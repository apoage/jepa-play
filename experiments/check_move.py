"""Can the frozen planner use a noisy post-action observation to request a refresh?"""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments import effect_reader, effect_sensor, exchange_control, exchange_fit, role_discrete
from jepa_play import predictive

ARMS = ("cost", "shuffle", "blind", "always", "never", "threshold")


def choose(p, residual, arm):
    """Only the projected discrepancy is available to the decision layer."""
    if arm not in ARMS:
        raise ValueError(arm)
    if arm in ("always", "never"):
        return jnp.full(residual.shape, arm == "always")
    if arm == "threshold":
        return residual > .002
    x = jnp.zeros_like(residual) if arm == "blind" else residual
    return effect_reader.logits(p, x) > 0


def plan(op, head, reader, x, desired, noise, projection, drop, arm):
    """Advance the private environment and the model's belief in separate states."""
    b, n, _ = x.shape
    goal = predictive.encode(op, desired)
    initial = predictive.encode(op, x)
    slots = jnp.arange(n)[None, :]
    rows = jnp.arange(b)[:, None]

    def step(state, error):
        actual, belief, ended, first = state
        cmd = exchange_control.select(head, belief, goal)
        move = (~ended) & (cmd != 0)
        left = jnp.where(move, (cmd - 1) // n, 0)[:, None]
        right = jnp.where(move, (cmd - 1) % n, 0)[:, None]
        flags = ((slots == left) | (slots == right)).astype(jnp.float32)
        predicted = role_discrete.hard_step(op, belief, flags)

        # The actuator state and the failure event stay inside the environment.
        applied = move & ~(first & drop)
        src = jnp.where(slots == left, right, jnp.where(slots == right, left, slots))
        actual = jnp.where(applied[:, None, None], actual[rows, src], actual)
        addresses = jnp.concatenate((left, right), axis=1)
        pair = exchange_control._safe_normalize(actual[rows, addresses])
        observed = pair @ projection + error

        forecast = exchange_control._safe_normalize(predicted[rows, addresses]) @ projection
        residual = jnp.mean((forecast - observed) ** 2, axis=(-2, -1))
        read = move & choose(reader, residual, arm)
        updated = jnp.where(read[:, None, None], actual, predicted)
        belief = jnp.where(move[:, None, None], updated, belief)
        trace = jnp.where(ended, -1, cmd), read, jnp.where(move, residual, 0.)
        return (actual, belief, ~move, first & ~move), trace

    init = initial, initial, jnp.zeros(b, bool), jnp.ones(b, bool)
    _, trace = jax.lax.scan(step, init, noise)
    return tuple(a.T for a in trace)


def eligible(summary, count):
    clean, failed = summary["normal"]["cost"], summary["drop"]["cost"]
    if not failed["attempted"]:
        return False
    baseline = sum(m["always"]["requests"] for m in summary.values())
    margin = all(failed["attempted"] == summary["drop"][a]["attempted"]
                 and failed["recovered"] - summary["drop"][a]["recovered"] >= .25 * failed["attempted"]
                 for a in ("never", "blind", "shuffle"))
    return bool(margin and clean["same"] == count and not clean["requests"]
                and clean["correct"] == failed["correct"] == count
                and failed["exact_reads"] == count and baseline > 0
                and 5 * (failed["requests"] + clean["requests"]) <= 3 * baseline)


def beats_prior(summary):
    """Match or improve paired completion, spending at most 60% of prior reads."""
    reads = lambda arm: sum(row[arm]["requests"] for row in summary.values())
    return (reads("prior") > 0 and reads("cost") * 5 <= 3 * reads("prior")
            and all(row["cost"]["correct"] >= row["prior"]["correct"]
                    for row in summary.values()))


def run(operators, heads, readers, out, dev, prior=None):
    from experiments.effect_audit import grade

    if jax.default_backend() != 'gpu' or len(jax.devices()) != 1:
        raise RuntimeError('select one leased GPU')
    out.mkdir(exist_ok=False, parents=True)
    roll = jax.jit(plan, static_argnames=("arm",))
    raw, decisions = {}, {}
    b = 16 if dev else 512
    seed_base = 925500 if prior is None else 933500
    arms = ARMS if prior is None else (*ARMS, "prior")
    for n in (3, 5, 8, 16):
        x, dest, goal = exchange_fit.observations(11 if dev else seed_base + n, b, n)
        raw[f"goal-{n}"] = goal
        rng = np.random.default_rng(11 if dev else seed_base + 300 + n)
        noise = rng.normal(0, .02, (n + 1, b, 2, 8)).astype(np.float32)
        for seed in (11, 12, 13):
            op = exchange_fit.load_operator(operators / f"jepa-{seed}.npz")
            h = exchange_fit.load_operator(heads / f"head-{seed}.npz")
            gates = {k: exchange_fit.load_operator(readers / f"{k}-{seed}.npz")
                     for k in ("cost", "shuffle")}
            if prior is not None:
                gates["prior"] = exchange_fit.load_operator(prior / f"cost-{seed}.npz")
            key = f"{seed}-{n}"
            results = {}
            for mode in ("normal", "drop"):
                stats = {}
                for arm in arms:
                    p = gates.get(arm, gates["cost"])
                    tape, reads, residual = map(np.asarray, roll(
                        op, h, p, x, dest, noise, effect_sensor.projection(), mode == "drop",
                        "cost" if arm == "prior" else arm))
                    if not np.isfinite(residual).all():
                        raise ValueError("nonfinite sensor discrepancy")
                    stats[arm] = grade(tape, reads, goal, mode == "drop")
                    for name, value in (("tape", tape), ("reads", reads), ("residual", residual)):
                        raw[f"{key}-{mode}-{arm}-{name}"] = value
                reference = raw[f"{key}-normal-never-tape"]
                for arm in arms:
                    tape = raw[f"{key}-{mode}-{arm}-tape"]
                    stats[arm]["same"] = int((tape == reference).all(axis=1).sum())
                    np.testing.assert_array_equal(tape[:, 0], reference[:, 0])
                results[mode] = stats
            passed = not dev and eligible(results, b)
            if prior is not None:
                passed = passed and beats_prior(results)
            decisions[key] = dict(results=results, passed=passed)
        print(n, "slots complete", flush=True)
    np.savez_compressed(out / "raw.npz", **raw)
    (out / "scores.json").write_text(json.dumps(decisions, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("operators", "heads", "readers", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--prior", type=Path, help="Round 183. Compare with round 182 on fresh worlds.")
    with jax.default_matmul_precision("highest"):
        run(**vars(parser.parse_args()))

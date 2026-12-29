"""Evaluate selective writes and score every proposal, including ignored reports."""
import argparse
from itertools import product
import json
from pathlib import Path

import jax
import numpy as np

from experiments import audit_replay, audit_grade, corroborate, inspect_core
from experiments import joint_retention_eval as legacy
from experiments import keyed_history, keyed_eval, keyed_replay, live_store, report_gate, verified_store

RUNS = ("endpoint", "direct", "shuffled", "authored", "all", "raw", "reset", "swap", "erase")
STEP = jax.jit(inspect_core.step)
PREFIX = jax.jit(report_gate.prefix, static_argnames=("mode",))


def continued_rollout(batch, policy, gate, obs, arm):
    """Advance the unchanged body from the hidden state and the last committed action."""
    mode = arm if arm in ("authored", "all") else "hard"
    h, prev, prefix, writes = PREFIX(policy, gate, obs, mode=mode)
    if not np.isfinite(h).all():
        raise ValueError("nonfinite hidden state")
    if arm == "reset":
        h = np.zeros_like(h)
    env = verified_store.Env(batch)
    x = env.reset()
    actions = np.full((len(x), keyed_replay.BODY_TICKS), -1, np.int32)
    done = np.zeros(len(x), bool)
    for t in range(actions.shape[1]):
        h, scores = STEP(policy, h, keyed_replay._normalize_sign(x), prev)
        if not np.isfinite(scores).all():
            raise ValueError("nonfinite action")
        prev = np.asarray(scores).argmax(-1).astype(np.int32)
        actions[~done, t] = prev[~done]
        x, done, correct, premature = env.step(prev)
        if done.all():
            break
    return (np.asarray(prefix), actions, done, correct, premature,
            env.primary_reads.copy(), env.secondary_reads.copy()), np.asarray(writes)


def summarize(groups, dev=False, *, raw_inputs=False):
    decision = {}
    for gap in legacy.GAP_KEYS:
        def winners(group):
            return set.intersection(*(set(stats[gap]["won"]) for stats in groups[group].values()))

        retained = winners("legacy") & winners("history")
        held = winners("endpoint")
        errors = {k: sum(stats[gap].get(k, 0) for name in ("legacy", "history", "endpoint")
                         for stats in groups[name].values()) for k in keyed_eval.ERRORS}
        controls = (("random", "shuffled", "reset", "swap") if raw_inputs
                    else ("shuffled", "all", "raw", "reset", "swap"))
        lead = {k: len(held) - len(winners(k)) for k in controls}
        runs = RUNS + ("random", "scalar") if raw_inputs else RUNS
        tick_hits = sum(s[gap]["tick_hits"] for s in groups["endpoint"].values())
        ticks = sum(s[gap]["ticks"] for s in groups["endpoint"].values())
        decision[gap] = dict(retained=len(retained), joint=len(held & retained),
                             worlds={k: len(winners(k)) for k in (*runs, "familiar", "stress")},
                             errors=errors, lead=lead, writes=[tick_hits, ticks],
                             passed=not dev and len(held & retained) >= 58 and not any(errors.values())
                             and min(lead.values()) >= 20 and tick_hits > .99 * ticks)
        if raw_inputs:
            scalar = len(winners("scalar") & retained)
            decision[gap]["scalar_joint"] = scalar
            decision[gap]["passed"] &= len(held & retained) >= scalar - 2
    return decision


def evaluate(fits, out, seed, dev, *, matcher=None):
    out.mkdir(exist_ok=False, parents=True)
    start = 911500 if matcher is not None else 901500
    runs = RUNS + ("random", "scalar") if matcher is not None else RUNS
    seeds = [11] if dev else range(start, start + 64)
    policy = legacy._load_params(fits / f"policy-{seed}.npz")
    gates = {}
    for name in ("endpoint", "direct", "shuffled"):
        with np.load(fits / f"{name}-{seed}.npz", allow_pickle=False) as data:
            gates[name] = {k: data[k] for k in ("w", "b")}
    groups, raw = {}, {}

    def record(group, key, trace, stats):
        groups.setdefault(group, {})[key] = stats
        for i, a in enumerate(trace):
            raw[f"{group}-{key}-{i}"] = np.asarray(a, dtype=np.int8)

    # These earlier protocols have no keyed prefix. Evaluate them once per frozen policy.
    for mode in legacy.ALL_MODES:
        missing = mode in legacy.MISSING_MODES
        batch = (live_store if missing else verified_store).build(seeds, legacy.GAPS, mode)
        env = legacy.MissingStoreWrapper(batch) if missing else verified_store.Env(batch)
        trace = legacy.run.rollout(batch, policy, env=env, step_fn=STEP)
        invalid = env.invalid_verify if missing else legacy.invalid_attempts(trace[0])
        trace += (invalid, env.primary_reads, env.secondary_reads)
        record("stress" if mode == "silent" else "legacy", mode,
               trace, legacy.score_mode(batch, *trace))

    for mode in audit_replay.ALLOWED_MODES:
        batch = verified_store.build(seeds, legacy.GAPS, mode)
        expert = corroborate.expert(batch)
        expected = np.where(expert["mask"], expert["actions"], -1)
        for sign in (-1, 1):
            trace = audit_replay.rollout(batch, policy, sign, step_fn=STEP)
            record("history", f"{mode}_{sign}", trace, audit_grade.grade(batch, trace))
            for layout, d0, d1 in product((*keyed_eval.HELD, "ABAB"), (-1, 1), (-1, 1)):
                key = f"{mode}_{sign}_{layout}_{d0}_{d1}"
                reference = np.array([v == "A" for v in layout])
                for arm in runs if layout in keyed_eval.HELD else ("familiar",):
                    obs = keyed_history.prefix(batch, sign, (d0, d1), layout,
                                               arm if arm in ("swap", "erase") else "normal")
                    if arm == "raw":
                        trace = keyed_replay.rollout(batch, policy, obs, step_fn=STEP)
                        record(arm, key, trace, keyed_eval.grade(batch, trace, expected))
                        continue
                    gate = gates.get(arm, gates["endpoint"])
                    if matcher is not None and arm not in ("authored", "all", "scalar"):
                        gate, obs = matcher(batch, sign, (d0, d1), layout, arm)
                    trace, writes = continued_rollout(batch, policy, gate, obs, arm)
                    stats = keyed_eval.grade(batch, trace, expected)
                    for gap in legacy.GAP_KEYS:
                        selected = writes[batch["gap"] == int(gap)]
                        stats[gap].update(tick_hits=int((selected == reference).sum()), ticks=int(selected.size))
                    record(arm, key, (*trace, writes), stats)
        print(seed, mode, "complete", flush=True)
    np.savez_compressed(out / "raw.npz", **raw)
    (out / "scores.json").write_text(json.dumps(groups))
    (out / "decision.json").write_text(json.dumps(
        summarize(groups, dev, raw_inputs=matcher is not None), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fits", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, required=True, choices=legacy.FITS)
    parser.add_argument("--dev", action="store_true")
    with jax.default_matmul_precision("highest"):
        evaluate(**vars(parser.parse_args()))

"""J233. Prospective transfer from one-step cycles to paired open paths."""

import argparse
import hashlib
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from experiments import random_bindings as rb
from experiments import text_transitions as tt
from experiments import token_routing as routing
from experiments import unseen_names as un

SEEDS = (247, 248, 249)
CASES = 512
STEPS = 8
ARMS = ("control", "crossed")
CONFIG = dict(
    seeds=list(SEEDS), cases=CASES, steps=STEPS, paths=2, nodes_per_path=12,
    crossed_edge=4, prompt_offset=8, entity_offset=5, batch_offset=4,
    binding_offset=rb.BINDING_RNG_OFFSET, train_steps=tt.TRAIN_STEPS,
    train_cycles=tt.TRAIN_CYCLES, batch_size=tt.BATCH_SIZE, learning_rate=tt.LEARNING_RATE,
    parameters=50950, attention_temperature=tt.ATTN_TEMP, dimension=tt.EMB_DIM,
    training="J232 single update", feedback="continuous", arms=list(ARMS),
    follows=tt.VERB_FOLLOWS, precedes=tt.VERB_PRECEDES,
    prefix_min=.95, both4_min=.95, both8_min=.90, margin_min=.40,
)


def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def generate(seed, count=CASES):
    """Arrays have leading axes [condition, pair], except the shared starts."""
    rng = np.random.default_rng(seed * 1000 + 8)
    clauses = np.empty((2, count, 22, 3), np.int32)
    starts = np.empty(count, np.int32)
    targets = np.empty((2, count, STEPS), np.int32)
    seen = set()
    for i in range(count):
        paths = rng.permutation(24).reshape(2, 12)
        a, b = paths
        starts[i] = a[0]
        targets[:, i] = a[1:9]
        targets[1, i, 3:] = b[4:9]
        src = paths[:, :-1].ravel()
        dest = paths[:, 1:].ravel()
        swapped = dest.copy()
        swapped[[3, 14]] = dest[[14, 3]]
        flip = rng.integers(0, 2, size=22).astype(bool)
        order = rng.permutation(22)
        for surface, dst in zip(clauses[:, i], (dest, swapped)):
            surface[:] = np.column_stack((
                np.where(flip, dst, src),
                np.where(flip, tt.VERB_PRECEDES, tt.VERB_FOLLOWS),
                np.where(flip, src, dst),
            ))[order]
            key = tuple(sorted(map(tuple, surface)))
            if key in seen:
                raise ValueError("Repeated prompt")
            seen.add(key)
        left, right = clauses[:, i]
        if np.count_nonzero(left != right) != 2 or not np.array_equal(
            np.sort(left.ravel()), np.sort(right.ravel())
        ):
            raise ValueError("Invalid paired intervention")
    return clauses, starts, targets


def infer(params, vocab, clauses, starts):
    """One condition. No paths, targets or symbolic traversal available here."""
    table = jnp.asarray(vocab)
    inputs = table[clauses].reshape(len(starts), 22, 3 * tt.EMB_DIM)
    states = routing.rollout_continuous(
        params, inputs, tt.l2_normalize(table[starts]), steps=STEPS
    )
    _, scores = un.score_states_full(states, table[:24])
    return np.asarray(scores, dtype=np.float32)


def metrics(pred, targets):
    correct = pred == targets
    both = correct.all(axis=0)
    old, new = pred[:, :, -1]
    end = targets[1, :, -1]
    return dict(
        by_step=dict(zip(ARMS, correct.mean(axis=1).tolist())),
        prefix_both=float(both[:, :3].all(axis=1).mean()),
        both4=float(both[:, 3].mean()), both8=float(both[:, 7].mean()),
        switch_correct8=float(((old != new) & (new == end)).mean()),
        stale8=float((old == end).mean()),
        single8=float((pred[1, :, 0] == end).mean()),
    )


def gate(m, split, frozen):
    final = m["by_step"]["crossed"][-1]
    return dict(
        split=split, frozen=frozen,
        prefix=m["prefix_both"] >= CONFIG["prefix_min"],
        paired4=m["both4"] >= CONFIG["both4_min"],
        paired8=m["both8"] >= CONFIG["both8_min"],
        stale_margin=final - m["stale8"] >= CONFIG["margin_min"],
        single_margin=final - m["single8"] >= CONFIG["margin_min"],
    )


def evaluate(seed, fit):
    params = fit["params"]
    base, _ = tt.make_embeddings(seed)
    vocab, bank = un.make_new_embeddings(seed, base)
    split = (
        np.array_equal(vocab[24:], base[24:])
        and len({digest(row) for row in vocab}) == 26
        and len(fit["train_row_hashes"]) == tt.TRAIN_STEPS * tt.NUM_ENTITIES
        and routing.check_no_dup_entity_vectors(fit["train_row_hashes"], [bank])
    )
    clauses, starts, targets = generate(seed)
    scores = np.stack([infer(params, vocab, arm, starts) for arm in clauses])
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite cosine score")
    pred = scores.argmax(axis=-1)
    symbolic = np.array([
        [tt.symbolic_traverse(row, start, STEPS) for row, start in zip(arm, starts)]
        for arm in clauses
    ])
    if not np.array_equal(symbolic, targets):
        raise ValueError("Symbolic traversal disagrees with generator")
    after = tt.params_fingerprint(params)
    m = metrics(pred, targets)
    checks = gate(m, split, fit["fp_trained"] == after != fit["fp_init"])
    return dict(
        seed=seed, checks=checks, passed=all(checks.values()), metrics=m,
        symbolic_by_step=(symbolic == targets).mean(axis=1).tolist(),
        training={k: fit[k] for k in (
            "n_params", "first_loss", "last_loss", "fp_init", "fp_trained",
            "batch_sha256", "tables_sha256",
        )},
        fp_after=after,
        sha256=dict(bank=digest(bank), verbs=digest(vocab[24:]), clauses=digest(clauses),
                    starts=digest(starts), targets=digest(targets), scores=digest(scores)),
        clauses=clauses.tolist(), starts=starts.tolist(), targets=targets.tolist(),
        predictions=pred.tolist(), scores=scores.tolist(),
    )


def report(results):
    lines = [
        "# J233. Crossing two open paths", "",
        "J232 trained 50,950 parameters per seed on one update of a 12-cycle with "
        "random bindings and fixed verbs. All three fits froze before the first "
        "paired prompt. Each seed used 512 pairs and a fresh bank of 24 codes. "
        "Local integer IDs recur. Both arms share verb flips and clause order. "
        "Only the destinations of the two fourth edges change among 22 clauses. "
        "Eight continuous updates precede nearest-code scoring.", "",
        "Each seed requires split and freeze checks, 95% paired correctness "
        "through step 3 and at step 4, 90% paired at step 8, and a 40 percentage "
        "point crossed advantage over each control. Each repeat must pass separately.", "",
        "| Seed | Condition | " + " | ".join(f"k{k}" for k in range(1, 9)) + " |",
        "|---|---|" + "---|" * 8,
    ]
    for row in results:
        for name, rates in row["metrics"]["by_step"].items():
            lines.append(f"| {row['seed']} | {name} | " + " | ".join(f"{r:.2%}" for r in rates) + " |")
    lines += [
        "", "| Seed | Prefix | Both 4 | Both 8 | Switch correct | Stale | Single | Split | Frozen | Pass |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in results:
        fields = ("prefix_both", "both4", "both8", "switch_correct8", "stale8", "single8")
        rates = " | ".join(f"{row['metrics'][k]:.2%}" for k in fields)
        checks = row["checks"]
        lines.append(f"| {row['seed']} | {rates} | {checks['split']} | {checks['frozen']} | {row['passed']} |")
    lines += [
        "", "Switch correct counts changed predictions that reach the crossed endpoint "
        "over all pairs. Stale scores the original eighth prediction against that "
        "endpoint. Single scores the crossed first prediction against it. Both "
        "controls aim at different nodes by design. Independent symbolic traversal "
        "matches every target in both conditions.", "",
        "This measures fixed-depth transfer on synthetic text. It does not evaluate "
        "a trained direct predictor, autonomous stopping or general language.", "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("notes/results"))
    out = parser.parse_args().output_dir
    fits = {}
    for seed in SEEDS:
        fit = routing.train_seed(seed)
        if fit["n_params"] != CONFIG["parameters"]:
            raise ValueError("Unexpected parameter count")
        fits[seed] = fit
    results = [evaluate(seed, fits[seed]) for seed in SEEDS]
    payload = dict(
        config=CONFIG,
        config_sha256=hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest(),
        results=results, passed=all(row["passed"] for row in results),
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "crossed-paths.json").write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False))
    (out / "crossed-paths.md").write_text(report(results))
    print(report(results))


if __name__ == "__main__":
    main()

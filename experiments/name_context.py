"""Combine static J15 uniform rows with isolated contextual name vectors.

Rung 1 round 3 comparison against J15's uniform average on the same previously
seen 40 training / 55 evaluation groups (156 candidates).

Frozen composition (no tuning, no candidate/role/label access):
1. Unit-normalize each contextual row from `.data/name-context/names.npz`.
2. Subtract the mean of unit-normalized contextual rows of unique training names
   only (including training distractors).
3. Unit-normalize each centered contextual row again.
4. Primary (`combined`): concatenate each J15 canonical uniform unit vector
   with its centered contextual unit vector and divide by sqrt(2).

Controls:
- `uniform`: J15 canonical uniform unit average.
- `context`: centered contextual unit vector alone.
- `permuted`: same concatenation with contextual rows randomly permuted within
  each split independently via a single `np.random.default_rng(18)` applied to
  sorted training names then sorted evaluation names.
"""
import argparse
import hashlib
import json
from pathlib import Path

import jax
import numpy as np

from experiments import multitoken
from experiments.piece_length import paired_vs_uniform, shared_subwords, unit
from experiments.relations import ROOT

SEED = 18


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_context(path, expected_names):
    with np.load(path, allow_pickle=False) as f:
        raw_names = [str(n) for n in f["names"]]
        raw_vectors = np.asarray(f["vectors"], dtype=np.float32)

    if len(raw_names) != len(set(raw_names)):
        raise ValueError("duplicate names in context file")
    expected_set = set(expected_names)
    actual_set = set(raw_names)
    if actual_set != expected_set:
        missing = sorted(expected_set - actual_set)[:5]
        extra = sorted(actual_set - expected_set)[:5]
        raise ValueError(f"name mismatch: missing={missing}, extra={extra}")
    if raw_vectors.ndim != 2 or raw_vectors.shape[0] != len(raw_names):
        raise ValueError(f"bad context vector shape: {raw_vectors.shape}")
    if not np.isfinite(raw_vectors).all():
        raise ValueError("non-finite values in context vectors")
    norms = np.linalg.norm(raw_vectors, axis=-1)
    if np.any(norms <= 1e-12):
        raise ValueError("zero-norm rows in context vectors")

    return dict(zip(raw_names, raw_vectors, strict=True))


def center_context(context_map, train_names):
    train_sorted = sorted(set(train_names))
    unit_map = {
        name: unit(np.asarray(vec, dtype=np.float64))
        for name, vec in context_map.items()
    }
    mean_vec = np.stack([unit_map[name] for name in train_sorted]).mean(axis=0)
    return {
        name: unit(vec - mean_vec).astype(np.float32)
        for name, vec in unit_map.items()
    }


def concat_norm(uniform_map, context_map):
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    return {
        name: (
            np.concatenate(
                [
                    np.asarray(uniform_map[name], dtype=np.float32),
                    np.asarray(context_map[name], dtype=np.float32),
                ]
            )
            * np.float32(inv_sqrt2)
        )
        for name in uniform_map
    }


def permute_within_splits(context_map, train_names, eval_names, seed=SEED):
    train_sorted = sorted(set(train_names))
    eval_sorted = sorted(set(eval_names))
    overlap = set(train_sorted) & set(eval_sorted)
    if overlap:
        raise ValueError(f"overlapping names between splits: {sorted(overlap)[:5]}")
    expected = set(train_sorted) | set(eval_sorted)
    if set(context_map) != expected:
        raise ValueError("context_map keys must exactly equal train_names | eval_names")

    rng = np.random.default_rng(seed)
    permuted = {}
    for split in (train_sorted, eval_sorted):
        order = rng.permutation(len(split))
        for dst_idx, src_idx in enumerate(order):
            permuted[split[dst_idx]] = context_map[split[src_idx]]
    return permuted


def check_gates(arms):
    base = arms["uniform"]["results"]["routed"]["by_length"]
    cap_multi = base["capital_multiple"]
    cap_single = base["capital_single"]
    adj_total = arms["uniform"]["results"]["routed"]["adjective"]
    assert cap_multi == [5, 33], f"unexpected baseline capital_multiple: {cap_multi}"
    assert cap_single == [20, 22], f"unexpected baseline capital_single: {cap_single}"
    assert adj_total == 46, f"unexpected baseline adjective: {adj_total}"

    prim = arms["combined"]["results"]["routed"]
    perm = arms["permuted"]["results"]["routed"]
    p_multi = prim["by_length"]["capital_multiple"][0]
    r_multi = perm["by_length"]["capital_multiple"][0]
    p_single = prim["by_length"]["capital_single"][0]
    p_adj = prim["adjective"]

    checks = dict(
        capital_multiple_at_least_9=p_multi >= 9,
        beats_permuted_by_2=p_multi - r_multi >= 2,
        retains_capital_single_19=p_single >= 19,
        retains_adjective_44=p_adj >= 44,
    )
    return dict(passed=all(checks.values()), checks=checks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=ROOT / ".data")
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    context_path = data_root / "name-context" / "names.npz"

    pieces, vectors, training, groups = multitoken.data(data_root)
    lengths = {w: len(seqs[0]) for w, seqs in pieces.items()}
    names = sorted({w for g in groups for w in g[1:] if w != "-"})
    train_names = sorted({w for g in training for w in g if w != "-"})
    eval_names = sorted({w for g in groups for w in g if w != "-"})

    assert len(training) == 40, f"expected 40 training groups, got {len(training)}"
    assert len(groups) == 55, f"expected 55 eval groups, got {len(groups)}"
    assert len(names) == 156, f"expected 156 candidates, got {len(names)}"
    assert not (set(train_names) & set(eval_names)), "overlapping full entity names"

    context_raw = load_context(context_path, pieces.keys())
    uniform_table = multitoken.pool(pieces, vectors, multi=False)
    context_centered = center_context(context_raw, train_names)
    combined_table = concat_norm(uniform_table, context_centered)
    permuted_context = permute_within_splits(context_centered, train_names, eval_names, seed=SEED)
    permuted_table = concat_norm(uniform_table, permuted_context)

    tables = {
        "uniform": uniform_table,
        "context": context_centered,
        "combined": combined_table,
        "permuted": permuted_table,
    }

    arms = {label: multitoken.run(table, training, groups, names, lengths) for label, table in tables.items()}
    gates = check_gates(arms)

    u_ans = arms["uniform"]["results"]["routed"]["answers"]
    is_cap_multi = lambda g: max(lengths[g[0]], lengths[g[1]]) > 1
    is_cap_single = lambda g: max(lengths[g[0]], lengths[g[1]]) == 1
    paired = {}
    for label in ("context", "combined", "permuted"):
        a_ans = arms[label]["results"]["routed"]["answers"]
        paired[label] = dict(
            capital_multiple=paired_vs_uniform(u_ans, a_ans, groups, 0, is_cap_multi),
            capital_single=paired_vs_uniform(u_ans, a_ans, groups, 0, is_cap_single),
            capital_all=paired_vs_uniform(u_ans, a_ans, groups, 0),
            adjective_all=paired_vs_uniform(u_ans, a_ans, groups, 1),
        )

    context_dim = next(iter(context_centered.values())).shape[0]
    static_dim = next(iter(uniform_table.values())).shape[0]
    report = dict(
        seed=SEED,
        gain=0.5,
        deterministic=True,
        planning=False,
        training=len(training),
        groups=len(groups),
        candidates=len(names),
        train_unique_names=len(train_names),
        eval_unique_names=len(eval_names),
        total_names=len(pieces),
        shared_subwords=shared_subwords(pieces, training, groups),
        static_dim=int(static_dim),
        context_dim=int(context_dim),
        context_file_sha256=sha256_file(context_path),
        device=jax.devices()[0].device_kind,
        gates=gates,
        paired_vs_uniform=paired,
        arms={
            label: {
                "routed_answers": arm["results"]["routed"]["answers"],
                "type_correct": arm["type_correct"],
                "passed_multitoken": arm["passed"],
                "results": {
                    k: {rk: rv for rk, rv in v.items() if rk != "answers"}
                    for k, v in arm["results"].items()
                },
            }
            for label, arm in arms.items()
        },
    )

    out_path = ROOT / "notes/results/name-context.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    print(
        f"device={report['device']} shared_subwords={report['shared_subwords']} "
        f"train_names={len(train_names)} eval_names={len(eval_names)} passed={gates['passed']}"
    )
    print("gates:", gates["checks"])
    for label, arm in arms.items():
        r = arm["results"]["routed"]
        print(
            label,
            f"cap_multi={r['by_length']['capital_multiple']}",
            f"cap_single={r['by_length']['capital_single']}",
            f"adj={r['adjective']}/{len(groups)}",
            f"both={r['both']}/{len(groups)}",
            f"type={arm['type_correct']}/{len(names)}",
        )
    print("paired_vs_uniform:", json.dumps(paired))


if __name__ == "__main__":
    main()

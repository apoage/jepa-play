"""Static piece-length-weighted pooling on multi-token names.

Rung 1 round 1 exploratory comparison against J15's naive uniform average on
the same previously seen 40 training / 55 evaluation groups (156 candidates).
Primary arm weights each unit-normalized piece in the canonical (first,
space-prefixed) tokenization by squared byte-level surface length excluding a
single leading 'Ġ' marker (minimum 1). Controls are uniform pooling and the
same squared weights reversed within each name.
"""
import argparse
import json
from math import comb
from pathlib import Path

import jax
import numpy as np

from experiments import multitoken
from experiments.relations import ROOT


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def piece_weight(surface):
    if surface.startswith("Ġ"):
        surface = surface[1:]
    length = max(1, len(surface))
    return float(length * length)


def pool_weighted(pieces, vectors, surfaces, reverse=False):
    result = {}
    for word, seqs in pieces.items():
        seq = seqs[0]
        vecs = unit(np.stack([vectors[i] for i in seq]))
        weights = np.array([piece_weight(surfaces[str(i)]) for i in seq], dtype=np.float64)
        if reverse:
            weights = weights[::-1]
        weighted = (vecs.astype(np.float64) * weights[:, None]).sum(axis=0)
        result[word] = unit(weighted).astype(vecs.dtype)
    return result


def sign_test_two_sided(gains, losses):
    n = gains + losses
    if n == 0:
        return 1.0
    k = min(gains, losses)
    tail = sum(comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def paired_vs_uniform(uniform_answers, arm_answers, groups, j, subset=None):
    gains = 0
    losses = 0
    for g in groups:
        if subset is not None and not subset(g):
            continue
        target = g[j + 1]
        u_ok = uniform_answers[g[0]][j] == target
        a_ok = arm_answers[g[0]][j] == target
        if a_ok and not u_ok:
            gains += 1
        elif u_ok and not a_ok:
            losses += 1
    return dict(gains=gains, losses=losses, discordances=gains + losses,
                sign_test_p=sign_test_two_sided(gains, losses))


def shared_subwords(pieces, training, groups):
    train_words = {w for g in training for w in g if w != "-"}
    eval_words = {w for g in groups for w in g if w != "-"}
    train_ids = {i for w in train_words for i in pieces[w][0]}
    eval_ids = {i for w in eval_words for i in pieces[w][0]}
    return len(train_ids & eval_ids)


def check_gates(arms):
    base = arms["uniform"]["results"]["routed"]["by_length"]
    cap_multi = base["capital_multiple"]
    cap_single = base["capital_single"]
    adj_total = arms["uniform"]["results"]["routed"]["adjective"]
    assert cap_multi == [5, 33], f"unexpected baseline capital_multiple: {cap_multi}"
    assert cap_single == [20, 22], f"unexpected baseline capital_single: {cap_single}"
    assert adj_total == 46, f"unexpected baseline adjective: {adj_total}"

    prim = arms["length_squared"]["results"]["routed"]
    rev = arms["reversed"]["results"]["routed"]
    p_multi = prim["by_length"]["capital_multiple"][0]
    r_multi = rev["by_length"]["capital_multiple"][0]
    p_single = prim["by_length"]["capital_single"][0]
    p_adj = prim["adjective"]

    checks = dict(
        capital_multiple_at_least_9=p_multi >= 9,
        beats_reversed_by_2=p_multi - r_multi >= 2,
        retains_capital_single_19=p_single >= 19,
        retains_adjective_44=p_adj >= 44,
    )
    return dict(passed=all(checks.values()), checks=checks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=ROOT / ".data")
    args = parser.parse_args()

    data_root = args.data_root.resolve()

    pieces, vectors, training, groups = multitoken.data(data_root)
    surfaces = json.loads((data_root / "glimmer-tokens" / "requested.json").read_text())
    lengths = {w: len(seqs[0]) for w, seqs in pieces.items()}
    names = sorted({w for g in groups for w in g[1:] if w != "-"})

    assert len(training) == 40, f"expected 40 training groups, got {len(training)}"
    assert len(groups) == 55, f"expected 55 eval groups, got {len(groups)}"
    assert len(names) == 156, f"expected 156 candidates, got {len(names)}"

    tables = {
        "uniform": multitoken.pool(pieces, vectors, multi=False),
        "length_squared": pool_weighted(pieces, vectors, surfaces, reverse=False),
        "reversed": pool_weighted(pieces, vectors, surfaces, reverse=True),
    }

    arms = {}
    for label, table in tables.items():
        arms[label] = multitoken.run(table, training, groups, names, lengths)

    gates = check_gates(arms)
    u_ans = arms["uniform"]["results"]["routed"]["answers"]
    is_cap_multi = lambda g: max(lengths[g[0]], lengths[g[1]]) > 1
    is_cap_single = lambda g: max(lengths[g[0]], lengths[g[1]]) == 1
    paired = {}
    for label in ("length_squared", "reversed"):
        a_ans = arms[label]["results"]["routed"]["answers"]
        paired[label] = dict(
            capital_multiple=paired_vs_uniform(u_ans, a_ans, groups, 0, is_cap_multi),
            capital_single=paired_vs_uniform(u_ans, a_ans, groups, 0, is_cap_single),
            capital_all=paired_vs_uniform(u_ans, a_ans, groups, 0),
            adjective_all=paired_vs_uniform(u_ans, a_ans, groups, 1),
        )

    report = dict(
        seed=None,
        gain=0.5,
        deterministic=True,
        planning=False,
        training=len(training),
        groups=len(groups),
        candidates=len(names),
        shared_subwords=shared_subwords(pieces, training, groups),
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

    out_path = ROOT / "notes/results/piece-length.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    print(f"device={report['device']} shared_subwords={report['shared_subwords']} passed={gates['passed']}")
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

"""Static alternate-spelling consensus pooling on multi-token names.

Rung 1 round 2 exploratory comparison against J15's naive uniform average on
the same previously seen 40 training / 55 evaluation groups (156 candidates).

Frozen rule (no tuning, no candidate/role/label access):
For each name, take only its first (canonical) tokenization as values.
For each unit-normalized canonical piece with token ID t, compute its cosine
with the unit-normalized mean of the OTHER unit-normalized piece vectors in
each alternative tokenization (excluding any occurrence of token ID t from
that alternative, skipping empty alternatives). Average those cosines over
nonempty alternatives (0.0 if none). Apply softmax at temperature 0.05 across
canonical positions. Unit-normalize the weighted sum of unit canonical values.

Controls: uniform (J15) and reversed (same consensus weights reversed within
each canonical name).
"""
import argparse
import json
from pathlib import Path

import jax
import numpy as np

from experiments import multitoken
from experiments.relations import ROOT
from experiments.piece_length import paired_vs_uniform, shared_subwords, unit

TEMPERATURE = 0.05


def softmax(x, temperature=TEMPERATURE):
    scaled = np.asarray(x, dtype=np.float64) / temperature
    scaled = scaled - np.max(scaled)
    exp = np.exp(scaled)
    return exp / np.sum(exp)


def consensus_weights(seqs, vectors, temperature=TEMPERATURE):
    canon = seqs[0]
    alts = seqs[1:]
    scores = np.zeros(len(canon), dtype=np.float64)

    for p, tid in enumerate(canon):
        v = unit(vectors[tid].astype(np.float64))
        cosines = []
        for alt in alts:
            other_ids = [i for i in alt if i != tid]
            if not other_ids:
                continue
            other_vecs = unit(np.stack([vectors[i].astype(np.float64) for i in other_ids]))
            other_mean = unit(other_vecs.mean(axis=0))
            cosines.append(float(np.dot(v, other_mean)))
        scores[p] = float(np.mean(cosines)) if cosines else 0.0

    return softmax(scores, temperature=temperature)


def pool_consensus(pieces, vectors, reverse=False, temperature=TEMPERATURE):
    result = {}
    weights_by_word = {}
    for word, seqs in pieces.items():
        canon = seqs[0]
        vecs = unit(np.stack([vectors[i] for i in canon]))
        w = consensus_weights(seqs, vectors, temperature=temperature)
        weights_by_word[word] = w
        if reverse:
            w = w[::-1]
        weighted = (vecs.astype(np.float64) * w[:, None]).sum(axis=0)
        result[word] = unit(weighted).astype(vecs.dtype)
    return result, weights_by_word


def count_changed_weights(weights_by_word):
    changed = 0
    for w in weights_by_word.values():
        if len(w) <= 1:
            continue
        unif = np.full_like(w, 1.0 / len(w))
        if not np.allclose(w, unif, atol=1e-12, rtol=0.0):
            changed += 1
    return changed


def check_gates(arms):
    base = arms["uniform"]["results"]["routed"]["by_length"]
    cap_multi = base["capital_multiple"]
    cap_single = base["capital_single"]
    adj_total = arms["uniform"]["results"]["routed"]["adjective"]
    assert cap_multi == [5, 33], f"unexpected baseline capital_multiple: {cap_multi}"
    assert cap_single == [20, 22], f"unexpected baseline capital_single: {cap_single}"
    assert adj_total == 46, f"unexpected baseline adjective: {adj_total}"

    prim = arms["consensus"]["results"]["routed"]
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
    lengths = {w: len(seqs[0]) for w, seqs in pieces.items()}
    names = sorted({w for g in groups for w in g[1:] if w != "-"})

    assert len(training) == 40, f"expected 40 training groups, got {len(training)}"
    assert len(groups) == 55, f"expected 55 eval groups, got {len(groups)}"
    assert len(names) == 156, f"expected 156 candidates, got {len(names)}"

    uniform_table = multitoken.pool(pieces, vectors, multi=False)
    consensus_table, weights_by_word = pool_consensus(pieces, vectors, reverse=False)
    reversed_table, _ = pool_consensus(pieces, vectors, reverse=True)

    changed_weights = count_changed_weights(weights_by_word)

    tables = {
        "uniform": uniform_table,
        "consensus": consensus_table,
        "reversed": reversed_table,
    }

    arms = {}
    for label, table in tables.items():
        arms[label] = multitoken.run(table, training, groups, names, lengths)

    gates = check_gates(arms)
    u_ans = arms["uniform"]["results"]["routed"]["answers"]
    is_cap_multi = lambda g: max(lengths[g[0]], lengths[g[1]]) > 1
    is_cap_single = lambda g: max(lengths[g[0]], lengths[g[1]]) == 1
    paired = {}
    for label in ("consensus", "reversed"):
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
        temperature=TEMPERATURE,
        deterministic=True,
        planning=False,
        training=len(training),
        groups=len(groups),
        candidates=len(names),
        shared_subwords=shared_subwords(pieces, training, groups),
        changed_weights=changed_weights,
        total_names=len(pieces),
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

    out_path = ROOT / "notes/results/consensus.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    print(
        f"device={report['device']} shared_subwords={report['shared_subwords']} "
        f"changed_weights={changed_weights}/{len(pieces)} passed={gates['passed']}"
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

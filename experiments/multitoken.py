"""Static retrieval on every group. Pre-score criteria for the multi-form arm:
>=60% both right, >=15pp above raw cosine on individual questions. Capital
status requires >=10pp over raw in direct city comparisons, with at least
70% wins. Same 55 evaluation groups as transfer.py, no new holdout claim.
"""
import json

import jax
import numpy as np

from experiments.relations import ROOT, summarize
from experiments.transfer import load, score

DATA = ROOT / ".data"


def pool(pieces, vectors, multi):
    # Unit-normalize each piece so large norms alone cannot dominate the name.
    def unit(x):
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)

    result = {}
    for word, seqs in pieces.items():
        means = [unit(np.stack([vectors[i] for i in seq])).mean(0) for seq in (seqs if multi else seqs[:1])]
        result[word] = unit(unit(np.stack(means)).mean(0))
    return result


def data(data_root=DATA):
    tokens = data_root / "glimmer-tokens"
    pieces = json.loads((tokens / "pieces.json").read_text())
    with np.load(tokens / "pieces.npz") as f:
        vectors = dict(zip(f["ids"], f["vectors"], strict=True))
    groups = []
    for folder in ("relations", "relations-fresh"):
        original, rows = load(folder, data_root)
        for word, v in original.items():
            seq = pieces[word][0]
            if len(seq) == 1:
                np.testing.assert_array_equal(vectors[seq[0]], v)
        groups.append(rows)
    if {w for g in groups[0] for w in g} & {w for g in groups[1] for w in g} - {"-"}:
        raise ValueError("overlapping entity names")
    return pieces, vectors, *groups


def compare(out):
    base = out["raw"]
    routed, status = out["routed"], out["status"]
    n = len(routed["answers"])
    pairs = status["city_pairs"]
    return dict(retrieval=routed["both"] >= .6*n and routed["correct"]-base["correct"] >= .3*n,
                capital_status=status["beats_other_city"] >= .7*pairs and
                status["beats_other_city"]-base["beats_other_city"] >= .1*pairs)


def run(table, training, groups, names, lengths):
    city_pairs = [g for g in training if g[3] != "-"]
    arrays = [np.stack([table[g[i]] for g in rows]) for rows, i in
              [(training, 1), (training, 2), (city_pairs, 1), (city_pairs, 3), (groups, 0)]]
    scores, type_score = jax.device_get(score(*arrays, np.stack([table[w] for w in names])))
    # Oracle categories quantify the upper bound for a perfect type gate with cosine ranking.
    adjectives = {g[2] for g in groups}
    gate = np.array([w in adjectives for w in names])
    scores["oracle_type"] = np.where(np.stack([~gate, gate]), scores["raw"], -np.inf)
    out = {}
    for key, s in scores.items():
        result = summarize(s, groups, names)
        by_length = {}
        for j, kind in enumerate(("capital", "adjective")):
            for split in ("single", "multiple"):
                cases = [g for g in groups if (max(lengths[g[0]], lengths[g[j+1]]) > 1) == (split == "multiple")]
                right = sum(result["answers"][g[0]][j] == g[j+1] for g in cases)
                by_length[f"{kind}_{split}"] = [right, len(cases)]
        result["by_length"] = by_length
        out[key] = result
    return dict(results=out, passed=compare(out),
                type_correct=int(((type_score < 0) == gate).sum()))


def main():
    pieces, vectors, training, groups = data()
    lengths = {w: len(seqs[0]) for w, seqs in pieces.items()}
    names = sorted({w for g in groups for w in g[1:] if w != "-"})
    report = dict(seed=None, gain=.5, training=len(training), groups=len(groups), names=names,
                  lengths=lengths, device=jax.devices()[0].device_kind)
    for multi in (False, True):
        label = "forms" if multi else "standard"
        arm = run(pool(pieces, vectors, multi), training, groups, names, lengths)
        report[label] = arm
        print(label, len(names), arm["type_correct"], arm["passed"])
        for key, r in arm["results"].items():
            print(key, {k: v for k, v in r.items() if k != "answers"})
    (ROOT / "notes/results/multitoken.json").write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")


if __name__ == "__main__":
    main()

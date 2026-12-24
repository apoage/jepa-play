"""Fresh-bank test. Freeze the original 36 groups as training data.
With no target-country labels in the fit, require >=60% both right on >=12
complete groups, >=15 pp gain over cosine. Report capital vs other city
separately. A candidate may be present even if its country lacks a token.
"""
import json

import jax
import jax.numpy as jnp
import numpy as np

from experiments.relations import ROOT, normalize, summarize


def load(folder, data_root=ROOT / ".data"):
    with np.load(data_root / folder / "rows.npz") as f:
        return dict(zip(f["names"].tolist(), f["vectors"], strict=True)), f["groups"].tolist()


@jax.jit
def score(capitals, adjectives, cities, others, countries, candidates):
    c = normalize(capitals)
    a = normalize(adjectives)
    b = normalize(candidates)
    raw = normalize(countries) @ b.T
    sign = jnp.array([1., -1.])[None, :, None]
    base = jnp.broadcast_to(raw[:, None], (len(raw), 2, len(b)))
    delta = normalize((c-a).mean(0))
    # Nearest prototype by cosine. Compare types without the country.
    type_score = (normalize(c.mean(0)) - normalize(a.mean(0))) @ b.T
    gate = sign * type_score > 0
    # Extra exploratory control: learn capital vs other city from paired examples.
    status = normalize((normalize(cities)-normalize(others)).mean(0)) @ b.T
    return dict(raw=base, additive=base+.5*sign*(delta @ b.T),
                routed=jnp.where(gate, base, -jnp.inf),
                status=jnp.where(gate, base+(sign>0)*.5*status, -jnp.inf)), type_score


def by_question(scores, groups, names):
    """Report each relation independently when the other answer is unavailable."""
    output = {}
    for j, relation in enumerate(("capital", "adjective")):
        eligible = [i for i, g in enumerate(groups) if g[j+1] in names]
        alternate = [i for i in eligible if groups[i][3] in names] if j == 0 else []
        counts = {}
        for arm, values in scores.items():
            right = 0
            beats = 0
            for i in eligible:
                row = values[i, j]
                target = row[names.index(groups[i][j+1])]
                right += int((row >= target).sum() == 1)
                if i in alternate:
                    beats += int(target > row[names.index(groups[i][3])])
            counts[arm] = dict(correct=right, beats_other_city=beats if j == 0 else None)
        output[relation] = dict(eligible=len(eligible), city_pairs=len(alternate), scores=counts)
    return output


def main():
    old, source = load('relations')
    table, fresh = load('relations-fresh')
    training = [g for g in source if all(w in old for w in g[:3])]
    dual = [g for g in training if g[3] in old]
    if set(old) & set(table):
        raise ValueError("overlapping train/test words")
    eligible = [g for g in fresh if all(w in table for w in g[:3])]
    names = sorted({w for g in fresh for w in g[1:] if w in table})
    if not eligible or not dual:
        raise ValueError("insufficient coverage")
    arrays = [np.stack([old[g[i]] for g in rows]) for rows, i in
              [(training, 1), (training, 2), (dual, 1), (dual, 3)]]
    observed = [g for g in fresh if g[0] in table]
    complete = [i for i, g in enumerate(observed) if g in eligible]
    x = np.stack([table[g[0]] for g in observed])
    bank = np.stack([table[w] for w in names])
    scores, type_score = jax.device_get(score(*arrays, x, bank))
    results = {k: summarize(v[complete], eligible, names) for k, v in scores.items()}
    for key, values in scores.items():
        # A filtered-out target cannot win, even if the entire category was filtered.
        if not np.isfinite(values.max(axis=-1)).all():
            raise ValueError(f"{key} has an empty candidate category")
    n = len(eligible)
    routed, raw = results["routed"], results["raw"]
    report = dict(independent=by_question(scores, observed, names), seed=None, gain=.5, fit_groups=len(training), fit_city_pairs=len(dual),
                  test_groups=len(fresh), eligible=eligible, candidates=names,
                  predicted_city=[w for w, s in zip(names, type_score) if s > 0],
                  passed=n >= 12 and routed["both"] >= .6*n and routed["correct"]-raw["correct"] >= .3*n,
                  results=results)
    (ROOT / 'notes/results/transfer.json').write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n')
    print(n, len(names), report['passed'])
    for k, v in results.items():
        print(k, {name: value for name, value in v.items() if name != "answers"})


if __name__ == '__main__':
    main()

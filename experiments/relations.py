"""Steer frozen country vectors towards capitals or nationality adjectives.

Leave one country and its entire answer group out of the direction estimate.
Test over a shared candidate bank of capitals, adjectives and competing cities.
Before scoring: require both answers correct on >=60% of eligible countries
and >=15 points better per question than raw cosine. Also report errors against
same-country distractors, where the direction may only identify 'city'.
"""
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GAIN = 0.25


def normalize(x):
    return x / jnp.maximum(jnp.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


@jax.jit
def retrieve(country, capital, adjective, bank):
    # Each row represents a different held-out fit. No held-out targets in its mean.
    delta = normalize(capital) - normalize(adjective)
    keep = 1 - jnp.eye(len(country))
    direction = normalize(keep @ delta)
    q = normalize(country)[:, None, :]
    offsets = direction[:, None, :] * jnp.array([1., -1.])[None, :, None]
    candidates = normalize(bank).T
    return {
        "country_only": jnp.broadcast_to(q, offsets.shape) @ candidates,
        "relation_only": offsets @ candidates,
        "steered": (q + GAIN * offsets) @ candidates,
        "wrong_relation": (q - GAIN * offsets) @ candidates,
    }


GAINS = (0., .125, .25, .5, 1., 2., 4.)


@jax.jit
def calibrate(country, capital, adjective, bank, targets, owners):
    """Exploratory nested validation. Axes are outer fold, inner fold, relation, candidate."""
    n = len(country)
    delta = normalize(capital) - normalize(adjective)
    keep = 1 - jnp.eye(n)
    # Exclude both folds before computing each direction.
    directions = normalize((keep[:, None, :] * keep[None, :, :]) @ delta)
    relation = (directions @ normalize(bank).T)[:, :, None, :] * jnp.array([1., -1.])[None, None, :, None]
    base = (normalize(country) @ normalize(bank).T)[None, :, None, :]
    allowed = owners[None, :] != jnp.arange(n)[:, None]

    def count(gain):
        scores = jnp.where(allowed[:, None, None, :], base + gain * relation, -jnp.inf)
        unique = (scores == scores.max(axis=-1, keepdims=True)).sum(axis=-1) == 1
        right = (scores.argmax(axis=-1) == targets[None]) & unique
        return (right.all(axis=-1) * keep).sum(axis=1)

    index = jax.vmap(count)(jnp.array(GAINS)).argmax(axis=0)
    return jnp.array(GAINS)[index]


def summarize(scores, groups, names):
    targets = np.array([[names.index(x) for x in group[1:3]] for group in groups])
    best = scores.argmax(axis=-1)
    ties = (scores == scores.max(axis=-1, keepdims=True)).sum(axis=-1) != 1
    best[ties] = -1
    right = best == targets
    hard = [i for i, g in enumerate(groups) if g[3] in names]
    return dict(correct=int(right.sum()), both=int(right.all(axis=1).sum()),
                capital=int(right[:, 0].sum()), adjective=int(right[:, 1].sum()),
                beats_other_city=sum(int(scores[i, 0, targets[i, 0]] > scores[i, 0, names.index(groups[i][3])])
                                     for i in hard), city_pairs=len(hard),
                answers={g[0]: [names[j] if j >= 0 else None for j in pair] for g, pair in zip(groups, best)})


def main():
    with np.load(ROOT / ".data/relations/rows.npz") as data:
        table = dict(zip(data["names"].tolist(), data["vectors"], strict=True))
        groups = [g for g in data["groups"].tolist() if all(w in table for w in g[:3])]
    if len(groups) < 2:
        raise ValueError("need at least two eligible groups")
    names = sorted({w for row in groups for w in row[1:] if w in table})
    x, y, z = [np.stack([table[g[i]] for g in groups]) for i in range(3)]
    bank = np.stack([table[w] for w in names])
    scores = jax.device_get(retrieve(x, y, z, bank))
    targets = np.array([[names.index(w) for w in g[1:3]] for g in groups])
    owners = np.array([next(i for i, g in enumerate(groups) if w in g[1:]) for w in names])
    gains = np.asarray(calibrate(x, y, z, bank, targets, owners))
    scores["calibrated"] = scores["country_only"] + gains[:, None, None] * scores["relation_only"]
    results = {key: summarize(s, groups, names) for key, s in scores.items()}
    raw, guided = results["country_only"], results["steered"]
    n = len(groups)
    result = dict(seed=None, gain=GAIN, exploratory_gains=gains.tolist(), device=jax.devices()[0].device_kind,
                  countries=n, candidates=len(names), dimension=x.shape[1], direction_bytes=x[0].nbytes,
                  bank_bytes=bank.nbytes, dtype=str(bank.dtype), groups=groups,
                  passed=guided["both"] >= .6*n and guided["correct"]-raw["correct"] >= .15*2*n,
                  results=results)
    (ROOT / "notes/results/relations.json").write_text(json.dumps(result, indent=2)+"\n")
    print({k: v for k, v in result.items() if k not in ("groups", "results")})
    for k, v in results.items():
        print(k, {name: value for name, value in v.items() if name != "answers"})


if __name__ == "__main__":
    main()

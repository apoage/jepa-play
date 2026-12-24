"""One-step learning, eight-step test. Run with python -m experiments.dials.

Before scoring: require >=95% exact final pairs on all 5 * 2**8 held-out
rollouts, >=20 points above reversed action order and a joint-code control.
The same weights must recover that score from a missing second dial with
correct memory and lose >=80 points with a false fact. Missing facts cause
explicit abstention. This tests composition with supplied structure, not
learned retrieval or learned uncertainty.
"""
import itertools
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

N, STEPS, RIDGE = 5, 8, 1e-4
STATES = list(itertools.product(range(N), repeat=2))
ACTIONS = ("tick", "swap")


def step(pair, action):
    x, y = pair
    if action == "tick":
        return ((x + 1) % N, y)
    if action == "swap":
        return (y, x)
    raise ValueError(action)


def examples(action):
    for x, y in STATES:
        after = step((x, y), action)
        if x != y and after[0] != after[1]:
            yield (x, y), after


def encode(pair, joint=False):
    x, y = pair
    if joint:
        return np.eye(N*N, dtype=np.float32)[x*N+y]
    return np.eye(N, dtype=np.float32)[[x, y]].reshape(-1)


def fit(joint=False):
    maps = {}
    for action in ACTIONS:
        x, y = (jnp.asarray([encode(p, joint) for p in rows]) for rows in zip(*examples(action)))
        maps[action] = np.asarray(jnp.linalg.solve(x.T @ x + RIDGE*jnp.eye(x.shape[1]), x.T @ y))
    return maps


def observe(first, second, key, memory):
    if second is None:
        second = memory.get(key)
    return None if second is None else (first, second)


def rollout(maps, initial, actions, joint=False):
    if initial is None:
        return None
    z = encode(initial, joint)
    for action in actions:
        z = z @ maps[action]
    return z


def decode(z, joint=False):
    if z is None:
        return None
    rows = z.reshape(1 if joint else 2, -1)
    if np.any((rows == rows.max(axis=1, keepdims=True)).sum(axis=1) != 1):
        return None
    indices = rows.argmax(axis=1).tolist()
    return STATES[indices[0]] if joint else tuple(indices)


def score(maps, control):
    totals = dict(held_out=0, standalone=0, retrieved=0, false_fact=0, missing_abstentions=0,
                  reversed_order=0, joint_code=0, unchanged=0)
    count = 0
    keys = ['owl', 'ash', 'fox', 'oak', 'elm']
    ledger = dict(zip(keys, range(N)))
    wrong = {key: (value+1) % N for key, value in ledger.items()}
    for i, key in itertools.product(range(N), keys):
        for seq in itertools.product(ACTIONS, repeat=STEPS):
            count += 1
            start = goal = (i, ledger[key])
            for action in seq:
                goal = step(goal, action)
            for name, initial in [('standalone', observe(*start, key, {})),
                                  ('retrieved', observe(i, None, key, ledger)),
                                  ('false_fact', observe(i, None, key, wrong))]:
                totals[name] += decode(rollout(maps, initial, seq)) == goal
            totals['missing_abstentions'] += rollout(maps, observe(i, None, key, {}), seq) is None
            if start[0] != start[1]:
                continue
            totals['held_out'] += decode(rollout(maps, start, seq)) == goal
            totals['reversed_order'] += decode(rollout(maps, start, reversed(seq))) == goal
            totals['joint_code'] += decode(rollout(control, start, seq, True), True) == goal
            totals['unchanged'] += start == goal
    return dict(all_starts_cases=count, diagonal_cases=count//N,
                all_starts={k: totals[k] for k in ('standalone', 'retrieved', 'false_fact', 'missing_abstentions')},
                diagonal={k: totals[k] for k in ('held_out', 'reversed_order', 'joint_code', 'unchanged')}, ridge=RIDGE, steps=STEPS, dial_size=N,
                seed=None, training_pairs={a: len(list(examples(a))) for a in ACTIONS},
                goal="tick advances first modulo N, swap exchanges dials, apply in supplied order")


if __name__ == "__main__":
    maps = fit()
    result = score(maps, fit(True))
    print(json.dumps(result, indent=2))
    root = Path(__file__).resolve().parents[1]
    (root / "notes/results/dials.json").write_text(json.dumps(result, indent=2) + "\n")
    weights = {a: m.round(6).astype(float).round(6).tolist() for a, m in maps.items()}
    (root / "demos/dials-weights.js").write_text("const weights = " + json.dumps(weights) + "\n")

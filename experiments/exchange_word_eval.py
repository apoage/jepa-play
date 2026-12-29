"""Frozen exchange policy on goals given as canonical labels or synonyms."""
import argparse
import json
from pathlib import Path

import jax
import numpy as np

from experiments import alias_inputs, exchange_control, exchange_eval, exchange_fit
from experiments import exchange_loop, exchange_words


def nearest(bank, ids, goal):
    """Separate geometry baseline. No permutation repair, reject top-score ties."""
    pairs = bank.reshape(32, 2, -1)[ids]
    start = pairs[:, :, 0]
    target = pairs[np.arange(len(ids))[:, None], goal, 1]
    scores = target @ start.swapaxes(-1, -2)
    unique = (scores == scores.max(axis=-1, keepdims=True)).sum(axis=-1) == 1
    return np.where(unique, scores.argmax(axis=-1), -1)


def eligible(cell, batch):
    exact, alias = cell['exact'], cell['alias']
    return (exact['shortest'] >= .99 * batch and alias['shortest'] >= .9 * batch
            and all(c['timeout'] == c['wrong_stop'] == 0 for c in (exact, alias))
            and alias['multi'] > 0 and all(
                alias['multi_shortest'] - cell[c]['multi_shortest'] >= .25 * alias['multi']
                for c in ('shifted', 'freeze', 'random')))


def evaluate(inputs, fits, heads, out, dev):
    out.mkdir(parents=True, exist_ok=False)
    raw = alias_inputs.load(inputs)
    projected = alias_inputs.project(raw)
    records, report = {}, {}
    batch = 16 if dev else 512
    for n in (3, 5, 8, 16):
        data = exchange_words.make(projected, n, 11 if dev else 891500 + n, batch)
        start, exact, alias, shifted, goal, ids = data
        records[f'goal-{n}'] = goal
        records[f'ids-{n}'] = ids
        for name, bank in [('raw', raw), ('projected', projected)]:
            pred = nearest(bank, ids, goal)
            records[f'{name}-{n}'] = pred
            report[f'{name}-{n}'] = int((pred == goal).all(axis=1).sum())
        for seed in (11, 12, 13):
            operator = exchange_fit.load_operator(fits / f'jepa-{seed}.npz')
            trained = exchange_fit.load_operator(heads / f'head-{seed}.npz')
            random = exchange_control.init(jax.random.split(jax.random.PRNGKey(seed))[0])
            cell = {}
            for mode, requested in [('exact', exact), ('alias', alias), ('shifted', shifted),
                                    ('freeze', alias), ('random', alias)]:
                actions, states = exchange_loop.plan(
                    operator, random if mode == 'random' else trained, start, requested,
                    'freeze' if mode == 'freeze' else 'hard')
                if not np.isfinite(states).all():
                    raise ValueError('nonfinite state')
                tape = np.asarray(actions)
                records[f'{mode}-{seed}-{n}'] = tape
                cell[mode] = exchange_eval.grade(tape, goal)
            cell['passed'] = eligible(cell, batch)
            report[f'{seed}-{n}'] = cell
        print(n, 'slots complete', flush=True)
    np.savez_compressed(out / 'raw.npz', **records)
    (out / 'scores.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs', 'fits', 'heads', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--dev', action='store_true')
    with jax.default_matmul_precision('highest'):
        evaluate(**vars(parser.parse_args()))

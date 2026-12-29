"""Test whether a synthetic view reader can identify word goals before acting."""
import argparse
import json
from pathlib import Path

import jax
import numpy as np

from experiments import alias_inputs, exchange_eval, exchange_fit, exchange_loop
from experiments import exchange_words, goal_reader, reference_fit


def requests(bank, ids, goal, seed):
    """Return full-width vectors. One missing role per paired incomplete request."""
    b, n = ids.shape
    row = np.arange(b)
    ordered = ids[row[:, None], goal]
    names = bank[ids, 0]
    aliases = bank[ordered, 1]
    shifted = np.roll(ids, 1, axis=1)[row[:, None], goal]
    rng = np.random.default_rng(seed)
    position = rng.integers(n, size=b)
    outside = np.array([rng.choice(np.setdiff1d(np.arange(len(bank)), i)) for i in ids])
    incomplete = aliases.copy()
    incomplete[row, position] = bank[outside, 1]
    return names, dict(exact=bank[ordered, 0], alias=aliases, missing=incomplete,
                       shifted=bank[shifted, 1]), position, outside


def decide(address):
    """Explicit guard against repeated references. Never repair a prediction."""
    n = address.shape[1]
    unknown = (address == n).any(axis=1)
    duplicate = ~unknown & (np.diff(np.sort(address, axis=1), axis=1) == 0).any(axis=1)
    return unknown, duplicate


def threshold(names, query):
    scores = query @ names.swapaxes(1, 2)
    return np.where(scores.max(axis=-1) >= .5, scores.argmax(axis=-1), names.shape[1])


def rollout(operator, policy, start, target, accept):
    """Run accepted requests only. Pad with copies to reuse compiled shapes."""
    out = np.full(start.shape[:2], -2, dtype=np.int32)
    rows = np.flatnonzero(accept)
    if rows.size:
        take = np.resize(rows, len(accept))
        tape, states = exchange_loop.plan(operator, policy, start[take], target[take])
        if not np.isfinite(states).all():
            raise ValueError('nonfinite state')
        out[rows] = np.asarray(tape)[:len(rows)]
    return out


def eligible(reports, count):
    a = reports['reader']['alias']
    missing = reports['reader']['missing']
    return bool(reports['reader']['exact']['same_tape'] == count
                and a['wrong_stop'] == 0 and a['timeout'] == 0 and a['shortest'] >= .80 * count
                and (a['slots'] < 8 or a['shortest'] - reports['direct']['alias']['shortest'] >= .10 * count)
                and missing['unknown'] >= .99 * count and not missing['admitted']
                and all(a['shortest'] - reports[arm]['alias']['shortest'] >= .25 * count
                        for arm in ('random', 'shuffled')))


def evaluate(inputs, fits, heads, readers, out, dev, *, address_bank=None, seed_base=897500):
    """Keep the planner payloads fixed while optionally varying the address source."""
    out.mkdir(parents=True, exist_ok=False)
    raw = alias_inputs.load(inputs)
    projected = alias_inputs.project(raw)
    bank = raw.reshape(32, 2, -1) if address_bank is None else np.asarray(address_bank)
    if (bank.ndim != 3 or bank.shape[:2] != (32, 2) or bank.dtype != np.float32
            or not np.isfinite(bank).all()
            or not np.allclose(np.linalg.norm(bank, axis=-1), 1.0, atol=1e-3)):
        raise ValueError('expected 32 finite pairs of unit FP32 name vectors')
    saved, scores = {}, {}
    count = 16 if dev else 512
    read = jax.jit(goal_reader.read)
    for n in (3, 5, 8, 16):
        start, exact, alias, shifted, goal, ids = exchange_words.make(
            projected, n, 11 if dev else seed_base + n, count)
        names, queries, where, outside = requests(bank, ids, goal, 11 if dev else seed_base + 300 + n)
        for k, v in dict(goal=goal, ids=ids, missing=where, outside=outside).items():
            saved[f'{k}-{n}'] = v
        for seed in (11, 12, 13):
            op = exchange_fit.load_operator(fits / f'jepa-{seed}.npz')
            h = exchange_fit.load_operator(heads / f'head-{seed}.npz')
            models = {k: exchange_fit.load_operator(readers / f'{k}-{seed}.npz')
                      for k in ('reader', 'shuffled')}
            models['random'] = reference_fit.initial(seed)[0]
            key = f'{seed}-{n}'
            result = {'direct': {}}
            for mode, target in [('exact', exact), ('alias', alias)]:
                tape = rollout(op, h, start, target, np.ones(count, bool))
                saved[f'direct-{mode}-{key}'] = tape
                result['direct'][mode] = exchange_eval.grade(tape, goal)
            for arm in (*models, 'threshold'):
                group = {}
                for mode, q in queries.items():
                    address = (threshold(names, q) if arm == 'threshold'
                               else np.asarray(read(models[arm], names, q)))
                    unknown, duplicate = decide(address)
                    accepted = ~(unknown | duplicate)
                    info = dict(slots=n, unknown=int(unknown.sum()), duplicate=int(duplicate.sum()),
                                admitted=int(accepted.sum()))
                    saved[f'address-{arm}-{mode}-{key}'] = address
                    if mode == 'missing':
                        info['located'] = int((address[np.arange(count), where] == n).sum())
                    # The target for a rejected row is never passed to the planner.
                    dest = start[np.arange(count)[:, None], np.minimum(address, n - 1)]
                    tape = rollout(op, h, start, dest, accepted)
                    saved[f'tape-{arm}-{mode}-{key}'] = tape
                    if mode != 'missing':
                        info.update(exchange_eval.grade(tape[accepted], goal[accepted]))
                    if mode == 'exact':
                        direct = saved[f'direct-exact-{key}']
                        info['same_tape'] = int((tape == direct).all(axis=1).sum())
                    group[mode] = info
                result[arm] = group
            result['passed'] = eligible(result, count)
            scores[key] = result
        print(n, 'slots complete', flush=True)
    np.savez_compressed(out / 'raw.npz', **saved)
    (out / 'scores.json').write_text(json.dumps(scores, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs', 'fits', 'heads', 'readers', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--dev', action='store_true')
    with jax.default_matmul_precision('highest'):
        evaluate(**vars(parser.parse_args()))

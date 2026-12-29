"""Reconstruct the effect of an unexpected exchange using sparse post-action evidence."""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments import exchange_control, exchange_fit, role_discrete, route_sensor, undo_fit
from jepa_play import predictive


def rollout(op, head, sensor, w, x, goal, noise, other, event, which, mode,
            *, sensor_score=route_sensor.logits):
    """Only the physical world uses event, which and other. The controller receives two readings."""
    b, n, _ = x.shape
    rows = jnp.arange(b)[:, None]
    slots = jnp.arange(n)[None, :]
    initial = predictive.encode(op, x)
    target = initial[rows, goal]

    def step(state, inputs):
        truth, prior, stopped = state
        tick, perturb = inputs
        cmd = exchange_control.select(head, prior, target)
        active = ~stopped & (cmd > 0)
        i, j = jnp.divmod(jnp.where(active, cmd - 1, 0), n)
        pair = jnp.stack([i, j], axis=1)
        requested = (slots == i[:, None]) | (slots == j[:, None])

        # The actuator substitutes an unrequested location. Readouts stay at i and j.
        third = other + (other >= i)
        third = third + (third >= j)
        redirect = (tick == 0) & (event == 2)
        miss = (tick == 0) & (event == 1)
        a = jnp.where(redirect, jnp.where(which == 0, i, j), i)[:, None]
        c = jnp.where(redirect, third, j)[:, None]
        index = jnp.where(slots == a, c, jnp.where(slots == c, a, slots))
        truth = jnp.where((active & ~miss)[:, None, None], truth[rows, index], truth)
        evidence = route_sensor.project(truth[rows, pair]) + perturb

        # No controller input identifies a redirection or the hidden location.
        score = sensor_score(sensor, prior, pair, evidence)
        analytic = route_sensor.nearest(prior, pair, evidence)
        rollback = undo_fit.margin(w, route_sensor.project(prior[rows, pair]),
                                   route_sensor.project(prior[rows, pair[:, ::-1]]), evidence)
        flags = jnp.where(mode == 1, analytic, jnp.where(
            mode == 2, requested & (rollback <= 0)[:, None], score > 0))
        flags &= active[:, None]
        source = role_discrete.destinations(op, flags)
        valid = jnp.all(jnp.sort(source) == slots, axis=1)
        following = jnp.where(active[:, None, None], prior[rows, source], prior)
        trace = jnp.where(stopped, -1, cmd), flags, source, active & ~valid, jnp.isfinite(score).all(1)
        return (truth, following, ~active), trace

    _, trace = jax.lax.scan(step, (initial, initial, jnp.zeros(b, bool)),
                            (jnp.arange(len(noise)), noise))
    return tuple(a.swapaxes(0, 1) for a in trace)


def grade(tape, flags, goal, other, event, which):
    b, n = goal.shape
    if tape.shape != (b, n+3) or flags.shape != (b, n+3, n):
        raise ValueError('action axes')
    order = np.tile(np.arange(n), (b, 1))
    first = np.zeros_like(order, bool)
    stopped = np.zeros(b, bool)
    for tick, cmd in enumerate(tape.T):
        if (cmd < -1).any() or not np.array_equal(cmd == -1, stopped) or flags[cmd <= 0, tick].any():
            raise ValueError('action after STOP or invalid padding')
        stopped |= cmd == 0
        rows = np.flatnonzero(cmd > 0)
        i, j = np.divmod(cmd[rows]-1, n)
        if not ((i < j) & (j < n)).all():
            raise ValueError('illegal move')
        if tick == 0:
            if event == 1:
                continue
            if event == 2:
                unrequested = np.nonzero((np.arange(n) != i[:, None]) &
                                         (np.arange(n) != j[:, None]))[1].reshape(len(rows), n-2)
                i = (i, j)[which]
                j = unrequested[np.arange(len(rows)), other[rows]]
            first[rows, i] = first[rows, j] = True
        order[rows, i], order[rows, j] = order[rows, j], order[rows, i]
    good = stopped & (order == goal).all(axis=1)
    exact = (flags[:, 0] == first).all(1) & (tape[:, 0] > 0)
    return dict(correct=int(good.sum()), wrong=int((stopped & ~good).sum()),
                timeout=int((~stopped).sum()), flags=int(exact.sum()))


def passed(records, b):
    for arms in records.values():
        a = arms['learned']
        if a['wrong'] or min(a['correct'], a['flags'])*100 < 99*b:
            return False
    if records['clean']['learned']['different']:
        return False
    red = records['redirect']
    return all(4*(red['learned']['correct'] - red[k]['correct']) >= b
               for k in ('initial', 'shuffled', 'binary'))


def run(root, out, dev):
    if jax.default_backend() != 'gpu' or len(jax.devices()) != 1:
        raise RuntimeError('one leased GPU required')
    execute = jax.jit(rollout)
    out.mkdir(exist_ok=False, parents=True)
    b = 16 if dev else 256
    which = 0 if dev else 1
    bank = np.load(root / 'bank.npy', allow_pickle=False)
    if bank.shape != (32, 32) or not np.isfinite(bank).all():
        raise ValueError('bad bank')
    raw, summary = {}, {}
    for n in (5, 8):
        def rng(seed):
            return np.random.default_rng(11 if dev else seed+n)
        shift = rng(950600).integers(1, n, size=b, dtype=np.int32)
        goal = (np.arange(n, dtype=np.int32) + shift[:, None]) % n
        other = rng(950800).integers(n-2, size=b, dtype=np.int32)
        noise = rng(950700).normal(0, .02, (n+3, b, 2, 8)).astype('f4')
        raw[f'goal-{n}'], raw[f'other-{n}'] = goal, other
        x = rng(950500).standard_normal((b, n, 32)).astype('f4')
        x /= np.linalg.norm(x, axis=-1, keepdims=True)
        sample = rng(950500)
        names = np.stack([sample.choice(32, n, replace=False) for _ in range(b)])
        raw[f'ids-{n}'] = names
        for seed in (11, 12, 13):
            load = exchange_fit.load_operator
            op = load(root/'ops'/f'jepa-{seed}.npz')
            head = load(root/'heads'/f'head-{seed}.npz')
            w = load(root/'undo'/f'learned-{seed}.npz')['w']
            p = load(root/'fit'/f'learned-{seed}.npz')
            sh = load(root/'fit'/f'shuffled-{seed}.npz')
            init = route_sensor.init(jax.random.split(jax.random.PRNGKey(seed))[0])
            arms = [('binary', p, 2), ('learned', p, 0), ('initial', init, 0),
                    ('shuffled', sh, 0), ('nearest', p, 1)]
            for domain, vec in [('gaussian', x), ('names', bank[names])]:
                key = f'{n}-{seed}-{domain}'
                first = None
                records = {}
                for event, case in enumerate(('clean', 'miss', 'redirect')):
                    scores = {}
                    for arm, params, mode in arms:
                        result = execute(op, head, params, w, vec, goal, noise, other, event, which, mode)
                        tape, flags, source, collisions, finite = map(np.asarray, result)
                        if not finite.all() or (tape[:, 0] <= 0).any():
                            raise ValueError('nonfinite or missing first attempt')
                        if first is None:
                            first = tape[:, 0]
                        np.testing.assert_array_equal(tape[:, 0], first)
                        if arm == 'binary':
                            baseline = tape
                        a = grade(tape, flags, goal, other, event, which)
                        a['collision'] = int(collisions.any(axis=1).sum())
                        a['different'] = int((tape != baseline).any(axis=1).sum())
                        scores[arm] = a
                        for kind, array in [('tape', tape), ('flags', flags), ('source', source)]:
                            raw[f'{key}-{case}-{arm}-{kind}'] = array
                    records[case] = scores
                summary[key] = dict(record=records, passed=not dev and passed(records, b))
            print(n, seed, 'complete', flush=True)
    np.savez_compressed(out/'raw.npz', **raw)
    (out/'scores.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--dev', action='store_true')
    args = parser.parse_args()
    with jax.default_matmul_precision('highest'):
        run(args.root, args.out, args.dev)

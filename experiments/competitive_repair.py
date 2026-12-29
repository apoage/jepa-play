"""Round 189. Learn a source metric from action outcomes with two noisy channels."""
from functools import partial
from pathlib import Path
import json

import jax
import jax.numpy as jnp
import numpy as np

from experiments import initialized_repair as paired, role_operator, route_recovery, route_sensor

SCALE = np.array([40, 40, 1, 1, 1, 1, 1, 1], dtype=np.float32)


def params(seed, random=False):
    matrix = jnp.eye(8)
    if random:
        matrix = jax.random.normal(jax.random.PRNGKey(seed), (8, 8)) / jnp.sqrt(8.)
    return dict(matrix=matrix, log_beta=jnp.log(4.))


def confidence(p, z, pair, evidence):
    """The metric is learned. Comparing a distribution with an address is authored."""
    diff = route_sensor.project(z)[:, :, None, :] - evidence[:, None, :, :]
    distance = jnp.sum((diff @ p['matrix']) ** 2, axis=-1)
    prob = jax.nn.softmax(-jnp.exp(p['log_beta']) * distance, axis=1)
    here = jnp.arange(z.shape[1])[None, :, None] == pair[:, None, :]
    return jnp.max(jnp.where(here, 1 - prob, prob), axis=-1)


def score(p, z, pair, evidence):
    return confidence(p, z, pair, evidence) - .5


def masked(p, z, pair, evidence):
    """Oracle knows the damaged channels and ignores both of them."""
    diff = route_sensor.project(z)[:, :, None, 2:] - evidence[:, None, :, 2:]
    source = jnp.argmin(jnp.sum(diff ** 2, axis=-1), axis=1)
    slots = jnp.arange(z.shape[1])[None, :, None]
    return jnp.any((slots == source[:, None]) != (slots == pair[:, None]), axis=-1) * 1. - .5


def loss(p, op, z, target, pair, evidence):
    post = role_operator.step(op, z, confidence(p, z, pair, evidence))
    return jnp.mean((post - jax.lax.stop_gradient(target)) ** 2)


def examples(op):
    z, target, pair, sensor = route_sensor.examples(op)
    truth = route_sensor.project(target[jnp.arange(len(z))[:, None], pair])
    return z, target, pair, truth + SCALE * (sensor - truth)


def fit(root, out):
    out.mkdir(exist_ok=False)
    train = jax.jit(partial(paired.refine, objective=loss))
    perm = np.random.default_rng(950001).permutation(512)
    for seed in range(11, 14):
        op = paired.load(root / 'ops' / f'jepa-{seed}.npz')
        z, target, pair, obs = examples(op)
        for arm in ('learned', 'random_fit', 'shuffled'):
            sensor = obs[perm] if arm == 'shuffled' else obs
            initial = params(seed, arm == 'random_fit')
            p, losses = train(op, jax.random.PRNGKey(seed), initial, z, target, pair, sensor)
            if not all(np.isfinite(v).all() for v in (*p.values(), losses)):
                raise ValueError('nonfinite fit')
            np.savez(out / f'{arm}-{seed}.npz', losses=losses, **p)
            print(arm, seed, float(losses[-1]), flush=True)


def evaluate(root, output, phase, dev):
    execute = jax.jit(partial(route_recovery.rollout, sensor_score=score))
    oracle = jax.jit(partial(route_recovery.rollout, sensor_score=masked))
    out = output / (phase + ('-dev' if dev else ''))
    out.mkdir(parents=True, exist_ok=False)
    bank = np.load(root / 'bank.npy', allow_pickle=False)
    which = 0 if dev else 1
    summary, raw = {}, {}
    for n in (5, 8):
        goal, other, noise, tags, domains = paired.inputs(bank, n, dev, offset=964000)
        raw[f'goal-{n}'], raw[f'other-{n}'], raw[f'ids-{n}'] = goal, other, tags
        for seed in (11, 12, 13):
            op = paired.load(root / 'ops' / f'jepa-{seed}.npz')
            head = paired.load(root / 'heads' / f'head-{seed}.npz')
            w = paired.load(root / 'undo' / f'learned-{seed}.npz')['w']
            p = params(seed)
            arms = [('binary', p, 2)]
            if phase == 'before':
                arms.extend([('identity', p, 0), ('random', params(seed, True), 0),
                             ('nearest', p, 1), ('masked', p, 0)])
            else:
                for arm in ('learned', 'random_fit', 'shuffled'):
                    arms.append((arm, paired.load(output / 'fit' / f'{arm}-{seed}.npz'), 0))
            for domain, vec in domains.items():
                first = None
                for level, eps in [('nominal', noise), ('degraded', noise * SCALE)]:
                    key = f'{n}-{seed}-{domain}-{level}'
                    summary[key] = {}
                    for event, case in enumerate(('clean', 'miss', 'redirect')):
                        scores = {}
                        for arm, sensor, mode in arms:
                            run = oracle if arm == 'masked' else execute
                            args = op, head, sensor, w, vec, goal, eps, other, event, which, mode
                            tape, flags, src, collisions, finite = map(np.asarray, run(*args))
                            if not finite.all() or (tape[:, 0] <= 0).any():
                                raise ValueError('nonfinite or missing first attempt')
                            if first is None:
                                first = tape[:, 0]
                            np.testing.assert_array_equal(tape[:, 0], first)
                            if arm == 'binary':
                                baseline = tape
                            a = route_recovery.grade(tape, flags, goal, other, event, which)
                            a['collision'] = int(collisions.any(axis=1).sum())
                            a['different'] = int((tape != baseline).any(axis=1).sum())
                            a['exact'] = paired.pointers(tape, src, other, event, which)
                            scores[arm] = a
                            for field, array in [('tape', tape), ('flags', flags), ('source', src)]:
                                raw[f'{key}-{case}-{arm}-{field}'] = array
                        summary[key][case] = scores
    np.savez_compressed(out / 'raw.npz', **raw)
    (out / 'scores.json').write_text(json.dumps(summary, indent=2))
    print(out.name, 'complete', flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['before', 'fit', 'after'])
    parser.add_argument('--dev', action='store_true')
    args = parser.parse_args()
    if jax.default_backend() != 'gpu' or len(jax.devices()) != 1:
        raise RuntimeError('one leased GPU required')
    with jax.default_matmul_precision('highest'):
        if args.stage == 'fit':
            if args.dev or not Path('out/before/scores.json').is_file():
                raise RuntimeError('score initializations first')
            fit(Path('.'), Path('out/fit'))
        else:
            evaluate(Path('.'), Path('out'), args.stage, args.dev)

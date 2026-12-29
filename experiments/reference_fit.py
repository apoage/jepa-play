"""Fit an UNKNOWN-aware address reader on synthetic views without language data."""
import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments import goal_reader, goal_views


def initial(seed):
    first, loop = jax.random.split(jax.random.PRNGKey(seed))
    return goal_reader.init(first), loop


def fit(seed, batch, steps=1500):
    x, q, labels = map(jnp.asarray, batch)
    p, loop = initial(seed)
    optimizer = optax.adam(.003)

    def update(carry, key):
        p, opt_state = carry
        rows = jax.random.randint(key, (64,), 0, len(x))
        loss, grad = jax.value_and_grad(goal_reader.loss)(p, x[rows], q[rows], labels[rows])
        delta, state = optimizer.update(grad, opt_state)
        return (optax.apply_updates(p, delta), state), loss

    (p, _), losses = jax.lax.scan(update, (p, optimizer.init(p)), jax.random.split(loop, steps))
    return p, losses


def run(seed, out):
    if jax.default_backend() != 'gpu' or len(jax.devices()) != 1:
        raise RuntimeError('select one leased GPU')
    x, q, labels = goal_views.make(seed=896000)
    shuffled = np.random.default_rng(897001).permutation(labels)
    for name, targets in [('reader', labels), ('shuffled', shuffled)]:
        p, losses = fit(seed, (x, q, targets))
        if sum(v.size for v in p.values()) != 82 or not all(
                np.isfinite(v).all() for v in [losses, *p.values()]):
            raise ValueError('invalid fit')
        with (out / f'{name}-{seed}.npz').open('xb') as f:
            np.savez(f, **p, losses=losses)
        print(jax.devices()[0].device_kind, seed, name, float(losses[-1]), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--seed', type=int, required=True, choices=(11, 12, 13))
    args = parser.parse_args()
    with jax.default_matmul_precision('highest'):
        run(args.seed, args.out)

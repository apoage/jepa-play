"""Estimate which slots changed from readings at the two requested addresses."""
import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments import exchange_control, exchange_fit, role_operator, undo_fit
from jepa_play import predictive


def project(z):
    return exchange_control._safe_normalize(z) @ undo_fit.projection()


def distances(z, pair, evidence):
    d2 = jnp.sum((project(z)[:, :, None] - evidence[:, None]) ** 2, axis=-1)
    here = jnp.arange(z.shape[1])[None, :, None] == pair[:, None]
    return d2, here


def init(key):
    k1, k2 = jax.random.split(key)
    gl = jax.nn.initializers.glorot_uniform()
    return dict(w1=gl(k1, (2, 16)), b1=jnp.zeros(16), w2=gl(k2, (16, 1)), b2=jnp.zeros(()))


def logits(p, z, pair, evidence):
    d2, here = distances(z, pair, evidence)
    x = jnp.stack([jnp.log(jnp.maximum(1e-6, d2)), here.astype(d2.dtype)], axis=-1)
    h = jnp.tanh(x @ p['w1'] + p['b1'])
    return (h @ p['w2'])[..., 0].max(axis=-1) + p['b2']


def nearest(z, pair, evidence):
    d2, here = distances(z, pair, evidence)
    source = d2.argmin(axis=1)
    there = jnp.arange(z.shape[1])[None, :, None] == source[:, None]
    return jnp.any(here != there, axis=-1)


def examples(op):
    rng = np.random.default_rng(950000)
    x = rng.standard_normal((512, 4, 32)).astype('f4')
    x /= np.linalg.norm(x, axis=-1, keepdims=True)
    order = np.stack([rng.permutation(4) for _ in x])
    pair = np.sort(order[:, :2], axis=-1)
    event = rng.integers(3, size=len(x))
    i = pair[:, 0]
    j = np.choose(event, [pair[:, 1], i, order[:, 2]])
    after = x.copy()
    rows = np.arange(len(x))
    after[rows, i], after[rows, j] = x[rows, j], x[rows, i]
    z = predictive.encode(op, x)
    target = predictive.encode(op, after)
    sensor = project(target[rows[:, None], pair]) + rng.normal(0, .02, (512, 2, 8)).astype('f4')
    return z, target, jnp.asarray(pair), sensor


def loss(params, op, z, target, pair, evidence):
    flags = jax.nn.sigmoid(logits(params, z, pair, evidence))
    post = role_operator.step(op, z, flags)
    return jnp.mean((post - jax.lax.stop_gradient(target)) ** 2)


def fit(op, key, z, target, pair, sensor):
    opt = optax.adam(.01)
    init_key, sample_key = jax.random.split(key)
    initial = init(init_key)

    def update(carry, subkey):
        p, state = carry
        ids = jax.random.randint(subkey, (64,), 0, len(z))
        value, grad = jax.value_and_grad(loss)(p, op, z[ids], target[ids], pair[ids], sensor[ids])
        delta, state = opt.update(grad, state)
        return (optax.apply_updates(p, delta), state), value

    (p, _), losses = jax.lax.scan(update, (initial, opt.init(initial)), jax.random.split(sample_key, 2000))
    return p, losses


def run(root, out):
    if jax.default_backend() != 'gpu' or len(jax.devices()) != 1:
        raise RuntimeError('one leased GPU required')
    out.mkdir(exist_ok=False, parents=True)
    train = jax.jit(fit)
    perm = np.random.default_rng(950001).permutation(512)
    for seed in (11, 12, 13):
        op = exchange_fit.load_operator(root / f'jepa-{seed}.npz')
        z, target, pair, sensor = examples(op)
        for arm, obs in [('learned', sensor), ('shuffled', sensor[perm])]:
            p, losses = train(op, jax.random.PRNGKey(seed), z, target, pair, obs)
            if sum(v.size for v in p.values()) != 65 or not all(
                    np.isfinite(v).all() for v in (*p.values(), losses)):
                raise ValueError('invalid fit')
            np.savez(out / f'{arm}-{seed}.npz', losses=losses, **p)
            print(arm, seed, float(losses[-1]), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ops', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    with jax.default_matmul_precision('highest'):
        run(args.ops, args.out)

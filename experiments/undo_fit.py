"""Fit the relative evidence for two possible state updates on noisy observations."""
import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments.effect_sensor import projection


def init(seed):
    return jax.random.normal(jax.random.PRNGKey(seed), (8, 8)) / jnp.sqrt(8.)


def margin(w, prior, forecast, sensor):
    return jnp.sum(((prior - forecast) @ w) * sensor, axis=(-2, -1))


def examples():
    rng = np.random.default_rng(935001)
    prior = rng.standard_normal((512, 2, 32)).astype(np.float32)
    prior /= np.linalg.norm(prior, axis=-1, keepdims=True)
    actual = np.where((rng.random(512) < .5)[:, None, None], prior[:, ::-1], prior)
    noise = rng.normal(0, .02, (512, 2, 8)).astype(np.float32)
    return prior, actual, actual @ projection() + noise


def loss(w, prior, target, observed):
    projected = prior @ projection()
    relative = margin(w, projected, projected[:, ::-1], observed)
    previous = jax.nn.sigmoid(relative)[:, None, None]
    state = previous * prior + (1 - previous) * prior[:, ::-1]
    return jnp.mean((state - jax.lax.stop_gradient(target)) ** 2)


def fit(seed, prior, target, sensor, steps=1500):
    data = tuple(map(jnp.asarray, (prior, target, sensor)))
    initial = init(seed)
    opt = optax.adam(.03)
    keys = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(seed), 1), steps)

    def update(carry, key):
        w, state = carry
        ids = jax.random.randint(key, (64,), 0, len(prior))
        value, gradient = jax.value_and_grad(loss)(w, *(x[ids] for x in data))
        updates, state = opt.update(gradient, state, w)
        return (optax.apply_updates(w, updates), state), value

    (w, _), losses = jax.lax.scan(update, (initial, opt.init(initial)), keys)
    return w, losses


def run(out):
    if jax.default_backend() != 'gpu' or len(jax.devices()) != 1:
        raise RuntimeError('select one leased GPU')
    out.mkdir(exist_ok=False, parents=True)
    prior, target, sensor = examples()
    shuffled = np.random.default_rng(935002).permutation(sensor)
    for seed in (11, 12, 13):
        for name, obs in [('learned', sensor), ('shuffle', shuffled)]:
            w, losses = fit(seed, prior, target, obs)
            if not np.isfinite(w).all() or not np.isfinite(losses).all():
                raise ValueError('nonfinite training trace')
            with (out / f'{name}-{seed}.npz').open('xb') as f:
                np.savez(f, w=w, losses=losses)
            print(seed, name, float(losses[-1]), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    with jax.default_matmul_precision('highest'):
        run(parser.parse_args().out)

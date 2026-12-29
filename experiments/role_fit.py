"""Fit one exchange at a time. Trajectories are reserved for frozen replay."""
import argparse
from itertools import combinations
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments import role_operator as op
from jepa_play import predictive


def worlds(rng, batch, slots, steps):
    """Object vectors, membership flags, and independent reference slot contents."""
    x = rng.standard_normal((batch, slots, 32)).astype(np.float32)
    x /= np.linalg.norm(x, axis=-1, keepdims=True)
    moves = [(0, 0), *combinations(range(slots), 2)]
    ids = rng.integers(len(moves), size=(steps, batch))
    flags = np.zeros((steps, batch, slots), np.float32)
    correct = np.empty((steps, batch, slots), np.int32)
    for i in range(batch):
        values = list(range(slots))
        for t in range(steps):
            a, b = moves[ids[t, i]]
            if a != b:
                flags[t, i, [a, b]] = 1
            values[a], values[b] = values[b], values[a]
            correct[t, i] = values
    return x, flags, correct


def authored(params):
    """Two high-score cases: nonparticipant self, participant's opposite endpoint."""
    w = jnp.zeros_like(params["w1"]).at[:, :2].set(
        jnp.asarray([[-6, 6], [-6, 6], [6, -6]], dtype=jnp.float32))
    b = jnp.zeros_like(params["b1"]).at[:2].set(jnp.array([-3., -9.]))
    v = jnp.zeros_like(params["w2"]).at[:2].set(10.)
    return dict(params, w1=w, b1=b, w2=v)


def fit(seed, arm, data, steps=1500):
    x, flags, truth = data
    x = jnp.asarray(x)
    f = jnp.asarray(flags[0])
    target = x[jnp.arange(len(x))[:, None], truth[0]]
    first, loop = jax.random.split(jax.random.PRNGKey(seed))
    p = op.init(first)
    if arm == "authored-jepa":
        p = authored(p)
        arm = "jepa"
    optimizer = optax.adam(.003)

    def update(carry, key):
        p, ema, state = carry
        sample, reg = jax.random.split(key)
        rows = jax.random.randint(sample, (64,), 0, len(x))
        loss, grad = jax.value_and_grad(op.loss)(p, ema, x[rows], f[rows], target[rows], reg, arm)
        delta, state = optimizer.update(grad, state)
        p = optax.apply_updates(p, delta)
        return (p, predictive.update_target(ema, p, .99), state), loss

    start = (p, predictive.initial_target(p), optimizer.init(p))
    (p, ema, _), losses = jax.lax.scan(update, start, jax.random.split(loop, steps))
    return p, ema, losses


def train(out, seed):
    if jax.default_backend() != "gpu" or len(jax.devices()) != 1:
        raise RuntimeError("select one leased GPU")
    data = worlds(np.random.default_rng(868000), 512, 3, 1)
    for arm in ("jepa", "shuffled", "supervised", "authored-jepa"):
        p, ema, losses = fit(seed, arm, data)
        values = {**p, **{"ema_" + k: v for k, v in ema.items()}}
        if not all(np.isfinite(v).all() for v in [losses, *values.values()]):
            raise ValueError("nonfinite fit")
        with (out / f"{arm}-{seed}.npz").open("xb") as file:
            np.savez(file, losses=losses, **values)
        print(seed, arm, sum(v.size for v in p.values()), sum(v.size for v in values.values()),
              float(losses[-1]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", required=True, choices=(11, 12, 13), type=int)
    args = parser.parse_args()
    with jax.default_matmul_precision("highest"):
        train(args.out, args.seed)

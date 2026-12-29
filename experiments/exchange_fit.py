"""Fit only the decision head over frozen learned representations of objects."""
import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments import exchange_control, exchange_world
from jepa_play import predictive


def load_operator(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: jnp.asarray(data[k]) for k in data if k != "losses" and not k.startswith("ema_")}


def observations(seed, batch, slots):
    x, goal = exchange_world.worlds(seed, batch, slots)
    x /= np.linalg.norm(x, axis=-1, keepdims=True)
    desired = x[np.arange(batch)[:, None], goal]
    return x, desired, goal


def fit(operator, seed, steps=1500, *, slots=3):
    x, desired, goal = observations(880000, 512, slots)
    labels = jnp.asarray(exchange_world.labels(np.tile(np.arange(slots), (len(x), 1)), goal))
    return fit_batch(operator, seed, steps, x, desired, labels)


def fit_batch(operator, seed, steps, x, desired, labels):
    """Keep the optimization identical when comparing sources of action labels."""
    labels = jnp.asarray(labels)
    z = predictive.encode(operator, x)
    target = predictive.encode(operator, desired)
    opt = optax.adam(.003)
    init, loop = jax.random.split(jax.random.PRNGKey(seed))
    p = exchange_control.init(init)

    def update(carry, key):
        p, state = carry
        rows = jax.random.randint(key, (64,), 0, len(x))
        loss, grad = jax.value_and_grad(exchange_control.loss)(p, z[rows], target[rows], labels[rows])
        delta, state = opt.update(grad, state)
        return (optax.apply_updates(p, delta), state), loss

    (head, _), losses = jax.lax.scan(update, (p, opt.init(p)), jax.random.split(loop, steps))
    return head, losses


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operator", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, required=True, choices=(11, 12, 13))
    parser.add_argument("--slots", type=int, default=3, choices=(3, 4))
    args = parser.parse_args()
    if jax.default_backend() != "gpu" or len(jax.devices()) != 1:
        raise RuntimeError("select one leased GPU")
    with jax.default_matmul_precision("highest"):
        head, losses = fit(load_operator(args.operator), args.seed, slots=args.slots)
        n = sum(v.size for v in head.values())
        if n != 98 or not all(np.isfinite(v).all() for v in [losses, *head.values()]):
            raise ValueError("invalid fit")
        with (args.out / f"head-{args.seed}.npz").open("xb") as file:
            np.savez(file, **head, losses=losses)
        print(jax.devices()[0].device_kind, args.seed, n, float(losses[-1]), flush=True)

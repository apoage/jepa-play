"""Learn action scores solely from the predicted effect of one sampled swap."""
import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments import exchange_control, exchange_fit, exchange_gain
from jepa_play import predictive


def fit(operator, seed, *, shuffled=False, unit=False, steps=1500):
    x, desired, _ = exchange_fit.observations(880000, 512, 4)
    cmd = jnp.asarray(exchange_gain.sample(*x.shape[:2]))
    z = predictive.encode(operator, x)
    goal = predictive.encode(operator, desired)
    # The optional target uses the same normalization as the decision features.
    before, desired_z = z, goal
    if unit:
        before = exchange_control._safe_normalize(z)
        desired_z = exchange_control._safe_normalize(goal)
    target = exchange_gain.gain(operator, before, desired_z, cmd)
    if shuffled:
        target = target[np.random.default_rng(915001).permutation(len(target))]
    init, loop = jax.random.split(jax.random.PRNGKey(seed))
    head = exchange_control.init(init)
    opt = optax.adam(.003)

    def update(carry, key):
        p, state = carry
        rows = jax.random.randint(key, (64,), 0, len(x))
        loss, grad = jax.value_and_grad(exchange_gain.loss)(
            p, z[rows], goal[rows], cmd[rows], target[rows])
        delta, state = opt.update(grad, state)
        return (optax.apply_updates(p, delta), state), loss

    (head, _), losses = jax.lax.scan(update, (head, opt.init(head)), jax.random.split(loop, steps))
    return head, losses


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operator", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, required=True, choices=(11, 12, 13))
    parser.add_argument("--unit", action="store_true")
    args = parser.parse_args()
    if jax.default_backend() != "gpu" or len(jax.devices()) != 1:
        raise RuntimeError("select one leased GPU")
    with jax.default_matmul_precision("highest"):
        for arm in ("gain", "shuffled"):
            head, losses = fit(exchange_fit.load_operator(args.operator), args.seed,
                               shuffled=arm == "shuffled", unit=args.unit)
            if sum(v.size for v in head.values()) != 98 or not all(
                    np.isfinite(v).all() for v in [losses, *head.values()]):
                raise ValueError("invalid fit")
            path = args.out / arm
            path.mkdir(exist_ok=True, parents=True)
            with (path / f"head-{args.seed}.npz").open("xb") as file:
                np.savez(file, **head, losses=losses)
            print(jax.devices()[0].device_kind, args.seed, arm, float(losses[-1]), flush=True)

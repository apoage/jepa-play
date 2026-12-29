"""Learn a write decision from the endpoint representation of a clean history."""
import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments import report_gate as gate, report_train


def fit(policy, seed, arm, steps=1500):
    obs, signs, correct = report_train.make()
    obs = jnp.asarray(obs)
    if arm == 'shuffled':
        signs = np.random.default_rng(901001).permutation(signs)
    if arm == 'direct':
        target = jnp.asarray(correct, dtype=jnp.float32)
    else:
        target = jax.lax.stop_gradient(gate.clean_state(policy, jnp.asarray(signs)))

    def loss(g, batch, y):
        if arm == 'direct':
            return optax.sigmoid_binary_cross_entropy(gate.logits(g, batch), y).mean()
        return jnp.square(gate.soft_state(policy, g, batch) - y).mean()

    optimizer = optax.adam(.03)

    def update(carry, key):
        p, state = carry
        rows = jax.random.randint(key, (64,), 0, len(obs))
        value, grad = jax.value_and_grad(loss)(p, obs[rows], target[rows])
        delta, state = optimizer.update(grad, state)
        return (optax.apply_updates(p, delta), state), value

    p = gate.init()
    keys = jax.random.split(jax.random.PRNGKey(seed), steps)
    (weights, _), losses = jax.lax.scan(update, (p, optimizer.init(p)), keys)
    return weights, losses


def run(policy_file, seed, out):
    if jax.default_backend() != 'gpu' or len(jax.devices()) != 1:
        raise RuntimeError('select one leased GPU')
    with np.load(policy_file, allow_pickle=False) as data:
        policy = {k[2:]: jnp.asarray(data[k]) for k in data if k.startswith('p_')}
    for arm in ('endpoint', 'direct', 'shuffled'):
        g, losses = fit(policy, seed, arm)
        if not all(np.isfinite(v).all() for v in [losses, *g.values()]):
            raise ValueError('nonfinite fit')
        with (out / f'{arm}-{seed}.npz').open('xb') as f:
            np.savez(f, **g, losses=losses)
        print(jax.devices()[0].device_kind, seed, arm, float(losses[-1]), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('policy_file', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--seed', type=int, required=True, choices=(11, 12, 13))
    args = parser.parse_args()
    with jax.default_matmul_precision('highest'):
        run(**vars(args))

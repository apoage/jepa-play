"""Fit a shared write comparator from separate cue and report keys."""
import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments import report_gate, report_match, report_raw

BRIDGE = {"w": 1., "b": 0.}


def packed(scores, signs):
    """Reuse the scalar write path without sending any key information to the GRU."""
    zeros = jnp.zeros((*scores.shape, 30), dtype=jnp.float32)
    return jnp.concatenate((scores[..., None], zeros, signs[..., None]), axis=-1)


def random_control(seed, kind):
    key = jax.random.PRNGKey(seed)
    p = report_match.init(key, kind)
    if kind == "bilinear":
        p["W"] = jax.nn.initializers.glorot_normal()(key, p["W"].shape, jnp.float32)
    return p


def fit(policy, seed, kind, arm, steps=1500):
    q, keys, signs, clean, mask = report_raw.make()
    if arm == "shuffled":
        clean = np.random.default_rng(901001).permutation(clean)
    elif arm not in ("endpoint", "direct"):
        raise ValueError(arm)
    q, keys, signs = map(jnp.asarray, (q, keys, signs))
    target = (jnp.asarray(mask, dtype=jnp.float32) if arm == "direct"
              else report_gate.clean_state(policy, jnp.asarray(clean)))

    def loss(params, rows):
        scores = report_match.logits(params, q[rows], keys[rows], kind)
        if arm == "direct":
            return optax.sigmoid_binary_cross_entropy(scores, target[rows]).mean()
        h = report_gate.soft_state(policy, BRIDGE, packed(scores, signs[rows]))
        return jnp.square(h - target[rows]).mean()

    optimizer = optax.adam(.003)

    def update(carry, key):
        p, state = carry
        rows = jax.random.randint(key, (64,), 0, len(q))
        value, grad = jax.value_and_grad(loss)(p, rows)
        delta, state = optimizer.update(grad, state)
        return (optax.apply_updates(p, delta), state), value

    key = jax.random.PRNGKey(seed)
    initial = report_match.init(key, kind)
    (weights, _), losses = jax.lax.scan(
        update, (initial, optimizer.init(initial)), jax.random.split(key, steps))
    return weights, losses


def run(policy_file, seed, out):
    if jax.default_backend() != 'gpu' or len(jax.devices()) != 1:
        raise RuntimeError('select one leased GPU')
    with np.load(policy_file, allow_pickle=False) as data:
        policy = {k[2:]: jnp.asarray(data[k]) for k in data if k.startswith('p_')}
    for kind in report_match.KINDS:
        for arm in ('endpoint', 'direct', 'shuffled'):
            params, losses = fit(policy, seed, kind, arm)
            if not all(np.isfinite(v).all() for v in [losses, *params.values()]):
                raise ValueError('nonfinite fit')
            with (out / f'{kind}-{arm}-{seed}.npz').open('xb') as f:
                np.savez(f, **params, losses=losses)
            print(jax.devices()[0].device_kind, seed, kind, arm, float(losses[-1]), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('policy_file', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--seed', type=int, required=True, choices=(11, 12, 13))
    args = parser.parse_args()
    with jax.default_matmul_precision('highest'):
        run(**vars(args))

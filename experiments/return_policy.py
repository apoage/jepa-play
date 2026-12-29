"""Frozen return-action policy adapter for J758."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import optax

from experiments import return_core
from jepa_play import predictive

RETURN_ACTION = 3
ABSTAIN_ACTION = 5
BATCH_SIZE = 128
LEARNING_RATE = 0.03
NORM_FLOOR = 1e-6


def _unit(x: jax.Array, floor: float = NORM_FLOOR) -> jax.Array:
    """Normalize vectors along the last axis with a norm floor."""
    norm = jnp.linalg.norm(x, axis=-1, keepdims=True)
    return x / jnp.maximum(norm, floor)


def features(
    params: dict[str, jax.Array],
    target: dict[str, jax.Array] | None,
    x: jax.Array,
    actions: jax.Array,
    mask: jax.Array,
    current: jax.Array,
    query: jax.Array,
    arm: str,
) -> jax.Array:
    """Compute stopped elementwise product of unit RETURN forecast and unit query encoding."""
    pred_return = return_core.forecast(
        params, x, actions, mask, current, arm=arm
    )[:, 1, :]
    query_f = jnp.asarray(query, dtype=jnp.float32)
    if arm == "supervised":
        query_enc = query_f
    else:
        query_enc = predictive.encode(target, query_f)
    prod = _unit(pred_return) * _unit(query_enc)
    return jax.lax.stop_gradient(prod)


def _logits(weights: jax.Array, feat: jax.Array) -> jax.Array:
    """Linear score from 32 feature weights and 1 bias term."""
    return jnp.asarray(feat, dtype=jnp.float32) @ weights[:-1] + weights[-1]


def fit(
    feat: jax.Array,
    labels: jax.Array,
    seed: int,
    steps: int = 512,
) -> tuple[jax.Array, jax.Array]:
    """Fit 33-parameter linear RETURN/ABSTAIN adapter with Adam and sigmoid BCE."""
    feat_all = jnp.asarray(feat, dtype=jnp.float32)
    labels_all = jnp.asarray(labels, dtype=jnp.float32)
    n_rows = int(feat_all.shape[0])
    dim = int(feat_all.shape[1])

    weights = jnp.zeros((dim + 1,), dtype=jnp.float32)
    optimizer = optax.adam(LEARNING_RATE)
    opt_state = optimizer.init(weights)
    step_keys = jax.random.split(jax.random.PRNGKey(seed), steps)

    def loss_fn(w: jax.Array, f_b: jax.Array, y_b: jax.Array) -> jax.Array:
        return jnp.mean(optax.sigmoid_binary_cross_entropy(_logits(w, f_b), y_b))

    def train_step(
        carry: tuple[jax.Array, optax.OptState],
        step_key: jax.Array,
    ) -> tuple[tuple[jax.Array, optax.OptState], jax.Array]:
        w, state = carry
        idx = jax.random.randint(step_key, (BATCH_SIZE,), 0, n_rows)
        loss_val, grads = jax.value_and_grad(loss_fn)(w, feat_all[idx], labels_all[idx])
        updates, new_state = optimizer.update(grads, state, w)
        new_w = optax.apply_updates(w, updates)
        return (new_w, new_state), loss_val

    (weights, _), losses = jax.lax.scan(train_step, (weights, opt_state), step_keys)
    return weights, losses


def decide(weights: jax.Array, feat: jax.Array) -> jax.Array:
    """Return RETURN (3) iff logit > 0 else ABSTAIN (5)."""
    return jnp.where(
        _logits(weights, feat) > 0.0,
        jnp.int32(RETURN_ACTION),
        jnp.int32(ABSTAIN_ACTION),
    )

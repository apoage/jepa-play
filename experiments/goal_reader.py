"""Minimal JAX evidence reader for references and missing referents (J895).

Experimental adapter (Ideas 08 and 09). Not a promotion.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

HIDDEN_DIM = 16
INPUT_DIM = 3


def init(key: jax.Array) -> dict[str, jax.Array]:
    """Initialize 82 flat parameters with Glorot uniform matrices and zero biases."""
    k1, k2 = jax.random.split(key)
    lim1 = jnp.sqrt(6.0 / (INPUT_DIM + HIDDEN_DIM))
    lim2 = jnp.sqrt(6.0 / (HIDDEN_DIM + 1))
    return {
        "w1": jax.random.uniform(
            k1, (INPUT_DIM, HIDDEN_DIM), minval=-lim1, maxval=lim1, dtype=jnp.float32
        ),
        "b1": jnp.zeros((HIDDEN_DIM,), dtype=jnp.float32),
        "w2": jax.random.uniform(
            k2, (HIDDEN_DIM,), minval=-lim2, maxval=lim2, dtype=jnp.float32
        ),
        "b2": jnp.zeros((), dtype=jnp.float32),
        "unknown": jnp.zeros((), dtype=jnp.float32),
    }


def _pairwise_features(x: jax.Array, q: jax.Array) -> jax.Array:
    """Compute [s_ij, max_{k!=j} s_ik, max_{r!=i} s_rj] for each (b, i, j).

    Excludes only the selected index (k==j or r==i), never tied values.
    """
    n = x.shape[1]
    if n < 2:
        raise ValueError(f"Expected N >= 2, got N={n}")

    s = jnp.matmul(q, jnp.swapaxes(x, -1, -2))  # [B, N, N]
    eye = jnp.eye(n, dtype=bool)

    row_masked = jnp.where(eye[None, None, :, :], -jnp.inf, s[:, :, None, :])
    row_other_max = jnp.max(row_masked, axis=-1)

    col_masked = jnp.where(eye[None, :, :, None], -jnp.inf, s[:, None, :, :])
    col_other_max = jnp.max(col_masked, axis=-2)

    return jnp.stack([s, row_other_max, col_other_max], axis=-1)


def logits(p: dict[str, jax.Array], x: jax.Array, q: jax.Array) -> jax.Array:
    """Return [B, N, N+1] logits where index N is the broadcast UNKNOWN score."""
    feats = _pairwise_features(x, q)
    hidden = jnp.tanh(feats @ p["w1"] + p["b1"])
    scores = hidden @ p["w2"] + p["b2"]  # [B, N, N]
    unk = jnp.broadcast_to(p["unknown"], (x.shape[0], x.shape[1], 1))
    return jnp.concatenate([scores, unk], axis=-1)


def loss(
    p: dict[str, jax.Array],
    x: jax.Array,
    q: jax.Array,
    labels: jax.Array,
) -> jax.Array:
    """Mean integer cross-entropy loss with labels [B, N] where N=UNKNOWN."""
    lg = logits(p, x, q)
    log_probs = jax.nn.log_softmax(lg, axis=-1)
    nll = -jnp.take_along_axis(log_probs, labels[..., None], axis=-1)[..., 0]
    return jnp.mean(nll)


def read(p: dict[str, jax.Array], x: jax.Array, q: jax.Array) -> jax.Array:
    """Return int32 argmax referent indices of shape [B, N] (N=UNKNOWN)."""
    return jnp.argmax(logits(p, x, q), axis=-1).astype(jnp.int32)

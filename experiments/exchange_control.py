"""Learned exchange decision head and STOP action (Idea 09, challenger).

Replaces the external exchange candidate simulator with a single JAX decision
head over latent slot similarities. Has a supplied similarity inductive bias
via pairwise cosine similarities between current and goal latent slots.
Frozen role operator and downstream evaluation are separate work.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

HIDDEN_DIM = 16
LATENT_DIM = 32
MASK_VALUE = -1e9
EPS = 1e-8


def init(key: jax.Array) -> dict[str, jax.Array]:
    """Initialize flat parameter dictionary for the exchange decision head.

    Shapes:
      w1: [4, 16]
      b1: [16]
      w2: [16]
      b2: scalar
      stop: scalar
    """
    k1, k2 = jax.random.split(key)
    w1 = jax.random.normal(k1, (4, HIDDEN_DIM), dtype=jnp.float32) * (1.0 / jnp.sqrt(4.0))
    b1 = jnp.zeros((HIDDEN_DIM,), dtype=jnp.float32)
    w2 = jax.random.normal(k2, (HIDDEN_DIM,), dtype=jnp.float32) * (1.0 / jnp.sqrt(HIDDEN_DIM))
    b2 = jnp.array(0.0, dtype=jnp.float32)
    stop = jnp.array(0.0, dtype=jnp.float32)
    return {"w1": w1, "b1": b1, "w2": w2, "b2": b2, "stop": stop}


def _safe_normalize(x: jax.Array, eps: float = EPS) -> jax.Array:
    """L2-normalize along the last axis, keeping zero vectors finite and zero."""
    norm = jnp.linalg.norm(x, axis=-1, keepdims=True)
    safe_norm = jnp.where(norm > eps, norm, 1.0)
    return jnp.where(norm > eps, x / safe_norm, 0.0)


def _cosine_matrix(z: jax.Array, goal: jax.Array) -> jax.Array:
    """Compute cosine(current_i, goal_j) matrix M with shape [B, N, N]."""
    z_hat = _safe_normalize(z)
    g_hat = _safe_normalize(goal)
    return jnp.einsum("bid,bjd->bij", z_hat, g_hat)


def logits(p: dict[str, jax.Array], z: jax.Array, goal: jax.Array) -> jax.Array:
    """Compute action logits [B, 1 + N*N] for current and goal slots [B, N, 32].

    Index 0 is the trainable scalar STOP logit.
    Ordered pair (i, j) maps to index 1 + i*N + j.
    Only upper-triangular pairs (i < j) are legal; others are masked to -1e9.
    """
    b, n, _ = z.shape
    m = _cosine_matrix(z, goal)  # [B, N, N]

    diag = jnp.diagonal(m, axis1=-2, axis2=-1)  # [B, N]
    m_ii = jnp.broadcast_to(diag[:, :, None], (b, n, n))
    m_jj = jnp.broadcast_to(diag[:, None, :], (b, n, n))
    m_ij = m
    m_ji = jnp.swapaxes(m, -2, -1)

    pair_features = jnp.stack([m_ii, m_jj, m_ij, m_ji], axis=-1)  # [B, N, N, 4]
    h = jnp.tanh(pair_features @ p["w1"] + p["b1"])  # [B, N, N, 16]
    pair_logits = h @ p["w2"] + p["b2"]  # [B, N, N]

    upper = jnp.triu(jnp.ones((n, n), dtype=bool), k=1)
    pair_logits = jnp.where(upper[None, :, :], pair_logits, MASK_VALUE)
    flat_pairs = pair_logits.reshape((b, n * n))

    stop_logit = jnp.broadcast_to(p["stop"].reshape((1, 1)), (b, 1))
    return jnp.concatenate([stop_logit, flat_pairs], axis=-1)


def select(p: dict[str, jax.Array], z: jax.Array, goal: jax.Array) -> jax.Array:
    """Return [B] int32 argmax command index."""
    return jnp.argmax(logits(p, z, goal), axis=-1).astype(jnp.int32)


def loss(
    p: dict[str, jax.Array],
    z: jax.Array,
    goal: jax.Array,
    acceptable: jax.Array,
) -> jax.Array:
    """Negative log summed probability of acceptable commands.

    Args:
      p: parameter dict from init(key).
      z: current latent slots [B, N, 32].
      goal: goal latent slots [B, N, 32].
      acceptable: boolean mask [B, 1 + N*N] of acceptable commands.
    """
    log_probs = jax.nn.log_softmax(logits(p, z, goal), axis=-1)
    acceptable = acceptable.astype(bool)
    log_acc_prob = jax.nn.logsumexp(log_probs, axis=-1, where=acceptable)
    return -jnp.mean(log_acc_prob)

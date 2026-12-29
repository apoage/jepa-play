"""Raw key-comparison matchers for J910 (JAX, flat FP32 parameter dicts).

Implements two learned comparison functions that score each reference key
independently against a query vector without explicit cosine, norm,
dot-product, threshold, template-position, or history features:

- ``kind="bilinear"``: ``q^T W k + b`` with zero-initialized ``W [31, 31]``
  and scalar ``b``.
- ``kind="mlp"``: concatenate ``[q, k]`` and apply a shared
  ``62 -> 32 (tanh) -> scalar`` MLP with Glorot-normal matrices and zero biases.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

KEY_DIM = 31
MLP_HIDDEN = 32
KINDS = ("bilinear", "mlp")


def init(key: jax.Array, kind: str) -> dict[str, jax.Array]:
    """Initialize a flat FP32 parameter dict for the given matcher kind."""
    if kind == "bilinear":
        return {
            "W": jnp.zeros((KEY_DIM, KEY_DIM), dtype=jnp.float32),
            "b": jnp.zeros((), dtype=jnp.float32),
        }
    if kind == "mlp":
        k1, k2 = jax.random.split(key)
        glorot = jax.nn.initializers.glorot_normal()
        return {
            "W1": glorot(k1, (2 * KEY_DIM, MLP_HIDDEN), jnp.float32),
            "b1": jnp.zeros((MLP_HIDDEN,), dtype=jnp.float32),
            "W2": glorot(k2, (MLP_HIDDEN, 1), jnp.float32),
            "b2": jnp.zeros((), dtype=jnp.float32),
        }
    raise ValueError(f"Unknown matcher kind: {kind!r}. Expected one of {KINDS}.")


def logits(
    p: dict[str, jax.Array],
    query: jax.Array,
    keys: jax.Array,
    kind: str,
) -> jax.Array:
    """Score each reference key in ``keys [B, T, 31]`` against ``query [B, 31]``.

    Returns an array of shape ``[B, T]``. Each time step ``t`` is scored
    independently of all other time steps.
    """
    q = jnp.asarray(query, dtype=jnp.float32)
    k = jnp.asarray(keys, dtype=jnp.float32)
    if q.ndim != 2 or q.shape[1] != KEY_DIM:
        raise ValueError(f"Expected query shape [B, {KEY_DIM}], got {q.shape}.")
    if k.ndim != 3 or k.shape[0] != q.shape[0] or k.shape[2] != KEY_DIM:
        raise ValueError(
            f"Expected keys shape [{q.shape[0]}, T, {KEY_DIM}], got {k.shape}."
        )

    if kind == "bilinear":
        return jnp.einsum("bi,ij,btj->bt", q, p["W"], k) + p["b"]
    if kind == "mlp":
        q_exp = jnp.broadcast_to(q[:, None, :], k.shape)
        x = jnp.concatenate([q_exp, k], axis=-1)
        h = jnp.tanh(jnp.dot(x, p["W1"]) + p["b1"])
        return jnp.squeeze(jnp.dot(h, p["W2"]), axis=-1) + p["b2"]
    raise ValueError(f"Unknown matcher kind: {kind!r}. Expected one of {KINDS}.")

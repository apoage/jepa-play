"""Discrete hard-routing operator extracted from learned JEPA routing logits (J875).

Applies an independent JAX argmax over sender slots for every receiver using
``role_operator.routing(params, flags)`` and gathers the corresponding latent
slots directly, without alignment to ground truth, permutation repair, or
collision resolution.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from experiments import role_operator as op


def destinations(params: dict[str, jax.Array], flags: jax.Array) -> jax.Array:
    """Return ``[B, N]`` argmax sender indices for each receiver."""
    weights = op.routing(params, flags)
    return jnp.argmax(weights, axis=-1)


def hard_step(params: dict[str, jax.Array], z: jax.Array, flags: jax.Array) -> jax.Array:
    """Gather latent slots ``z [B, N, D]`` using argmax senders from ``op.routing``."""
    idx = destinations(params, flags)
    return jnp.take_along_axis(z, idx[:, :, None], axis=1)


def route_stats(params: dict[str, jax.Array], flags: jax.Array) -> dict[str, jax.Array]:
    """Return per-world routing diagnostics as JAX arrays of shape ``[B]``.

    Keys:
      - ``margin``: minimum probability gap between the top two senders across receivers.
      - ``permutation``: True iff all argmax sender indices in the world are distinct.
      - ``finite``: True iff all routing weights in the world are finite.
    """
    weights = op.routing(params, flags)
    finite = jnp.all(jnp.isfinite(weights), axis=(-2, -1))
    n = weights.shape[-1]
    if n >= 2:
        top2, _ = jax.lax.top_k(weights, k=2)
        gap = top2[..., 0] - top2[..., 1]
        margin = jnp.min(gap, axis=-1)
    else:
        margin = jnp.zeros((weights.shape[0],), dtype=weights.dtype)
    idx = jnp.argmax(weights, axis=-1)
    sorted_idx = jnp.sort(idx, axis=-1)
    permutation = jnp.all(sorted_idx[:, 1:] != sorted_idx[:, :-1], axis=-1)
    return {
        "margin": margin,
        "permutation": permutation,
        "finite": finite,
    }

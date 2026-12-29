"""Frozen 33-parameter SAVE/RETURN reuse policy (J773, Goal #153).

Reuses the exact `gate_w` (shape [32]) and `gate_b` (scalar) from J769
without read training or any empty-register check / engineered veto.

Sequential behavior per item n in [0, N):
  1. Register z starts at zeros([32], float32).
  2. For t in (0, 1):
       p_write = keys[n, t] * cue_eff[n]
       write_t = dot(gate_w, p_write) + gate_b > 0.0   (ties do not write)
       if write_t: z = values[n, t]
  3. For q in (0, 1, 2) separately (without mutating z):
       p_read = z * queries_eff[n, q]
       cmd_q = RETURN (3) if dot(gate_w, p_read) + gate_b > 0.0 else ABSTAIN (5)

For arm == 'erased', cue_eff and queries_eff are zeroed.
Returns (writes bool[N,2], commands int32[N,3], products float32[N,5,32]).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

ARMS = ("raw", "supervised", "jepa", "erased")
RETURN = 3
ABSTAIN = 5
DIM = 32


def _gate_logits(gate_w: jax.Array, gate_b: jax.Array, products: jax.Array) -> jax.Array:
    """Apply the shared 33-parameter linear gate to elementwise products."""
    return jnp.einsum("...d,d->...", products, gate_w) + gate_b


def act(
    params: dict[str, jax.Array],
    keys: jax.Array,
    cue: jax.Array,
    values: jax.Array,
    queries: jax.Array,
    arm: str,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Run the frozen SAVE/RETURN reuse policy.

    Args:
        params: Dict containing at least 'gate_w' float32[32] and 'gate_b' float32[].
            Any other entries (e.g. encoder weights) are ignored.
        keys: float32[N, 2, 32]
        cue: float32[N, 32]
        values: float32[N, 2, 32]
        queries: float32[N, 3, 32]
        arm: One of ('raw', 'supervised', 'jepa', 'erased').

    Returns:
        writes: bool[N, 2]
        commands: int32[N, 3] with values RETURN (3) or ABSTAIN (5)
        products: float32[N, 5, 32] containing the 2 write and 3 read products
    """
    if arm not in ARMS:
        raise ValueError(f"Unknown arm: {arm!r}; expected one of {ARMS}")

    gate_w = jnp.asarray(params["gate_w"], dtype=jnp.float32)
    gate_b = jnp.asarray(params["gate_b"], dtype=jnp.float32)

    k = jnp.asarray(keys, dtype=jnp.float32)
    c = jnp.asarray(cue, dtype=jnp.float32)
    v = jnp.asarray(values, dtype=jnp.float32)
    q = jnp.asarray(queries, dtype=jnp.float32)

    if k.ndim != 3 or k.shape[1:] != (2, DIM):
        raise ValueError(f"keys must have shape [N, 2, {DIM}], got {k.shape}")
    n = k.shape[0]
    if c.shape != (n, DIM):
        raise ValueError(f"cue must have shape [{n}, {DIM}], got {c.shape}")
    if v.shape != (n, 2, DIM):
        raise ValueError(f"values must have shape [{n}, 2, {DIM}], got {v.shape}")
    if q.shape != (n, 3, DIM):
        raise ValueError(f"queries must have shape [{n}, 3, {DIM}], got {q.shape}")

    if arm == "erased":
        c = jnp.zeros_like(c)
        q = jnp.zeros_like(q)

    # Sequential 2-step write pass starting from a zero register.
    write_products = k * c[:, None, :]
    z = jnp.zeros((n, DIM), dtype=jnp.float32)
    write_flags = []
    for t in range(2):
        w_t = _gate_logits(gate_w, gate_b, write_products[:, t, :]) > 0.0
        write_flags.append(w_t)
        z = jnp.where(w_t[:, None], v[:, t, :], z)
    writes = jnp.stack(write_flags, axis=1)

    # Separate read decisions reusing the exact same gate on register * query.
    read_products = z[:, None, :] * q
    read_logits = _gate_logits(gate_w, gate_b, read_products)
    commands = jnp.where(read_logits > 0.0, RETURN, ABSTAIN).astype(jnp.int32)

    products = jnp.concatenate([write_products, read_products], axis=1).astype(jnp.float32)
    return writes, commands, products

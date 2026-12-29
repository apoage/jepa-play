"""Predicted gain of one sampled exchange action (J913 / Round 180).

Provides:
  - ``sample(batch, slots)``: uniform legal swap commands via ``rng 915000``.
  - ``gain(operator, z, goal, cmd)``: stop-gradient FP32 squared-L2 error
    reduction (before minus after) using ``role_discrete.hard_step`` once per
    world from binary pair flags.
  - ``loss(head, z, goal, cmd, target)``: MSE regression of
    ``logit(cmd) - logit(STOP)`` against the scalar gain target using
    ``exchange_control.logits``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from experiments import exchange_control
from experiments import role_discrete

SAMPLE_SEED = 915000


def sample(batch: int, slots: int) -> np.ndarray:
    """Sample ``batch`` uniformly random legal swap commands as int32 ``[B]``.

    Legal commands are encoded as ``1 + i * slots + j`` for row-major
    upper-triangle pairs ``0 <= i < j < slots``. Uses
    ``numpy.random.default_rng(915000).integers``.
    """
    if not isinstance(batch, (int, np.integer)) or batch < 0:
        raise ValueError(f"batch must be a non-negative integer, got {batch!r}")
    if not isinstance(slots, (int, np.integer)) or slots < 1:
        raise ValueError(f"slots must be a positive integer, got {slots!r}")
    b = int(batch)
    n = int(slots)
    if b == 0:
        return np.empty((0,), dtype=np.int32)
    if n < 2:
        raise ValueError(f"slots must be >= 2 to sample legal swaps, got {n}")

    pairs = np.array(
        [1 + i * n + j for i in range(n) for j in range(i + 1, n)],
        dtype=np.int32,
    )
    rng = np.random.default_rng(SAMPLE_SEED)
    idx = rng.integers(0, len(pairs), size=b)
    return pairs[idx].astype(np.int32)


def _pair_flags(cmd: jax.Array, slots: int) -> jax.Array:
    """Convert encoded command indices ``[B]`` to binary pair flags ``[B, N]``."""
    cmd_i = jnp.asarray(cmd, dtype=jnp.int32)
    idx = cmd_i - 1
    i = idx // slots
    j = idx % slots
    slot_ids = jnp.arange(slots, dtype=jnp.int32)[None, :]
    active = (cmd_i > 0)[:, None]
    flagged = active & ((slot_ids == i[:, None]) | (slot_ids == j[:, None]))
    return flagged.astype(jnp.float32)


def gain(
    operator: dict[str, jax.Array],
    z: jax.Array,
    goal: jax.Array,
    cmd: jax.Array,
) -> jax.Array:
    """Return stop-gradient FP32 squared-L2 gain ``[B]`` (before minus after).

    Sums squared differences across slots and channels. Applies
    ``role_discrete.hard_step(operator, z, flags)`` once per world.
    """
    z_f = jnp.asarray(z, dtype=jnp.float32)
    goal_f = jnp.asarray(goal, dtype=jnp.float32)
    flags = _pair_flags(cmd, z_f.shape[1])

    after = role_discrete.hard_step(operator, z_f, flags)
    before_err = jnp.sum(jnp.square(z_f - goal_f), axis=(-2, -1))
    after_err = jnp.sum(jnp.square(after - goal_f), axis=(-2, -1))
    return jax.lax.stop_gradient((before_err - after_err).astype(jnp.float32))


def loss(
    head: dict[str, jax.Array],
    z: jax.Array,
    goal: jax.Array,
    cmd: jax.Array,
    target: jax.Array,
) -> jax.Array:
    """Mean squared error of ``logit(cmd) - logit(STOP)`` vs scalar ``target``.

    Uses ``exchange_control.logits`` directly and gathers the single sampled
    command logit per row without performing action inference.
    """
    all_logits = exchange_control.logits(head, z, goal)
    stop_logit = all_logits[:, 0]
    cmd_i = jnp.asarray(cmd, dtype=jnp.int32)
    cmd_logit = jnp.take_along_axis(all_logits, cmd_i[:, None], axis=-1).squeeze(-1)
    pred = cmd_logit - stop_logit
    tgt = jax.lax.stop_gradient(jnp.asarray(target, dtype=jnp.float32))
    return jnp.mean(jnp.square(pred - tgt))

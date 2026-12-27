"""J464-persistence-loss: State-persistence penalty at first mismatch.

Extends ``joint_batch.loss(..., arm="stable")`` with a weight-1.0 mean-square
state-change penalty per selected element between post-step states ``t`` and
``t - 1`` for valid ``t = d + 8`` (zero-based, first mismatch) strictly on
appended task-0 hidden-tail rows:
    - ``keys[:, 0] == 0`` (task revision)
    - ``2000 <= keys[:, 1] <= 2031`` (appended row index)
    - ``keys[:, 2] in {1, 2}`` (delay ``d``)
    - ``keys[:, 4] in {20, 21}`` (shallow_hit / shallow_miss)

No ``stop_gradient`` / detach is applied. All sibling ``experiments.*``
imports are lazy.
"""

from __future__ import annotations

from typing import Mapping

import jax
import jax.numpy as jnp

EXPERIMENT_ID: str = "J464-persistence-loss"
PERSISTENCE_WEIGHT: float = 1.0

TASK_REVISION: int = 0
APPENDED_ID_MIN: int = 2000
APPENDED_ID_MAX: int = 2031
MISMATCH_OFFSET: int = 8


def _get_joint_batch():
    from experiments import joint_batch

    return joint_batch


def _get_chain_fit():
    from experiments import chain_fit

    return chain_fit


def selection_mask(keys: jax.Array, valid: jax.Array) -> jax.Array:
    """Return JAX bool ``[B, T]`` selecting the first mismatch step ``t = d + 8``.

    Selects only valid steps where:
        - ``keys[:, 0] == 0``
        - ``2000 <= keys[:, 1] <= 2031``
        - ``keys[:, 2] in {1, 2}``
        - ``keys[:, 4] in {20, 21}``
        - ``t == d + 8`` (zero-based)
    """
    keys_arr = jnp.asarray(keys, dtype=jnp.int32)
    valid_arr = jnp.asarray(valid, dtype=jnp.bool_)
    t_len = valid_arr.shape[1]

    task = keys_arr[:, 0]
    row_id = keys_arr[:, 1]
    d = keys_arr[:, 2]
    col4 = keys_arr[:, 4]

    row_ok = (
        (task == TASK_REVISION)
        & (row_id >= APPENDED_ID_MIN)
        & (row_id <= APPENDED_ID_MAX)
        & ((d == 1) | (d == 2))
        & ((col4 == 20) | (col4 == 21))
    )
    t_idx = jnp.arange(t_len, dtype=jnp.int32)[None, :]
    target_t = d[:, None] + MISMATCH_OFFSET
    return row_ok[:, None] & (t_idx == target_t) & valid_arr


def loss(
    params: Mapping[str, jax.Array],
    obs: jax.Array,
    actions: jax.Array,
    valid: jax.Array,
    reset: jax.Array,
    keys: jax.Array,
) -> jax.Array:
    """Compute ``joint_batch.loss(..., arm="stable")`` plus persistence penalty.

    JIT-compatible. Adds exact zero with no NaNs when no steps are selected.
    """
    joint_batch = _get_joint_batch()
    chain_fit = _get_chain_fit()

    obs_arr = jnp.asarray(obs, dtype=jnp.float32)
    actions_arr = jnp.asarray(actions, dtype=jnp.int32)
    valid_arr = jnp.asarray(valid, dtype=jnp.bool_)
    reset_arr = jnp.asarray(reset, dtype=jnp.bool_)
    keys_arr = jnp.asarray(keys, dtype=jnp.int32)

    with jax.default_matmul_precision("highest"):
        base_loss = joint_batch.loss(
            params,
            obs_arr,
            actions_arr,
            valid_arr,
            reset_arr,
            keys_arr,
            arm="stable",
        )
        states, _ = chain_fit.scan_policy(params, obs_arr, reset_arr, arm="carry")

        mask = selection_mask(keys_arr, valid_arr)
        mask_f = mask.astype(jnp.float32)
        zeros_t0 = jnp.zeros_like(states[:, :1, :])
        diffs = jnp.concatenate([zeros_t0, states[:, 1:, :] - states[:, :-1, :]], axis=1)
        sq_diffs = diffs * diffs
        denom = jnp.sum(mask_f) * jnp.asarray(states.shape[-1], dtype=jnp.float32)
        pers_loss = jnp.where(
            denom > 0.0,
            jnp.sum(sq_diffs * mask_f[:, :, None]) / jnp.maximum(denom, 1.0),
            0.0,
        )
        return base_loss + PERSISTENCE_WEIGHT * pers_loss

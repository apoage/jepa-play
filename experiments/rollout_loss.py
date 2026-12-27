"""J485-rollout-loss: Predictive stability rollout loss over neutral steps.

Adds one extra coefficient-1 penalty on top of ``joint_batch.loss(..., arm="stable")``:
    - ``double``: MSE(state[t], state[t-1]) on selected valid second neutral t.
    - ``rollout``: MSE(state_after_2_steps, state[t-1]) where two further
      ``read_action.step`` updates are applied starting from ``state[t]`` using
      identical ``obs[t]`` twice.

States are post-step carry states from ``chain_fit.scan_policy(..., arm="carry")``.
All gradients flow through the extra penalty. The mean is taken across selected
rows and state entries (32), returning exact finite zero when no row is selected.
"""

from __future__ import annotations

from typing import Mapping, Tuple

import jax
import jax.numpy as jnp

EXPERIMENT_ID: str = "J485-rollout-loss"
ARMS: Tuple[str, ...] = ("double", "rollout")
PENALTY_WEIGHT: float = 1.0


def _get_joint_batch():
    from experiments import joint_batch

    return joint_batch


def _get_chain_fit():
    from experiments import chain_fit

    return chain_fit


def _get_read_action():
    from jepa_play import read_action

    return read_action


def loss(
    params: Mapping[str, jax.Array],
    obs: jax.Array,
    actions: jax.Array,
    valid: jax.Array,
    reset: jax.Array,
    keys: jax.Array,
    *,
    arm: str,
) -> jax.Array:
    """Compute scalar loss for ``double`` or ``rollout`` arm.

    JIT-safe. Returns exact finite zero for the extra penalty when no frames
    are selected.
    """
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")

    joint_batch = _get_joint_batch()
    chain_fit = _get_chain_fit()
    read_action = _get_read_action()

    obs_arr = jnp.asarray(obs, dtype=jnp.float32)
    actions_arr = jnp.asarray(actions, dtype=jnp.int32)
    valid_arr = jnp.asarray(valid, dtype=jnp.bool_)
    reset_arr = jnp.asarray(reset, dtype=jnp.bool_)
    keys_arr = jnp.asarray(keys, dtype=jnp.int32)

    with jax.default_matmul_precision("highest"):
        base_loss = joint_batch.loss(
            params, obs_arr, actions_arr, valid_arr, reset_arr, keys_arr, arm="stable"
        )
        states, _ = chain_fit.scan_policy(params, obs_arr, reset_arr, arm="carry")
        mask = joint_batch.selection_mask(keys_arr, valid_arr)

        t_len = obs_arr.shape[1]
        t_idx = jnp.arange(t_len, dtype=jnp.int32)[None, :]
        valid_sel = mask & (t_idx >= 1)

        row_selected = jnp.any(valid_sel, axis=1)
        row_t = jnp.argmax(valid_sel.astype(jnp.int32), axis=1)
        row_prev_t = jnp.maximum(row_t - 1, 0)

        batch_idx = jnp.arange(obs_arr.shape[0], dtype=jnp.int32)
        state_t = states[batch_idx, row_t]
        state_prev = states[batch_idx, row_prev_t]

        if arm == "double":
            target_state = state_t
        else:
            obs_t = obs_arr[batch_idx, row_t]
            out1 = read_action.step(params, obs_t, state_t)
            out2 = read_action.step(params, obs_t, out1.state)
            target_state = out2.state

        row_mask_f = row_selected.astype(jnp.float32)
        sq_diffs = (target_state - state_prev) ** 2
        denom = jnp.sum(row_mask_f) * jnp.asarray(states.shape[-1], dtype=jnp.float32)
        extra_loss = jnp.where(
            denom > 0.0,
            jnp.sum(sq_diffs * row_mask_f[:, None]) / jnp.maximum(denom, 1.0),
            0.0,
        )
        return base_loss + PENALTY_WEIGHT * extra_loss

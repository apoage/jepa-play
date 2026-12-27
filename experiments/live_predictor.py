"""Streaming 7-action controller bridge for a frozen J598 recurrent predictor (J611).

Pure JAX FP32 functions with no fork mask, schedule, labels, metadata, or
Python branch gates on observations/state.

Every tick:
1. Runs the aligned base 7-action controller step via
   ``policy_step.step(base, observation, base_state, aligned=True)``.
2. Reads predictions ``p0, p1`` from the *previous* GRU state so at any fork
   they reflect the entire history up to (excluding) the current observation.
3. Computes a symmetric goal-distance feature:
       feat = concat(base_out.state, [1]) * (mean((p1 - z_goal)^2) - mean((p0 - z_goal)^2)) * norm(raw_goal)
   with ablation arms:
   - ``"normal"``: as above
   - ``"reverse"``: negates the distance difference
   - ``"erased"``: zeros the feature
   - ``"shuffled"``: rolls ``raw_goal`` by +1 along the last axis
4. Feeds the online-encoded ``current`` vector to ``predictive._gru_step``.
5. In ``step``, adds ``feat @ read_map.T`` to ``base_logits`` and detaches
   ``segment_latent = stop_gradient(next_state)``.
"""

from __future__ import annotations

from typing import Mapping, Tuple

import jax
import jax.numpy as jnp

from jepa_play import policy_step, predictive, recurrent

BASE_DIM: int = recurrent.STATE_DIM  # 32
OBS_DIM: int = predictive.OBS_DIM  # 32
FEATURE_DIM: int = BASE_DIM + 1  # 33
VALID_ARMS: tuple[str, ...] = ("normal", "reverse", "erased", "shuffled")


def initial_state(
    base: Mapping[str, jax.Array],
    params: Mapping[str, jax.Array],
) -> jax.Array:
    """Return initial FP32 state: concat(base['h0'] (32,), zeros (gru_width,))."""
    base_h0 = jnp.asarray(base["h0"], dtype=jnp.float32)
    gru_width = params["gru_w_hh"].shape[0]
    gru_h0 = jnp.zeros((gru_width,), dtype=jnp.float32)
    return jnp.concatenate([base_h0, gru_h0], axis=-1)


def features(
    base: Mapping[str, jax.Array],
    params: Mapping[str, jax.Array],
    target: Mapping[str, jax.Array],
    observation: jax.Array,
    state: jax.Array,
    *,
    arm: str = "normal",
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Compute ``(next_state, base_logits, feat)`` for scalar or single-batch inputs.

    Supports scalar ``observation (78,)``, ``state (32 + W,)`` and batched
    ``observation (B, 78)``, ``state (B, 32 + W)``.
    """
    if arm not in VALID_ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {VALID_ARMS}")

    obs = jnp.asarray(observation, dtype=jnp.float32)
    st = jnp.asarray(state, dtype=jnp.float32)

    is_scalar = obs.ndim == 1
    if is_scalar:
        obs_2d = obs[None, :]
        st_2d = st[None, :]
    elif obs.ndim == 2:
        obs_2d = obs
        st_2d = st
    else:
        raise ValueError(
            f"Expected observation ndim 1 or 2, got shape {tuple(obs.shape)}"
        )

    base_state = st_2d[:, :BASE_DIM]
    prev_gru = st_2d[:, BASE_DIM:]

    base_out = policy_step.step(base, obs_2d, base_state, aligned=True)

    current = obs_2d[:, :OBS_DIM]
    raw_goal = obs_2d[:, OBS_DIM : 2 * OBS_DIM]
    goal_used = jnp.roll(raw_goal, 1, axis=-1) if arm == "shuffled" else raw_goal

    n = obs_2d.shape[0]
    a0 = jnp.zeros((n,), dtype=jnp.int32)
    a1 = jnp.ones((n,), dtype=jnp.int32)
    p0 = predictive.predict(params, prev_gru, a0)
    p1 = predictive.predict(params, prev_gru, a1)
    z_goal = predictive.encode(target, goal_used)

    d0 = jnp.mean((p0 - z_goal) ** 2, axis=-1, keepdims=True)
    d1 = jnp.mean((p1 - z_goal) ** 2, axis=-1, keepdims=True)
    score = d1 - d0
    if arm == "reverse":
        score = -score
    elif arm == "erased":
        score = jnp.zeros_like(score)

    goal_norm = jnp.linalg.norm(goal_used, axis=-1, keepdims=True)
    ones = jnp.ones_like(base_out.state[:, :1])
    state_aug = jnp.concatenate([base_out.state, ones], axis=-1)
    feat_2d = state_aug * score * goal_norm

    z_cur = predictive.encode(params, current)
    next_gru = predictive._gru_step(params, prev_gru, z_cur)
    next_state_2d = jnp.concatenate([base_out.state, next_gru], axis=-1)

    if is_scalar:
        return next_state_2d[0], base_out.logits[0], feat_2d[0]
    return next_state_2d, base_out.logits, feat_2d


def step(
    base: Mapping[str, jax.Array],
    params: Mapping[str, jax.Array],
    target: Mapping[str, jax.Array],
    read_map: jax.Array,
    observation: jax.Array,
    state: jax.Array,
    *,
    arm: str = "normal",
) -> recurrent.StepOutput:
    """Single streaming controller step returning ``recurrent.StepOutput``."""
    next_state, base_logits, feat = features(
        base, params, target, observation, state, arm=arm
    )
    rm = jnp.asarray(read_map, dtype=jnp.float32)
    logits = base_logits + feat @ rm.T
    action = jnp.argmax(logits, axis=-1)
    top2, _ = jax.lax.top_k(logits, 2)
    margin = top2[..., 0] - top2[..., 1]
    segment_latent = jax.lax.stop_gradient(next_state)
    return recurrent.StepOutput(
        state=next_state,
        logits=logits,
        action=action,
        margin=margin,
        segment_latent=segment_latent,
    )

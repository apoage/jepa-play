"""Visibility-gated streaming controller bridge for J621.

Extends ``experiments.live_predictor`` (J611) with a single FP32
``prev_visible`` state slot initialized to ``1.0``. Every tick delegates the
prior ``state[:-1]`` to ``live_predictor.features`` and builds a 66-dim feature:

    visible = (sum(raw_goal**2) > 0).astype(float32)
    aug     = concat(next_base_state, [1.0])
    feat    = concat([(1.0 - visible) * aug,
                      (1.0 - prev_visible) * existing_J611_feat])

When the goal has been visible on both the previous and current tick
(``prev_visible == 1`` and ``visible == 1``), ``feat`` is identically zero,
preserving the aligned base controller logits and memory trajectory.
"""

from __future__ import annotations

from typing import Mapping, Tuple

import jax
import jax.numpy as jnp

from experiments import live_predictor
from jepa_play import recurrent

BASE_DIM: int = live_predictor.BASE_DIM  # 32
OBS_DIM: int = live_predictor.OBS_DIM  # 32
AUG_DIM: int = live_predictor.FEATURE_DIM  # 33
FEATURE_DIM: int = 2 * AUG_DIM  # 66
VALID_ARMS: tuple[str, ...] = live_predictor.VALID_ARMS


def initial_state(
    base: Mapping[str, jax.Array],
    params: Mapping[str, jax.Array],
) -> jax.Array:
    """Return J611 initial state with ``prev_visible`` initialized to ``1.0``."""
    prior = live_predictor.initial_state(base, params)
    prev_visible = jnp.ones((1,), dtype=jnp.float32)
    return jnp.concatenate([prior, prev_visible], axis=-1)


def features(
    base: Mapping[str, jax.Array],
    params: Mapping[str, jax.Array],
    target: Mapping[str, jax.Array],
    observation: jax.Array,
    state: jax.Array,
    *,
    arm: str = "normal",
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Compute ``(next_state, base_logits, feat)`` for scalar or batched inputs.

    Supports scalar ``observation (78,)``, ``state (32 + W + 1,)`` and batched
    ``observation (B, 78)``, ``state (B, 32 + W + 1)``.
    """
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

    prev_prior = st_2d[:, :-1]
    prev_visible = st_2d[:, -1:]

    next_prior, base_logits, existing_feat = live_predictor.features(
        base, params, target, obs_2d, prev_prior, arm=arm
    )

    raw_goal = obs_2d[:, OBS_DIM : 2 * OBS_DIM]
    visible = (jnp.sum(raw_goal**2, axis=-1, keepdims=True) > 0).astype(jnp.float32)

    next_base_state = next_prior[:, :BASE_DIM]
    ones = jnp.ones_like(next_base_state[:, :1])
    aug = jnp.concatenate([next_base_state, ones], axis=-1)

    feat_2d = jnp.concatenate(
        [(1.0 - visible) * aug, (1.0 - prev_visible) * existing_feat],
        axis=-1,
    )
    next_state_2d = jnp.concatenate([next_prior, visible], axis=-1)

    if is_scalar:
        return next_state_2d[0], base_logits[0], feat_2d[0]
    return next_state_2d, base_logits, feat_2d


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

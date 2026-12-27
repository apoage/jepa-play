"""Learned prediction-use gating controller bridge for J670.

Replaces the authored ``prev_visible`` state slot and binary visibility
threshold of ``experiments.visibility_cell`` (J621) with a learned 2-channel
sigmoid gate computed from ``aug = concat(next_base_state, [1.0])``.

Every tick delegates to ``live_predictor.features`` (retaining its authored
current goal norm factor) and builds a 66-dim feature:

    aug   = concat(next_base_state, [1.0])        # (33,)
    gates = 0.5 (constant=True) or sigmoid(aug @ gate_w)  # (2,)
    feat  = concat([g0 * aug, g1 * existing_feat])        # (66,)

State width is 144 (32 base + 112 predictor GRU, no ``prev_visible`` slot).
``read_map`` shape is ``(7, 66)``. ``gate_w`` shape is ``(33, 2)``, zero-init.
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
GATE_SHAPE: tuple[int, int] = (AUG_DIM, 2)  # (33, 2)
VALID_ARMS: tuple[str, ...] = live_predictor.VALID_ARMS


def initial_gate_w() -> jax.Array:
    """Return zero-initialized FP32 gate weights of shape ``(33, 2)``."""
    return jnp.zeros(GATE_SHAPE, dtype=jnp.float32)


def initial_state(
    base: Mapping[str, jax.Array],
    params: Mapping[str, jax.Array],
) -> jax.Array:
    """Return J611 initial state (144 dims, no ``prev_visible`` bit)."""
    return live_predictor.initial_state(base, params)


def features(
    base: Mapping[str, jax.Array],
    params: Mapping[str, jax.Array],
    target: Mapping[str, jax.Array],
    gate_w: jax.Array,
    observation: jax.Array,
    state: jax.Array,
    *,
    arm: str = "normal",
    constant: bool = False,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Compute ``(next_state, base_logits, feat)`` for scalar or batched inputs.

    Supports scalar ``observation (78,)``, ``state (32 + W,)`` and batched
    ``observation (B, 78)``, ``state (B, 32 + W)``.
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

    next_state_2d, base_logits, existing_feat = live_predictor.features(
        base, params, target, obs_2d, st_2d, arm=arm
    )

    next_base_state = next_state_2d[:, :BASE_DIM]
    ones = jnp.ones_like(next_base_state[:, :1])
    aug = jnp.concatenate([next_base_state, ones], axis=-1)

    if constant:
        gates = jnp.full((obs_2d.shape[0], 2), 0.5, dtype=jnp.float32)
    else:
        gw = jnp.asarray(gate_w, dtype=jnp.float32)
        if gw.shape != GATE_SHAPE:
            raise ValueError(
                f"Expected gate_w shape {GATE_SHAPE}, got {tuple(gw.shape)}"
            )
        gates = jax.nn.sigmoid(aug @ gw)

    g0 = gates[:, :1]
    g1 = gates[:, 1:]
    feat_2d = jnp.concatenate([g0 * aug, g1 * existing_feat], axis=-1)

    if is_scalar:
        return next_state_2d[0], base_logits[0], feat_2d[0]
    return next_state_2d, base_logits, feat_2d


def step(
    base: Mapping[str, jax.Array],
    params: Mapping[str, jax.Array],
    target: Mapping[str, jax.Array],
    read_map: jax.Array,
    gate_w: jax.Array,
    observation: jax.Array,
    state: jax.Array,
    *,
    arm: str = "normal",
    constant: bool = False,
) -> recurrent.StepOutput:
    """Single streaming controller step returning ``recurrent.StepOutput``."""
    next_state, base_logits, feat = features(
        base, params, target, gate_w, observation, state, arm=arm, constant=constant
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

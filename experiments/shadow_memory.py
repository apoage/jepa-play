"""J716-shadow-step: Shadow goal-withheld state for causal goal revision.

Augments a frozen J678/J684 ``visible_bridge`` bundle (state width 71) with a
32-dim goal register and a 71-dim shadow goal-withheld state (total state width
174). No new learned parameters are added; both the shadow branch and the main
branch call ``visible_bridge.step(..., arm="zero")`` with shared parameters.

State layout (174 FP32):
  - ``state[0:71]``:    main policy state (``prior[70]`` + ``visible[1]``)
  - ``state[71:103]``:  goal register (latest nonzero raw ``obs[32:64]``)
  - ``state[103:174]``: shadow state (updated on actual ``obs`` with goal zeroed)

Arms supported by ``step``:
  - ``shadow``: on changed nonzero goal (nonempty register, sq diff > 1e-12),
                use ``prev_shadow`` as the prior main state.
  - ``reset``:  on changed nonzero goal, use ``bundle["h0"][:71]`` as prior main.
  - ``hold``:   on changed nonzero goal, keep ``prev_main`` as prior main.

All sibling ``experiments.*`` imports are lazy for mock testing.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Tuple

import jax
import jax.numpy as jnp

from jepa_play import recurrent

EXPERIMENT_ID: str = "J716-shadow-step"
OBS_DIM: int = 32
GOAL_DIM: int = 32
COMPACT_STATE_SIZE: int = 71
TOTAL_STATE_SIZE: int = COMPACT_STATE_SIZE + GOAL_DIM + COMPACT_STATE_SIZE
CHANGE_TOL_SQ: float = 1e-12
VALID_ARMS: Tuple[str, ...] = ("shadow", "reset", "hold")
EXPECTED_ACTIVE_PARAMS: int = 36539


def _get_visible_bridge() -> Any:
    from experiments import visible_bridge

    return visible_bridge


def augment(bundle: Mapping[str, Any]) -> Dict[str, Any]:
    """Return a shallow copy of a ``visible_bridge`` bundle with shadow state.

    Sets ``h0 = concat(original_h0[71], zeros[32], original_h0[71])`` (width 174).
    """
    h0 = jnp.asarray(bundle["h0"], dtype=jnp.float32)
    if h0.shape != (COMPACT_STATE_SIZE,):
        raise ValueError(
            f"Expected h0 shape ({COMPACT_STATE_SIZE},), got {tuple(h0.shape)}"
        )

    out = dict(bundle)
    out["h0"] = jnp.concatenate(
        [h0, jnp.zeros((GOAL_DIM,), dtype=jnp.float32), h0], axis=0
    )
    return out


def step(
    bundle: Mapping[str, Any],
    observation: jax.Array,
    state: jax.Array,
    *,
    arm: str = "shadow",
) -> recurrent.StepOutput:
    """Single streaming step returning ``recurrent.StepOutput`` (scalar or batch)."""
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

    if st_2d.shape[-1] != TOTAL_STATE_SIZE:
        raise ValueError(
            f"Expected state size {TOTAL_STATE_SIZE}, got {st_2d.shape[-1]}"
        )
    if obs_2d.shape[-1] < OBS_DIM + GOAL_DIM:
        raise ValueError(
            f"Expected observation size >= {OBS_DIM + GOAL_DIM}, got {obs_2d.shape[-1]}"
        )

    reg_end = COMPACT_STATE_SIZE + GOAL_DIM
    prev_main = st_2d[:, :COMPACT_STATE_SIZE]
    prev_register = st_2d[:, COMPACT_STATE_SIZE:reg_end]
    prev_shadow = st_2d[:, reg_end:]

    obs_prefix = obs_2d[:, :OBS_DIM]
    raw_goal = obs_2d[:, OBS_DIM : OBS_DIM + GOAL_DIM]
    obs_suffix = obs_2d[:, OBS_DIM + GOAL_DIM :]

    raw_present = jnp.sum(raw_goal**2, axis=-1, keepdims=True) > 0
    has_prev_reg = jnp.sum(prev_register**2, axis=-1, keepdims=True) > 0
    diff_sq = jnp.sum((raw_goal - prev_register) ** 2, axis=-1, keepdims=True)
    goal_changed = raw_present & has_prev_reg & (diff_sq > CHANGE_TOL_SQ)
    register = jnp.where(raw_present, raw_goal, prev_register)

    vb = _get_visible_bridge()

    blank_goal = jnp.zeros_like(raw_goal)
    shadow_obs = jnp.concatenate([obs_prefix, blank_goal, obs_suffix], axis=-1)
    shadow_out = vb.step(bundle, shadow_obs, prev_shadow, arm="zero")
    next_shadow = shadow_out.state

    if arm == "shadow":
        alt_prior = prev_shadow
    elif arm == "reset":
        h0_main = jnp.asarray(bundle["h0"], dtype=jnp.float32)[:COMPACT_STATE_SIZE]
        alt_prior = jnp.broadcast_to(h0_main[None, :], prev_main.shape)
    else:
        alt_prior = prev_main

    main_prior_in = jnp.where(goal_changed, alt_prior, prev_main)
    main_obs = jnp.concatenate([obs_prefix, register, obs_suffix], axis=-1)
    main_out = vb.step(bundle, main_obs, main_prior_in, arm="zero")
    next_main = main_out.state
    logits_2d = main_out.logits

    next_state_2d = jnp.concatenate([next_main, register, next_shadow], axis=-1)
    if is_scalar:
        next_state = next_state_2d[0]
        logits = logits_2d[0]
    else:
        next_state = next_state_2d
        logits = logits_2d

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

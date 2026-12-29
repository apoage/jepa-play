"""J721-dual-state: Dual-state frozen controller combining compact and goal-register trajectories.

Combines a retained compact policy (state width 71, ``visible_bridge.step(..., arm="zero")``)
and a learned goal-register trajectory (state width 103, ``goal_register.step(..., arm="learned")``)
inside one frozen controller with an explicit, authored permanent latch (state width 1).

State layout (175 FP32):
  - ``state[0:71]``:    main compact policy state (``prior[70]`` + ``visible[1]``)
  - ``state[71:174]``:  learned goal-register state (``prior[70]`` + ``visible[1]`` + ``register[32]``)
  - ``state[174:175]``: permanent latch (0.0 before first visible goal change, 1.0 from that tick onward)

Arms supported by ``step``:
  - ``dual``: keep the learned branch's own prior 103 on every tick.
  - ``cold``: on the first visible goal change (before the latch is set), replace
              the learned prior's first 71 dims with ``prev_main`` while preserving
              its 32-dim register prior before running the learned step.

Both branches share parameters and receive actual observations (the main branch receives
the held latest nonzero raw goal from the learned register prior when absent).
All sibling ``experiments.*`` imports are lazy for mock testing.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Tuple

import jax
import jax.numpy as jnp

from jepa_play import recurrent

EXPERIMENT_ID: str = "J721-dual-state"
OBS_DIM: int = 32
GOAL_DIM: int = 32
COMPACT_STATE_SIZE: int = 71
LEARNED_STATE_SIZE: int = COMPACT_STATE_SIZE + GOAL_DIM
LATCH_SIZE: int = 1
TOTAL_STATE_SIZE: int = COMPACT_STATE_SIZE + LEARNED_STATE_SIZE + LATCH_SIZE
CHANGE_TOL_SQ: float = 1e-12
VALID_ARMS: Tuple[str, ...] = ("dual", "cold")
EXPECTED_ACTIVE_PARAMS: int = 36604


def _get_visible_bridge() -> Any:
    from experiments import visible_bridge

    return visible_bridge


def _get_goal_register() -> Any:
    from experiments import goal_register

    return goal_register


def augment(bundle: Mapping[str, Any], gate: jax.Array | Any) -> Dict[str, Any]:
    """Return ``goal_register.augment(bundle, gate)`` with dual-state ``h0``.

    Sets ``h0 = concat(original_compact_h0[71], learned_h0[103], latch[0])`` (width 175).
    """
    compact_h0 = jnp.asarray(bundle["h0"], dtype=jnp.float32)
    if compact_h0.shape != (COMPACT_STATE_SIZE,):
        raise ValueError(
            f"Expected h0 shape ({COMPACT_STATE_SIZE},), got {tuple(compact_h0.shape)}"
        )

    gr = _get_goal_register()
    out = dict(gr.augment(bundle, gate))
    learned_h0 = jnp.asarray(out["h0"], dtype=jnp.float32)
    if learned_h0.shape != (LEARNED_STATE_SIZE,):
        raise ValueError(
            f"Expected goal_register h0 shape ({LEARNED_STATE_SIZE},), "
            f"got {tuple(learned_h0.shape)}"
        )

    latch0 = jnp.zeros((LATCH_SIZE,), dtype=jnp.float32)
    out["h0"] = jnp.concatenate([compact_h0, learned_h0, latch0], axis=0)
    return out


def step(
    bundle: Mapping[str, Any],
    observation: jax.Array,
    state: jax.Array,
    *,
    arm: str = "dual",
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

    learned_end = COMPACT_STATE_SIZE + LEARNED_STATE_SIZE
    prev_main = st_2d[:, :COMPACT_STATE_SIZE]
    prev_learned = st_2d[:, COMPACT_STATE_SIZE:learned_end]
    prev_latch = st_2d[:, learned_end:]
    prev_register = prev_learned[:, COMPACT_STATE_SIZE:]

    obs_prefix = obs_2d[:, :OBS_DIM]
    raw_goal = obs_2d[:, OBS_DIM : OBS_DIM + GOAL_DIM]
    obs_suffix = obs_2d[:, OBS_DIM + GOAL_DIM :]

    raw_present = jnp.sum(raw_goal**2, axis=-1, keepdims=True) > 0
    has_prev_reg = jnp.sum(prev_register**2, axis=-1, keepdims=True) > 0
    diff_sq = jnp.sum((raw_goal - prev_register) ** 2, axis=-1, keepdims=True)
    goal_changed = raw_present & has_prev_reg & (diff_sq > CHANGE_TOL_SQ)

    was_latched = prev_latch > 0.5
    first_change = goal_changed & ~was_latched
    latch = jnp.where(
        was_latched | goal_changed,
        jnp.ones_like(prev_latch),
        jnp.zeros_like(prev_latch),
    )

    held_goal = jnp.where(raw_present, raw_goal, prev_register)
    main_obs = jnp.concatenate([obs_prefix, held_goal, obs_suffix], axis=-1)

    vb = _get_visible_bridge()
    main_out = vb.step(bundle, main_obs, prev_main, arm="zero")

    if arm == "cold":
        cold_prior = jnp.concatenate([prev_main, prev_register], axis=-1)
        learned_prior_in = jnp.where(first_change, cold_prior, prev_learned)
    else:
        learned_prior_in = prev_learned

    gr = _get_goal_register()
    learned_out = gr.step(bundle, obs_2d, learned_prior_in, arm="learned")

    use_learned = latch > 0.5
    logits_2d = jnp.where(use_learned, learned_out.logits, main_out.logits)
    next_state_2d = jnp.concatenate([main_out.state, learned_out.state, latch], axis=-1)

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

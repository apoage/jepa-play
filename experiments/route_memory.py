"""J732-router-step: Learned scalar router replacing the permanent latch in dual_memory.

Uses the same 175-dim FP32 state layout as ``experiments.dual_memory``:
  - ``state[0:71]``:    main compact policy state (``prior[70]`` + ``visible[1]``)
  - ``state[71:174]``:  learned goal-register state (``prior[70]`` + ``visible[1]`` + ``register[32]``)
  - ``state[174:175]``: scalar router state ``q`` in (-1, 1)

Instead of an authored permanent latch, ``step`` computes a scalar router value:
  ``q = tanh(dot(weights, [1, prev_q, sum(goal**2), sum(prev_register**2), dot(goal, prev_register)]))``
and mixes branch logits smoothly:
  ``logits = main_logits + sigmoid(5 * q) * (learned_logits - main_logits)``

Features use ``raw_goal`` (not the held goal). Arms supported:
  - ``learned``:  all 5 features active.
  - ``erased``:   zeros only the ``dot(goal, prev_register)`` feature.
  - ``constant``: zeros all features except the constant ``1`` bias term.

All sibling ``experiments.*`` imports are lazy for mock testing.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Tuple

import jax
import jax.numpy as jnp

from jepa_play import recurrent

EXPERIMENT_ID: str = "J732-router-step"
OBS_DIM: int = 32
GOAL_DIM: int = 32
COMPACT_STATE_SIZE: int = 71
LEARNED_STATE_SIZE: int = COMPACT_STATE_SIZE + GOAL_DIM
ROUTER_STATE_SIZE: int = 1
TOTAL_STATE_SIZE: int = COMPACT_STATE_SIZE + LEARNED_STATE_SIZE + ROUTER_STATE_SIZE
ROUTER_SIZE: int = 5
LOGIT_SCALE: float = 5.0
VALID_ARMS: Tuple[str, ...] = ("learned", "erased", "constant")
EXPECTED_ACTIVE_PARAMS: int = 36609


def _get_visible_bridge() -> Any:
    from experiments import visible_bridge

    return visible_bridge


def _get_goal_register() -> Any:
    from experiments import goal_register

    return goal_register


def augment(bundle: Mapping[str, Any], weights: jax.Array | Any) -> Dict[str, Any]:
    """Shallow-copy an already augmented dual bundle (``h0`` shape 175) and add ``router`` (5,)."""
    h0 = jnp.asarray(bundle["h0"], dtype=jnp.float32)
    if h0.shape != (TOTAL_STATE_SIZE,):
        raise ValueError(
            f"Expected dual bundle h0 shape ({TOTAL_STATE_SIZE},), got {tuple(h0.shape)}"
        )

    router = jnp.asarray(weights, dtype=jnp.float32)
    if router.shape != (ROUTER_SIZE,):
        raise ValueError(
            f"Expected router weights shape ({ROUTER_SIZE},), got {tuple(router.shape)}"
        )

    out = dict(bundle)
    out["router"] = router
    return out


def step(
    bundle: Mapping[str, Any],
    observation: jax.Array,
    state: jax.Array,
    *,
    arm: str = "learned",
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

    weights = jnp.asarray(bundle["router"], dtype=jnp.float32)
    if weights.shape != (ROUTER_SIZE,):
        raise ValueError(
            f"Expected router weights shape ({ROUTER_SIZE},), got {tuple(weights.shape)}"
        )

    learned_end = COMPACT_STATE_SIZE + LEARNED_STATE_SIZE
    prev_main = st_2d[:, :COMPACT_STATE_SIZE]
    prev_learned = st_2d[:, COMPACT_STATE_SIZE:learned_end]
    prev_q = st_2d[:, learned_end:]
    prev_register = prev_learned[:, COMPACT_STATE_SIZE:]

    obs_prefix = obs_2d[:, :OBS_DIM]
    raw_goal = obs_2d[:, OBS_DIM : OBS_DIM + GOAL_DIM]
    obs_suffix = obs_2d[:, OBS_DIM + GOAL_DIM :]

    # Mirror dual_memory main and learned updates exactly (no cold, no latch).
    raw_present = jnp.sum(raw_goal**2, axis=-1, keepdims=True) > 0
    held_goal = jnp.where(raw_present, raw_goal, prev_register)
    main_obs = jnp.concatenate([obs_prefix, held_goal, obs_suffix], axis=-1)

    vb = _get_visible_bridge()
    main_out = vb.step(bundle, main_obs, prev_main, arm="zero")

    gr = _get_goal_register()
    learned_out = gr.step(bundle, obs_2d, prev_learned, arm="learned")

    # Router features use raw_goal (never held_goal).
    ones = jnp.ones_like(prev_q)
    goal_sq = jnp.sum(raw_goal**2, axis=-1, keepdims=True)
    reg_sq = jnp.sum(prev_register**2, axis=-1, keepdims=True)
    dot = jnp.sum(raw_goal * prev_register, axis=-1, keepdims=True)

    if arm == "erased":
        dot = jnp.zeros_like(dot)
        prev_q_feat = prev_q
    elif arm == "constant":
        prev_q_feat = jnp.zeros_like(prev_q)
        goal_sq = jnp.zeros_like(goal_sq)
        reg_sq = jnp.zeros_like(reg_sq)
        dot = jnp.zeros_like(dot)
    else:
        prev_q_feat = prev_q

    features = jnp.concatenate([ones, prev_q_feat, goal_sq, reg_sq, dot], axis=-1)
    q = jnp.tanh(jnp.sum(features * weights[None, :], axis=-1, keepdims=True))
    mix = jax.nn.sigmoid(LOGIT_SCALE * q)

    logits_2d = main_out.logits + mix * (learned_out.logits - main_out.logits)
    next_state_2d = jnp.concatenate([main_out.state, learned_out.state, q], axis=-1)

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

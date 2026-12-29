"""J697-goal-register: Persistent goal register with learned scalar exposure gate.

Augments a frozen J678 wide compact bundle (state width 71) with a 32-dim goal
register (total state width 103) and a single FP32 gate vector of shape (65,).
At each step, the register is overwritten with raw ``observation[32:64]`` when
its norm is positive and otherwise held.

Arms supported by ``step``:
  - ``learned``:   expose ``r * register`` and ``visible = r * has_register`` where
                   ``r = sigmoid(concat(obs[:32], prior[:32], 1) @ gate)``.
  - ``protected``: same as ``learned`` except ``r = where(raw_present > 0, 1.0, r)``
                   after the sigmoid.
  - ``always``:    same as ``learned`` with fixed ``r = 1.0``.
  - ``cut``:       use raw current goal and raw presence directly (identical to
                   frozen J678 / ``visible_bridge.step(..., arm="zero")``).

No extra J684 bridge residual is applied. All sibling ``experiments.*`` imports
are lazy for mock testing.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Tuple

import jax
import jax.numpy as jnp

from jepa_play import recurrent

EXPERIMENT_ID: str = "J697-goal-register"
BASE_DIM: int = 32
OBS_DIM: int = 32
GOAL_DIM: int = 32
PRIOR_SIZE: int = 70
COMPACT_STATE_SIZE: int = 71
TOTAL_STATE_SIZE: int = COMPACT_STATE_SIZE + GOAL_DIM
GATE_SHAPE: Tuple[int, ...] = (OBS_DIM + BASE_DIM + 1,)
GATE_KEY: str = "gate"
VALID_ARMS: Tuple[str, ...] = ("learned", "protected", "always", "cut")


def _get_live_predictor() -> Any:
    from experiments import live_predictor

    return live_predictor


def augment(bundle: Mapping[str, Any], gate: jax.Array | Any) -> Dict[str, Any]:
    """Return a shallow copy of a ``visible_bridge`` bundle with goal register.

    Extends ``h0`` from 71 to 103 floats by appending 32 zeros and stores the
    FP32 ``gate`` vector of shape ``(65,)``.
    """
    h0 = jnp.asarray(bundle["h0"], dtype=jnp.float32)
    if h0.shape != (COMPACT_STATE_SIZE,):
        raise ValueError(
            f"Expected h0 shape ({COMPACT_STATE_SIZE},), got {tuple(h0.shape)}"
        )

    gate_arr = jnp.asarray(gate, dtype=jnp.float32)
    if gate_arr.shape != GATE_SHAPE:
        raise ValueError(
            f"Expected gate shape {GATE_SHAPE}, got {tuple(gate_arr.shape)}"
        )

    out = dict(bundle)
    out["h0"] = jnp.concatenate(
        [h0, jnp.zeros((GOAL_DIM,), dtype=jnp.float32)], axis=0
    )
    out[GATE_KEY] = gate_arr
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

    prev_prior = st_2d[:, :PRIOR_SIZE]
    prev_visible = st_2d[:, PRIOR_SIZE:COMPACT_STATE_SIZE]
    prev_register = st_2d[:, COMPACT_STATE_SIZE:]

    obs_prefix = obs_2d[:, :OBS_DIM]
    raw_goal = obs_2d[:, OBS_DIM : OBS_DIM + GOAL_DIM]
    obs_suffix = obs_2d[:, OBS_DIM + GOAL_DIM :]

    raw_norm_sq = jnp.sum(raw_goal**2, axis=-1, keepdims=True)
    raw_present = (raw_norm_sq > 0).astype(jnp.float32)
    register = jnp.where(raw_norm_sq > 0, raw_goal, prev_register)

    if arm == "cut":
        exposed_goal = raw_goal
        visible = raw_present
    else:
        reg_norm_sq = jnp.sum(register**2, axis=-1, keepdims=True)
        has_register = (reg_norm_sq > 0).astype(jnp.float32)
        if arm == "always":
            r = jnp.ones_like(has_register)
        else:
            gate = jnp.asarray(bundle[GATE_KEY], dtype=jnp.float32)
            if gate.shape != GATE_SHAPE:
                raise ValueError(
                    f"Expected gate shape {GATE_SHAPE}, got {tuple(gate.shape)}"
                )
            ones_g = jnp.ones_like(obs_prefix[:, :1])
            gate_in = jnp.concatenate(
                [obs_prefix, prev_prior[:, :BASE_DIM], ones_g], axis=-1
            )
            r = jax.nn.sigmoid(gate_in @ gate)[:, None]
            if arm == "protected":
                r = jnp.where(raw_present > 0, 1.0, r)
        # Mask the gate derivative before the predictor takes a norm at zero.
        scaled = r * register
        nonzero = jnp.sum(scaled**2, axis=-1, keepdims=True) > 0
        exposed_goal = jnp.where(nonzero, scaled, jax.lax.stop_gradient(scaled))
        visible = r * has_register

    adj_obs = jnp.concatenate([obs_prefix, exposed_goal, obs_suffix], axis=-1)

    lp = _get_live_predictor()
    next_prior, base_logits, existing_feat = lp.features(
        bundle["base"],
        bundle["params"],
        bundle["target"],
        adj_obs,
        prev_prior,
        arm="normal",
    )

    next_base_state = next_prior[:, :BASE_DIM]
    ones = jnp.ones_like(next_base_state[:, :1])
    aug = jnp.concatenate([next_base_state, ones], axis=-1)

    vis_feat = jnp.concatenate(
        [(1.0 - visible) * aug, (1.0 - prev_visible) * existing_feat],
        axis=-1,
    )
    rm = jnp.asarray(bundle["read_map"], dtype=jnp.float32)
    logits_2d = base_logits + vis_feat @ rm.T
    next_state_2d = jnp.concatenate([next_prior, visible, register], axis=-1)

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

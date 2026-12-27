"""J576-contrast-cell: Fixed recurrent contrast cell added to a frozen dense controller.

Extends the 32-dim base recurrent state to 67 dims:
    - state[..., 0:32]   : base controller state (exact from policy_step.step aligned=True)
    - state[..., 32:64]  : contrast accumulator (starts at 0)
    - state[..., 64:67]  : 3-dim phase shift register (starts at [1, 0, 0])

Every call:
    1. Slices params["h0"] to 32 dims before calling policy_step.step(..., aligned=True).
    2. Extracts current = observation[..., :32] and goal = observation[..., 32:64].
    3. Updates contrast += 0.5 * (p1 - p2) * current BEFORE reading the bonus.
    4. Shifts phase to [0, p0, p1].
    5. Computes bonus = 128 * relu(4 * current[..., 0] - 3) * dot(contrast, goal) * arm_mult
       where arm_mult is 1.0 ("normal"), -1.0 ("reverse"), or 0.0 ("erased").
    6. Adds bonus to logits[..., INSPECT_0] and subtracts bonus from logits[..., INSPECT_1].
    7. Recomputes argmax action and top-2 margin.
    8. Returns detached segment_latent from the new base state (jax.lax.stop_gradient).

No Python branching on observation values. Supports scalar and arbitrarily batched inputs.
"""

from __future__ import annotations

from typing import Mapping

import jax
import jax.numpy as jnp

from jepa_play import policy_step, recurrent

BASE_DIM: int = recurrent.STATE_DIM  # 32
CONTRAST_DIM: int = 32
PHASE_DIM: int = 3
STATE_DIM: int = BASE_DIM + CONTRAST_DIM + PHASE_DIM  # 67

CONTRAST_SLICE: slice = slice(BASE_DIM, BASE_DIM + CONTRAST_DIM)
PHASE_SLICE: slice = slice(BASE_DIM + CONTRAST_DIM, STATE_DIM)

INSPECT_0: int = 1
INSPECT_1: int = 2
BONUS_SCALE: float = 128.0

ARMS: tuple[str, ...] = ("normal", "reverse", "erased")
_ARM_MULTIPLIERS: dict[str, float] = {
    "normal": 1.0,
    "reverse": -1.0,
    "erased": 0.0,
}


def init(params: Mapping[str, jax.Array]) -> dict[str, jax.Array]:
    """Return a copy of ``params`` with ``h0`` extended to 67 dims.

    Layout: ``[base_h0 (32), zeros (32), [1, 0, 0] (3)]``.
    """
    out = dict(params)
    h0 = jnp.asarray(params["h0"], dtype=jnp.float32)
    if h0.shape != (BASE_DIM,):
        raise ValueError(f"Expected params['h0'] shape ({BASE_DIM},), got {h0.shape}")
    contrast0 = jnp.zeros((CONTRAST_DIM,), dtype=jnp.float32)
    phase0 = jnp.asarray([1.0, 0.0, 0.0], dtype=jnp.float32)
    out["h0"] = jnp.concatenate([h0, contrast0, phase0], axis=0)
    return out


def step(
    params: Mapping[str, jax.Array],
    observation: jax.Array,
    state: jax.Array,
    *,
    arm: str = "normal",
) -> recurrent.StepOutput:
    """Pure FP32 single-step update with the fixed recurrent contrast cell.

    Supports scalar ``observation (78,)``, ``state (67,)`` and arbitrarily
    batched inputs ``observation (..., 78)``, ``state (..., 67)``.
    """
    if arm not in _ARM_MULTIPLIERS:
        raise ValueError(f"Unsupported arm: {arm!r}; expected one of {ARMS}")
    mult = jnp.asarray(_ARM_MULTIPLIERS[arm], dtype=jnp.float32)

    base_params = dict(params)
    base_params["h0"] = params["h0"][..., :BASE_DIM]

    base_state = state[..., :BASE_DIM]
    contrast = state[..., CONTRAST_SLICE]
    phase = state[..., PHASE_SLICE]

    base_out = policy_step.step(base_params, observation, base_state, aligned=True)

    current = observation[..., :BASE_DIM]
    goal = observation[..., BASE_DIM : 2 * BASE_DIM]

    p0 = phase[..., 0:1]
    p1 = phase[..., 1:2]
    p2 = phase[..., 2:3]

    next_contrast = contrast + jnp.float32(0.5) * (p1 - p2) * current
    next_phase = jnp.concatenate([jnp.zeros_like(p0), p0, p1], axis=-1)

    gate = jax.nn.relu(jnp.float32(4.0) * current[..., 0] - jnp.float32(3.0))
    dot = jnp.sum(next_contrast * goal, axis=-1)
    bonus = jnp.float32(BONUS_SCALE) * gate * dot * mult

    logits = base_out.logits.at[..., INSPECT_0].add(bonus)
    logits = logits.at[..., INSPECT_1].add(-bonus)

    action = jnp.argmax(logits, axis=-1)
    top2, _ = jax.lax.top_k(logits, 2)
    margin = top2[..., 0] - top2[..., 1]
    next_state = jnp.concatenate([base_out.state, next_contrast, next_phase], axis=-1)
    segment_latent = jax.lax.stop_gradient(base_out.state)

    return recurrent.StepOutput(
        state=next_state,
        logits=logits,
        action=action,
        margin=margin,
        segment_latent=segment_latent,
    )

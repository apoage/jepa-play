"""J588-read-cell: Learned read map on top of a frozen J584 learned writer.

Replaces the authored J576/J584 fork gate, sign, 128 bonus, and action routing
with a learned linear read map ``read_map (7, 33)`` driven by a supplied
symmetric similarity feature:

    dot = sum(next_acc * goal, axis=-1)
    feature = dot * concat([new_base_state, 1])   # length 33
    logits = base_logits + read_map @ feature

State layout (64 dims):
    - state[..., 0:32]  : base controller state (exact from learned_write.step)
    - state[..., 32:64] : vector accumulator (starts at 0, unclipped)

Extra parameter (231 total):
    - read_map : (7, 33) float32, initialized to zeros

Arms:
    - "normal"   : similarity dot with observation goal
    - "reverse"  : negates similarity dot
    - "erased"   : zeros similarity dot
    - "shuffled" : rolls observation goal by +1 along the last axis
"""

from __future__ import annotations

from typing import Dict, Mapping, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from jepa_play import recurrent

EXPERIMENT_ID: str = "J588-read-cell"
BASE_DIM: int = recurrent.STATE_DIM  # 32
ACC_DIM: int = 32
STATE_DIM: int = BASE_DIM + ACC_DIM  # 64
ACC_SLICE: slice = slice(BASE_DIM, STATE_DIM)

NUM_ACTIONS: int = 7
FEATURE_DIM: int = BASE_DIM + 1  # 33

ARMS: Tuple[str, ...] = ("normal", "reverse", "erased", "shuffled")

EXTRA_PARAM_SHAPES: Dict[str, Tuple[int, ...]] = {
    "read_map": (NUM_ACTIONS, FEATURE_DIM),
}


def _get_learned_write():
    from experiments import learned_write

    return learned_write


def _check_arm(arm: str) -> None:
    if arm not in ARMS:
        raise ValueError(f"Unsupported arm {arm!r}; expected one of {ARMS}")


def _strip_read_map(params: Mapping[str, jax.Array]) -> Dict[str, jax.Array]:
    return {k: v for k, v in params.items() if k != "read_map"}


def init(params: Mapping[str, jax.Array]) -> Dict[str, jax.Array]:
    """Add zero ``read_map (7, 33)`` FP32 parameter to learned_write full params."""
    lw = _get_learned_write()
    lw.validate(params)

    out: Dict[str, jax.Array] = {
        k: jnp.asarray(v, dtype=jnp.float32) for k, v in params.items()
    }
    out["read_map"] = jnp.zeros((NUM_ACTIONS, FEATURE_DIM), dtype=jnp.float32)
    return out


def validate(params: Mapping[str, jax.Array]) -> None:
    """Validate read_cell parameter schema, dtype, finiteness, h0, and alignment.

    Call outside ``jax.jit``.
    """
    lw = _get_learned_write()
    expected_keys = set(lw.FULL_PARAM_SHAPES.keys()) | set(EXTRA_PARAM_SHAPES.keys())
    actual_keys = set(params.keys())
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise ValueError(
            f"Parameter key mismatch: missing={missing}, extra={extra}"
        )

    for key, expected_shape in EXTRA_PARAM_SHAPES.items():
        arr = params[key]
        if tuple(arr.shape) != expected_shape:
            raise ValueError(
                f"Parameter {key!r} shape {tuple(arr.shape)} != {expected_shape}"
            )
        if arr.dtype != jnp.float32:
            raise ValueError(f"Parameter {key!r} dtype {arr.dtype} != float32")
        if not bool(np.all(np.isfinite(np.asarray(arr)))):
            raise ValueError(f"Parameter {key!r} contains non-finite values")

    lw.validate(_strip_read_map(params))


def features(
    output_state: jax.Array,
    observation: jax.Array,
    *,
    arm: str = "normal",
) -> jax.Array:
    """Compute length-33 similarity feature from output state and observation.

    Supports scalar ``output_state (64,)``, ``observation (78,)`` and batched
    ``output_state (..., 64)``, ``observation (..., 78)``.
    """
    _check_arm(arm)

    new_base_state = output_state[..., :BASE_DIM]
    acc = output_state[..., ACC_SLICE]
    goal = observation[..., BASE_DIM : 2 * BASE_DIM]

    if arm == "shuffled":
        goal = jnp.roll(goal, shift=1, axis=-1)

    dot = jnp.sum(acc * goal, axis=-1)
    if arm == "reverse":
        dot = -dot
    elif arm == "erased":
        dot = jnp.zeros_like(dot)

    ones = jnp.ones_like(new_base_state[..., :1])
    state_aug = jnp.concatenate([new_base_state, ones], axis=-1)
    return dot[..., None] * state_aug


def step(
    params: Mapping[str, jax.Array],
    observation: jax.Array,
    state: jax.Array,
    *,
    arm: str = "normal",
) -> recurrent.StepOutput:
    """Pure FP32 single-step update supporting scalar and batched inputs."""
    _check_arm(arm)
    lw = _get_learned_write()

    lw_params = _strip_read_map(params)
    base_out = lw.step(lw_params, observation, state, arm="erased")

    feat = features(base_out.state, observation, arm=arm)
    delta = jnp.einsum("ak,...k->...a", params["read_map"], feat)
    logits = base_out.logits + delta

    action = jnp.argmax(logits, axis=-1)
    top2, _ = jax.lax.top_k(logits, 2)
    margin = top2[..., 0] - top2[..., 1]

    return recurrent.StepOutput(
        state=base_out.state,
        logits=logits,
        action=action,
        margin=margin,
        segment_latent=base_out.segment_latent,
    )

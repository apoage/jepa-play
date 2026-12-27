"""J584-learned-write: Learned 33-parameter scalar write on a frozen dense controller.

Replaces the authored J576 preview timing with one learned scalar write gate
trained only through action cross-entropy while keeping the dense J570 base
parameters frozen.

State layout (64 dims):
    - state[..., 0:32]  : base controller state (exact from policy_step.step aligned=True)
    - state[..., 32:64] : vector accumulator (starts at 0, unclipped)

Extra parameters (33 total):
    - write_w : (32,) float32, initialized to zeros
    - write_b : (1,)  float32, initialized to zeros

Arms:
    - "normal"   : writer sees previous base state; read multiplier +1.0
    - "reverse"  : writer sees previous base state; read multiplier -1.0
    - "erased"   : writer sees previous base state; read multiplier  0.0
    - "constant" : writer sees initial base h0;     read multiplier +1.0

"""

from __future__ import annotations

from typing import Dict, Mapping, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from jepa_play import policy_step, read_action, recurrent

EXPERIMENT_ID: str = "J584-learned-write"
BASE_DIM: int = recurrent.STATE_DIM  # 32
ACC_DIM: int = 32
STATE_DIM: int = BASE_DIM + ACC_DIM  # 64
ACC_SLICE: slice = slice(BASE_DIM, STATE_DIM)

INSPECT_0: int = 1
INSPECT_1: int = 2
BONUS_SCALE: float = 128.0
WRITE_SCALE: float = 0.5

ARMS: Tuple[str, ...] = ("normal", "reverse", "erased", "constant")
_ARM_MULTIPLIERS: Dict[str, float] = {
    "normal": 1.0,
    "reverse": -1.0,
    "erased": 0.0,
    "constant": 1.0,
}

EXTRA_PARAM_SHAPES: Dict[str, Tuple[int, ...]] = {
    "write_w": (BASE_DIM,),
    "write_b": (1,),
}

BASE_PARAM_SHAPES: Dict[str, Tuple[int, ...]] = dict(read_action.PARAM_SHAPES)
FULL_PARAM_SHAPES: Dict[str, Tuple[int, ...]] = {
    **{k: ((STATE_DIM,) if k == "h0" else v) for k, v in BASE_PARAM_SHAPES.items()},
    **EXTRA_PARAM_SHAPES,
}


def _check_arm(arm: str) -> None:
    if arm not in _ARM_MULTIPLIERS:
        raise ValueError(f"Unsupported arm {arm!r}; expected one of {ARMS}")


def _strip_to_base(params: Mapping[str, jax.Array]) -> Dict[str, jax.Array]:
    base = {k: params[k] for k in BASE_PARAM_SHAPES}
    base["h0"] = params["h0"][..., :BASE_DIM]
    return base


def init(base: Mapping[str, jax.Array]) -> Dict[str, jax.Array]:
    """Return flat FP32 params with ``h0`` extended to 64 and zero write params."""
    base_dict = {k: base[k] for k in BASE_PARAM_SHAPES}
    read_action.validate_params(base_dict)
    policy_step.validate_alignment(base_dict)

    out: Dict[str, jax.Array] = {
        k: jnp.asarray(base_dict[k], dtype=jnp.float32) for k in BASE_PARAM_SHAPES
    }
    h0 = jnp.asarray(base_dict["h0"], dtype=jnp.float32)
    acc0 = jnp.zeros((ACC_DIM,), dtype=jnp.float32)
    out["h0"] = jnp.concatenate([h0, acc0], axis=0)
    out["write_w"] = jnp.zeros((BASE_DIM,), dtype=jnp.float32)
    out["write_b"] = jnp.zeros((1,), dtype=jnp.float32)
    return out


def validate(params: Mapping[str, jax.Array]) -> None:
    """Validate full learned-write parameter schema, dtype, finiteness, h0, and alignment.

    Call outside ``jax.jit``.
    """
    expected_keys = set(FULL_PARAM_SHAPES.keys())
    actual_keys = set(params.keys())
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise ValueError(
            f"Parameter key mismatch: missing={missing}, extra={extra}"
        )

    h0 = params["h0"]
    if tuple(h0.shape) != (STATE_DIM,):
        raise ValueError(
            f"Parameter 'h0' shape {tuple(h0.shape)} != ({STATE_DIM},)"
        )
    if h0.dtype != jnp.float32:
        raise ValueError(f"Parameter 'h0' dtype {h0.dtype} != float32")
    h0_np = np.asarray(h0)
    if not bool(np.all(np.isfinite(h0_np))):
        raise ValueError("Parameter 'h0' contains non-finite values")
    if not bool(np.all(h0_np[BASE_DIM:] == 0.0)):
        raise ValueError("Parameter 'h0' accumulator tail [32:64] must be zeros")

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

    base = _strip_to_base(params)
    read_action.validate_params(base)
    policy_step.validate_alignment(base)


def step(
    params: Mapping[str, jax.Array],
    observation: jax.Array,
    state: jax.Array,
    *,
    arm: str = "normal",
) -> recurrent.StepOutput:
    """Pure FP32 single-step update supporting scalar and batched inputs.

    Supports scalar ``observation (78,)``, ``state (64,)`` and arbitrarily
    batched inputs ``observation (..., 78)``, ``state (..., 64)``.
    """
    _check_arm(arm)
    mult = jnp.asarray(_ARM_MULTIPLIERS[arm], dtype=jnp.float32)

    base_params = _strip_to_base(params)
    base_state = state[..., :BASE_DIM]
    prev_acc = state[..., ACC_SLICE]

    base_out = policy_step.step(base_params, observation, base_state, aligned=True)

    current = observation[..., :BASE_DIM]
    goal = observation[..., BASE_DIM : 2 * BASE_DIM]

    if arm == "constant":
        writer_state = jnp.broadcast_to(
            params["h0"][..., :BASE_DIM], base_state.shape
        )
    else:
        writer_state = base_state

    write_score = (
        jnp.sum(writer_state * params["write_w"], axis=-1, keepdims=True)
        + params["write_b"]
    )
    write_gate = jnp.float32(WRITE_SCALE) * jnp.tanh(write_score)
    next_acc = prev_acc + write_gate * current

    read_gate = jax.nn.relu(
        jnp.float32(4.0) * current[..., 0] - jnp.float32(3.0)
    )
    dot = jnp.sum(next_acc * goal, axis=-1)
    bonus = jnp.float32(BONUS_SCALE) * read_gate * dot * mult

    logits = base_out.logits.at[..., INSPECT_0].add(bonus)
    logits = logits.at[..., INSPECT_1].add(-bonus)

    action = jnp.argmax(logits, axis=-1)
    top2, _ = jax.lax.top_k(logits, 2)
    margin = top2[..., 0] - top2[..., 1]
    next_state = jnp.concatenate([base_out.state, next_acc], axis=-1)
    segment_latent = jax.lax.stop_gradient(base_out.state)

    return recurrent.StepOutput(
        state=next_state,
        logits=logits,
        action=action,
        margin=margin,
        segment_latent=segment_latent,
    )

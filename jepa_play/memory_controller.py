"""Consolidated FP32 learned write/read memory controller.

Promotes the passing J584+J588 normal write/read controller from
``experiments/learned_write.py`` and ``experiments/read_cell.py`` (which remain
untouched for historical reproduction) into ``jepa_play``.

Computation:
    1. Base step via ``policy_step.step(base_params, observation, base_state, aligned=True)``.
    2. Learned scalar write gate into the 32-dim vector accumulator:
           write_score = sum(base_state * write_w, axis=-1, keepdims=True) + write_b
           write_gate  = 0.5 * tanh(write_score)
           next_acc    = prev_acc + write_gate * current
    3. Supplied symmetric similarity feature and learned linear read map:
           dot     = sum(next_acc * goal, axis=-1)
           feature = dot[..., None] * concat([next_base_state, 1], axis=-1)
           logits  = base_logits + read_map @ feature
    4. No legacy disabled branch bonus and no control arms.

State layout (64 dims):
    - state[..., 0:32]  : base controller state
    - state[..., 32:64] : vector accumulator (starts at 0, unclipped)

Parameter schema (flat exact J588 normal checkpoint, 16,023 FP32 values):
    - Base ``read_action.PARAM_SHAPES`` keys, with ``h0`` extended to ``(64,)``
      (``|h0[:32]| <= 1.0``, ``h0[32:64] == 0.0``) and canonical J273 aligned
      ``w1[:64, :]`` / ``b1[:64]``
    - ``write_w``  : ``(32,)``
    - ``write_b``  : ``(1,)``
    - ``read_map`` : ``(7, 33)``

Call ``validate(params)`` outside ``jax.jit``.
"""

from __future__ import annotations

from typing import Dict, Mapping, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from jepa_play import policy_step, read_action, recurrent

BASE_DIM: int = recurrent.STATE_DIM  # 32
ACC_DIM: int = 32
STATE_DIM: int = BASE_DIM + ACC_DIM  # 64
ACC_SLICE: slice = slice(BASE_DIM, STATE_DIM)

NUM_ACTIONS: int = read_action.NUM_ACTIONS  # 7
FEATURE_DIM: int = BASE_DIM + 1  # 33
WRITE_SCALE: float = 0.5

BASE_PARAM_SHAPES: Dict[str, Tuple[int, ...]] = dict(read_action.PARAM_SHAPES)
EXTRA_PARAM_SHAPES: Dict[str, Tuple[int, ...]] = {
    "write_w": (BASE_DIM,),
    "write_b": (1,),
    "read_map": (NUM_ACTIONS, FEATURE_DIM),
}
PARAM_SHAPES: Dict[str, Tuple[int, ...]] = {
    **{k: ((STATE_DIM,) if k == "h0" else v) for k, v in BASE_PARAM_SHAPES.items()},
    **EXTRA_PARAM_SHAPES,
}
TOTAL_PARAMS: int = sum(int(np.prod(shape)) for shape in PARAM_SHAPES.values())  # 16023


def _strip_to_base(params: Mapping[str, jax.Array]) -> Dict[str, jax.Array]:
    base = {k: params[k] for k in BASE_PARAM_SHAPES}
    base["h0"] = params["h0"][..., :BASE_DIM]
    return base


def validate(params: Mapping[str, jax.Array]) -> None:
    """Validate J588 normal parameter schema, dtype, finiteness, h0, and alignment.

    Call outside ``jax.jit``.
    """
    expected_keys = set(PARAM_SHAPES.keys())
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


def initial_state(params: Mapping[str, jax.Array]) -> jax.Array:
    """Return the initial 64-dim FP32 recurrent state from ``params['h0']``."""
    return jnp.asarray(params["h0"], dtype=jnp.float32)


def step(
    params: Mapping[str, jax.Array],
    observation: jax.Array,
    state: jax.Array,
) -> recurrent.StepOutput:
    """Pure FP32 single-step update supporting scalar and batched inputs.

    Supports scalar ``observation (78,)``, ``state (64,)`` and arbitrarily
    batched inputs ``observation (..., 78)``, ``state (..., 64)``.
    """
    base_params = _strip_to_base(params)
    base_state = state[..., :BASE_DIM]
    prev_acc = state[..., ACC_SLICE]

    base_out = policy_step.step(base_params, observation, base_state, aligned=True)

    current = observation[..., :BASE_DIM]
    goal = observation[..., BASE_DIM : 2 * BASE_DIM]

    write_score = (
        jnp.sum(base_state * params["write_w"], axis=-1, keepdims=True)
        + params["write_b"]
    )
    write_gate = jnp.float32(WRITE_SCALE) * jnp.tanh(write_score)
    next_acc = prev_acc + write_gate * current

    dot = jnp.sum(next_acc * goal, axis=-1)
    ones = jnp.ones_like(base_out.state[..., :1])
    state_aug = jnp.concatenate([base_out.state, ones], axis=-1)
    feat = dot[..., None] * state_aug
    delta = jnp.einsum("ak,...k->...a", params["read_map"], feat)
    logits = base_out.logits + delta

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

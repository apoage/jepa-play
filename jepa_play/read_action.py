"""Explicit READ action extension for the shared FP32 recurrent policy.

Extends ``jepa_play.recurrent`` (J272) with one trainable seventh action
``READ = 6`` at fixed observation width (78) and recurrent state width (32).
At migration (``upgrade``), ``read_w`` is initialized to zeros and ``read_b``
to a finite static negative bias strictly below every legacy logit whenever
``|state| <= 1``, so legacy logits, actions, and margins are preserved without
runtime suppression or hardcoded disabled logits.

Caller responsibilities:
- Call ``with_memory`` to populate observation slots 64 (``available``, t0 only)
  and 65 (``reply``) on a legacy restricted packed vector whose slots 64:70
  and 77 are zero.
- Call ``validate_params`` outside ``jax.jit`` when loading or constructing
  parameters.
"""

from __future__ import annotations

import hashlib
from typing import Mapping

import jax
import jax.numpy as jnp
import numpy as np

from jepa_play import recurrent

OBS_DIM = recurrent.OBS_DIM
STATE_DIM = recurrent.STATE_DIM
NUM_ACTIONS = recurrent.NUM_ACTIONS + 1  # 7
READ = recurrent.NUM_ACTIONS  # 6

MEM_AVAILABLE_SLOT = 64
MEM_REPLY_SLOT = 65
RESERVED_ZERO_SLICES = (slice(64, 70), slice(77, 78))

EXTRA_PARAM_SHAPES: dict[str, tuple[int, ...]] = {
    "read_w": (STATE_DIM,),
    "read_b": (1,),
}
PARAM_SHAPES: dict[str, tuple[int, ...]] = {
    **recurrent.PARAM_SHAPES,
    **EXTRA_PARAM_SHAPES,
}
TOTAL_PARAMS = sum(int(np.prod(shape)) for shape in PARAM_SHAPES.values())  # 15727


def _split_legacy(params: Mapping[str, jax.Array]) -> dict[str, jax.Array]:
    return {k: params[k] for k in recurrent.PARAM_SHAPES}


def _validate_h0(h0: jax.Array) -> None:
    arr = np.asarray(h0, dtype=np.float32)
    if np.any(np.abs(arr) > 1.0):
        raise ValueError("Parameter 'h0' must satisfy |h0| <= 1.0")


def with_memory(
    packed: np.ndarray | jax.Array,
    *,
    available: bool = False,
    reply: bool = False,
) -> np.ndarray:
    """Return a fresh FP32 observation vector with slots 64/65 populated.

    Validates shape ``(78,)``, finiteness, and that legacy reserved slots
    ``64:70`` and ``77`` are all zero.
    """
    arr = np.asarray(packed, dtype=np.float32)
    if arr.shape != (OBS_DIM,):
        raise ValueError(f"Expected packed shape ({OBS_DIM},), got {arr.shape}")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("packed observation contains non-finite values")
    for sl in RESERVED_ZERO_SLICES:
        if np.any(arr[sl] != 0.0):
            raise ValueError(
                f"Reserved slots {sl.start}:{sl.stop} must be zero in legacy pack"
            )
    out = np.array(arr, dtype=np.float32, copy=True)
    out[MEM_AVAILABLE_SLOT] = np.float32(1.0 if available else 0.0)
    out[MEM_REPLY_SLOT] = np.float32(1.0 if reply else 0.0)
    return out


def _initial_read_bias(wa: jax.Array, ba: jax.Array) -> jax.Array:
    wa_f64 = np.asarray(wa, dtype=np.float64)
    ba_f64 = np.asarray(ba, dtype=np.float64)
    max_row_l1 = float(np.max(np.sum(np.abs(wa_f64), axis=1)))
    max_abs_b = float(np.max(np.abs(ba_f64)))
    magnitude = max_row_l1 + max_abs_b
    slack = max(1.0, 1e-3 * magnitude)
    value = np.float32(-(magnitude + slack))
    if not bool(np.isfinite(value)):
        raise ValueError("Derived initial read_b is not finite")
    return jnp.asarray([value], dtype=jnp.float32)


def upgrade(params: Mapping[str, jax.Array]) -> dict[str, jax.Array]:
    """Migrate J272 recurrent params to the 7-action READ schema."""
    recurrent.validate_params(params)
    _validate_h0(params["h0"])
    upgraded = {k: params[k] for k in recurrent.PARAM_SHAPES}
    upgraded["read_w"] = jnp.zeros(EXTRA_PARAM_SHAPES["read_w"], dtype=jnp.float32)
    upgraded["read_b"] = _initial_read_bias(params["wa"], params["ba"])
    return upgraded


def validate_params(params: Mapping[str, jax.Array]) -> None:
    """Validate 7-action READ parameters outside ``jax.jit``."""
    expected_keys = set(PARAM_SHAPES.keys())
    actual_keys = set(params.keys())
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise ValueError(
            f"Parameter key mismatch: missing={missing}, extra={extra}"
        )

    recurrent.validate_params(_split_legacy(params))
    _validate_h0(params["h0"])

    for key, expected_shape in EXTRA_PARAM_SHAPES.items():
        arr = params[key]
        if tuple(arr.shape) != expected_shape:
            raise ValueError(
                f"Parameter {key!r} shape {tuple(arr.shape)} != {expected_shape}"
            )
        if arr.dtype != jnp.float32:
            raise ValueError(
                f"Parameter {key!r} dtype {arr.dtype} != float32"
            )
        if not bool(np.all(np.isfinite(np.asarray(arr)))):
            raise ValueError(f"Parameter {key!r} contains non-finite values")


def param_fingerprint(params: Mapping[str, jax.Array]) -> str:
    """Return a stable SHA-256 fingerprint covering legacy and READ params."""
    validate_params(params)
    hasher = hashlib.sha256()
    for key in sorted(params.keys()):
        arr = np.ascontiguousarray(np.asarray(params[key], dtype=np.float32))
        hasher.update(key.encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(str(arr.dtype).encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(str(arr.shape).encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(arr.tobytes())
    return hasher.hexdigest()


def step(
    params: Mapping[str, jax.Array],
    observation: jax.Array,
    state: jax.Array,
) -> recurrent.StepOutput:
    """Pure single-step update returning 7-way logits including READ."""
    base = recurrent.step(_split_legacy(params), observation, state)
    read_logit = (
        jnp.sum(base.state * params["read_w"], axis=-1, keepdims=True)
        + params["read_b"]
    )
    logits = jnp.concatenate([base.logits, read_logit], axis=-1)
    action = jnp.argmax(logits, axis=-1)
    top2, _ = jax.lax.top_k(logits, 2)
    margin = top2[..., 0] - top2[..., 1]
    return recurrent.StepOutput(
        state=base.state,
        logits=logits,
        action=action,
        margin=margin,
        segment_latent=base.segment_latent,
    )

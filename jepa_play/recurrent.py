"""Shared small FP32 recurrent policy interface.

Promoted from the frozen J259 reference ``experiments/recurrent_policy.py``,
which must remain byte-identical for historical reproduction. This module
provides a pure, environment-agnostic gated recurrent step suitable for both
directly authored (e.g. J261) and fitted policies under ideas 09/10.

No simulator, branch scheduling, legal action masks, hidden clock, or action
semantics belong in this module, and it must not import from ``experiments``.

Caller responsibilities:
- Reset recurrent state explicitly to ``params["h0"]`` (broadcast across any
  leading batch dimensions) at episode/sequence boundaries.
- Enforce any step/compute budget outside ``step``.
- Execute chosen operations/actions explicitly from ``StepOutput.action`` or
  ``StepOutput.logits``.
- Consume ``StepOutput.segment_latent`` (detached with ``stop_gradient``) in a
  separate expression pathway so decoder gradients never enter the policy core.
- Call ``validate_params`` outside ``jax.jit`` when loading or constructing
  parameters.
"""

from __future__ import annotations

import hashlib
from typing import Mapping, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

OBS_DIM = 78
STATE_DIM = 32
INPUT_DIM = OBS_DIM + STATE_DIM  # 110
HIDDEN_DIM = 88
NUM_ACTIONS = 6

PARAM_SHAPES: dict[str, tuple[int, ...]] = {
    "w1": (HIDDEN_DIM, INPUT_DIM),
    "b1": (HIDDEN_DIM,),
    "wz": (STATE_DIM, HIDDEN_DIM),
    "bz": (STATE_DIM,),
    "wh": (STATE_DIM, HIDDEN_DIM),
    "bh": (STATE_DIM,),
    "wa": (NUM_ACTIONS, STATE_DIM),
    "ba": (NUM_ACTIONS,),
    "h0": (STATE_DIM,),
}

TOTAL_PARAMS = sum(int(np.prod(shape)) for shape in PARAM_SHAPES.values())


class StepOutput(NamedTuple):
    """Output of a single recurrent policy step."""

    state: jax.Array
    logits: jax.Array
    action: jax.Array
    margin: jax.Array
    segment_latent: jax.Array


def _glorot_uniform(key: jax.Array, shape: tuple[int, ...]) -> jax.Array:
    fan_out, fan_in = shape
    limit = jnp.sqrt(jnp.asarray(6.0 / (fan_in + fan_out), dtype=jnp.float32))
    return jax.random.uniform(
        key, shape, dtype=jnp.float32, minval=-limit, maxval=limit
    )


def init_params(seed: int, kind: str = "glorot") -> dict[str, jax.Array]:
    """Initialize FP32 policy parameters deterministically.

    Args:
        seed: Integer PRNG seed.
        kind: Either ``"glorot"`` (Glorot uniform) or ``"orthogonal"`` (unit scale).
    """
    if kind not in ("glorot", "orthogonal"):
        raise ValueError(f"Unsupported init kind: {kind!r}")

    key = jax.random.PRNGKey(seed)
    k_w1, k_wz, k_wh, k_wa = jax.random.split(key, 4)

    if kind == "glorot":
        w1 = _glorot_uniform(k_w1, PARAM_SHAPES["w1"])
        wz = _glorot_uniform(k_wz, PARAM_SHAPES["wz"])
        wh = _glorot_uniform(k_wh, PARAM_SHAPES["wh"])
        wa = _glorot_uniform(k_wa, PARAM_SHAPES["wa"])
    else:
        orth = jax.nn.initializers.orthogonal(scale=1.0, dtype=jnp.float32)
        w1 = orth(k_w1, PARAM_SHAPES["w1"])
        wz = orth(k_wz, PARAM_SHAPES["wz"])
        wh = orth(k_wh, PARAM_SHAPES["wh"])
        wa = orth(k_wa, PARAM_SHAPES["wa"])

    return {
        "w1": w1,
        "b1": jnp.zeros(PARAM_SHAPES["b1"], dtype=jnp.float32),
        "wz": wz,
        "bz": jnp.zeros(PARAM_SHAPES["bz"], dtype=jnp.float32),
        "wh": wh,
        "bh": jnp.zeros(PARAM_SHAPES["bh"], dtype=jnp.float32),
        "wa": wa,
        "ba": jnp.zeros(PARAM_SHAPES["ba"], dtype=jnp.float32),
        "h0": jnp.zeros(PARAM_SHAPES["h0"], dtype=jnp.float32),
    }


def validate_params(params: Mapping[str, jax.Array]) -> None:
    """Validate parameter keys, shapes, FP32 dtype, and finiteness outside jit."""
    expected_keys = set(PARAM_SHAPES.keys())
    actual_keys = set(params.keys())
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise ValueError(
            f"Parameter key mismatch: missing={missing}, extra={extra}"
        )

    for key in sorted(expected_keys):
        arr = params[key]
        expected_shape = PARAM_SHAPES[key]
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


def step(
    params: Mapping[str, jax.Array],
    observation: jax.Array,
    state: jax.Array,
) -> StepOutput:
    """Pure single-step gated recurrent update.

    Supports arbitrary leading batch dimensions with trailing dims
    ``observation[..., 78]`` and ``state[..., 32]``.
    """
    x = jnp.concatenate([observation, state], axis=-1)
    u = jax.nn.relu(x @ params["w1"].T + params["b1"])
    z = jax.nn.sigmoid(u @ params["wz"].T + params["bz"])
    candidate = jnp.tanh(u @ params["wh"].T + params["bh"])
    next_state = (1.0 - z) * state + z * candidate
    logits = next_state @ params["wa"].T + params["ba"]
    action = jnp.argmax(logits, axis=-1)
    top2, _ = jax.lax.top_k(logits, 2)
    margin = top2[..., 0] - top2[..., 1]
    segment_latent = jax.lax.stop_gradient(next_state)
    return StepOutput(
        state=next_state,
        logits=logits,
        action=action,
        margin=margin,
        segment_latent=segment_latent,
    )


def param_fingerprint(params: Mapping[str, jax.Array]) -> str:
    """Return a stable host SHA-256 fingerprint over sorted keys, dtype, shape, and bytes."""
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

"""J362 plastic parameter mapping for the J360 authored echo-comparison circuit.

Replaces exactly 260 FP32 entries of ``echo_circuit.build(disconnected=...)``:
  - ``wh[16, 60:88]`` (28 entries)
  - ``bh[16]`` (1 entry)
  - ``wa`` (192 entries)
  - ``ba`` (6 entries)
  - ``read_w`` (32 entries)
  - ``read_b`` (1 entry)

All other parameters, including ``h0``, remain frozen bytewise from
``echo_circuit.build(disconnected=disconnected)``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from experiments import echo_circuit
from jepa_play import read_action, recurrent

THETA_SIZE = 260
INIT_STD = 0.05

WH_ROW = echo_circuit.STATE_TIMING  # 16
WH_COL_START = echo_circuit.HIDDEN_TEMP_START  # 60
WH_COL_STOP = echo_circuit.HIDDEN_DIM  # 88
BH_IDX = echo_circuit.STATE_TIMING  # 16

WA_SHAPE = recurrent.PARAM_SHAPES["wa"]
BA_SHAPE = recurrent.PARAM_SHAPES["ba"]
READ_W_SHAPE = read_action.EXTRA_PARAM_SHAPES["read_w"]
READ_B_SHAPE = read_action.EXTRA_PARAM_SHAPES["read_b"]

_WH_SLICE_LEN = WH_COL_STOP - WH_COL_START  # 28
_BH_SLICE_LEN = 1
_WA_LEN = int(np.prod(WA_SHAPE))
_BA_LEN = int(np.prod(BA_SHAPE))
_READ_W_LEN = int(np.prod(READ_W_SHAPE))
_READ_B_LEN = int(np.prod(READ_B_SHAPE))

_OFF_WH = 0
_OFF_BH = _OFF_WH + _WH_SLICE_LEN
_OFF_WA = _OFF_BH + _BH_SLICE_LEN
_OFF_BA = _OFF_WA + _WA_LEN
_OFF_READ_W = _OFF_BA + _BA_LEN
_OFF_READ_B = _OFF_READ_W + _READ_W_LEN
_TOTAL = _OFF_READ_B + _READ_B_LEN

if _TOTAL != THETA_SIZE:
    raise RuntimeError(f"Expected {THETA_SIZE} trainable entries, got {_TOTAL}")


def initial(seed: int) -> np.ndarray:
    """Return initial FP32 parameter vector of shape ``(260,)``."""
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, INIT_STD, THETA_SIZE).astype(np.float32)


def _validate_theta(theta: jnp.ndarray | np.ndarray) -> jnp.ndarray:
    if isinstance(theta, np.ndarray) and theta.dtype != np.float32:
        raise ValueError(f"theta must have dtype float32, got {theta.dtype}")
    arr = jnp.asarray(theta)
    if arr.shape != (THETA_SIZE,):
        raise ValueError(f"theta must have shape ({THETA_SIZE},), got {arr.shape}")
    if arr.dtype != jnp.float32:
        raise ValueError(f"theta must have dtype float32, got {arr.dtype}")
    return arr


_BASE_CACHE: dict[bool, dict[str, np.ndarray]] = {}


def _get_base(disconnected: bool) -> dict[str, np.ndarray]:
    key = bool(disconnected)
    if key not in _BASE_CACHE:
        with jax.ensure_compile_time_eval():
            raw = echo_circuit.build(disconnected=key)
        frozen: dict[str, np.ndarray] = {}
        for name, arr in raw.items():
            np_arr = np.array(arr, dtype=np.float32, copy=True)
            np_arr.setflags(write=False)
            frozen[name] = np_arr
        _BASE_CACHE[key] = frozen
    return _BASE_CACHE[key]


def assemble(theta, disconnected: bool = False) -> dict[str, jnp.ndarray]:
    """Assemble full ``read_action`` param dict from plastic vector ``theta``.

    Differentiable and JIT-compatible with respect to ``theta``.
    """
    t = _validate_theta(theta)
    base_np = _get_base(disconnected)

    wh_vals = t[_OFF_WH:_OFF_BH]
    bh_val = t[_OFF_BH]
    wa = jnp.reshape(t[_OFF_WA:_OFF_BA], WA_SHAPE)
    ba = jnp.reshape(t[_OFF_BA:_OFF_READ_W], BA_SHAPE)
    read_w = jnp.reshape(t[_OFF_READ_W:_OFF_READ_B], READ_W_SHAPE)
    read_b = jnp.reshape(t[_OFF_READ_B:_TOTAL], READ_B_SHAPE)

    params = {name: jnp.asarray(arr, dtype=jnp.float32) for name, arr in base_np.items()}
    params["wh"] = params["wh"].at[WH_ROW, WH_COL_START:WH_COL_STOP].set(wh_vals)
    params["bh"] = params["bh"].at[BH_IDX].set(bh_val)
    params["wa"] = wa
    params["ba"] = ba
    params["read_w"] = read_w
    params["read_b"] = read_b
    return params

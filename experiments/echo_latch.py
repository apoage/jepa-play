"""J365 latch parameter mapping extending J362 (``echo_plastic``).

Builds on ``echo_plastic.assemble(theta[:260], disconnected=False)`` for BOTH arms
and replaces 33 additional FP32 entries from ``theta[260:293]`` in order:
  - ``wh[15, :30]`` (30 entries)
  - ``bh[15]`` (1 entry)
  - ``wz[15, 30]`` (1 entry)
  - ``bz[15]`` (1 entry)

When ``disconnected=True``, zeros only ``w1[30, 92]`` (``78 + 14``) so the gate
cannot see the started flag; temporal rows remain unchanged.

Total: 293 optimized FP32 slots. All other parameters, including ``h0``, remain
frozen bytewise from authored J360 (``echo_circuit.build(disconnected=False)``)
plus the single-entry ablation when ``disconnected=True``.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from experiments import echo_circuit, echo_plastic

THETA_SIZE = 293
BASE_THETA_SIZE = echo_plastic.THETA_SIZE  # 260
INIT_STD = 0.05

SIDE_ROW = 15
WH_SIDE_COL_START = 0
WH_SIDE_COL_STOP = 30
WZ_GATE_COL = 30

ABLATE_ROW = 30
ABLATE_COL = 78 + 14  # 92

_OFF_WH_SIDE = BASE_THETA_SIZE  # 260
_OFF_BH_SIDE = _OFF_WH_SIDE + (WH_SIDE_COL_STOP - WH_SIDE_COL_START)  # 290
_OFF_WZ_SIDE = _OFF_BH_SIDE + 1  # 291
_OFF_BZ_SIDE = _OFF_WZ_SIDE + 1  # 292
_TOTAL = _OFF_BZ_SIDE + 1  # 293

if _TOTAL != THETA_SIZE:
    raise RuntimeError(f"Expected {THETA_SIZE} trainable entries, got {_TOTAL}")


def initial(seed: int) -> np.ndarray:
    """Return initial FP32 parameter vector of shape ``(293,)``.

    First 260 entries are identical to ``echo_plastic.initial(seed)``.
    """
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


def assemble(theta, disconnected: bool = False) -> dict[str, jnp.ndarray]:
    """Assemble full ``read_action`` param dict from latch vector ``theta``.

    Differentiable and JIT-compatible with respect to ``theta``.
    """
    t = _validate_theta(theta)
    params = echo_plastic.assemble(t[:BASE_THETA_SIZE], disconnected=False)

    wh_side = t[_OFF_WH_SIDE:_OFF_BH_SIDE]
    bh_side = t[_OFF_BH_SIDE]
    wz_side = t[_OFF_WZ_SIDE]
    bz_side = t[_OFF_BZ_SIDE]

    params["wh"] = params["wh"].at[SIDE_ROW, WH_SIDE_COL_START:WH_SIDE_COL_STOP].set(wh_side)
    params["bh"] = params["bh"].at[SIDE_ROW].set(bh_side)
    params["wz"] = params["wz"].at[SIDE_ROW, WZ_GATE_COL].set(wz_side)
    params["bz"] = params["bz"].at[SIDE_ROW].set(bz_side)

    if disconnected:
        params["w1"] = params["w1"].at[ABLATE_ROW, ABLATE_COL].set(jnp.float32(0.0))

    return params


_FULLY_TRAINABLE_KEYS = frozenset({"wa", "ba", "read_w", "read_b"})


def verify_frozen(params: dict, disconnected: bool = False) -> bool:
    """Verify bytewise equality of all frozen entries against authored J360.

    Compares ``params`` against ``echo_circuit.build(disconnected=False)``
    with ``w1[30, 92]`` zeroed when ``disconnected=True``, excluding only
    the exact 293 trainable slots.
    """
    base = echo_circuit.build(disconnected=False)
    if set(params.keys()) != set(base.keys()):
        return False

    for key, base_arr in base.items():
        got_raw = np.asarray(params[key])
        base_np = np.array(base_arr, dtype=np.float32, copy=True)
        if got_raw.dtype != np.float32 or got_raw.shape != base_np.shape:
            return False
        if key in _FULLY_TRAINABLE_KEYS:
            continue

        got_np = np.array(got_raw, dtype=np.float32, copy=True)
        if key == "w1" and disconnected:
            base_np[ABLATE_ROW, ABLATE_COL] = np.float32(0.0)
        elif key == "wh":
            base_np[echo_plastic.WH_ROW, echo_plastic.WH_COL_START:echo_plastic.WH_COL_STOP] = 0.0
            got_np[echo_plastic.WH_ROW, echo_plastic.WH_COL_START:echo_plastic.WH_COL_STOP] = 0.0
            base_np[SIDE_ROW, WH_SIDE_COL_START:WH_SIDE_COL_STOP] = 0.0
            got_np[SIDE_ROW, WH_SIDE_COL_START:WH_SIDE_COL_STOP] = 0.0
        elif key == "bh":
            base_np[echo_plastic.BH_IDX] = 0.0
            got_np[echo_plastic.BH_IDX] = 0.0
            base_np[SIDE_ROW] = 0.0
            got_np[SIDE_ROW] = 0.0
        elif key == "wz":
            base_np[SIDE_ROW, WZ_GATE_COL] = 0.0
            got_np[SIDE_ROW, WZ_GATE_COL] = 0.0
        elif key == "bz":
            base_np[SIDE_ROW] = 0.0
            got_np[SIDE_ROW] = 0.0

        if got_np.tobytes() != base_np.tobytes():
            return False

    return True

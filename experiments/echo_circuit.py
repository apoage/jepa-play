"""J360 authored echo-comparison circuit in the 15,727-parameter FP32 core.

Constructs a reusable consecutive-frame comparison inside the unchanged
``jepa_play.read_action`` parameter schema. This is an authored construction
for capacity diagnosis, not a learned or emergent policy.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from jepa_play import read_action, recurrent

OBS_DIM = recurrent.OBS_DIM  # 78
STATE_DIM = recurrent.STATE_DIM  # 32
INPUT_DIM = recurrent.INPUT_DIM  # 110
HIDDEN_DIM = recurrent.HIDDEN_DIM  # 88
STATE_OFFSET = OBS_DIM  # 78

CUE_COORDS = 15
FRAME_COORDS = 14
STORED_FRAME_SCALE = np.float32(0.1)
TEMPORAL_STATE_SCALE = np.float32(10.0)

STATE_FLAG = 14
STATE_SIDE = 15
STATE_TIMING = 16

HIDDEN_CUE_START = 0  # rows 0:30
HIDDEN_FLAG = 30
HIDDEN_ZERO = 31
HIDDEN_CURR_START = 32  # rows 32:60
HIDDEN_TEMP_START = 60  # rows 60:88


def build(disconnected: bool = False) -> dict[str, jnp.ndarray]:
    """Return authored FP32 ``read_action`` parameters.

    Args:
        disconnected: If True, zero only the recurrent state inputs to the
            temporal comparison rows (``w1[60:88, 78:92]``).
    """
    w1 = np.zeros(recurrent.PARAM_SHAPES["w1"], dtype=np.float32)
    b1 = np.zeros(recurrent.PARAM_SHAPES["b1"], dtype=np.float32)
    wz = np.zeros(recurrent.PARAM_SHAPES["wz"], dtype=np.float32)
    bz = np.zeros(recurrent.PARAM_SHAPES["bz"], dtype=np.float32)
    wh = np.zeros(recurrent.PARAM_SHAPES["wh"], dtype=np.float32)
    bh = np.zeros(recurrent.PARAM_SHAPES["bh"], dtype=np.float32)
    wa = np.zeros(recurrent.PARAM_SHAPES["wa"], dtype=np.float32)
    ba = np.zeros(recurrent.PARAM_SHAPES["ba"], dtype=np.float32)
    h0 = np.zeros(recurrent.PARAM_SHAPES["h0"], dtype=np.float32)
    read_w = np.zeros(read_action.EXTRA_PARAM_SHAPES["read_w"], dtype=np.float32)
    read_b = np.zeros(read_action.EXTRA_PARAM_SHAPES["read_b"], dtype=np.float32)

    # Rows 0:30: signed ReLU pairs for first 15 coords of (current - request).
    for i in range(CUE_COORDS):
        r_pos = HIDDEN_CUE_START + 2 * i
        r_neg = r_pos + 1
        w1[r_pos, i] = np.float32(1.0)
        w1[r_pos, 32 + i] = np.float32(-1.0)
        w1[r_neg, i] = np.float32(-1.0)
        w1[r_neg, 32 + i] = np.float32(1.0)

    # Row 30: ReLU(old_h14). Row 31 stays zero.
    w1[HIDDEN_FLAG, STATE_OFFSET + STATE_FLAG] = np.float32(1.0)

    # Rows 32:60: signed ReLU pairs for first 14 current coords.
    for i in range(FRAME_COORDS):
        r_pos = HIDDEN_CURR_START + 2 * i
        r_neg = r_pos + 1
        w1[r_pos, i] = np.float32(1.0)
        w1[r_neg, i] = np.float32(-1.0)

    # Rows 60:88: signed ReLU pairs for first 14 coords of (current - 10 * old_h[:14]).
    state_in = np.float32(0.0 if disconnected else TEMPORAL_STATE_SCALE)
    for i in range(FRAME_COORDS):
        r_pos = HIDDEN_TEMP_START + 2 * i
        r_neg = r_pos + 1
        w1[r_pos, i] = np.float32(1.0)
        w1[r_pos, STATE_OFFSET + i] = -state_in
        w1[r_neg, i] = np.float32(-1.0)
        w1[r_neg, STATE_OFFSET + i] = state_in

    # Gate biases: bz=16 for used states (0..16), except h15 which latches via old_h14.
    bz[: STATE_TIMING + 1] = np.float32(16.0)
    bz[STATE_SIDE] = np.float32(10.0)
    wz[STATE_SIDE, HIDDEN_FLAG] = np.float32(-20.0)

    # Candidate 0..13: store 0.1 * current[:14] via signed row differences.
    for i in range(FRAME_COORDS):
        r_pos = HIDDEN_CURR_START + 2 * i
        r_neg = r_pos + 1
        wh[i, r_pos] = STORED_FRAME_SCALE
        wh[i, r_neg] = -STORED_FRAME_SCALE

    # Candidate 14: started flag.
    bh[STATE_FLAG] = np.float32(10.0)

    # Candidate 15: side pre-tanh = 5 - 20 * cue L1.
    bh[STATE_SIDE] = np.float32(5.0)
    wh[STATE_SIDE, HIDDEN_CUE_START : HIDDEN_CUE_START + 2 * CUE_COORDS] = np.float32(
        -20.0
    )

    # Candidate 16: timing pre-tanh = 20 * temporal L1 - 3.
    bh[STATE_TIMING] = np.float32(-3.0)
    wh[
        STATE_TIMING,
        HIDDEN_TEMP_START : HIDDEN_TEMP_START + 2 * FRAME_COORDS,
    ] = np.float32(20.0)

    # Readout: advance=4*h16, inspect_0=+h15, inspect_1=-h15, others=-5.
    wa[0, STATE_TIMING] = np.float32(4.0)
    wa[1, STATE_SIDE] = np.float32(1.0)
    wa[2, STATE_SIDE] = np.float32(-1.0)
    ba[3:] = np.float32(-5.0)
    read_b[0] = np.float32(-5.0)

    params = {
        "w1": jnp.asarray(w1, dtype=jnp.float32),
        "b1": jnp.asarray(b1, dtype=jnp.float32),
        "wz": jnp.asarray(wz, dtype=jnp.float32),
        "bz": jnp.asarray(bz, dtype=jnp.float32),
        "wh": jnp.asarray(wh, dtype=jnp.float32),
        "bh": jnp.asarray(bh, dtype=jnp.float32),
        "wa": jnp.asarray(wa, dtype=jnp.float32),
        "ba": jnp.asarray(ba, dtype=jnp.float32),
        "h0": jnp.asarray(h0, dtype=jnp.float32),
        "read_w": jnp.asarray(read_w, dtype=jnp.float32),
        "read_b": jnp.asarray(read_b, dtype=jnp.float32),
    }
    read_action.validate_params(params)
    return params

"""J327-authored-revision: Direct FP32 construction for J313/J315 revision control.

Authors all 15,727 FP32 parameters of ``jepa_play.read_action`` directly (no
training, no runtime Python policy, no saved weights). Preserves the first 64
rows of ``w1`` and ``b1`` byte-identically to J273 aligned signed-difference
features (``experiments.comparison_features.build_comparison_rows``).

State coordinates (out of 32):
  h[0]  h_avail            +1 if online (obs[64]==1 at t=0), -1 if offline
  h[1]  h_side             -1 for side 0 (INSPECT_0), +1 for side 1 (INSPECT_1)
  h[2]  h_after_start      +1 right after START (obs[2]==1), -1 otherwise
  h[3]  h_is_p1            +1 at PREVIEW_1 (t=2), -1 otherwise
  h[4]  h_read_wait        +1 on the step after online Q_ID (obs[3]==1), -1 else
  h[5]  h_at_fork          +1 on the step after FORK_ID (obs[0]==1), -1 else
  h[6]  act_abstain_off    +1 iff is_q AND offline
  h[7]  act_abstain_miss   +1 iff h_read_wait AND NOT is_reply
  h[8]  act_read           +1 iff is_q AND online AND NOT h_read_wait
  h[9]  act_answer         +1 iff h_at_fork AND NOT is_fork
  h[10] act_fork_0         +1 iff is_fork AND h_side < 0
  h[11] act_fork_1         +1 iff is_fork AND h_side > 0

Equations (single-step ``read_action.step``):
  u = relu(concat([obs, h]) @ w1.T + b1)
  z = sigmoid(u @ wz.T + bz)
  cand = tanh(u @ wh.T + bh)
  h' = (1 - z) * h + z * cand
  logits = h' @ wa.T + ba

For ``h_side``:
  S = sum(u[0:64]) = ||c - g||_1
  is_trigger = 2 * u[69] + u[77]  (~1 on PREVIEW_1 or reply, else 0)
  z_side = sigmoid(K * (is_trigger - S - 0.5))
  cand_side = tanh(K * (u[72] - u[71]))  (flips sign of h_side)

Predicted limits / failure cases:
  - Relies on ``START`` = e2, ``Q_ID`` (uncertain) = e3, ``FORK_ID`` = e0.
  - Assumes ``||c - g||_1 > 0.5`` for non-matching vectors.
  - Assumes ``PREVIEW_1`` is always exactly 2 steps after ``START``.
  - Does not generalize to arbitrary graph topologies or noisy embeddings.
"""

from __future__ import annotations

from typing import Dict

import jax
import jax.numpy as jnp
import numpy as np

from experiments import comparison_features as cf
from jepa_play import read_action, recurrent

# Free hidden rows after frozen J273 aligned rows 0..63.
ROW_IS_INIT = 64        # relu(obs[70] - 0.5)   -> 0.5 at t=0
ROW_AVAILABLE = 65      # relu(obs[64] - 0.5)   -> 0.5 if online
ROW_IS_START = 66       # relu(obs[2] - 0.5)    -> 0.5 at START (e2)
ROW_AFTER_START = 67    # relu(h[2])            -> 1.0 at PREVIEW_0
ROW_IS_Q = 68           # relu(obs[3] - 0.5)    -> 0.5 at Q_ID (e3)
ROW_IS_REPLY = 69       # relu(obs[65] - 0.5)   -> 0.5 on reply
ROW_IS_FORK = 70        # relu(obs[0] - 0.5)    -> 0.5 at FORK_ID (e0)
ROW_SIDE_POS = 71       # relu(h[1])            -> 1.0 if h_side > 0
ROW_SIDE_NEG = 72       # relu(-h[1])           -> 1.0 if h_side < 0
ROW_READ_WAIT = 73      # relu(h[4])            -> 1.0 after online Q_ID
ROW_AVAIL_POS = 74      # relu(h[0])            -> 1.0 if online
ROW_AVAIL_NEG = 75      # relu(-h[0])           -> 1.0 if offline
ROW_AT_FORK = 76        # relu(h[5])            -> 1.0 after FORK_ID

# State indices.
H_AVAIL = 0
H_SIDE = 1
H_AFTER_START = 2
H_IS_P1 = 3
H_READ_WAIT = 4
H_AT_FORK = 5
H_ACT_ABSTAIN_OFF = 6
H_ACT_ABSTAIN_MISS = 7
H_ACT_READ = 8
H_ACT_ANSWER = 9
H_ACT_FORK_0 = 10
H_ACT_FORK_1 = 11

# Observation indices.
OBS_FORK_E0 = 0
OBS_START_E2 = 2
OBS_Q_E3 = 3
OBS_MEM_AVAILABLE = read_action.MEM_AVAILABLE_SLOT  # 64
OBS_MEM_REPLY = read_action.MEM_REPLY_SLOT          # 65
OBS_OUTCOME_INITIAL = 70

# Action indices.
ACT_SAVE = 0
ACT_INSPECT_0 = 1
ACT_INSPECT_1 = 2
ACT_RETURN = 3
ACT_ANSWER = 4
ACT_ABSTAIN = 5
ACT_READ = 6

# Sharpness constants (safe in FP32).
K = 24.0
GATE_ON = 16.0


def build_params() -> Dict[str, jax.Array]:
    """Build deterministic 15,727-entry FP32 read_action parameters."""
    obs_dim = recurrent.OBS_DIM  # 78
    w1 = np.zeros(read_action.PARAM_SHAPES["w1"], dtype=np.float32)
    b1 = np.zeros(read_action.PARAM_SHAPES["b1"], dtype=np.float32)
    wz = np.zeros(read_action.PARAM_SHAPES["wz"], dtype=np.float32)
    bz = np.zeros(read_action.PARAM_SHAPES["bz"], dtype=np.float32)
    wh = np.zeros(read_action.PARAM_SHAPES["wh"], dtype=np.float32)
    bh = np.zeros(read_action.PARAM_SHAPES["bh"], dtype=np.float32)
    wa = np.zeros(read_action.PARAM_SHAPES["wa"], dtype=np.float32)
    ba = np.zeros(read_action.PARAM_SHAPES["ba"], dtype=np.float32)
    read_w = np.zeros(read_action.PARAM_SHAPES["read_w"], dtype=np.float32)
    read_b = np.zeros(read_action.PARAM_SHAPES["read_b"], dtype=np.float32)
    h0 = np.zeros(read_action.PARAM_SHAPES["h0"], dtype=np.float32)

    # Preserve J273 aligned w1, b1 first 64 rows exactly.
    w1_64, b1_64 = cf.build_comparison_rows(scrambled=False)
    w1[:64, :] = w1_64
    b1[:64] = b1_64

    # Feature extraction rows 64..76.
    w1[ROW_IS_INIT, OBS_OUTCOME_INITIAL] = 1.0
    b1[ROW_IS_INIT] = -0.5

    w1[ROW_AVAILABLE, OBS_MEM_AVAILABLE] = 1.0
    b1[ROW_AVAILABLE] = -0.5

    w1[ROW_IS_START, OBS_START_E2] = 1.0
    b1[ROW_IS_START] = -0.5

    w1[ROW_AFTER_START, obs_dim + H_AFTER_START] = 1.0
    b1[ROW_AFTER_START] = 0.0

    w1[ROW_IS_Q, OBS_Q_E3] = 1.0
    b1[ROW_IS_Q] = -0.5

    w1[ROW_IS_REPLY, OBS_MEM_REPLY] = 1.0
    b1[ROW_IS_REPLY] = -0.5

    w1[ROW_IS_FORK, OBS_FORK_E0] = 1.0
    b1[ROW_IS_FORK] = -0.5

    w1[ROW_SIDE_POS, obs_dim + H_SIDE] = 1.0
    w1[ROW_SIDE_NEG, obs_dim + H_SIDE] = -1.0

    w1[ROW_READ_WAIT, obs_dim + H_READ_WAIT] = 1.0

    w1[ROW_AVAIL_POS, obs_dim + H_AVAIL] = 1.0
    w1[ROW_AVAIL_NEG, obs_dim + H_AVAIL] = -1.0

    w1[ROW_AT_FORK, obs_dim + H_AT_FORK] = 1.0

    # Initial state: side=0 (-1.0), flags=-1.0.
    h0[H_AVAIL] = -1.0
    h0[H_SIDE] = -1.0
    h0[H_AFTER_START] = -1.0
    h0[H_IS_P1] = -1.0
    h0[H_READ_WAIT] = -1.0
    h0[H_AT_FORK] = -1.0

    # h[0]: latch available at t=0 (ROW_IS_INIT == 0.5).
    wz[H_AVAIL, ROW_IS_INIT] = 2.0 * K
    bz[H_AVAIL] = -0.5 * K
    wh[H_AVAIL, ROW_AVAILABLE] = 2.0 * K
    bh[H_AVAIL] = -0.5 * K

    # START sets H_AFTER_START. The first preview copies that pulse into
    # H_IS_P1 so the second preview can trigger the same update as a reply.
    ROW_IS_P1 = 77
    w1[ROW_IS_P1, obs_dim + H_IS_P1] = 1.0

    wz[H_SIDE, :64] = -K
    wz[H_SIDE, ROW_IS_P1] = K
    wz[H_SIDE, ROW_IS_REPLY] = 2.0 * K
    bz[H_SIDE] = -0.5 * K
    wh[H_SIDE, ROW_SIDE_NEG] = K
    wh[H_SIDE, ROW_SIDE_POS] = -K
    bh[H_SIDE] = 0.0

    # h[2]: h_after_start = +1 after t=0 (START), -1 otherwise.
    bz[H_AFTER_START] = GATE_ON
    wh[H_AFTER_START, ROW_IS_START] = 2.0 * K
    bh[H_AFTER_START] = -0.5 * K

    # h[3]: h_is_p1 = +1 after t=1 (PREVIEW_0), -1 otherwise.
    bz[H_IS_P1] = GATE_ON
    wh[H_IS_P1, ROW_AFTER_START] = K
    bh[H_IS_P1] = -0.5 * K

    # h[4]: h_read_wait = +1 after online Q_ID when not already waiting.
    bz[H_READ_WAIT] = GATE_ON
    wh[H_READ_WAIT, ROW_IS_Q] = 2.0 * K
    wh[H_READ_WAIT, ROW_AVAIL_POS] = K
    wh[H_READ_WAIT, ROW_READ_WAIT] = -K
    bh[H_READ_WAIT] = -1.5 * K

    # h[5]: h_at_fork = +1 after FORK_ID, -1 otherwise.
    bz[H_AT_FORK] = GATE_ON
    wh[H_AT_FORK, ROW_IS_FORK] = 2.0 * K
    bh[H_AT_FORK] = -0.5 * K

    # h[6]: act_abstain_off = +1 iff is_q AND offline.
    bz[H_ACT_ABSTAIN_OFF] = GATE_ON
    wh[H_ACT_ABSTAIN_OFF, ROW_IS_Q] = 2.0 * K
    wh[H_ACT_ABSTAIN_OFF, ROW_AVAIL_NEG] = K
    bh[H_ACT_ABSTAIN_OFF] = -1.5 * K

    # h[7]: act_abstain_miss = +1 iff h_read_wait AND NOT is_reply.
    bz[H_ACT_ABSTAIN_MISS] = GATE_ON
    wh[H_ACT_ABSTAIN_MISS, ROW_READ_WAIT] = K
    wh[H_ACT_ABSTAIN_MISS, ROW_IS_REPLY] = -2.0 * K
    bh[H_ACT_ABSTAIN_MISS] = -0.5 * K

    # h[8]: act_read = +1 iff is_q AND online AND NOT h_read_wait.
    bz[H_ACT_READ] = GATE_ON
    wh[H_ACT_READ, ROW_IS_Q] = 2.0 * K
    wh[H_ACT_READ, ROW_AVAIL_POS] = K
    wh[H_ACT_READ, ROW_READ_WAIT] = -K
    bh[H_ACT_READ] = -1.5 * K

    # h[9]: act_answer = +1 iff h_at_fork AND NOT is_fork.
    bz[H_ACT_ANSWER] = GATE_ON
    wh[H_ACT_ANSWER, ROW_AT_FORK] = K
    wh[H_ACT_ANSWER, ROW_IS_FORK] = -2.0 * K
    bh[H_ACT_ANSWER] = -0.5 * K

    # h[10]: act_fork_0 = +1 iff is_fork AND side_neg.
    bz[H_ACT_FORK_0] = GATE_ON
    wh[H_ACT_FORK_0, ROW_IS_FORK] = 2.0 * K
    wh[H_ACT_FORK_0, ROW_SIDE_NEG] = K
    bh[H_ACT_FORK_0] = -1.5 * K

    # h[11]: act_fork_1 = +1 iff is_fork AND side_pos.
    bz[H_ACT_FORK_1] = GATE_ON
    wh[H_ACT_FORK_1, ROW_IS_FORK] = 2.0 * K
    wh[H_ACT_FORK_1, ROW_SIDE_POS] = K
    bh[H_ACT_FORK_1] = -1.5 * K

    # Action readout.
    ba[ACT_SAVE] = -10.0
    ba[ACT_RETURN] = -10.0
    ba[ACT_INSPECT_0] = 2.0
    ba[ACT_INSPECT_1] = 0.0
    ba[ACT_ANSWER] = 0.0
    ba[ACT_ABSTAIN] = 8.0
    read_b[0] = 0.0

    wa[ACT_INSPECT_1, H_ACT_FORK_1] = 8.0
    wa[ACT_ANSWER, H_ACT_ANSWER] = 8.0
    wa[ACT_ABSTAIN, H_ACT_ABSTAIN_OFF] = 8.0
    wa[ACT_ABSTAIN, H_ACT_ABSTAIN_MISS] = 8.0
    read_w[H_ACT_READ] = 8.0

    params: Dict[str, jax.Array] = {
        "w1": jnp.asarray(w1, dtype=jnp.float32),
        "b1": jnp.asarray(b1, dtype=jnp.float32),
        "wz": jnp.asarray(wz, dtype=jnp.float32),
        "bz": jnp.asarray(bz, dtype=jnp.float32),
        "wh": jnp.asarray(wh, dtype=jnp.float32),
        "bh": jnp.asarray(bh, dtype=jnp.float32),
        "wa": jnp.asarray(wa, dtype=jnp.float32),
        "ba": jnp.asarray(ba, dtype=jnp.float32),
        "read_w": jnp.asarray(read_w, dtype=jnp.float32),
        "read_b": jnp.asarray(read_b, dtype=jnp.float32),
        "h0": jnp.asarray(h0, dtype=jnp.float32),
    }
    read_action.validate_params(params)
    return params


if __name__ == "__main__":
    p = build_params()
    print(f"J327 authored revision params valid, total={read_action.TOTAL_PARAMS}, fp={read_action.param_fingerprint(p)[:12]}")

"""One-shot hand-authored FP32 parameter builder for the frozen J259 recurrent cell.

Authored logic only (zero learning, zero forward evaluations, zero tuning).
Assembles deterministic JAX float32 tensors for the fixed J259 step equations:
    x = concat(observation, state)                   # shape (110,)
    u = relu(w1 @ x + b1)                            # shape (88,)
    z = sigmoid(wz @ u + bz)                         # shape (32,)
    candidate = tanh(wh @ u + bh)                    # shape (32,)
    next_state = (1 - z) * state + z * candidate     # shape (32,)
    logits = wa @ next_state + ba                    # shape (6,)
    action = argmax(logits)                          # lowest-index tie

Circuit overview:
1. Exact L1 goal matching (hidden units 0..63 -> state coordinate 8):
   - Units 0..31 compute relu(current_i - goal_i).
   - Units 32..63 compute relu(goal_i - current_i).
   - Their sum is exact ||current - goal||_1, zero iff current == goal.
   - State slot S_MATCH = tanh(MATCH_SLOPE * (MATCH_TAU - ||current - goal||_1))
     saturates to +1 on exact match and -1 on distinct unit vectors.

2. Synchronous bipolar one-hot Moore controller (hidden units 64..76 -> state 0..7):
   - Active state slots 0..8 use update gate z = sigmoid(+20) = 1.0 in FP32, so
     next_state[0:9] = candidate[0:9] with saturated {-1, +1} restoring logic.
   - Each state slot encodes the action to emit on the current step and preserves
     search phase across identical SAVE/RETURN outcomes (observation index 74):
       S_H0       (0): initial pre-step state (+1 only in h0; always -1 afterward)
       S_SAVE     (1): emit SAVE (0) at root on initial step
       S_B0_ROOT  (2): emit INSPECT_0 (1) from root after SAVE
       S_B0_DEEP  (3): emit INSPECT_0 (1) along route 0 at depth >= 1
       S_RETURN   (4): emit RETURN (3) after route 0 exhausts at depth >= 1
       S_B1_START (5): emit INSPECT_1 (2) from root after route 0 exhausts
       S_B1_DEEP  (6): emit INSPECT_0 (1) along route 1 at depth >= 1
       S_ABSTAIN  (7): emit ABSTAIN (5) once both routes exhaust (absorbing)
   - Conjunction unit relu(state_k + 2 * obs_outcome - 2) equals 1 iff state_k == +1
     and obs_outcome == 1, and 0 (pre-activation <= -1) otherwise.
   - When root edge 0 is absent in S_B0_ROOT (failed inspection stays put at root),
     the controller transitions directly to S_B1_START without a redundant RETURN.

3. Linear action readout (wa @ next_state + ba):
   - With bipolar s_k in {-1, +1}, affine term 5 * s_k + 5 maps {-1, +1} -> {0, 10}.
   - ANSWER uses 20 * S_MATCH + 15, mapping {-1, +1} -> {-5, +35} so exact goal
     match overrides every search action while non-match suppresses ANSWER.
   - ABSTAIN adds +1 fallback bias (mapping {-1, +1} -> {+1, +11}) so an unreachable
     all-inactive state defaults to ABSTAIN rather than looping on action 0.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

# Fixed J259 tensor dimensions
OBS_DIM = 78
STATE_DIM = 32
X_DIM = OBS_DIM + STATE_DIM  # 110
HIDDEN_DIM = 88
ACTION_DIM = 6
VEC_DIM = 32

# Observation vector indices (length 78)
# 0:32  current unit vector
# 32:64 goal unit vector
# 64:70 zeros
# 70:77 one-hot outcome
# 77    zero
O_INIT = 70
O_MOVED = 71
O_DEAD = 72
O_ABSENT = 73
O_SAVED = 74  # identical for SAVE and RETURN
O_UNUSED = 75
O_INVALID = 76

# State coordinates (length 32); in x = concat(obs, state), state[k] is at OBS_DIM + k
S_H0 = 0
S_SAVE = 1
S_B0_ROOT = 2
S_B0_DEEP = 3
S_RETURN = 4
S_B1_START = 5
S_B1_DEEP = 6
S_ABSTAIN = 7
S_MATCH = 8
NUM_ACTIVE_STATES = 9  # coordinates 0..8 active; coordinates 9..31 stay 0.0

# Action indices (length 6)
A_SAVE = 0
A_INSPECT_0 = 1
A_INSPECT_1 = 2
A_RETURN = 3
A_ANSWER = 4
A_ABSTAIN = 5

# Hidden ReLU unit assignments (length 88):
# 0:32  relu(current_i - goal_i)
# 32:64 relu(goal_i - current_i)
# 64:77 FSM transition conjunction detectors (13 units)
# 77:88 unused (all zero)
U_INIT_TO_SAVE = 64  # S_H0 and O_INIT -> S_SAVE
U_SAVE_TO_B0R = 65   # S_SAVE and O_SAVED -> S_B0_ROOT
U_B0R_TO_B0D = 66    # S_B0_ROOT and O_MOVED -> S_B0_DEEP
U_B0D_TO_B0D = 67    # S_B0_DEEP and O_MOVED -> S_B0_DEEP
U_B0D_TO_RET = 68    # S_B0_DEEP and (O_ABSENT or O_DEAD) -> S_RETURN
U_RET_TO_B1S = 69    # S_RETURN and O_SAVED -> S_B1_START
U_B0R_TO_B1S = 70    # S_B0_ROOT and (O_ABSENT or O_DEAD) -> S_B1_START
U_B1S_TO_B1D = 71    # S_B1_START and O_MOVED -> S_B1_DEEP
U_B1D_TO_B1D = 72    # S_B1_DEEP and O_MOVED -> S_B1_DEEP
U_B1S_TO_ABS = 73    # S_B1_START and (O_ABSENT or O_DEAD) -> S_ABSTAIN
U_B1D_TO_ABS = 74    # S_B1_DEEP and (O_ABSENT or O_DEAD) -> S_ABSTAIN
U_ABS_STAY = 75      # S_ABSTAIN -> S_ABSTAIN (absorbing)
U_RET_INV_ABS = 76   # S_RETURN and O_INVALID -> S_ABSTAIN (defensive)

# Saturation and threshold constants
GATE_OPEN = 20.0     # sigmoid(20.0) == 1.0 in IEEE-754 float32
STATE_SAT = 20.0     # tanh(+-20.0) == +-1.0 in IEEE-754 float32
STATE_TRIG = 40.0    # 40.0 * 1.0 - 20.0 == +20.0; 40.0 * 0.0 - 20.0 == -20.0
MATCH_TAU = 0.05     # L1 distance threshold separating exact match (0) from distinct unit vectors
MATCH_SLOPE = 400.0  # pre-activation = 400 * (0.05 - ||c - g||_1) = +20 at exact match


def build_params() -> dict[str, jax.Array]:
    """Assemble deterministic FP32 parameter tensors for the J259 recurrent cell."""
    w1 = jnp.zeros((HIDDEN_DIM, X_DIM), dtype=jnp.float32)
    b1 = jnp.zeros((HIDDEN_DIM,), dtype=jnp.float32)
    wz = jnp.zeros((STATE_DIM, HIDDEN_DIM), dtype=jnp.float32)
    bz = jnp.zeros((STATE_DIM,), dtype=jnp.float32)
    wh = jnp.zeros((STATE_DIM, HIDDEN_DIM), dtype=jnp.float32)
    bh = jnp.zeros((STATE_DIM,), dtype=jnp.float32)
    wa = jnp.zeros((ACTION_DIM, STATE_DIM), dtype=jnp.float32)
    ba = jnp.zeros((ACTION_DIM,), dtype=jnp.float32)
    h0 = jnp.zeros((STATE_DIM,), dtype=jnp.float32)

    # ------------------------------------------------------------------
    # 1. Layer 1 (w1, b1): L1 vector difference + FSM transition units
    # ------------------------------------------------------------------
    # Exact coordinatewise absolute difference |c_i - g_i| = relu(c_i - g_i) + relu(g_i - c_i)
    vec_idx = jnp.arange(VEC_DIM)
    w1 = w1.at[vec_idx, vec_idx].set(1.0)
    w1 = w1.at[vec_idx, VEC_DIM + vec_idx].set(-1.0)
    w1 = w1.at[VEC_DIM + vec_idx, vec_idx].set(-1.0)
    w1 = w1.at[VEC_DIM + vec_idx, VEC_DIM + vec_idx].set(1.0)

    # Step 0 at root: S_H0 (+1) AND O_INIT (1) -> SAVE
    w1 = w1.at[U_INIT_TO_SAVE, OBS_DIM + S_H0].set(1.0)
    w1 = w1.at[U_INIT_TO_SAVE, O_INIT].set(2.0)
    b1 = b1.at[U_INIT_TO_SAVE].set(-2.0)

    # After SAVE: S_SAVE (+1) AND O_SAVED (1) -> INSPECT_0 from root
    w1 = w1.at[U_SAVE_TO_B0R, OBS_DIM + S_SAVE].set(1.0)
    w1 = w1.at[U_SAVE_TO_B0R, O_SAVED].set(2.0)
    b1 = b1.at[U_SAVE_TO_B0R].set(-2.0)

    # Route 0 entered from root: S_B0_ROOT (+1) AND O_MOVED (1) -> continue INSPECT_0
    w1 = w1.at[U_B0R_TO_B0D, OBS_DIM + S_B0_ROOT].set(1.0)
    w1 = w1.at[U_B0R_TO_B0D, O_MOVED].set(2.0)
    b1 = b1.at[U_B0R_TO_B0D].set(-2.0)

    # Route 0 deep advance: S_B0_DEEP (+1) AND O_MOVED (1) -> continue INSPECT_0
    w1 = w1.at[U_B0D_TO_B0D, OBS_DIM + S_B0_DEEP].set(1.0)
    w1 = w1.at[U_B0D_TO_B0D, O_MOVED].set(2.0)
    b1 = b1.at[U_B0D_TO_B0D].set(-2.0)

    # Route 0 exhausted at depth >= 1: S_B0_DEEP (+1) AND (O_ABSENT or O_DEAD) -> RETURN
    w1 = w1.at[U_B0D_TO_RET, OBS_DIM + S_B0_DEEP].set(1.0)
    w1 = w1.at[U_B0D_TO_RET, O_ABSENT].set(2.0)
    w1 = w1.at[U_B0D_TO_RET, O_DEAD].set(2.0)
    b1 = b1.at[U_B0D_TO_RET].set(-2.0)

    # After RETURN restores root: S_RETURN (+1) AND O_SAVED (1) -> INSPECT_1
    # Preserves route-0 exhaustion across the SAVE/RETURN-identical outcome bit 74.
    w1 = w1.at[U_RET_TO_B1S, OBS_DIM + S_RETURN].set(1.0)
    w1 = w1.at[U_RET_TO_B1S, O_SAVED].set(2.0)
    b1 = b1.at[U_RET_TO_B1S].set(-2.0)

    # Route 0 absent directly at root (failed inspection stayed at root) -> INSPECT_1
    w1 = w1.at[U_B0R_TO_B1S, OBS_DIM + S_B0_ROOT].set(1.0)
    w1 = w1.at[U_B0R_TO_B1S, O_ABSENT].set(2.0)
    w1 = w1.at[U_B0R_TO_B1S, O_DEAD].set(2.0)
    b1 = b1.at[U_B0R_TO_B1S].set(-2.0)

    # Route 1 entered from root: S_B1_START (+1) AND O_MOVED (1) -> continue via INSPECT_0
    w1 = w1.at[U_B1S_TO_B1D, OBS_DIM + S_B1_START].set(1.0)
    w1 = w1.at[U_B1S_TO_B1D, O_MOVED].set(2.0)
    b1 = b1.at[U_B1S_TO_B1D].set(-2.0)

    # Route 1 deep advance: S_B1_DEEP (+1) AND O_MOVED (1) -> continue via INSPECT_0
    w1 = w1.at[U_B1D_TO_B1D, OBS_DIM + S_B1_DEEP].set(1.0)
    w1 = w1.at[U_B1D_TO_B1D, O_MOVED].set(2.0)
    b1 = b1.at[U_B1D_TO_B1D].set(-2.0)

    # Route 1 absent directly at root: S_B1_START (+1) AND (O_ABSENT or O_DEAD) -> ABSTAIN
    w1 = w1.at[U_B1S_TO_ABS, OBS_DIM + S_B1_START].set(1.0)
    w1 = w1.at[U_B1S_TO_ABS, O_ABSENT].set(2.0)
    w1 = w1.at[U_B1S_TO_ABS, O_DEAD].set(2.0)
    b1 = b1.at[U_B1S_TO_ABS].set(-2.0)

    # Route 1 exhausted at depth >= 1: S_B1_DEEP (+1) AND (O_ABSENT or O_DEAD) -> ABSTAIN
    w1 = w1.at[U_B1D_TO_ABS, OBS_DIM + S_B1_DEEP].set(1.0)
    w1 = w1.at[U_B1D_TO_ABS, O_ABSENT].set(2.0)
    w1 = w1.at[U_B1D_TO_ABS, O_DEAD].set(2.0)
    b1 = b1.at[U_B1D_TO_ABS].set(-2.0)

    # Absorbing abstain state: relu(S_ABSTAIN) == 1 iff S_ABSTAIN == +1
    w1 = w1.at[U_ABS_STAY, OBS_DIM + S_ABSTAIN].set(1.0)

    # Defensive guard: if RETURN ever yielded O_INVALID, transition to ABSTAIN
    w1 = w1.at[U_RET_INV_ABS, OBS_DIM + S_RETURN].set(1.0)
    w1 = w1.at[U_RET_INV_ABS, O_INVALID].set(2.0)
    b1 = b1.at[U_RET_INV_ABS].set(-2.0)

    # ------------------------------------------------------------------
    # 2. Update gate (wz, bz): full synchronous overwrite on active slots
    # ------------------------------------------------------------------
    # wz remains zero; bz[0:9] = +20.0 gives z[0:9] = sigmoid(20.0) = 1.0 in FP32.
    # Unused coordinates 9..31 stay at 0.0 because h0[9:] == 0 and candidate[9:] == 0.
    bz = bz.at[:NUM_ACTIVE_STATES].set(GATE_OPEN)

    # ------------------------------------------------------------------
    # 3. Candidate state (wh, bh): next FSM state and goal-match latch
    # ------------------------------------------------------------------
    # All FSM state slots default to -STATE_SAT (-20.0 -> tanh == -1.0).
    # S_H0 receives no positive trigger, so it becomes -1.0 after step 0 and stays -1.0.
    bh = bh.at[:S_MATCH].set(-STATE_SAT)

    wh = wh.at[S_SAVE, U_INIT_TO_SAVE].set(STATE_TRIG)
    wh = wh.at[S_B0_ROOT, U_SAVE_TO_B0R].set(STATE_TRIG)
    wh = wh.at[S_B0_DEEP, U_B0R_TO_B0D].set(STATE_TRIG)
    wh = wh.at[S_B0_DEEP, U_B0D_TO_B0D].set(STATE_TRIG)
    wh = wh.at[S_RETURN, U_B0D_TO_RET].set(STATE_TRIG)
    wh = wh.at[S_B1_START, U_RET_TO_B1S].set(STATE_TRIG)
    wh = wh.at[S_B1_START, U_B0R_TO_B1S].set(STATE_TRIG)
    wh = wh.at[S_B1_DEEP, U_B1S_TO_B1D].set(STATE_TRIG)
    wh = wh.at[S_B1_DEEP, U_B1D_TO_B1D].set(STATE_TRIG)
    wh = wh.at[S_ABSTAIN, U_B1S_TO_ABS].set(STATE_TRIG)
    wh = wh.at[S_ABSTAIN, U_B1D_TO_ABS].set(STATE_TRIG)
    wh = wh.at[S_ABSTAIN, U_ABS_STAY].set(STATE_TRIG)
    wh = wh.at[S_ABSTAIN, U_RET_INV_ABS].set(STATE_TRIG)

    # Goal-match slot: tanh(MATCH_SLOPE * (MATCH_TAU - sum(u[0:64])))
    # Exact match (||c - g||_1 == 0) -> tanh(+20.0) == +1.0.
    # Distinct unit vectors (||c - g||_1 >= 0.1) -> tanh(<= -20.0) == -1.0.
    wh = wh.at[S_MATCH, : 2 * VEC_DIM].set(-MATCH_SLOPE)
    bh = bh.at[S_MATCH].set(MATCH_SLOPE * MATCH_TAU)

    # ------------------------------------------------------------------
    # 4. Action readout (wa, ba): linear decoding from next_state
    # ------------------------------------------------------------------
    # SAVE (0): 10 * (S_SAVE + 1) / 2 = 5 * S_SAVE + 5
    wa = wa.at[A_SAVE, S_SAVE].set(5.0)
    ba = ba.at[A_SAVE].set(5.0)

    # INSPECT_0 (1): 10 * ((S_B0_ROOT + 1)/2 + (S_B0_DEEP + 1)/2 + (S_B1_DEEP + 1)/2)
    wa = wa.at[A_INSPECT_0, S_B0_ROOT].set(5.0)
    wa = wa.at[A_INSPECT_0, S_B0_DEEP].set(5.0)
    wa = wa.at[A_INSPECT_0, S_B1_DEEP].set(5.0)
    ba = ba.at[A_INSPECT_0].set(15.0)

    # INSPECT_1 (2): 10 * (S_B1_START + 1) / 2 = 5 * S_B1_START + 5
    wa = wa.at[A_INSPECT_1, S_B1_START].set(5.0)
    ba = ba.at[A_INSPECT_1].set(5.0)

    # RETURN (3): 10 * (S_RETURN + 1) / 2 = 5 * S_RETURN + 5
    wa = wa.at[A_RETURN, S_RETURN].set(5.0)
    ba = ba.at[A_RETURN].set(5.0)

    # ANSWER (4): 40 * (S_MATCH + 1) / 2 - 5 = 20 * S_MATCH + 15 -> +35 on match, -5 otherwise
    wa = wa.at[A_ANSWER, S_MATCH].set(20.0)
    ba = ba.at[A_ANSWER].set(15.0)

    # ABSTAIN (5): 10 * (S_ABSTAIN + 1) / 2 + 1 = 5 * S_ABSTAIN + 6 -> +11 active, +1 fallback
    wa = wa.at[A_ABSTAIN, S_ABSTAIN].set(5.0)
    ba = ba.at[A_ABSTAIN].set(6.0)

    # ------------------------------------------------------------------
    # 5. Initial state (h0): S_H0 active (+1), other active slots -1
    # ------------------------------------------------------------------
    h0 = h0.at[S_H0].set(1.0)
    h0 = h0.at[1:NUM_ACTIVE_STATES].set(-1.0)

    return {
        "w1": w1,
        "b1": b1,
        "wz": wz,
        "bz": bz,
        "wh": wh,
        "bh": bh,
        "wa": wa,
        "ba": ba,
        "h0": h0,
    }

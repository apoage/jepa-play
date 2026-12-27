"""Tests for J377-branch-rearm internal reopening modification."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from experiments import branch_rearm
from experiments import written_controller as wc
from jepa_play import read_action


def _obs(outcome_idx: int, *, match: bool = False) -> jnp.ndarray:
    """Build a packed observation with distinct or matching unit vectors."""
    vec = np.zeros(wc.OBS_DIM, dtype=np.float32)
    vec[0] = 1.0  # current_vec
    if match:
        vec[wc.VEC_DIM] = 1.0  # goal_vec == current_vec
    else:
        vec[wc.VEC_DIM + 1] = 1.0  # goal_vec != current_vec
    vec[outcome_idx] = 1.0
    return jnp.asarray(vec, dtype=jnp.float32)


def _state(active_idx: int, *, match: bool = False) -> jnp.ndarray:
    s = np.zeros(wc.STATE_DIM, dtype=np.float32)
    s[: wc.NUM_ACTIVE_STATES] = -1.0
    s[active_idx] = 1.0
    s[wc.S_MATCH] = 1.0 if match else -1.0
    return jnp.asarray(s, dtype=np.float32)


def test_build_schema_and_exact_delta() -> None:
    orig = branch_rearm.build(edited=False)
    edit = branch_rearm.build(edited=True)

    read_action.validate_params(orig)
    read_action.validate_params(edit)
    assert set(orig.keys()) == set(edit.keys())

    # Untouched keys must be bit-identical
    for key in orig:
        if key in ("w1", "b1", "wh"):
            continue
        np.testing.assert_array_equal(np.asarray(edit[key]), np.asarray(orig[key]))

    # w1: only row 77 at cols (OBS_DIM+S_ABSTAIN, OBS_DIM+S_MATCH) changed to 1.0
    dw1 = np.asarray(edit["w1"]) - np.asarray(orig["w1"])
    expected_dw1 = np.zeros_like(dw1)
    expected_dw1[branch_rearm.U_REARM, wc.OBS_DIM + wc.S_ABSTAIN] = 1.0
    expected_dw1[branch_rearm.U_REARM, wc.OBS_DIM + wc.S_MATCH] = 1.0
    np.testing.assert_array_equal(dw1, expected_dw1)

    # b1: only row 77 changed to 1.0
    db1 = np.asarray(edit["b1"]) - np.asarray(orig["b1"])
    expected_db1 = np.zeros_like(db1)
    expected_db1[branch_rearm.U_REARM] = 1.0
    np.testing.assert_array_equal(db1, expected_db1)

    # wh: only col 77 at rows (S_SAVE, S_B0_DEEP, S_B1_DEEP, S_ABSTAIN)
    dwh = np.asarray(edit["wh"]) - np.asarray(orig["wh"])
    expected_dwh = np.zeros_like(dwh)
    expected_dwh[wc.S_SAVE, branch_rearm.U_REARM] = 40.0
    expected_dwh[wc.S_B0_DEEP, branch_rearm.U_REARM] = -40.0
    expected_dwh[wc.S_B1_DEEP, branch_rearm.U_REARM] = -40.0
    expected_dwh[wc.S_ABSTAIN, branch_rearm.U_REARM] = -40.0
    np.testing.assert_array_equal(dwh, expected_dwh)


def test_edited_matches_original_when_non_terminal() -> None:
    orig = branch_rearm.build(edited=False)
    edit = branch_rearm.build(edited=True)

    states = [
        wc.S_H0,
        wc.S_SAVE,
        wc.S_B0_ROOT,
        wc.S_B0_DEEP,
        wc.S_RETURN,
        wc.S_B1_START,
        wc.S_B1_DEEP,
    ]
    outcomes = [wc.O_INIT, wc.O_MOVED, wc.O_DEAD, wc.O_ABSENT, wc.O_SAVED, wc.O_INVALID]
    for st in states:
        s = _state(st, match=False)
        for out in outcomes:
            obs = _obs(out, match=False)
            o_res = read_action.step(orig, obs, s)
            e_res = read_action.step(edit, obs, s)
            np.testing.assert_array_equal(np.asarray(e_res.state), np.asarray(o_res.state))
            np.testing.assert_array_equal(np.asarray(e_res.logits), np.asarray(o_res.logits))


def test_rearm_after_abstain_emits_save_and_clears_abstain() -> None:
    edit = branch_rearm.build(edited=True)
    orig = branch_rearm.build(edited=False)

    s_abstain = _state(wc.S_ABSTAIN, match=False)
    obs = _obs(wc.O_MOVED, match=False)

    o_res = read_action.step(orig, obs, s_abstain)
    e_res = read_action.step(edit, obs, s_abstain)

    assert int(jnp.argmax(o_res.logits)) == wc.A_ABSTAIN
    assert int(jnp.argmax(e_res.logits)) == wc.A_SAVE
    assert float(e_res.state[wc.S_SAVE]) == 1.0
    assert float(e_res.state[wc.S_ABSTAIN]) == -1.0
    assert float(e_res.state[wc.S_B0_DEEP]) == -1.0
    assert float(e_res.state[wc.S_B1_DEEP]) == -1.0


def test_rearm_after_answer_emits_save_and_suppresses_deep() -> None:
    edit = branch_rearm.build(edited=True)

    for st in (wc.S_B0_DEEP, wc.S_B1_DEEP, wc.S_ABSTAIN, wc.S_SAVE):
        s_match = _state(st, match=True)
        obs = _obs(wc.O_MOVED, match=False)
        res = read_action.step(edit, obs, s_match)
        assert int(jnp.argmax(res.logits)) == wc.A_SAVE
        assert float(res.state[wc.S_SAVE]) == 1.0
        assert float(res.state[wc.S_B0_DEEP]) == -1.0
        assert float(res.state[wc.S_B1_DEEP]) == -1.0
        assert float(res.state[wc.S_ABSTAIN]) == -1.0

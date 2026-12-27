"""Unit tests for J379-rearm-rollout using injected mock sibling modules."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import branch_clock
from experiments.branch_env import (
    ABSTAIN,
    ANSWER,
    INSPECT_0,
    OUTCOME_MOVED,
    RETURN,
    SAVE,
    BranchEnv,
    generate_dev_pairs,
)
from experiments import rearm_rollout
from jepa_play import read_action, recurrent


def _make_mock_params(bias_action: int = ABSTAIN, read_bias: float = -10.0) -> Dict[str, jnp.ndarray]:
    """Create minimal valid 7-action read_action params producing a deterministic action."""
    params: Dict[str, jnp.ndarray] = {}
    for k, shape in recurrent.PARAM_SHAPES.items():
        params[k] = jnp.zeros(shape, dtype=jnp.float32)
    ba = np.full(recurrent.PARAM_SHAPES["ba"], -1.0, dtype=np.float32)
    ba[bias_action] = 5.0
    params["ba"] = jnp.asarray(ba)
    upgraded = read_action.upgrade(params)
    upgraded["read_b"] = jnp.asarray([read_bias], dtype=jnp.float32)
    return upgraded


def _make_mock_world_mod(seed: int = 1402):
    pairs_rc = generate_dev_pairs(seed=seed, pairs_per_stratum=2)["return_challenge"]
    w1 = pairs_rc[0].complete
    w2_orig = pairs_rc[1].complete

    # Force second root vector to match tree1's label-0 child vector, and goal to match tree1's goal
    first_root = w1.root_id
    first_child0 = w1.edges[(first_root, 0)]
    new_node_vecs = {k: v.copy() for k, v in w2_orig.node_vecs.items()}
    new_node_vecs[w2_orig.root_id] = w1.node_vecs[first_child0].copy()
    w2 = type(w2_orig)(
        world_id=w2_orig.world_id + "_alias",
        stratum="return_challenge",
        is_complete=w2_orig.is_complete,
        winning_side=w2_orig.winning_side,
        root_id=w2_orig.root_id,
        goal_vec=w1.goal_vec.copy(),
        goal_node_id=w2_orig.goal_node_id,
        node_vecs=new_node_vecs,
        edges=dict(w2_orig.edges),
        hidden_edge=w2_orig.hidden_edge,
    )

    def cases(s: int, n: int):
        for i in range(n):
            yield ((i, "return_challenge", 0, 0, 0, 0), w1, w2)

    def pack_next(obs) -> np.ndarray:
        masked = obs.copy()
        masked.last_outcome[:] = 0.0
        masked.last_outcome[OUTCOME_MOVED] = 1.0
        return branch_clock.pack(masked)

    return SimpleNamespace(cases=cases, pack_next=pack_next)


def test_run_rollout_writes_artifacts_and_logs(tmp_path: Path) -> None:
    br_mod = SimpleNamespace(build=lambda edited=True: _make_mock_params(bias_action=ABSTAIN))
    rw_mod = _make_mock_world_mod(seed=1402)

    out_dir = tmp_path / "dev_out"
    summary = rearm_rollout.run_rollout(
        out_dir=out_dir,
        seed=1402,
        n=2,
        branch_rearm_mod=br_mod,
        rearm_world_mod=rw_mod,
    )

    assert (out_dir / "summary.json").exists()
    assert (out_dir / "traces.jsonl").exists()
    assert summary["cases_per_arm"] == 2
    assert set(summary["arms"].keys()) == set(rearm_rollout.ARMS)

    lines = (out_dir / "traces.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2 * len(rearm_rollout.ARMS)

    records = [json.loads(line) for line in lines]
    edited_recs = [r for r in records if r["arm"] == "edited"]
    assert len(edited_recs) == 2
    for rec in edited_recs:
        assert rec["replay_ok"] is True
        assert len(rec["tree1_states_before"]) == len(rec["tree1_actions"])
        assert len(rec["tree1_states_after"]) == len(rec["tree1_actions"])
        assert len(rec["tree1_margins"]) == len(rec["tree1_actions"])
        assert rec["tree2_skipped"] is False


def test_replay_detects_corruption() -> None:
    w = generate_dev_pairs(seed=1402, pairs_per_stratum=2)["direct"][0].complete
    res = rearm_rollout._replay_trace(w, [ABSTAIN], [999], False)
    assert res["outcomes_match"] is False
    assert res["replay_ok"] is False

    res_corr = rearm_rollout._replay_trace(w, [ABSTAIN], [1], True)
    assert res_corr["correct_match"] is False
    assert res_corr["replay_ok"] is False


def test_read_action_fails_immediately() -> None:
    w = generate_dev_pairs(seed=1402, pairs_per_stratum=2)["direct"][0].complete
    # Force READ (action 6) via high read_b
    params = _make_mock_params(bias_action=ABSTAIN, read_bias=100.0)
    jstep = rearm_rollout._make_jit_step(params)
    h0 = jnp.asarray(params["h0"], dtype=jnp.float32)

    out = rearm_rollout._rollout_neural_tree(
        world=w,
        jit_step=jstep,
        state=h0,
        h0=h0,
        pack_first_fn=branch_clock.pack,
    )
    assert out["read_failed"] is True
    assert out["terminated_by"] == "READ"
    assert out["correct"] is False
    assert out["invalid_ops"] == 1
    assert out["actions"] == [read_action.READ]


def test_alias_witness_exact_match() -> None:
    rw_mod = _make_mock_world_mod(seed=1402)
    (_, w1, w2) = next(rw_mod.cases(1402, 2))
    env1 = BranchEnv(w1)
    obs1 = env1.reset()
    p0 = branch_clock.pack(obs1)
    obs1, _, _ = env1.step(SAVE)
    p1 = branch_clock.pack(obs1)
    obs1, _, _ = env1.step(INSPECT_0)
    p2 = branch_clock.pack(obs1)

    env2 = BranchEnv(w2)
    obs2 = env2.reset()
    p2_0 = rw_mod.pack_next(obs2)

    check = rearm_rollout._check_alias_witness
    first = [SAVE, INSPECT_0, INSPECT_0]
    assert not check(first, [p0, p1, p2], [p2_0], [INSPECT_0])["alias_matched"]
    assert not check(first[:2] + [SAVE], [p0, p1, p2], [p2_0], [SAVE])["alias_matched"]
    witness = check(first, [p0, p1, p2], [p2_0], [SAVE])
    assert witness["alias_matched"] is True
    assert witness["alias_indices"] == [2, 0]


def test_compute_gates_pass_and_fail() -> None:
    base = {
        "edited": {"groups_total": 32, "groups_all_correct": 30, "joint_rate": 0.95, "unsupported_answers": 0, "invalid_ops": 0, "read_failures": 0, "alias_all_matched": True, "replay_all_ok": True},
        "original": {"groups_total": 32, "groups_all_correct": 20, "joint_rate": 0.65, "unsupported_answers": 0, "invalid_ops": 0, "read_failures": 0, "alias_all_matched": False, "replay_all_ok": True},
        "external_reset": {"groups_total": 32, "groups_all_correct": 32, "joint_rate": 1.0, "unsupported_answers": 0, "invalid_ops": 0, "read_failures": 0, "alias_all_matched": False, "replay_all_ok": True},
        "edited_return_reset": {"groups_total": 32, "groups_all_correct": 10, "joint_rate": 0.50, "unsupported_answers": 0, "invalid_ops": 0, "read_failures": 0, "alias_all_matched": True, "replay_all_ok": True},
        "scripted": {"groups_total": 32, "groups_all_correct": 32, "joint_rate": 1.0, "unsupported_answers": 0, "invalid_ops": 0, "read_failures": 0, "alias_all_matched": False, "replay_all_ok": True},
        "fixed_left": {"groups_total": 32, "groups_all_correct": 0, "joint_rate": 0.0, "unsupported_answers": 0, "invalid_ops": 0, "read_failures": 0, "alias_all_matched": False, "replay_all_ok": True},
    }
    g = rearm_rollout.compute_gates(base)
    assert g["passed"] is True
    assert g["return_reset_drop_pp"] == pytest.approx(0.45)

    bad = {k: dict(v) for k, v in base.items()}
    bad["edited_return_reset"]["joint_rate"] = 0.85
    g_bad = rearm_rollout.compute_gates(bad)
    assert g_bad["return_reset_drop_ge_20pp"] is False
    assert g_bad["passed"] is False


def test_state_carry_across_trees() -> None:
    rw_mod = _make_mock_world_mod(seed=1402)
    (key, w1, w2) = next(rw_mod.cases(1402, 2))
    params = _make_mock_params(bias_action=ABSTAIN)
    h0 = jnp.asarray(params["h0"], dtype=jnp.float32)

    # Custom step that marks state with +1.0 on each call so carry is unmistakable
    def marking_step(obs_vec, state):
        next_state = state + 1.0
        return next_state, jnp.asarray(ABSTAIN, dtype=jnp.int32), jnp.asarray(1.0, dtype=jnp.float32)

    rec_cont = rearm_rollout._run_case_for_arm("edited", key, w1, w2, rw_mod.pack_next, marking_step, h0)
    rec_ext = rearm_rollout._run_case_for_arm("external_reset", key, w1, w2, rw_mod.pack_next, marking_step, h0)

    # Continuous arm carries tree1's final state (+1.0) into tree2
    assert rec_cont["tree2_states_before"][0][0] == pytest.approx(1.0)
    # External reset arm resets tree2's initial state back to h0 (0.0)
    assert rec_ext["tree2_states_before"][0][0] == pytest.approx(0.0)

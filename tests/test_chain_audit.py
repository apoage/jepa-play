"""Mock unit tests for experiments.chain_audit (J387-chain-audit)."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

from experiments import chain_audit as ca

INSPECT_0 = 1
INSPECT_1 = 2
ANSWER = 4
ABSTAIN = 5


def _vec(val: float, dim: int = 32) -> np.ndarray:
    v = np.zeros((dim,), dtype=np.float32)
    v[0] = np.float32(val)
    return v


def _make_mock_batch() -> tuple[Dict[str, np.ndarray], np.ndarray]:
    """Two pairs with schedules (1, 1) and (2, 1), shape [2, 12, ...]."""
    keys = np.array(
        [
            [0, 1, 1, 0, 0, 1, 0],  # d1=1 -> f1=3, e2_start=5, d2=1 -> f2=8
            [1, 2, 1, 1, 0, 0, 1],  # d1=2 -> f1=4, e2_start=6, d2=1 -> f2=9
        ],
        dtype=np.int32,
    )
    reset = np.zeros((2, 12), dtype=bool)
    reset[0, 5] = True
    reset[1, 6] = True
    obs = np.zeros((2, 12, 78), dtype=np.float32)
    actions = np.zeros((2, 12), dtype=np.int32)
    valid = np.ones((2, 12), dtype=bool)

    states = np.zeros((2, 12, 32), dtype=np.float32)
    states[0, 3] = _vec(1.0)  # E1 side 0
    states[0, 8] = _vec(2.0)  # E2 side 1
    states[1, 4] = _vec(2.0)  # E1 side 1 (exact overlap with row 0 E2)
    states[1, 9] = _vec(3.0)  # E2 side 0

    return {"obs": obs, "actions": actions, "valid": valid, "reset": reset, "keys": keys}, states


def _write_traces(path: Path, records: List[Dict[str, Any]]) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")


def test_extract_train_fork_states_indices_and_validation() -> None:
    batch, states = _make_mock_batch()
    f_states, f_sides, f_eps, f_scheds = ca.extract_train_fork_states(batch, states)
    assert f_states.shape == (4, 32)
    assert f_sides.tolist() == [0, 1, 1, 0]
    assert f_eps.tolist() == [1, 2, 1, 2]
    assert f_scheds.tolist() == [[1, 1], [1, 1], [2, 1], [2, 1]]
    assert np.allclose(f_states[:, 0], [1.0, 2.0, 2.0, 3.0])

    bad_batch = dict(batch)
    bad_reset = np.zeros_like(batch["reset"])
    bad_batch["reset"] = bad_reset
    with pytest.raises(ValueError, match="Expected exactly 1 reset frame"):
        ca.extract_train_fork_states(bad_batch, states)


def test_exact_unique_stats_and_overlap() -> None:
    batch, states = _make_mock_batch()
    f_states, f_sides, f_eps, _ = ca.extract_train_fork_states(batch, states)
    held = np.stack([_vec(1.0), _vec(9.0)], axis=0)
    stats = ca.exact_unique_stats(f_states, f_sides, f_eps, heldout_states=held)
    assert stats["train_total"] == 4
    assert stats["train_unique"] == 3
    assert stats["train_e1_unique"] == 2
    assert stats["train_e2_unique"] == 2
    assert stats["train_e1_e2_overlap"] == 1
    assert stats["train_side0_side1_overlap"] == 0
    assert stats["heldout_total"] == 2
    assert stats["heldout_unique"] == 2
    assert stats["train_heldout_overlap"] == 1


def test_one_nn_tie_break_first_training_row() -> None:
    train = np.stack([_vec(0.0), _vec(2.0), _vec(2.0)], axis=0)
    sides = np.array([1, 0, 1], dtype=np.int32)
    # Query at 1.0 is equidistant from row 0 (side 1) and row 1/2 -> first row (0, side 1) wins.
    # Query at 2.0 ties row 1 (side 0) and row 2 (side 1) -> row 1 (side 0) wins.
    queries = np.stack([_vec(1.0), _vec(2.0)], axis=0)
    pred, idx, dists = ca.one_nn_predict(train, sides, queries)
    assert idx.tolist() == [0, 1]
    assert pred.tolist() == [1, 0]
    assert np.allclose(dists, [1.0, 0.0])


def test_prefix_and_episode_filters() -> None:
    # d=2 -> fork_idx=4, len=6 for complete episode
    good_e1 = [INSPECT_0, INSPECT_0, INSPECT_0, INSPECT_0, INSPECT_1, ANSWER]
    bad_prefix = [INSPECT_0, INSPECT_1, INSPECT_0, INSPECT_0, INSPECT_1, ANSWER]
    wrong_term = [INSPECT_0, INSPECT_0, INSPECT_0, INSPECT_0, INSPECT_1, ABSTAIN]

    assert ca.is_correct_prefix(good_e1, 2, inspect_0=INSPECT_0)
    assert not ca.is_correct_prefix(bad_prefix, 2, inspect_0=INSPECT_0)
    assert ca.is_correct_episode(
        good_e1, 2, side=1, missing=0,
        inspect_0=INSPECT_0, inspect_1=INSPECT_1, answer=ANSWER, abstain=ABSTAIN,
    )
    assert not ca.is_correct_episode(
        wrong_term, 2, side=1, missing=0,
        inspect_0=INSPECT_0, inspect_1=INSPECT_1, answer=ANSWER, abstain=ABSTAIN,
    )


def test_run_audit_end_to_end_and_refuse_overwrite(tmp_path: Path) -> None:
    batch, states = _make_mock_batch()
    traces_path = tmp_path / "traces.jsonl.gz"

    # Case 0: schedule (2,1), E1 complete & correct (s1=0, m1=0), E2 prefix ok, actual s2=1.
    c0_t1_act = [INSPECT_0, INSPECT_0, INSPECT_0, INSPECT_0, INSPECT_0, ANSWER]
    c0_t1_st = [_vec(0.0).tolist()] * 4 + [_vec(1.0).tolist(), _vec(0.0).tolist()]
    c0_t2_act = [INSPECT_0, INSPECT_0, INSPECT_0, INSPECT_1, ANSWER]
    c0_t2_st = [_vec(0.0).tolist()] * 3 + [_vec(2.0).tolist(), _vec(0.0).tolist()]

    # Case 1: schedule (2,1), E1 prefix ok but wrong terminal -> E1 included, E2 excluded.
    c1_t1_act = [INSPECT_0, INSPECT_0, INSPECT_0, INSPECT_0, INSPECT_1, ABSTAIN]
    c1_t1_st = [_vec(0.0).tolist()] * 4 + [_vec(2.0).tolist(), _vec(0.0).tolist()]
    c1_t2_act = [INSPECT_0, INSPECT_0, INSPECT_0, INSPECT_0, ANSWER]
    c1_t2_st = [_vec(0.0).tolist()] * 3 + [_vec(3.0).tolist(), _vec(0.0).tolist()]

    records = [
        {
            "arm": "carry_2901",
            "key": [0, 2, 1, 0, 0, 1, 0],
            "tree1_actions": c0_t1_act,
            "tree2_actions": c0_t2_act,
            "tree1_states_after": c0_t1_st,
            "tree2_states_after": c0_t2_st,
            "joint_correct": True,
        },
        {
            "arm": "carry_2901",
            "key": [1, 2, 1, 1, 0, 0, 0],
            "tree1_actions": c1_t1_act,
            "tree2_actions": c1_t2_act,
            "tree1_states_after": c1_t1_st,
            "tree2_states_after": c1_t2_st,
            "joint_correct": False,
        },
        {
            "arm": "restart_2901",
            "key": [0, 2, 1, 0, 0, 1, 0],
            "tree1_actions": c0_t1_act,
            "tree2_actions": c0_t2_act,
            "tree1_states_after": c0_t1_st,
            "tree2_states_after": c0_t2_st,
            "joint_correct": True,
        },
        {
            "arm": "script",
            "key": [0, 2, 1, 0, 0, 1, 0],
            "tree1_actions": c0_t1_act,
            "tree2_actions": c0_t2_act,
            "tree1_states_after": [],
            "tree2_states_after": [],
            "joint_correct": True,
        },
    ]
    _write_traces(traces_path, records)

    out_dir = tmp_path / "audit_out"
    report = ca.run_audit(
        root=tmp_path / "fits",
        traces_path=traces_path,
        out_dir=out_dir,
        held_out=False,
        batch_fn=lambda seed, n: batch,
        load_frozen_fn=lambda root, arm, seed: {"mock": True, "arm": arm, "seed": seed},
        scan_policy_fn=lambda params, obs: (states, np.zeros((2, 12, 7), dtype=np.float32)),
        train_seed=1402,
        train_n=2,
    )

    assert report["experiment_id"] == "J387-chain-audit"
    assert report["arms_audited"] == ["carry_2901"]
    assert report["claim_scope"] == "posthoc_representation_audit_no_closed_loop_knn_claim"
    assert (out_dir / "report.json").exists()

    arm = report["arms"]["carry_2901"]
    assert arm["coverage"]["(2,1)/E1"] == {"reached": 2, "total": 2, "rate": 1.0}
    assert arm["coverage"]["(2,1)/E2"] == {"reached": 1, "total": 2, "rate": 0.5}
    assert arm["one_nn_vs_actual"] == {"matches": 3, "total": 3, "rate": 1.0}
    assert arm["nn_distances"]["min"] == 0.0
    assert arm["nn_distances"]["max"] == 0.0
    assert arm["exact_unique"]["train_heldout_overlap"] == 2

    with pytest.raises(FileExistsError):
        ca.run_audit(
            root=tmp_path / "fits",
            traces_path=traces_path,
            out_dir=out_dir,
            batch_fn=lambda seed, n: batch,
            load_frozen_fn=lambda root, arm, seed: {},
            scan_policy_fn=lambda params, obs: (states, np.zeros((2, 12, 7), dtype=np.float32)),
            train_seed=1402,
            train_n=2,
        )

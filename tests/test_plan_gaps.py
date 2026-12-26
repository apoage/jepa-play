"""Independent replay and gate verification for J253 plan gaps."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import goal_rollout as gr
from experiments import plan_gaps as pg


def _replay(row: dict):
    seed = row["seed"]
    del_idx = np.array(row["del_idx"], dtype=np.int32)
    starts = np.array(row["starts"], dtype=np.int32)
    goals = np.array(row["goals"], dtype=np.int32)
    block_depths = np.array(row["block_depths"], dtype=np.int32)
    sims = np.array(row["sims"], dtype=np.float32)
    pred_status = np.array(row["pred_status"], dtype=np.int32)
    pred_choices = np.array(row["pred_choices"], dtype=np.int32)

    assert del_idx.shape == (512,)
    assert starts.shape == (512,)
    assert goals.shape == (512, 12)
    assert block_depths.shape == (512, 16)
    assert sims.shape == (512, 12, 16)
    assert pred_status.shape == (512, 12)
    assert pred_choices.shape == (512, 12)

    assert pg.digest(del_idx) == row["sha256"]["del_idx"]
    assert pg.digest(starts) == row["sha256"]["starts"]
    assert pg.digest(goals) == row["sha256"]["goals"]
    assert pg.digest(block_depths) == row["sha256"]["block_depths"]
    assert pg.digest(sims) == row["sha256"]["sims"]
    assert pg.digest(pred_status) == row["sha256"]["pred_status"]
    assert pg.digest(pred_choices) == row["sha256"]["pred_choices"]

    # Independently regenerate test graphs and deletion indices
    regen = gr.tr.generate_test(seed)
    full_held = regen["held_clauses"]
    np.testing.assert_array_equal(starts, regen["starts"])
    assert pg.digest(full_held) == row["sha256"]["held_clauses_full"]

    expected_del = np.random.default_rng(seed * 1000 + pg.DELETE_RNG_OFFSET).integers(0, 24, size=512).astype(np.int32)
    np.testing.assert_array_equal(del_idx, expected_del)
    visible, _ = pg.delete_one_clause(full_held, seed)
    assert pg.digest(visible) == row["sha256"]["visible_clauses"]

    # Verify decisions match saved sims and block depths
    exp_s, exp_c = pg.decide_with_gaps(sims, block_depths, accept_threshold=pg.ACCEPT_THRESHOLD)
    np.testing.assert_array_equal(pred_status, exp_s)
    np.testing.assert_array_equal(pred_choices, exp_c)

    ib_s = np.array(row["controls"]["ignore_blocking"]["status"], dtype=np.int32)
    ib_c = np.array(row["controls"]["ignore_blocking"]["choices"], dtype=np.int32)
    bu_s = np.array(row["controls"]["blanket_unknown"]["status"], dtype=np.int32)
    bu_c = np.array(row["controls"]["blanket_unknown"]["choices"], dtype=np.int32)
    assert pg.digest(ib_s) == row["sha256"]["controls"]["ignore_blocking"]["status"]
    assert pg.digest(ib_c) == row["sha256"]["controls"]["ignore_blocking"]["choices"]
    assert pg.digest(bu_s) == row["sha256"]["controls"]["blanket_unknown"]["status"]
    assert pg.digest(bu_c) == row["sha256"]["controls"]["blanket_unknown"]["choices"]

    exp_ib_s, exp_ib_c = pg.decide_ignore_blocking(sims, accept_threshold=pg.ACCEPT_THRESHOLD)
    np.testing.assert_array_equal(ib_s, exp_ib_s)
    np.testing.assert_array_equal(ib_c, exp_ib_c)
    exp_bu_s, exp_bu_c = pg.decide_blanket_unknown(sims, block_depths, accept_threshold=pg.ACCEPT_THRESHOLD)
    np.testing.assert_array_equal(bu_s, exp_bu_s)
    np.testing.assert_array_equal(bu_c, exp_bu_c)

    # Independent symbolic verification
    sym_end_vis, sym_block_vis = pg.symbolic_visible_rollout(visible, starts)
    sym_end_full = gr.symbolic_endpoints(full_held, starts)
    ctrl_decisions = {
        "ignore_blocking": (ib_s, ib_c),
        "blanket_unknown": (bu_s, bu_c),
    }
    expected_metrics = pg.compute_metrics(
        pred_status, pred_choices, block_depths, ctrl_decisions, goals, sym_end_vis, sym_block_vis, sym_end_full
    )
    assert row["metrics"] == expected_metrics

    fit = row["training"]
    frozen = fit["fp_init"] != fit["fp_trained"] == row["fp_after"]
    expected_gates = pg.evaluate_gates(
        expected_metrics,
        row["gates"]["prerequisites"]["split"],
        frozen,
        fit["train_cells_ok"],
    )
    assert row["gates"] == expected_gates
    assert row["passed"] == expected_gates["passed"]


def test_decide_ties_and_thresholds():
    # Blocked plan has higher cosine (0.99) than unblocked (0.80); must ignore blocked and pick first unblocked tie
    sims = np.zeros((1, 1, 16), dtype=np.float32)
    sims[0, 0, 0] = 0.99  # blocked
    sims[0, 0, 3] = 0.80  # unblocked, tie
    sims[0, 0, 7] = 0.80  # unblocked, tie
    block = np.zeros((1, 16), dtype=np.int32)
    block[0, 0] = 2

    s, c = pg.decide_with_gaps(sims, block, accept_threshold=0.80)
    assert int(s[0, 0]) == pg.STATUS_SOLVED
    assert int(c[0, 0]) == 3

    # Just below threshold -> UNKNOWN because plan 0 is blocked
    sims[0, 0, 3] = 0.799
    sims[0, 0, 7] = 0.799
    s, c = pg.decide_with_gaps(sims, block, accept_threshold=0.80)
    assert int(s[0, 0]) == pg.STATUS_UNKNOWN
    assert int(c[0, 0]) == -1

    # No plan blocked and below threshold -> UNREACHABLE
    block[0, 0] = 0
    sims[0, 0, 0] = 0.50
    s, c = pg.decide_with_gaps(sims, block, accept_threshold=0.80)
    assert int(s[0, 0]) == pg.STATUS_UNREACHABLE
    assert int(c[0, 0]) == -1


def test_gates_mutation_rejection():
    metrics = dict(
        denominators=dict(
            total_goals=400, total_plans=100, SOLVED=150, UNKNOWN=150, UNREACHABLE=100, hidden_only=60, alternatives=120
        ),
        block_depth_exact=100,
        block_depth_acc=1.0,
        policy=dict(
            overall_acc=0.98,
            per_status={
                "SOLVED": dict(count=150, correct=148, acc=148 / 150),
                "UNKNOWN": dict(count=150, correct=147, acc=147 / 150),
                "UNREACHABLE": dict(count=100, correct=97, acc=0.97),
            },
            alternatives_correct=118,
            alternatives_acc=118 / 120,
            hidden_only_correct=58,
            hidden_only_acc=58 / 60,
            accepted_unsupported=0,
            hidden_only_called_unreachable=0,
        ),
        controls={
            "ignore_blocking": dict(overall_acc=0.80, margin_pp=18.0),
            "blanket_unknown": dict(overall_acc=0.50, margin_pp=48.0),
        },
    )
    assert pg.evaluate_gates(metrics, True, True, True)["passed"] is True
    assert pg.evaluate_gates(metrics, True, False, True)["passed"] is False

    bad_unsupp = json.loads(json.dumps(metrics))
    bad_unsupp["policy"]["accepted_unsupported"] = 1
    assert pg.evaluate_gates(bad_unsupp, True, True, True)["passed"] is False

    bad_ho = json.loads(json.dumps(metrics))
    bad_ho["policy"]["hidden_only_called_unreachable"] = 1
    assert pg.evaluate_gates(bad_ho, True, True, True)["passed"] is False

    bad_margin = json.loads(json.dumps(metrics))
    bad_margin["controls"]["ignore_blocking"]["overall_acc"] = 0.90
    assert pg.evaluate_gates(bad_margin, True, True, True)["passed"] is False

    bad_count = json.loads(json.dumps(metrics))
    bad_count["denominators"]["hidden_only"] = 49
    assert pg.evaluate_gates(bad_count, True, True, True)["prerequisites_passed"] is False


@pytest.mark.parametrize("suffix", ["", "-repeat"])
def test_scored_report(suffix):
    path = Path(f"notes/results/plan-gaps{suffix}.json")
    assert path.exists(), "Run experiments.plan_gaps first"
    payload = json.loads(path.read_text())
    assert payload["config"] == pg.CONFIG
    assert payload["config_sha256"] == hashlib.sha256(
        json.dumps(pg.CONFIG, sort_keys=True).encode()
    ).hexdigest()
    assert [r["seed"] for r in payload["results"]] == [295, 296, 297]
    for row in payload["results"]:
        assert row["training"]["n_params"] == 256
        assert row["training"]["train_cells_ok"] is True
        _replay(row)

    # Mutation rejection
    row = json.loads(json.dumps(payload["results"][0]))
    row["block_depths"][0][0] = (row["block_depths"][0][0] + 1) % 5
    with pytest.raises(AssertionError):
        _replay(row)
    row = json.loads(json.dumps(payload["results"][0]))
    row["gates"]["checks"]["zero_accepted_unsupported"] = not row["gates"]["checks"]["zero_accepted_unsupported"]
    with pytest.raises(AssertionError):
        _replay(row)

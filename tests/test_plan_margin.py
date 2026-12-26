"""CPU-only unit and independent-replay tests for J184 plan_margin diagnostic."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import action_plans as j183
from experiments import plan_margin as j184


def _make_synthetic_seed_record(seed: int = 190) -> dict:
    rng = np.random.default_rng(seed)
    n = j183.TEST_TOTAL
    m = j183.NUM_PLANS
    hidden = np.repeat(np.arange(m, dtype=np.int32), j183.TEST_PER_PLAN)
    rng.shuffle(hidden)

    true_sq = np.ones((n, m), dtype=np.float64) * 2.0
    true_sq[np.arange(n), hidden] = 0.0
    pred_sq = true_sq.copy()
    cand_order = np.stack([rng.permutation(m) for _ in range(n)], axis=0).astype(np.int32)
    shuf_perm = np.stack([np.roll(np.arange(m, dtype=np.int32), -1) for _ in range(n)], axis=0)
    greedy_choices = np.zeros(n, dtype=np.int32)

    return {
        "seed": seed,
        "trainable_param_count": 16832,
        "train_sequences": j183.TRAIN_SEQUENCES,
        "train_plan_counts": [j183.TRAIN_PER_PLAN] * m,
        "init_fingerprint": "0" * 64,
        "final_fingerprint": f"{seed:064x}",
        "losses": {
            "final_train_mse": 0.001,
            "mean_last_50_train_mse": 0.0012,
            "all_losses_finite": True,
        },
        "split_check": {
            "tolerance": 1e-6,
            "train_frames": 5,
            "test_plans": 16,
            "test_frames": 5,
            "min_train_test_linf": 0.1,
            "min_train_start_dup_linf": 0.1,
            "min_test_start_dup_linf": 0.1,
            "passed": True,
        },
        "hidden_plans": hidden.tolist(),
        "candidate_order": cand_order.tolist(),
        "shuffled_perm": shuf_perm.tolist(),
        "greedy_choices": greedy_choices.tolist(),
        "pred_sq_dists": pred_sq.tolist(),
        "true_sq_dists": true_sq.tolist(),
    }


def _make_payload() -> dict:
    return {
        "experiment": "J183-action-plans",
        "config": j183.protocol_config(),
        "seeds": [_make_synthetic_seed_record(s) for s in j183.SEEDS],
    }


def test_tie_controls_ascending_row_index():
    scores = np.array([1.0, 2.0, 2.0, 1.0, 2.0], dtype=np.float64)
    acc, flg = j184.select_cohort(scores, accept_count=2, descending=True)
    # Equal score 2.0 at rows 1, 2, 4 -> ascending row index keeps 1, 2
    np.testing.assert_array_equal(acc, np.array([1, 2], dtype=np.int32))
    np.testing.assert_array_equal(flg, np.array([0, 3, 4], dtype=np.int32))

    acc_c, flg_c = j184.select_cohort(scores, accept_count=1, descending=False)
    # Equal score 1.0 at rows 0, 3 -> ascending row index keeps 0
    np.testing.assert_array_equal(acc_c, np.array([0], dtype=np.int32))
    np.testing.assert_array_equal(flg_c, np.array([1, 2, 3, 4], dtype=np.int32))


def test_sqrt_gap_differs_from_squared_gap():
    # Row 0: L2 = (0.0, 0.2) -> sqrt gap = 0.20, sq gap = 0.04
    # Row 1: L2 = (1.0, 1.1) -> sqrt gap = 0.10, sq gap = 0.21
    pred_sq = np.array([
        [0.0, 0.04, 9.0, 16.0],
        [1.0, 1.21, 9.0, 16.0],
    ], dtype=np.float64)
    margin, winner_l2 = j184.compute_margin_and_winner_l2(pred_sq)
    sq_sorted = np.sort(pred_sq, axis=1)
    sq_gap = sq_sorted[:, 1] - sq_sorted[:, 0]

    assert margin[0] > margin[1]  # sqrt gap prefers row 0
    assert sq_gap[1] > sq_gap[0]  # squared gap would prefer row 1
    np.testing.assert_allclose(margin, np.array([0.2, 0.1]))
    np.testing.assert_allclose(winner_l2, np.array([0.0, 1.0]))

    acc, _ = j184.select_cohort(margin, accept_count=1, descending=True)
    assert list(acc) == [0]


def test_candidate_permutation_equivariance():
    rng = np.random.default_rng(7)
    n, m = 16, 16
    pred_sq = rng.uniform(0.0, 4.0, size=(n, m))
    cand_order = np.stack([rng.permutation(m) for _ in range(n)], axis=0).astype(np.int32)

    w0, r0 = j184.select_winner_and_runner_up(pred_sq, cand_order)
    m0, wl0 = j184.compute_margin_and_winner_l2(pred_sq)
    acc0, flg0 = j184.select_cohort(m0, accept_count=12, descending=True)

    perm = rng.permutation(m).astype(np.int32)
    inv_perm = np.argsort(perm)
    pred_sq_p = pred_sq[:, perm]
    cand_order_p = inv_perm[cand_order]

    w1, r1 = j184.select_winner_and_runner_up(pred_sq_p, cand_order_p)
    m1, wl1 = j184.compute_margin_and_winner_l2(pred_sq_p)
    acc1, flg1 = j184.select_cohort(m1, accept_count=12, descending=True)

    np.testing.assert_array_equal(perm[w1], w0)
    np.testing.assert_array_equal(perm[r1], r0)
    np.testing.assert_allclose(m1, m0)
    np.testing.assert_allclose(wl1, wl0)
    np.testing.assert_array_equal(acc1, acc0)
    np.testing.assert_array_equal(flg1, flg0)


def test_truth_mutation_cannot_affect_selections():
    payload = _make_payload()
    rec_a = copy.deepcopy(payload["seeds"][0])
    rec_b = copy.deepcopy(payload["seeds"][0])

    # Mutate all non-hidden true distances in rec_b (keep hidden=0 to pass J183 validation)
    hidden = np.asarray(rec_b["hidden_plans"], dtype=np.int32)
    rng = np.random.default_rng(99)
    new_true = rng.uniform(0.001, 5.0, size=(j183.TEST_TOTAL, j183.NUM_PLANS))
    new_true[np.arange(j183.TEST_TOTAL), hidden] = 0.0
    rec_b["true_sq_dists"] = new_true.tolist()

    res_a = j184.analyze_seed(rec_a)
    res_b = j184.analyze_seed(rec_b)
    assert res_a["selected_indices"] == res_b["selected_indices"]


def test_kendall_tau_b_with_ties():
    x = np.array([1.0, 2.0, 2.0, 3.0])
    y = np.array([1.0, 2.0, 2.0, 3.0])
    assert j184.kendall_tau_b(x, y) == pytest.approx(1.0)
    assert j184.kendall_tau_b(x, -y) == pytest.approx(-1.0)
    assert j184.kendall_tau_b(np.ones(4), np.arange(4.0)) == 0.0


def test_malformed_data_rejection(tmp_path: Path):
    good = _make_payload()
    p1 = tmp_path / "a.json"
    p2 = tmp_path / "b.json"
    p1.write_text(json.dumps(good))
    bad = copy.deepcopy(good)
    bad["seeds"][0]["pred_sq_dists"][0][0] = 999.0
    p2.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="not identical"):
        j184.load_and_verify_identical(p1, p2)

    with pytest.raises(ValueError):
        j184.compute_margin_and_winner_l2(np.array([[np.nan, 1.0]]))
    with pytest.raises(ValueError):
        j184.compute_margin_and_winner_l2(np.array([[-0.1, 1.0]]))
    with pytest.raises(ValueError):
        j184.select_cohort(np.array([1.0, np.inf]), accept_count=1)


def test_independent_saved_file_recomputation():
    root = Path(__file__).resolve().parents[1]
    in_a = root / "notes" / "results" / "action-plans.json"
    in_b = root / "notes" / "results" / "action-plans-repeat.json"
    out_path = root / "notes" / "results" / "plan-margin.json"
    assert in_a.read_text() == in_b.read_text()
    raw = json.loads(in_a.read_text())
    saved = json.loads(out_path.read_text())

    tol_sq = 0.10 ** 2
    for row, s_rep in zip(raw["seeds"], saved["per_seed"], strict=True):
        pred_sq = np.asarray(row["pred_sq_dists"], dtype=np.float64)
        true_sq = np.asarray(row["true_sq_dists"], dtype=np.float64)
        order = np.asarray(row["candidate_order"], dtype=np.int32)
        n = len(pred_sq)
        idx = np.arange(n)

        # Independent winner selection
        winners = np.empty(n, dtype=np.int32)
        for i in range(n):
            best = np.min(pred_sq[i])
            for pid in order[i]:
                if pred_sq[i, pid] == best:
                    winners[i] = pid
                    break

        ok = true_sq[idx, winners] <= tol_sq
        s_l2 = np.sort(np.sqrt(pred_sq), axis=1)
        margin = s_l2[:, 1] - s_l2[:, 0]
        wl2 = s_l2[:, 0]

        m_acc = np.sort(np.argsort(-margin, kind="mergesort")[:384])
        c_acc = np.sort(np.argsort(wl2, kind="mergesort")[:384])

        np.testing.assert_array_equal(m_acc, s_rep["selected_indices"]["margin_accepted"])
        np.testing.assert_array_equal(c_acc, s_rep["selected_indices"]["control_accepted"])

        m_ok = int(ok[m_acc].sum())
        m_fail = int(384 - m_ok)
        c_fail = int(384 - ok[c_acc].sum())
        tot_fail = int((~ok).sum())
        flg_fail = tot_fail - m_fail

        assert s_rep["margin_policy"]["accepted_successes"] == m_ok
        assert s_rep["margin_policy"]["accepted_failures"] == m_fail
        assert s_rep["margin_policy"]["flagged_failures"] == flg_fail
        assert s_rep["winner_dist_control"]["accepted_failures"] == c_fail

        # Independent gate recomputation
        g_acc = m_ok >= 365
        g_rec = tot_fail > 0 and (flg_fail / tot_fail) >= 0.50
        g_ctrl = m_fail < c_fail
        assert s_rep["gates"]["accepted_ge_95pct"] is g_acc
        assert s_rep["gates"]["failure_recall_ge_50pct"] is g_rec
        assert s_rep["gates"]["fewer_failures_than_control"] is g_ctrl
        assert s_rep["gates"]["passed"] is (g_acc and g_rec and g_ctrl)

    assert saved["overall_pass"] is all(s["gates"]["passed"] for s in saved["per_seed"])

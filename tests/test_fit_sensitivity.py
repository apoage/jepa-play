"""CPU-only unit tests for J197 fit-sensitivity."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import fit_sensitivity as fs
from experiments import role_binding as rb


def _make_valid_payload(*, init_repaired: int = 30, batch_repaired: int = 0) -> dict:
    hp = np.repeat(np.arange(rb.NUM_PLANS, dtype=np.int32), rb.TEST_PER_PLAN).tolist()
    co = [list(range(rb.NUM_PLANS)) for _ in range(rb.TEST_TOTAL)]
    true_sq = np.full((rb.TEST_TOTAL, rb.NUM_PLANS), 1.0, dtype=np.float64)
    for i, p in enumerate(hp):
        true_sq[i, p] = 0.0

    # baseline misses 65 queries (indices 0..64) -> 447/512
    base_sq = true_sq.copy()
    for i in range(65):
        base_sq[i, hp[i]] = 1.0
        base_sq[i, (hp[i] + 1) % rb.NUM_PLANS] = 0.0

    init_sq = base_sq.copy()
    for i in range(init_repaired):
        init_sq[i, hp[i]] = 0.0
        init_sq[i, (hp[i] + 1) % rb.NUM_PLANS] = 1.0

    batch_sq = base_sq.copy()
    for i in range(batch_repaired):
        batch_sq[i, hp[i]] = 0.0
        batch_sq[i, (hp[i] + 1) % rb.NUM_PLANS] = 1.0

    both_sq = base_sq.copy()

    cells = {
        "baseline": {
            "init_key": 216005,
            "batch_key": 216004,
            "trainable_param_count": rb.TRAINABLE_PARAM_COUNT,
            "init_fingerprint": "1" * 64,
            "final_fingerprint": "a" * 64,
            "eval_fingerprint": "a" * 64,
            "losses": {"final_train_mse": 0.01, "mean_last_50_train_mse": 0.01, "all_losses_finite": True},
        },
        "init_only": {
            "init_key": 216105,
            "batch_key": 216004,
            "trainable_param_count": rb.TRAINABLE_PARAM_COUNT,
            "init_fingerprint": "2" * 64,
            "final_fingerprint": "b" * 64,
            "eval_fingerprint": "b" * 64,
            "losses": {"final_train_mse": 0.01, "mean_last_50_train_mse": 0.01, "all_losses_finite": True},
        },
        "batch_only": {
            "init_key": 216005,
            "batch_key": 216104,
            "trainable_param_count": rb.TRAINABLE_PARAM_COUNT,
            "init_fingerprint": "1" * 64,
            "final_fingerprint": "c" * 64,
            "eval_fingerprint": "c" * 64,
            "losses": {"final_train_mse": 0.01, "mean_last_50_train_mse": 0.01, "all_losses_finite": True},
        },
        "both": {
            "init_key": 216105,
            "batch_key": 216104,
            "trainable_param_count": rb.TRAINABLE_PARAM_COUNT,
            "init_fingerprint": "2" * 64,
            "final_fingerprint": "d" * 64,
            "eval_fingerprint": "d" * 64,
            "losses": {"final_train_mse": 0.01, "mean_last_50_train_mse": 0.01, "all_losses_finite": True},
        },
    }
    ref_ver = {
        "matched": True,
        "checks": {
            "baseline_final_fingerprint_match": True,
            "baseline_clean_choices_exact": True,
            "true_sq_dists_exact": True,
            "hidden_plans_exact": True,
            "candidate_order_exact": True,
            "split_passed": True,
            "init_fingerprint_pattern_valid": True,
            "four_distinct_final_fingerprints": True,
        },
        "mismatches": [],
        "reference_final_planner_fingerprint": "a" * 64,
    }
    return {
        "experiment": fs.EXPERIMENT_NAME,
        "config": fs.protocol_config(),
        "record": {
            "seed": fs.SEED,
            "train_sequences": rb.TRAIN_SEQUENCES,
            "train_plan_counts": [rb.TRAIN_PER_PLAN] * rb.NUM_PLANS,
            "split_check": {
                "train_frames": rb.HORIZON + 1,
                "test_plans": rb.NUM_PLANS,
                "test_frames": rb.HORIZON + 1,
                "tolerance": rb.LEAK_TOL,
                "min_train_test_linf": 0.1,
                "min_train_start_dup_linf": 0.1,
                "min_test_start_dup_linf": 0.1,
                "passed": True,
            },
            "cells": cells,
            "hidden_plans": hp,
            "candidate_order": co,
            "true_sq_dists": true_sq.tolist(),
            "pred_sq_dists": {
                "baseline": base_sq.tolist(),
                "init_only": init_sq.tolist(),
                "batch_only": batch_sq.tolist(),
                "both": both_sq.tolist(),
            },
        },
        "reference_verification": ref_ver,
    }


def test_grid_wiring_with_mocked_training():
    seen_tr_z = []
    seen_tr_actions = []
    seen_batch_keys = []
    seen_starts = []

    def fake_fit_arm(init_model, tr_z, tr_actions, batch_key, arm):
        seen_tr_z.append(np.asarray(tr_z))
        seen_tr_actions.append(np.asarray(tr_actions))
        seen_batch_keys.append(np.asarray(jax.random.key_data(batch_key)).tolist())
        losses = np.linspace(1.0, 0.1, rb.TRAIN_STEPS, dtype=np.float32)
        v = jnp.full((2 * rb.STATE_DIM,), float(len(seen_tr_z)), dtype=jnp.float32)
        return init_model, v, losses, rb.TRAINABLE_PARAM_COUNT

    def fake_predict(model, v, starts, arm):
        arr = np.asarray(starts)
        seen_starts.append(arr)
        return jnp.broadcast_to(arr[:, None, :], (arr.shape[0], rb.NUM_PLANS, rb.STATE_DIM))

    with (
        mock.patch.object(fs.j185, "_fit_arm", side_effect=fake_fit_arm),
        mock.patch.object(fs.j185, "predict_all_plans", side_effect=fake_predict),
    ):
        rec = fs._train_and_predict_grid()

    assert list(rec["cells"].keys()) == list(fs.CELL_NAMES)
    assert len(seen_tr_z) == 4
    for i in range(1, 4):
        np.testing.assert_array_equal(seen_tr_z[0], seen_tr_z[i])
        np.testing.assert_array_equal(seen_tr_actions[0], seen_tr_actions[i])
        np.testing.assert_array_equal(seen_starts[0], seen_starts[i])

    # Batch keys: 0 == 1 (216004), 2 == 3 (216104), 0 != 2
    assert seen_batch_keys[0] == seen_batch_keys[1]
    assert seen_batch_keys[2] == seen_batch_keys[3]
    assert seen_batch_keys[0] != seen_batch_keys[2]

    fp_checks = fs._check_fingerprint_pattern(rec["cells"])
    assert fp_checks["init_fingerprint_pattern_valid"] is True
    assert fp_checks["four_distinct_final_fingerprints"] is True


def test_replay_mismatch_reports_inconclusive():
    payload = _make_valid_payload()
    payload["reference_verification"]["checks"]["baseline_final_fingerprint_match"] = False
    payload["reference_verification"]["mismatches"] = ["baseline_final_fingerprint_match"]
    payload["reference_verification"]["matched"] = False

    summary = fs.evaluate_payload(payload, reference_path=None)
    assert summary["verdict"] == "INCONCLUSIVE"
    assert summary["sensitive"] is False


def test_gate_replay_and_mutation_rejection():
    sensitive_payload = _make_valid_payload(init_repaired=26, batch_repaired=0)
    s1 = fs.evaluate_payload(sensitive_payload, reference_path=None)
    assert s1["verdict"] == "SENSITIVE"
    assert s1["sensitive"] is True
    assert s1["init_only_passes_gate"] is True
    assert s1["batch_only_passes_gate"] is False
    assert s1["paired_differences"]["init_at_base_batch"] == 26
    assert s1["paired_differences"]["difference_in_differences"] == -26

    not_sens_payload = _make_valid_payload(init_repaired=25, batch_repaired=10)
    s2 = fs.evaluate_payload(not_sens_payload, reference_path=None)
    assert s2["verdict"] == "NOT_SENSITIVE"
    assert s2["sensitive"] is False

    # Tampered summary rejected
    bad = copy.deepcopy(sensitive_payload)
    bad["summary"] = copy.deepcopy(s1)
    bad["summary"]["verdict"] = "NOT_SENSITIVE"
    with pytest.raises(ValueError, match="inconsistent summary"):
        fs.evaluate_payload(bad, reference_path=None)

    # Fingerprint drift rejected
    bad = copy.deepcopy(sensitive_payload)
    bad["record"]["cells"]["init_only"]["eval_fingerprint"] = "f" * 64
    with pytest.raises(ValueError, match="fingerprint drift"):
        fs.evaluate_payload(bad, reference_path=None)

    # Bad candidate order rejected
    bad = copy.deepcopy(sensitive_payload)
    bad["record"]["candidate_order"][0][0] = 1
    with pytest.raises(ValueError, match="permutation"):
        fs.evaluate_payload(bad, reference_path=None)

    # Non-zero oracle distance rejected
    bad = copy.deepcopy(sensitive_payload)
    bad["record"]["true_sq_dists"][0][0] = 0.5
    with pytest.raises(ValueError, match="exact goal"):
        fs.evaluate_payload(bad, reference_path=None)

    # Inconsistent reference_verification.matched rejected
    bad = copy.deepcopy(sensitive_payload)
    bad["reference_verification"]["checks"]["hidden_plans_exact"] = False
    with pytest.raises(ValueError, match="inconsistent reference_verification"):
        fs.evaluate_payload(bad, reference_path=None)


@pytest.mark.parametrize("suffix", ["", "-repeat"])
def test_real_saved_file_replay(suffix):
    path = Path(__file__).resolve().parents[1] / f"notes/results/fit-sensitivity{suffix}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    summary = fs.evaluate_payload(payload)
    assert summary == payload["summary"]

    rec = payload["record"]
    rows = np.arange(rb.TEST_TOTAL)
    hidden = np.asarray(rec["hidden_plans"], dtype=np.int32)
    order = np.asarray(rec["candidate_order"], dtype=np.int32)
    truth = np.asarray(rec["true_sq_dists"], dtype=np.float64)

    ref = json.loads(path.with_name("clean-gap.json").read_text(encoding="utf-8"))["record"]
    assert rec["cells"]["baseline"]["final_fingerprint"] == ref["planner"]["final_fingerprint"]
    assert rec["split_check"] == ref["split_check"]
    assert rec["hidden_plans"] == ref["hidden_plans"]
    assert rec["candidate_order"] == ref["candidate_order"]
    assert rec["true_sq_dists"] == ref["true_sq_dists"]

    # Check 2x2 init fingerprint equality pattern and 4 distinct finals
    c = rec["cells"]
    assert c["baseline"]["init_fingerprint"] == c["batch_only"]["init_fingerprint"]
    assert c["init_only"]["init_fingerprint"] == c["both"]["init_fingerprint"]
    assert c["baseline"]["init_fingerprint"] != c["init_only"]["init_fingerprint"]
    assert len({c[name]["final_fingerprint"] for name in fs.CELL_NAMES}) == 4

    # Independent simulator replay
    rng = np.random.default_rng(216003)
    x, y = rng.uniform(0, 2 * np.pi, size=(2, 512, 1))
    ids = np.repeat(np.arange(16), 32)
    rng.shuffle(ids)
    np.testing.assert_array_equal(hidden, ids)
    rng = np.random.default_rng(216008)
    np.testing.assert_array_equal(order, [rng.permutation(16) for _ in rows])
    for shift in (3, 2, 1, 0):
        a = (2 * ((np.arange(16) >> shift) & 1) - 1).astype(np.float32)
        x, y = (x + 0.65 + 0.35 * np.sin(y) + 0.4 * a,
                y + 0.45 + 0.30 * np.cos(x) - 0.3 * a)
    q = np.linalg.qr(np.random.default_rng(216001).normal(size=(64, 4)))[0]
    xy = np.stack([np.sin(x), np.cos(x), np.sin(y), np.cos(y)], axis=-1)
    ends = (xy @ q.T).astype(np.float32).astype(float)
    expected = ((ends - ends[rows, ids][:, None]) ** 2).sum(-1)
    np.testing.assert_allclose(truth, expected, atol=5.1e-9, rtol=0)

    ref_clean = np.asarray(ref["pred_sq_dists"]["clean_clean"], dtype=np.float64)
    ref_choices = order[rows, ref_clean[rows[:, None], order].argmin(1)]

    ok_map = {}
    for name, scores in dict(rec["pred_sq_dists"], oracle=truth).items():
        d = np.asarray(scores, dtype=np.float64)
        ch = order[rows, d[rows[:, None], order].argmin(1)]
        if name == "baseline":
            np.testing.assert_array_equal(ch, ref_choices)
        ok = expected[rows, ch] <= 0.10 ** 2
        ok_map[name] = ok
        assert int(ok.sum()) == summary["cells"][name]["success_count"]
        tied = (d == d.min(axis=1, keepdims=True)).sum(axis=1) > 1
        assert int(tied.sum()) == summary["cells"][name]["ties"]

    assert ok_map["oracle"].all()
    base = ok_map["baseline"]
    assert base.sum() == 447
    for name, ok in ok_map.items():
        cell = summary["cells"][name]
        assert cell["repaired"] == (~base & ok).sum()
        assert cell["newly_broken"] == (base & ~ok).sum()
        assert cell["delta_vs_baseline"] == ok.sum() - base.sum()
    b, i, m, j = (int(ok_map[name].sum()) for name in
                  ("baseline", "init_only", "batch_only", "both"))
    assert summary["paired_differences"] == {
        "init_at_base_batch": i-b, "init_at_alt_batch": j-m,
        "batch_at_base_init": m-b, "batch_at_alt_init": j-i,
        "difference_in_differences": (j-m)-(i-b),
    }
    for name, count in (("init_only", i), ("batch_only", m)):
        assert summary[name + "_passes_gate"] == (count-b >= 26 and count >= 461)
    assert max(i, m) >= max(b+26, 461)
    assert summary["verdict"] == "SENSITIVE"

    # Tampered reference fingerprint rejected
    payload["reference_verification"]["reference_final_planner_fingerprint"] = "0" * 64
    with pytest.raises(ValueError, match="against J196"):
        fs.evaluate_payload(payload)

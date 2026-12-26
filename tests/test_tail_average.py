"""CPU-only unit tests for J198 tail-average."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from unittest import mock

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import role_binding as rb
from experiments import tail_average as ta
from jepa_play import core


def _make_valid_payload(
    *,
    base_avg: int = 473,
    init_avg: int = 490,
    batch_avg: int = 490,
    both_avg: int = 490,
    base_term: int = 447,
    init_term: int = 490,
    batch_term: int = 490,
    both_term: int = 490,
) -> dict:
    hp = np.repeat(np.arange(rb.NUM_PLANS, dtype=np.int32), rb.TEST_PER_PLAN).tolist()
    co = [list(range(rb.NUM_PLANS)) for _ in range(rb.TEST_TOTAL)]
    true_sq = np.full((rb.TEST_TOTAL, rb.NUM_PLANS), 1.0, dtype=np.float64)
    for i, p in enumerate(hp):
        true_sq[i, p] = 0.0

    def _mat(n_ok: int) -> list[list[float]]:
        m = true_sq.copy()
        for i in range(n_ok, rb.TEST_TOTAL):
            m[i, hp[i]] = 1.0
            m[i, (hp[i] + 1) % rb.NUM_PLANS] = 0.0
        return m.tolist()

    fp_init = {"baseline": "1" * 64, "init_only": "2" * 64, "batch_only": "1" * 64, "both": "2" * 64}
    fp_term = {"baseline": "a" * 64, "init_only": "b" * 64, "batch_only": "c" * 64, "both": "d" * 64}
    fp_avg = {"baseline": "e" * 64, "init_only": "f" * 64, "batch_only": "0" * 64, "both": "9" * 64}

    cells = {}
    for name, init_k, batch_k in ta.GRID_CELLS:
        cells[name] = {
            "init_key": init_k,
            "batch_key": batch_k,
            "trainable_param_count": rb.TRAINABLE_PARAM_COUNT,
            "avg_sample_count": ta.AVG_COUNT,
            "init_fingerprint": fp_init[name],
            "final_fingerprint": fp_term[name],
            "eval_fingerprint": fp_term[name],
            "averaged_fingerprint": fp_avg[name],
            "averaged_eval_fingerprint": fp_avg[name],
            "losses": {
                "final_train_mse": 0.01,
                "mean_last_50_train_mse": 0.01,
                "mean_window_200_train_mse": 0.01,
                "all_losses_finite": True,
            },
        }

    ref_ver = {
        "matched": True,
        "checks": {
            "all_four_final_fingerprints_match": True,
            "all_four_terminal_choices_exact": True,
            "true_sq_dists_exact": True,
            "hidden_plans_exact": True,
            "candidate_order_exact": True,
            "split_passed": True,
            "init_fingerprint_pattern_valid": True,
            "four_distinct_final_fingerprints": True,
            "avg_sample_count_exact": True,
        },
        "mismatches": [],
        "reference_final_fingerprints": fp_term,
    }
    return {
        "experiment": ta.EXPERIMENT_NAME,
        "config": ta.protocol_config(),
        "record": {
            "seed": ta.SEED,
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
                "baseline": {"terminal": _mat(base_term), "averaged": _mat(base_avg)},
                "init_only": {"terminal": _mat(init_term), "averaged": _mat(init_avg)},
                "batch_only": {"terminal": _mat(batch_term), "averaged": _mat(batch_avg)},
                "both": {"terminal": _mat(both_term), "averaged": _mat(both_avg)},
            },
        },
        "reference_verification": ref_ver,
    }


def test_post_update_window_and_leaves_synthetic():
    """Verify exact post-update [avg_start_step, avg_end_step) mean with zero feedback."""
    cfg = core.Config(state=rb.STATE_DIM)
    init_model = core.Core(cfg, jax.random.key(0))
    z = jnp.zeros((4, rb.HORIZON + 1, rb.STATE_DIM), dtype=jnp.float32)
    acts = jnp.ones((4, rb.HORIZON), dtype=jnp.float32)

    # Synthetic unit increments give a known trajectory on every leaf.
    # No gradient computation or fitting in the CPU suite.
    def fake_grad(_):
        def step(params, *_):
            return jnp.float32(0), jax.tree.map(jnp.ones_like, params)
        return step

    with (mock.patch.object(ta.jax, "value_and_grad", side_effect=fake_grad),
          mock.patch.object(ta.optax, "adam", return_value=ta.optax.identity())):
        term_m, term_v, avg_m, avg_v, _, _, count = ta._fit_arm_with_tail_avg(
            init_model, z, acts, jax.random.key(1), "gain",
            train_steps=10, batch_sequences=2, avg_start_step=4, avg_end_step=8,
        )
    assert count == 4
    filt = ta.j171.make_predictor_filter_spec(init_model)
    def leaves(m, v):
        return jax.tree.leaves((eqx.partition(m, filt)[0], v))
    for initial, terminal, averaged in zip(
        leaves(init_model, jnp.zeros_like(term_v)), leaves(term_m, term_v),
        leaves(avg_m, avg_v), strict=True,
    ):
        np.testing.assert_allclose(terminal, initial + 10, atol=2e-6, rtol=0)
        # Indices 4..7 are post-update values 5..8.
        np.testing.assert_allclose(averaged, initial + 6.5, atol=2e-6, rtol=0)


def test_grid_wiring_with_mocked_training():
    seen_tr_z = []
    seen_tr_actions = []
    seen_batch_keys = []
    seen_starts = []

    def fake_fit(init_model, tr_z, tr_actions, batch_key, arm):
        seen_tr_z.append(np.asarray(tr_z))
        seen_tr_actions.append(np.asarray(tr_actions))
        seen_batch_keys.append(np.asarray(jax.random.key_data(batch_key)).tolist())
        losses = np.linspace(1.0, 0.1, rb.TRAIN_STEPS, dtype=np.float32)
        idx = float(len(seen_tr_z))
        v_term = jnp.full((2 * rb.STATE_DIM,), idx, dtype=jnp.float32)
        v_avg = jnp.full((2 * rb.STATE_DIM,), idx + 0.5, dtype=jnp.float32)
        return init_model, v_term, init_model, v_avg, losses, rb.TRAINABLE_PARAM_COUNT, ta.AVG_COUNT

    def fake_predict(model, v, starts, arm):
        arr = np.asarray(starts)
        seen_starts.append(arr)
        return jnp.broadcast_to(arr[:, None, :], (arr.shape[0], rb.NUM_PLANS, rb.STATE_DIM))

    with (
        mock.patch.object(ta, "_fit_arm_with_tail_avg", side_effect=fake_fit),
        mock.patch.object(ta.j185, "predict_all_plans", side_effect=fake_predict),
    ):
        rec = ta._train_and_predict_grid()

    assert list(rec["cells"].keys()) == list(ta.CELL_NAMES)
    assert len(seen_tr_z) == 4
    for i in range(1, 4):
        np.testing.assert_array_equal(seen_tr_z[0], seen_tr_z[i])
        np.testing.assert_array_equal(seen_tr_actions[0], seen_tr_actions[i])
    assert seen_batch_keys[0] == seen_batch_keys[1]
    assert seen_batch_keys[2] == seen_batch_keys[3]
    assert seen_batch_keys[0] != seen_batch_keys[2]
    assert ta._check_fingerprint_pattern(rec["cells"]) == {
        "init_fingerprint_pattern_valid": True,
        "four_distinct_final_fingerprints": True,
        "avg_sample_count_exact": True,
    }


def test_replay_mismatch_reports_inconclusive():
    payload = _make_valid_payload()
    payload["reference_verification"]["checks"]["all_four_final_fingerprints_match"] = False
    payload["reference_verification"]["mismatches"] = ["all_four_final_fingerprints_match"]
    payload["reference_verification"]["matched"] = False

    summary = ta.evaluate_payload(payload, reference_path=None)
    assert summary["verdict"] == "INCONCLUSIVE"
    assert summary["stabilized"] is False


def test_gate_replay_and_mutation_rejection():
    p_pass = _make_valid_payload(base_avg=473, init_avg=485, batch_avg=485, both_avg=485)
    s_pass = ta.evaluate_payload(p_pass, reference_path=None)
    assert s_pass["verdict"] == "PASS"
    assert s_pass["stabilized"] is True
    assert s_pass["baseline_avg_delta_vs_447"] == 26
    assert s_pass["other_cells_within_5_loss"] is True

    # Baseline improves by only 25 -> FAIL
    p_fail1 = _make_valid_payload(base_avg=472)
    assert ta.evaluate_payload(p_fail1, reference_path=None)["verdict"] == "FAIL"

    # Another cell loses 6 -> FAIL
    p_fail2 = _make_valid_payload(base_avg=480, init_term=490, init_avg=484)
    s_fail2 = ta.evaluate_payload(p_fail2, reference_path=None)
    assert s_fail2["verdict"] == "FAIL"
    assert s_fail2["other_cells_within_5_loss"] is False

    # Tampered summary rejected
    bad = copy.deepcopy(p_pass)
    bad["summary"] = copy.deepcopy(s_pass)
    bad["summary"]["verdict"] = "FAIL"
    with pytest.raises(ValueError, match="inconsistent summary"):
        ta.evaluate_payload(bad, reference_path=None)

    # Averaged fingerprint drift rejected
    bad = copy.deepcopy(p_pass)
    bad["record"]["cells"]["baseline"]["averaged_eval_fingerprint"] = "1" * 64
    with pytest.raises(ValueError, match="fingerprint drift"):
        ta.evaluate_payload(bad, reference_path=None)

    # Wrong avg_sample_count rejected in reference_verification
    bad = copy.deepcopy(p_pass)
    bad["reference_verification"]["checks"]["avg_sample_count_exact"] = False
    with pytest.raises(ValueError, match="inconsistent reference_verification"):
        ta.evaluate_payload(bad, reference_path=None)


@pytest.mark.parametrize("suffix", ["", "-repeat"])
def test_real_saved_file_replay(suffix):
    path = Path(__file__).resolve().parents[1] / f"notes/results/tail-average{suffix}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    summary = ta.evaluate_payload(payload)
    assert summary == payload["summary"]

    rec = payload["record"]
    rows = np.arange(rb.TEST_TOTAL)
    hidden = np.asarray(rec["hidden_plans"], dtype=np.int32)
    order = np.asarray(rec["candidate_order"], dtype=np.int32)
    truth = np.asarray(rec["true_sq_dists"], dtype=np.float64)

    ref = json.loads(path.with_name("fit-sensitivity.json").read_text(encoding="utf-8"))["record"]
    assert rec["hidden_plans"] == ref["hidden_plans"]
    assert rec["candidate_order"] == ref["candidate_order"]
    assert rec["true_sq_dists"] == ref["true_sq_dists"]
    assert rec["split_check"] == ref["split_check"]

    c = rec["cells"]
    assert c["baseline"]["init_fingerprint"] == c["batch_only"]["init_fingerprint"]
    assert c["init_only"]["init_fingerprint"] == c["both"]["init_fingerprint"]
    assert c["baseline"]["init_fingerprint"] != c["init_only"]["init_fingerprint"]
    assert len({c[name]["final_fingerprint"] for name in ta.CELL_NAMES}) == 4
    for name in ta.CELL_NAMES:
        assert c[name]["avg_sample_count"] == ta.AVG_COUNT
        assert c[name]["final_fingerprint"] == ref["cells"][name]["final_fingerprint"]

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

    for name in ta.CELL_NAMES:
        ref_d = np.asarray(ref["pred_sq_dists"][name], dtype=np.float64)
        ref_ch = order[rows, ref_d[rows[:, None], order].argmin(1)]
        t_d = np.asarray(rec["pred_sq_dists"][name]["terminal"], dtype=np.float64)
        a_d = np.asarray(rec["pred_sq_dists"][name]["averaged"], dtype=np.float64)
        t_ch = order[rows, t_d[rows[:, None], order].argmin(1)]
        a_ch = order[rows, a_d[rows[:, None], order].argmin(1)]
        np.testing.assert_array_equal(t_ch, ref_ch)
        t_ok = expected[rows, t_ch] <= 0.10 ** 2
        a_ok = expected[rows, a_ch] <= 0.10 ** 2
        cs = summary["cells"][name]
        assert int(t_ok.sum()) == cs["terminal"]["success_count"]
        assert int(a_ok.sum()) == cs["averaged"]["success_count"]
        assert int((a_ch == t_ch).sum()) == cs["agreement_count"]
        assert int((~t_ok & a_ok).sum()) == cs["repaired"]
        assert int((t_ok & ~a_ok).sum()) == cs["newly_broken"]

        assert c[name]["avg_sample_count"] == 200
        if name == "baseline":
            assert t_ok.sum() == 447 and a_ok.sum() >= 473
        else:
            assert t_ok.sum() - a_ok.sum() <= 5
    assert summary["verdict"] == "PASS"

    # Tampered reference fingerprint rejected
    payload["reference_verification"]["reference_final_fingerprints"]["baseline"] = "0" * 64
    with pytest.raises(ValueError, match="against J197"):
        ta.evaluate_payload(payload)

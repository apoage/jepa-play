"""CPU-only unit tests for J196 clean-gap."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from unittest import mock

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import clean_gap as cg
from experiments import role_binding as rb


def _make_valid_payload() -> dict:
    hp = np.repeat(np.arange(rb.NUM_PLANS, dtype=np.int32), rb.TEST_PER_PLAN).tolist()
    co = [list(range(rb.NUM_PLANS)) for _ in range(rb.TEST_TOTAL)]
    true_sq = np.full((rb.TEST_TOTAL, rb.NUM_PLANS), 1.0, dtype=np.float64)
    for i, p in enumerate(hp):
        true_sq[i, p] = 0.0

    # Primary misses 63 queries: indices 0..62
    bad_sq = np.full((rb.TEST_TOTAL, rb.NUM_PLANS), 1.0, dtype=np.float64)
    for i, p in enumerate(hp):
        bad_sq[i, p] = 0.0
    for i in range(63):
        bad_sq[i, hp[i]] = 1.0
        bad_sq[i, (hp[i] + 1) % rb.NUM_PLANS] = 0.0

    # clean_clean misses 55 of those 63 queries (0..54) -> persists (<461 and >=51/63)
    cc_sq = true_sq.copy()
    for i in range(55):
        cc_sq[i, hp[i]] = 1.0
        cc_sq[i, (hp[i] + 1) % rb.NUM_PLANS] = 0.0

    fp = "a" * 64
    emb_fp = "b" * 64
    rec = {
        "seed": cg.SEED,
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
        "binding": {
            "truth_offset": rb.truth_offset_for_seed(cg.SEED),
            "chosen_offset": rb.truth_offset_for_seed(cg.SEED),
            "offset_correct": True,
            "train_mse_offset_minus1": 0.01,
            "train_mse_offset_plus1": 0.001,
            "chosen_vocab_size": rb.EXPECTED_ROLE_KEYS,
            "expected_role_keys": rb.EXPECTED_ROLE_KEYS,
            "chosen_embed_param_count": rb.EXPECTED_ROLE_KEYS * rb.STATE_DIM,
            "chosen_embedding_fingerprint": emb_fp,
            "missing_primary_tokens": 0,
            "held_out_order_seen_in_train": 0,
        },
        "planner": {
            "trainable_param_count": rb.TRAINABLE_PARAM_COUNT,
            "init_fingerprint": "0" * 64,
            "final_fingerprint": fp,
            "arm_fingerprints": {name: fp for name in cg.EVAL_ARMS},
            "losses": {
                "final_train_mse": 0.01,
                "mean_last_50_train_mse": 0.01,
                "all_losses_finite": True,
            },
        },
        "hidden_plans": hp,
        "candidate_order": co,
        "true_sq_dists": true_sq.tolist(),
        "pred_sq_dists": {
            "word_word": bad_sq.tolist(),
            "clean_word": bad_sq.tolist(),
            "word_clean": bad_sq.tolist(),
            "clean_clean": cc_sq.tolist(),
        },
    }
    ref_ver = {
        "matched": True,
        "checks": {
            "final_planner_fingerprint_match": True,
            "chosen_embedding_fingerprint_match": True,
            "split_passed": True,
            "true_sq_dists_exact": True,
            "hidden_plans_exact": True,
            "candidate_order_exact": True,
            "primary_choices_exact": True,
        },
        "mismatches": [],
        "reference_final_planner_fingerprint": fp,
        "reference_chosen_embedding_fingerprint": emb_fp,
    }
    return {
        "experiment": cg.EXPERIMENT_NAME,
        "config": cg.protocol_config(),
        "record": rec,
        "reference_verification": ref_ver,
    }


def test_2x2_wiring_with_sentinels():
    def fake_fit_arm(init_model, tr_z, tr_actions, batch_key, arm):
        losses = np.linspace(1.0, 0.1, rb.TRAIN_STEPS, dtype=np.float32)
        v = jnp.zeros((2 * rb.STATE_DIM,), dtype=jnp.float32)
        return init_model, v, losses, rb.TRAINABLE_PARAM_COUNT

    seen_calls = []

    def fake_predict(model, v, starts, arm):
        arr = np.asarray(starts)
        seen_calls.append(arr.shape)
        return jnp.broadcast_to(arr[:, None, :], (arr.shape[0], rb.NUM_PLANS, rb.STATE_DIM))

    enc_values = iter([10.0, 12.0])

    def fake_encode(strings, *args):
        return np.full((len(strings), rb.STATE_DIM), next(enc_values), dtype=np.float32), 0

    with (
        mock.patch.object(rb, "encode_role_descriptions", side_effect=fake_encode),
        mock.patch.object(cg.j185, "_fit_arm", side_effect=fake_fit_arm),
        mock.patch.object(cg.j185, "predict_all_plans", side_effect=fake_predict),
    ):
        rec = cg._reconstruct_and_predict(cg.SEED)

    for arm, low, high in (("clean_clean", 0, 9), ("word_clean", 6000, 6800),
                           ("clean_word", 8800, 9600)):
        values = np.asarray(rec["pred_sq_dists"][arm])
        assert values.min() >= low and values.max() <= high
    assert len(seen_calls) == 4
    assert all(shape == (rb.TEST_TOTAL, rb.STATE_DIM) for shape in seen_calls)
    assert set(rec["pred_sq_dists"].keys()) == set(cg.EVAL_ARMS)
    # word_word has constant sentinels 10.0 and 12.0 -> sq dist = 64 * 4 = 256.0
    assert np.all(np.asarray(rec["pred_sq_dists"]["word_word"]) == 256.0)


def test_replay_mismatch_reports_inconclusive():
    payload = _make_valid_payload()
    payload["reference_verification"]["checks"]["final_planner_fingerprint_match"] = False
    payload["reference_verification"]["mismatches"] = ["final_planner_fingerprint_match"]
    payload["reference_verification"]["matched"] = False

    summary = cg.evaluate_payload(payload, reference_path=None)
    assert summary["verdict"] == "INCONCLUSIVE"
    assert summary["persists"] is False


def test_gate_replay_and_mutation_rejection():
    payload = _make_valid_payload()
    summary = cg.evaluate_payload(payload, reference_path=None)
    assert summary["verdict"] == "PERSISTS"
    assert summary["persists"] is True
    assert summary["clean_clean_shared_misses"] == 55
    assert summary["repaired_only_by_joint_change_count"] == 8

    # Tampered summary rejected
    bad = copy.deepcopy(payload)
    bad["summary"] = copy.deepcopy(summary)
    bad["summary"]["verdict"] = "NO_PERSISTENCE"
    with pytest.raises(ValueError, match="inconsistent summary"):
        cg.evaluate_payload(bad, reference_path=None)

    # Fingerprint drift rejected
    bad = copy.deepcopy(payload)
    bad["record"]["planner"]["arm_fingerprints"]["clean_clean"] = "f" * 64
    with pytest.raises(ValueError, match="fingerprint drift"):
        cg.evaluate_payload(bad, reference_path=None)

    # Bad candidate order rejected
    bad = copy.deepcopy(payload)
    bad["record"]["candidate_order"][0][0] = 1
    with pytest.raises(ValueError, match="permutation"):
        cg.evaluate_payload(bad, reference_path=None)

    # Non-zero oracle distance rejected
    bad = copy.deepcopy(payload)
    bad["record"]["true_sq_dists"][0][0] = 0.5
    with pytest.raises(ValueError, match="exact goal"):
        cg.evaluate_payload(bad, reference_path=None)

    # Inconsistent reference_verification.matched rejected
    bad = copy.deepcopy(payload)
    bad["reference_verification"]["checks"]["hidden_plans_exact"] = False
    with pytest.raises(ValueError, match="inconsistent reference_verification"):
        cg.evaluate_payload(bad, reference_path=None)


@pytest.mark.parametrize("suffix", ["", "-repeat"])
def test_real_saved_file_replay(suffix):
    path = Path(__file__).resolve().parents[1] / f"notes/results/clean-gap{suffix}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    summary = cg.evaluate_payload(payload)
    assert summary == payload["summary"]

    rec = payload["record"]
    rows = np.arange(rb.TEST_TOTAL)
    hidden = np.asarray(rec["hidden_plans"], dtype=np.int32)
    order = np.asarray(rec["candidate_order"], dtype=np.int32)
    truth = np.asarray(rec["true_sq_dists"], dtype=np.float64)

    ref = json.loads(path.with_name("role-binding.json").read_text())["seeds"][2]
    assert ref["seed"] == 216
    assert rec["planner"]["final_fingerprint"] == ref["planner"]["final_fingerprint"]
    assert rec["binding"]["chosen_embedding_fingerprint"] == ref["binding"]["chosen_embedding_fingerprint"]
    assert rec["split_check"] == ref["split_check"]
    rng = np.random.default_rng(216003)
    x, y = rng.uniform(0, 2*np.pi, size=(2, 512, 1))
    ids = np.repeat(np.arange(16), 32)
    rng.shuffle(ids)
    np.testing.assert_array_equal(hidden, ids)
    rng = np.random.default_rng(216008)
    np.testing.assert_array_equal(order, [rng.permutation(16) for _ in rows])
    for shift in (3, 2, 1, 0):
        a = (2 * ((np.arange(16) >> shift) & 1) - 1).astype(np.float32)
        x, y = (x + .65 + .35*np.sin(y) + .4*a,
                y + .45 + .30*np.cos(x) - .3*a)
    q = np.linalg.qr(np.random.default_rng(216001).normal(size=(64, 4)))[0]
    xy = np.stack([np.sin(x), np.cos(x), np.sin(y), np.cos(y)], axis=-1)
    ends = (xy @ q.T).astype(np.float32).astype(float)
    expected = ((ends - ends[rows, ids][:, None])**2).sum(-1)
    np.testing.assert_allclose(truth, expected, atol=5.1e-9, rtol=0)
    original = np.asarray(ref["pred_sq_dists"]["selected_primary"])
    original_choices = order[rows, original[rows[:, None], order].argmin(1)]
    ok_map = {}
    for arm, scores in dict(rec["pred_sq_dists"], oracle=truth).items():
        d = np.asarray(scores, dtype=np.float64)
        ch = order[rows, d[rows[:, None], order].argmin(1)]
        if arm == "word_word":
            np.testing.assert_array_equal(ch, original_choices)
        ok = expected[rows, ch] <= 0.10 ** 2
        ok_map[arm] = ok
        assert int(ok.sum()) == summary["arms"][arm]["success_count"]
        tied = (d == d.min(axis=1, keepdims=True)).sum(axis=1) > 1
        assert int(tied.sum()) == summary["arms"][arm]["ties"]

    assert ok_map["oracle"].all()
    pri_miss = ~ok_map["word_word"]
    assert int(pri_miss.sum()) == summary["primary_misses"]
    assert int((pri_miss & ~ok_map["clean_clean"]).sum()) == summary["clean_clean_shared_misses"]

    assert pri_miss.sum() == 63
    assert ok_map["clean_clean"].sum() < 461
    assert (pri_miss & ~ok_map["clean_clean"]).sum() >= 51
    joint = pri_miss & ok_map["clean_clean"] & ~ok_map["clean_word"] & ~ok_map["word_clean"]
    assert np.flatnonzero(joint).tolist() == summary["repaired_only_by_joint_change_indices"]
    assert summary["verdict"] == "PERSISTS"
    payload["reference_verification"]["reference_final_planner_fingerprint"] = "0"*64
    with pytest.raises(ValueError, match="against J195"):
        cg.evaluate_payload(payload)

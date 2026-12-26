"""CPU-only unit tests for J195 role binding."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import role_binding as rb


def _make_synthetic_dataset(seed: int, n_rows: int = 256):
    rng = np.random.default_rng(seed)
    marker_first = seed % 2 == 0
    truth_offset = rb.truth_offset_for_seed(seed)

    # Distinct linear embeddings per role-value pair so true offset reconstructs exactly
    w_dax = rng.normal(size=(rb.N_BINS, rb.STATE_DIM))
    w_wug = rng.normal(size=(rb.N_BINS, rb.STATE_DIM))

    descs = []
    zs = np.zeros((n_rows, rb.STATE_DIM), dtype=np.float64)
    for i in range(n_rows):
        bx = int(rng.integers(0, rb.N_BINS))
        by = int(rng.integers(0, rb.N_BINS))
        if i % 2 == 0:
            order = rb.TRAIN_SIX_ORDERS[int(rng.integers(0, len(rb.TRAIN_SIX_ORDERS)))]
            filler = int(rng.integers(0, rb.N_BINS))
        else:
            order = rb.TRAIN_FOUR_ORDERS[int(rng.integers(0, len(rb.TRAIN_FOUR_ORDERS)))]
            filler = None
        descs.append(rb.render_state_string(bx, by, order, marker_first, filler))
        zs[i] = w_dax[bx] + w_wug[by]
    return descs, zs, truth_offset


def test_both_directions_training_only_selection():
    for seed in (214, 215):
        descs, zs, truth_offset = _make_synthetic_dataset(seed, n_rows=400)
        res = rb.fit_offset_candidates(descs, zs, ridge_lambda=1e-6)
        assert res["chosen_offset"] == truth_offset
        assert res["opposite_offset"] == -truth_offset
        assert res["fits"][truth_offset]["train_mse"] < res["fits"][-truth_offset]["train_mse"]


def test_held_out_order_isolation():
    assert rb.PRIMARY_ORDER not in rb.TRAIN_SIX_ORDERS
    assert len(rb.TRAIN_SIX_ORDERS) == 5
    assert len(set(rb.TRAIN_SIX_ORDERS)) == 5
    assert rb.REORDERED_ORDER in rb.TRAIN_SIX_ORDERS


def test_filler_and_marker_interventions():
    s_pri = rb.render_state_string(10, 20, rb.PRIMARY_ORDER, marker_first=True, filler_bin=77)
    s_red = rb.render_state_string(10, 20, rb.PRIMARY_ORDER, marker_first=True, filler_bin=200)
    s_reo = rb.render_state_string(10, 20, rb.REORDERED_ORDER, marker_first=True, filler_bin=77)
    s_swp = rb.swap_role_markers(s_pri)

    # Role pair extraction ignores zup and filler, invariant to clause reordering
    pairs_pri = sorted(rb.extract_role_value_pairs(s_pri, offset=1))
    pairs_red = sorted(rb.extract_role_value_pairs(s_red, offset=1))
    pairs_reo = sorted(rb.extract_role_value_pairs(s_reo, offset=1))
    assert pairs_pri == [("dax", "v010"), ("wug", "v020")]
    assert pairs_red == pairs_pri
    assert pairs_reo == pairs_pri

    # Swapping role markers exchanges only dax and wug
    assert sorted(rb.extract_role_value_pairs(s_swp, offset=1)) == [("dax", "v020"), ("wug", "v010")]
    assert "zup v077" in s_swp

    # Bag counts include the filler token
    x_bag, vocab_bag = rb.build_bag_value_counts([s_pri])
    assert vocab_bag.keys() == {"v010", "v020", "v077"}
    assert np.sum(x_bag) == 3.0


def test_odd_seed_extraction_and_tie_break():
    s_odd = rb.render_state_string(5, 9, rb.PRIMARY_ORDER, marker_first=False, filler_bin=33)
    assert sorted(rb.extract_role_value_pairs(s_odd, offset=-1)) == [("dax", "v005"), ("wug", "v009")]

    # Tie-break chooses -1 when MSEs are equal
    descs = ["dax v001 wug v002", "wug v002 dax v001"]
    zs = np.zeros((2, rb.STATE_DIM), dtype=np.float64)
    res = rb.fit_offset_candidates(descs, zs, ridge_lambda=1e-3)
    assert res["chosen_offset"] == -1


def test_word_only_arm_wiring_mocked():
    # Mock j185._fit_arm and j185.predict_all_plans to verify word-only arm wiring without training
    def fake_fit_arm(init_model, tr_z, tr_actions, batch_key, arm):
        losses = np.linspace(1.0, 0.1, rb.TRAIN_STEPS, dtype=np.float32)
        v = jnp.zeros((2 * rb.STATE_DIM,), dtype=jnp.float32)
        return init_model, v, losses, rb.TRAINABLE_PARAM_COUNT

    seen_calls = []

    def fake_predict(model, v, starts, arm):
        arr = np.asarray(starts)
        seen_calls.append(arr.shape)
        return jnp.broadcast_to(arr[:, None, :], (arr.shape[0], rb.NUM_PLANS, rb.STATE_DIM))

    values = iter([10, 11, 10, 11, 10, 11, 20, 22, 30, 33, 14])

    def sentinel(strings, *args):
        return np.full((len(strings), 64), next(values), dtype=np.float32), 0

    with (
        mock.patch.object(rb, "encode_role_descriptions", side_effect=sentinel),
        mock.patch.object(rb, "encode_bag_descriptions", side_effect=sentinel),
        mock.patch.object(rb.j185, "_fit_arm", side_effect=fake_fit_arm),
        mock.patch.object(rb.j185, "predict_all_plans", side_effect=fake_predict),
    ):
        rec = rb.run_seed(214)

    for arm, delta in zip(rb.EVAL_ARMS, (1, 1, 1, 2, 3, 4), strict=True):
        assert np.all(np.asarray(rec["pred_sq_dists"][arm]) == 64 * delta**2)
    assert len(seen_calls) == len(rb.EVAL_ARMS)
    assert all(shape == (rb.TEST_TOTAL, rb.STATE_DIM) for shape in seen_calls)
    assert rec["binding"]["held_out_order_seen_in_train"] == 0
    assert set(rec["pred_sq_dists"].keys()) == set(rb.EVAL_ARMS)
    assert set(rec["planner"]["arm_fingerprints"].keys()) == set(rb.EVAL_ARMS)


def _make_valid_seed_record(seed: int = 214, fp_char: str = "a") -> dict:
    hp = np.repeat(np.arange(rb.NUM_PLANS, dtype=np.int32), rb.TEST_PER_PLAN).tolist()
    co = [list(range(rb.NUM_PLANS)) for _ in range(rb.TEST_TOTAL)]
    true_sq = np.full((rb.TEST_TOTAL, rb.NUM_PLANS), 1.0, dtype=np.float64)
    for i, p in enumerate(hp):
        true_sq[i, p] = 0.0

    # Good arm matches oracle; controls pick a wrong plan (dist = 1.0)
    bad_sq = np.full((rb.TEST_TOTAL, rb.NUM_PLANS), 1.0, dtype=np.float64)
    for i, p in enumerate(hp):
        bad_sq[i, (p + 1) % rb.NUM_PLANS] = 0.0

    fp = fp_char * 64
    truth = rb.truth_offset_for_seed(seed)
    return {
        "seed": seed,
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
            "truth_offset": truth,
            "chosen_offset": truth,
            "opposite_offset": -truth,
            "offset_correct": True,
            "train_mse_offset_minus1": 0.01 if truth == 1 else 0.001,
            "train_mse_offset_plus1": 0.001 if truth == 1 else 0.01,
            "train_mse_bag": 0.05,
            "chosen_vocab_size": rb.EXPECTED_ROLE_KEYS,
            "opposite_vocab_size": rb.EXPECTED_ROLE_KEYS,
            "bag_vocab_size": rb.N_BINS,
            "expected_role_keys": rb.EXPECTED_ROLE_KEYS,
            "chosen_embed_param_count": rb.EXPECTED_ROLE_KEYS * rb.STATE_DIM,
            "opposite_embed_param_count": rb.EXPECTED_ROLE_KEYS * rb.STATE_DIM,
            "bag_embed_param_count": rb.N_BINS * rb.STATE_DIM,
            "chosen_embedding_fingerprint": "1" * 64,
            "opposite_embedding_fingerprint": "2" * 64,
            "bag_embedding_fingerprint": "3" * 64,
            "missing_selected_tokens": 0,
            "missing_opposite_tokens": 0,
            "missing_bag_tokens": 0,
            "all_role_keys_covered": True,
            "held_out_order_seen_in_train": 0,
            "train_six_order_counts": {",".join(o): 512 for o in rb.TRAIN_SIX_ORDERS},
        },
        "planner": {
            "trainable_param_count": rb.TRAINABLE_PARAM_COUNT,
            "init_fingerprint": "0" * 64,
            "final_fingerprint": fp,
            "arm_fingerprints": {name: fp for name in rb.EVAL_ARMS},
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
            "selected_primary": true_sq.tolist(),
            "selected_reordered": true_sq.tolist(),
            "selected_redrawn": true_sq.tolist(),
            "opposite_primary": bad_sq.tolist(),
            "bag_primary": bad_sq.tolist(),
            "swapped_goal_primary": bad_sq.tolist(),
        },
    }


def test_gate_replay_and_mutation_rejection():
    payload = {
        "experiment": rb.EXPERIMENT_NAME,
        "config": rb.protocol_config(),
        "seeds": [_make_valid_seed_record(214, "a"), _make_valid_seed_record(215, "b"), _make_valid_seed_record(216, "c")],
    }
    replay = rb.evaluate_payload(payload)
    assert replay["passed"] is True
    assert replay["distinct_planners"] is True

    # Tampered summary rejected
    bad = copy.deepcopy(payload)
    bad["summary"] = {"passed": False, "distinct_planners": True}
    with pytest.raises(ValueError, match="summary.passed"):
        rb.evaluate_payload(bad)

    # Held-out order leak rejected
    bad = copy.deepcopy(payload)
    bad["seeds"][0]["binding"]["held_out_order_seen_in_train"] = 1
    with pytest.raises(ValueError, match="leaked"):
        rb.evaluate_payload(bad)

    # Fingerprint drift rejected
    bad = copy.deepcopy(payload)
    bad["seeds"][0]["planner"]["arm_fingerprints"]["bag_primary"] = "f" * 64
    with pytest.raises(ValueError, match="fingerprint drift"):
        rb.evaluate_payload(bad)

    # Unbalanced hidden plans rejected
    bad = copy.deepcopy(payload)
    bad["seeds"][0]["hidden_plans"][0] = 1
    with pytest.raises(ValueError, match="unbalanced hidden plan"):
        rb.evaluate_payload(bad)

    # Bad candidate_order rejected
    bad = copy.deepcopy(payload)
    bad["seeds"][0]["candidate_order"][0][0] = 1
    with pytest.raises(ValueError, match="permutation"):
        rb.evaluate_payload(bad)

    # Non-zero oracle distance rejected
    bad = copy.deepcopy(payload)
    bad["seeds"][0]["true_sq_dists"][0][0] = 0.5
    with pytest.raises(ValueError, match="exact goal"):
        rb.evaluate_payload(bad)


@pytest.mark.parametrize("suffix", ["", "-repeat"])
def test_real_replay(suffix):
    path = Path(__file__).resolve().parents[1] / "notes/results" / f"role-binding{suffix}.json"
    payload = json.loads(path.read_text())
    assert rb.evaluate_payload(payload) == payload["summary"]
    rows = np.arange(512)
    for seed, rec, report in zip((214, 215, 216), payload["seeds"],
                                  payload["summary"]["per_seed"], strict=True):
        rng = np.random.default_rng(seed * 1000 + 3)
        x, y = rng.uniform(0, 2*np.pi, size=(2, 512, 1))
        hidden = np.repeat(np.arange(16), 32)
        rng.shuffle(hidden)
        np.testing.assert_array_equal(hidden, rec["hidden_plans"])
        for shift in (3, 2, 1, 0):
            a = (2 * ((np.arange(16) >> shift) & 1) - 1).astype(np.float32)
            x, y = (x + .65 + .35*np.sin(y) + .4*a,
                    y + .45 + .30*np.cos(x) - .3*a)
        q = np.linalg.qr(np.random.default_rng(seed*1000+1).normal(size=(64, 4)))[0]
        xy = np.stack([np.sin(x), np.cos(x), np.sin(y), np.cos(y)], axis=-1)
        ends = (xy @ q.T).astype(np.float32).astype(float)
        truth = ((ends - ends[rows, hidden][:, None])**2).sum(-1)
        np.testing.assert_allclose(truth, rec["true_sq_dists"], atol=5.1e-9, rtol=0)
        rng = np.random.default_rng(seed*1000+8)
        order = np.array([rng.permutation(16) for _ in rows])
        np.testing.assert_array_equal(order, rec["candidate_order"])
        choices, ok = {}, {}
        for arm, scores in dict(rec["pred_sq_dists"], oracle=truth).items():
            d = np.asarray(scores)
            choices[arm] = order[rows, d[rows[:, None], order].argmin(1)]
            ok[arm] = truth[rows, choices[arm]] <= .1**2
            assert ok[arm].sum() == report["arms"][arm]["success_count"]
            tied = (d == d.min(axis=1, keepdims=True)).sum(axis=1) > 1
            assert tied.sum() == report["arms"][arm]["ties"]
        primary = ok["selected_primary"]
        assert ok["oracle"].all()
        for arm in ("selected_reordered", "selected_redrawn"):
            np.testing.assert_array_equal(choices[arm], choices["selected_primary"])
        for arm in ("opposite_primary", "bag_primary", "swapped_goal_primary"):
            assert primary.sum() - ok[arm].sum() >= .20 * 512
            assert report["paired_vs_controls"][arm] == {
                "wins": int((primary & ~ok[arm]).sum()), "losses": int((~primary & ok[arm]).sum())}
        b = rec["binding"]
        assert b["chosen_offset"] == (1 if seed % 2 == 0 else -1)
        assert b["chosen_vocab_size"] == 512 and rec["split_check"]["passed"]
        assert report["passed"] == (primary.mean() >= .90)
    payload["summary"]["per_seed"][0]["passed"] = False
    with pytest.raises(ValueError, match="summary.per_seed"):
        rb.evaluate_payload(payload)


@pytest.mark.parametrize("arm", ["bag", "opposite"])
def test_control_metadata(arm):
    for field, value in [(f"{arm}_vocab_size", 0), (f"{arm}_embed_param_count", 1),
                         (f"missing_{arm}_tokens", -1), (f"missing_{arm}_tokens", 10000)]:
        row = _make_valid_seed_record()
        del row["binding"][field]
        with pytest.raises(ValueError, match=field):
            rb.evaluate_seed_record(row)
        row["binding"][field] = value
        with pytest.raises(ValueError, match=field):
            rb.evaluate_seed_record(row)

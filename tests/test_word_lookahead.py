"""CPU-only unit tests and independent replay verification for J193."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import action_plans as j183
from experiments import word_lookahead as j193

ROOT = Path(__file__).resolve().parent.parent
RESULTS_JSON = ROOT / "notes" / "results" / "word-lookahead.json"
TWO_PI = 2.0 * np.pi


def _independent_select(sq_dists: np.ndarray, cand_order: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = sq_dists.shape[0]
    choices = np.empty(n, dtype=np.int32)
    ties = np.empty(n, dtype=bool)
    for i in range(n):
        order = cand_order[i]
        ordered = sq_dists[i, order]
        best = float(np.min(ordered))
        ties[i] = int(np.sum(ordered == best)) > 1
        choices[i] = int(order[int(np.argmin(ordered))])
    return choices, ties


def test_single_depth_exact_permutation_ties() -> None:
    rng = np.random.default_rng(7)
    starts = rng.standard_normal((8, j193.STATE_DIM)).astype(np.float32)

    # Nonlinear fake action_step that depends only on (z, a)
    def fake_action_step(model, v, z, a, arm):
        return z + jnp.tanh(z * a + 0.1 * a)

    with patch.object(j193.j185, "action_step", side_effect=fake_action_step):
        preds = j193.predict_single_depth_plans(None, None, starts, "gain")

    assert preds.shape == (8, 16, j193.STATE_DIM)
    # Group plans by action count; all permutations must be bit-for-bit identical
    counts = [int(np.sum(j183.ALL_PLANS[p] == 1.0)) for p in range(16)]
    for c in set(counts):
        group = [p for p in range(16) if counts[p] == c]
        ref = preds[:, group[0], :]
        for p in group[1:]:
            np.testing.assert_array_equal(preds[:, p, :], ref)


def test_direct_rbf_train_only_fit() -> None:
    rng = np.random.default_rng(11)
    n_tr = 32
    d = j193.STATE_DIM
    tr_s = rng.standard_normal((n_tr, d)).astype(np.float32)
    tr_g = rng.standard_normal((n_tr, d)).astype(np.float32)
    tr_y = np.arange(n_tr, dtype=np.int32) % 16

    scores, stats = j193.fit_and_score_direct_rbf(tr_s, tr_g, tr_y, tr_s[:4], tr_g[:4])
    assert scores.shape == (4, 16)
    assert np.all(np.isfinite(scores))
    # On training points with small ridge, top-1 should recover training labels
    np.testing.assert_array_equal(np.argmax(scores, axis=1), tr_y[:4])
    assert stats["train_sequences"] == n_tr
    assert stats["feature_dim"] == 2 * d
    assert stats["support_feature_count"] == n_tr * 2 * d
    assert stats["dual_weight_count"] == n_tr * 16


def test_real_word_only_arm_wiring_with_sentinels_and_mocked_training() -> None:
    four_calls: list[np.ndarray] = []
    sd_calls: list[np.ndarray] = []
    greedy_calls: list[tuple[np.ndarray, np.ndarray]] = []
    rbf_calls: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    def fake_fit_arm(init_model, tr_z, tr_actions, batch_key, arm):
        losses = jnp.full((4,), 0.25, dtype=jnp.float32)
        v = jnp.zeros((2 * j193.STATE_DIM,), dtype=jnp.float32)
        return init_model, v, losses, j193.TRAINABLE_PARAM_COUNT

    def fake_predict_all_plans(model, v, starts, arm):
        s = np.asarray(starts, dtype=np.float32)
        four_calls.append(s)
        return jnp.broadcast_to(jnp.asarray(s)[:, None, :], (s.shape[0], 16, j193.STATE_DIM))

    def fake_single_depth(model, v, starts, arm):
        s = np.asarray(starts, dtype=np.float64)
        sd_calls.append(s)
        return np.broadcast_to(s[:, None, :], (s.shape[0], 16, j193.STATE_DIM))

    def fake_greedy(model, v, starts, goals, arm):
        greedy_calls.append((np.asarray(starts), np.asarray(goals)))
        return jnp.zeros((starts.shape[0],), dtype=jnp.int32), jnp.zeros((starts.shape[0],), dtype=jnp.int32)

    def fake_rbf(tr_s, tr_g, tr_y, te_s, te_g, ridge_lambda):
        rbf_calls.append((tr_s, tr_g, te_s, te_g))
        return np.zeros((te_s.shape[0], 16), dtype=np.float64), {
            "train_sequences": int(len(tr_y)),
            "feature_dim": 2 * j193.STATE_DIM,
            "support_feature_count": int(len(tr_y) * 2 * j193.STATE_DIM),
            "dual_weight_count": int(len(tr_y) * 16),
            "total_stored_floats": int(len(tr_y) * (2 * j193.STATE_DIM + 16)),
            "median_offdiag_sq_dist": 1.0,
            "ridge_lambda": float(ridge_lambda),
            "extra_supervision": "mock",
        }

    enc_values = [1.0, 2.0, 10.0, 11.0]
    enc_idx = {"i": 0}

    def sentinel(descs, w, vocab):
        val = enc_values[enc_idx["i"]]
        enc_idx["i"] += 1
        return np.full((len(descs), j193.STATE_DIM), val, dtype=np.float32), 0

    with (
        patch.object(j193.j192, "encode_descriptions", side_effect=sentinel),
        patch.object(j193.j185, "_fit_arm", side_effect=fake_fit_arm),
        patch.object(j193.j185, "predict_all_plans", side_effect=fake_predict_all_plans),
        patch.object(j193, "predict_single_depth_plans", side_effect=fake_single_depth),
        patch.object(j193.j185, "greedy_rollout_batch", side_effect=fake_greedy),
        patch.object(j193, "fit_and_score_direct_rbf", side_effect=fake_rbf),
    ):
        rec = j193.run_seed(211)

    for distances in rec["pred_sq_dists"].values():
        assert np.all(np.asarray(distances) == 64.0)
    # Every non-oracle arm received word-encoded sentinels (10 for starts, 11 for goals)
    assert len(four_calls) == 1 and np.all(four_calls[0] == 10.0)
    assert len(sd_calls) == 1 and np.all(sd_calls[0] == 10.0)
    assert len(greedy_calls) == 1
    assert np.all(greedy_calls[0][0] == 10.0) and np.all(greedy_calls[0][1] == 11.0)
    assert len(rbf_calls) == 1
    assert np.all(rbf_calls[0][0] == 1.0) and np.all(rbf_calls[0][1] == 2.0)
    assert np.all(rbf_calls[0][2] == 10.0) and np.all(rbf_calls[0][3] == 11.0)
    assert rec["planner"]["trainable_param_count"] == j193.TRAINABLE_PARAM_COUNT


@pytest.mark.parametrize("suffix", ["", "-repeat"])
def test_saved_results_independent_replay(suffix) -> None:
    RESULTS_JSON = ROOT / "notes" / "results" / f"word-lookahead{suffix}.json"
    payload = json.loads(RESULTS_JSON.read_text())

    assert payload["experiment"] == "J193-word-lookahead"
    assert payload["config"]["seeds"] == [211, 212, 213]
    assert len(payload["seeds"]) == 3

    summary = j193.summarize_and_gate(payload)
    tol_sq = float(payload["config"]["endpoint_tol"]) ** 2
    idx = np.arange(512)

    for rec, sr in zip(payload["seeds"], summary["per_seed"], strict=True):
        seed = rec["seed"]
        tr_rng = np.random.default_rng(seed * 1000 + 2)
        tr_x0 = tr_rng.uniform(0.0, TWO_PI, size=1024)
        tr_y0 = tr_rng.uniform(0.0, TWO_PI, size=1024)
        tr_plan_ids = np.repeat(np.arange(16, dtype=np.int32), 64)
        tr_rng.shuffle(tr_plan_ids)

        def simulate(x, y, ids):
            frames = [(x, y)]
            for shift in (3, 2, 1, 0):
                a = (2 * ((ids >> shift) & 1) - 1).astype(np.float32)
                x, y = (x + 0.65 + 0.35 * np.sin(y) + 0.4 * a,
                        y + 0.45 + 0.30 * np.cos(x) - 0.3 * a)
                frames.append((x, y))
            return frames

        def pairs(x, y):
            return list(zip(*(np.floor(v % TWO_PI * 256 / TWO_PI).astype(int)
                              for v in (x, y)), strict=True))

        tr_pair_set = set()
        for x, y in simulate(tr_x0, tr_y0, tr_plan_ids):
            tr_pair_set.update(pairs(x, y))

        te_rng = np.random.default_rng(seed * 1000 + 3)
        te_x0 = te_rng.uniform(0.0, TWO_PI, size=512)
        te_y0 = te_rng.uniform(0.0, TWO_PI, size=512)
        hidden = np.repeat(np.arange(16, dtype=np.int32), 32)
        te_rng.shuffle(hidden)
        np.testing.assert_array_equal(hidden, rec["hidden_plans"])

        ex, ey = simulate(te_x0[:, None], te_y0[:, None], np.arange(16))[-1]
        starts = pairs(te_x0, te_y0)
        goals = pairs(ex[idx, hidden], ey[idx, hidden])
        expected_novel = [s not in tr_pair_set and g not in tr_pair_set
                          for s, g in zip(starts, goals, strict=True)]
        assert rec["novel_mask"] == expected_novel

        # Independent true simulator squared distances
        q = np.linalg.qr(np.random.default_rng(seed * 1000 + 1).standard_normal((64, 4)))[0]
        xy = np.stack([np.sin(ex), np.cos(ex), np.sin(ey), np.cos(ey)], axis=-1)
        endpoints = (xy @ q.T).astype(np.float32).astype(np.float64)
        truth = ((endpoints - endpoints[idx, hidden][:, None]) ** 2).sum(axis=-1)
        np.testing.assert_allclose(truth, rec["true_sq_dists"], rtol=0, atol=5.1e-9)

        co = np.asarray(rec["candidate_order"], dtype=np.int32)
        order_rng = np.random.default_rng(seed * 1000 + 8)
        np.testing.assert_array_equal(co, [order_rng.permutation(16) for _ in idx])

        true_sq = np.asarray(rec["true_sq_dists"], dtype=np.float64)
        choices = {"greedy": np.asarray(rec["greedy_choices"])}
        for m in ("four_step", "single_depth"):
            ch, tied = _independent_select(np.asarray(rec["pred_sq_dists"][m], dtype=np.float64), co)
            choices[m] = ch
            assert int(np.sum(true_sq[idx, ch] <= tol_sq)) == sr["methods"][m]["success_count"]
            assert int(np.sum(tied)) == sr["methods"][m]["ties"]
            assert int(np.sum((truth[idx, ch] <= tol_sq)[expected_novel])) == sr["novel_methods"][m]["success_count"]

        d_ch, d_tied = _independent_select(-np.asarray(rec["direct_scores"], dtype=np.float64), co)
        assert int(np.sum(true_sq[idx, d_ch] <= tol_sq)) == sr["methods"]["direct_rbf"]["success_count"]
        assert int(np.sum(d_tied)) == sr["methods"]["direct_rbf"]["ties"]
        choices["direct_rbf"] = d_ch
        assert sum(expected_novel) >= 350
        assert rec["split_check"]["passed"] and rec["diagnostics"]["all_words_covered"]
        assert np.all(truth.min(axis=1) == 0)
        for key, mask in (("methods", np.ones(512, bool)), ("novel_methods", expected_novel)):
            counts = {m: int((truth[idx, ch][mask] <= 0.1**2).sum())
                      for m, ch in choices.items()}
            for m, count in counts.items():
                assert sr[key][m]["success_count"] == count
            assert counts["four_step"] >= .90 * sum(mask)
            for ctrl in ("single_depth", "greedy", "direct_rbf"):
                assert counts["four_step"] - counts[ctrl] >= .05 * sum(mask)
    assert payload["summary"]["overall_pass"] is True


def test_mutation_rejections() -> None:
    payload = json.loads(RESULTS_JSON.read_text())

    mut = copy.deepcopy(payload)
    mut["seeds"][0]["hidden_plans"][0] = (mut["seeds"][0]["hidden_plans"][0] + 1) % 16
    with pytest.raises(ValueError, match="unbalanced hidden plan"):
        j193.summarize_and_gate(mut)

    mut = copy.deepcopy(payload)
    mut["seeds"][0]["diagnostics"]["all_words_covered"] = False
    with pytest.raises(ValueError, match="inconsistent all_words_covered"):
        j193.summarize_and_gate(mut)

    mut = copy.deepcopy(payload)
    mut["seeds"][0]["diagnostics"]["novel_count"] -= 1
    with pytest.raises(ValueError, match="inconsistent novel_count"):
        j193.summarize_and_gate(mut)

    mut = copy.deepcopy(payload)
    mut["seeds"][0]["planner"]["arm_fingerprints"]["greedy"] = "0" * 64
    with pytest.raises(ValueError, match="fingerprint drift"):
        j193.summarize_and_gate(mut)

    mut = copy.deepcopy(payload)
    mut["config"]["n_bins"] = 128
    with pytest.raises(ValueError, match="wrong or missing protocol"):
        j193.summarize_and_gate(mut)

    mut = copy.deepcopy(payload)
    mut["summary"]["overall_pass"] = not mut["summary"]["overall_pass"]
    with pytest.raises(ValueError, match="inconsistent saved summary"):
        j193.summarize_and_gate(mut)

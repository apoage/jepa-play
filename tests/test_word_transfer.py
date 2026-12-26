"""CPU-only unit tests and independent replay verification for J192."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import word_resolution as j191
from experiments import word_transfer as j192

ROOT = Path(__file__).resolve().parent.parent
RESULTS_JSON = ROOT / "notes" / "results" / "word-transfer.json"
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


def test_synthetic_composition_and_train_only_fit() -> None:
    rng = np.random.default_rng(42)
    # Exact additive ground truth for arbitrary token names (no numeric parsing)
    tokens_x = ["alpha", "beta", "gamma", "delta"]
    tokens_y = ["red", "green", "blue", "gold"]
    true_wx = {t: rng.standard_normal(j192.STATE_DIM) for t in tokens_x}
    true_wy = {t: rng.standard_normal(j192.STATE_DIM) for t in tokens_y}

    descs = [f"{tx} {ty}" for tx in tokens_x for ty in tokens_y]
    z = np.stack([true_wx[tx] + true_wy[ty] for tx in tokens_x for ty in tokens_y], axis=0)

    w_mat, vocab, stats = j192.fit_word_embeddings(descs, z, ridge_lambda=1e-3)
    assert stats["train_vocab_seen"] == 8
    assert stats["embed_param_count"] == 8 * j192.STATE_DIM
    assert w_mat.shape == (8, j192.STATE_DIM)

    # Order invariance by construction
    fwd, miss_f = j192.encode_descriptions(["alpha red", "delta gold"], w_mat, vocab)
    rev, miss_r = j192.encode_descriptions(["red alpha", "gold delta"], w_mat, vocab)
    assert miss_f == 0 and miss_r == 0
    np.testing.assert_array_equal(fwd, rev)
    assert fwd.dtype == np.float32

    # Unseen token is counted as missing (no crash, zero contribution)
    _, miss_u = j192.encode_descriptions(["alpha unknown_tok"], w_mat, vocab)
    assert miss_u == 1


def test_real_arm_wiring_with_sentinels_and_mocked_training() -> None:
    calls: list[np.ndarray] = []

    def fake_fit_arm(init_model, tr_z, tr_actions, batch_key, arm):
        losses = jnp.full((4,), 0.25, dtype=jnp.float32)
        v = jnp.zeros((2 * j192.STATE_DIM,), dtype=jnp.float32)
        return init_model, v, losses, j192.TRAINABLE_PARAM_COUNT

    def fake_predict_all_plans(model, v, starts, arm):
        s_np = np.asarray(starts, dtype=np.float32)
        calls.append(s_np)
        return jnp.broadcast_to(jnp.asarray(s_np)[:, None, :], (s_np.shape[0], 16, j192.STATE_DIM))

    texts = []
    def sentinel(descs, w, vocab):
        texts.append(descs)
        value = [10, 11, 10, 11, 13][len(texts) - 1]
        return np.full((512, 64), value, dtype=np.float32), 0

    with (
        patch.object(j192, "encode_descriptions", side_effect=sentinel),
        patch.object(j192.j185, "_fit_arm", side_effect=fake_fit_arm),
        patch.object(j192.j185, "predict_all_plans", side_effect=fake_predict_all_plans),
    ):
        rec = j192.run_seed(208)

    # 4 arms called: clean, words, words_reversed, words_rolled
    assert len(calls) == 4
    assert texts[2] == [" ".join(d.split()[::-1]) for d in texts[0]]
    assert texts[3] == [" ".join(d.split()[::-1]) for d in texts[1]]
    assert texts[4] == texts[1][-1:] + texts[1][:-1]
    assert np.all(calls[1] == 10)
    for name, distance in (("words", 64), ("words_reversed", 64), ("words_rolled", 576)):
        assert np.all(np.asarray(rec["pred_sq_dists"][name]) == distance)
    # words and words_reversed receive identical summed embeddings
    np.testing.assert_array_equal(calls[1], calls[2])
    # words and words_rolled receive identical starts
    np.testing.assert_array_equal(calls[1], calls[3])
    # clean arm matches true_sq_dists shape and finite values
    assert np.asarray(rec["pred_sq_dists"]["clean"]).shape == (512, 16)
    assert rec["planner"]["trainable_param_count"] == j192.TRAINABLE_PARAM_COUNT


@pytest.mark.parametrize("suffix", ["", "-repeat"])
def test_saved_results_independent_replay(suffix) -> None:
    RESULTS_JSON = ROOT / "notes" / "results" / f"word-transfer{suffix}.json"
    assert RESULTS_JSON.exists(), f"Missing {RESULTS_JSON}"
    payload = json.loads(RESULTS_JSON.read_text())

    assert payload["experiment"] == "J192-word-transfer"
    assert payload["config"]["seeds"] == [208, 209, 210]
    assert len(payload["seeds"]) == 3

    summary = j192.summarize_and_gate(payload)
    assert summary["overall_pass"] is True
    assert summary["gates"]["distinct_fits_across_seeds"] is True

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
                x, y = (x + .65 + .35*np.sin(y) + .4*a,
                        y + .45 + .30*np.cos(x) - .3*a)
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
        xy = np.stack(
            [np.sin(ex), np.cos(ex),
             np.sin(ey), np.cos(ey)],
            axis=-1,
        )
        endpoints = (xy @ q.T).astype(np.float32).astype(np.float64)
        truth = ((endpoints - endpoints[idx, hidden][:, None]) ** 2).sum(axis=-1)
        np.testing.assert_allclose(truth, rec["true_sq_dists"], rtol=0, atol=5.1e-9)

        # Independent tie-order selection and counts
        co = np.asarray(rec["candidate_order"], dtype=np.int32)
        order_rng = np.random.default_rng(seed * 1000 + 8)
        np.testing.assert_array_equal(co, [order_rng.permutation(16) for _ in idx])

        true_sq = np.asarray(rec["true_sq_dists"], dtype=np.float64)
        counts, choices = {}, {}
        for m in ("clean", "words", "words_reversed", "words_rolled"):
            ch, tied = _independent_select(np.asarray(rec["pred_sq_dists"][m], dtype=np.float64), co)
            assert int(np.sum(true_sq[idx, ch] <= tol_sq)) == sr["methods"][m]["success_count"]
            assert int(np.sum(tied)) == sr["methods"][m]["ties"]

            choices[m] = ch
            ok = truth[idx, ch] <= .1**2
            counts[m] = ok.sum()
            assert ok[expected_novel].sum() == sr["novel_methods"][m]["success_count"]
        assert sum(expected_novel) >= 350
        assert sr["novel_methods"]["words"]["success_count"] >= .9 * sum(expected_novel)
        assert counts["clean"] >= .9 * 512
        assert counts["words"] >= max(.9 * 512, .95 * counts["clean"], counts["words_rolled"] + .3 * 512)
        np.testing.assert_array_equal(choices["words"], choices["words_reversed"])
        assert sr["gates"]["passed"] is True


def test_mutation_rejections() -> None:
    payload = json.loads(RESULTS_JSON.read_text())

    mut = copy.deepcopy(payload)
    mut["seeds"][0]["hidden_plans"][0] = (mut["seeds"][0]["hidden_plans"][0] + 1) % 16
    with pytest.raises(ValueError, match="unbalanced hidden plan"):
        j192.summarize_and_gate(mut)

    mut = copy.deepcopy(payload)
    mut["seeds"][0]["diagnostics"]["all_words_covered"] = False
    with pytest.raises(ValueError, match="inconsistent all_words_covered"):
        j192.summarize_and_gate(mut)

    mut = copy.deepcopy(payload)
    mut["seeds"][0]["diagnostics"]["novel_count"] -= 1
    with pytest.raises(ValueError, match="inconsistent novel_count"):
        j192.summarize_and_gate(mut)

    mut = copy.deepcopy(payload)
    mut["seeds"][0]["planner"]["arm_fingerprints"]["words"] = "0" * 64
    with pytest.raises(ValueError, match="fingerprint drift"):
        j192.summarize_and_gate(mut)

    mut = copy.deepcopy(payload)
    mut["seeds"][0]["true_sq_dists"][0][mut["seeds"][0]["hidden_plans"][0]] = 0.5
    with pytest.raises(ValueError, match="hidden plan must reach"):
        j192.summarize_and_gate(mut)

    mut = copy.deepcopy(payload)
    mut["config"]["n_bins"] = 128
    with pytest.raises(ValueError, match="wrong or missing protocol"):
        j192.summarize_and_gate(mut)

    mut = copy.deepcopy(payload)
    mut["summary"]["overall_pass"] = False
    with pytest.raises(ValueError, match="inconsistent saved summary"):
        j192.summarize_and_gate(mut)

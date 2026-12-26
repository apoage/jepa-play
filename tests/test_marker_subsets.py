"""CPU tests for J202-marker-subsets. No training in tests."""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import latent_time as j171
from experiments import marker_subsets as j202
from experiments import role_binding as j195
from experiments import word_resolution as j191

RESULTS_JSON = Path(__file__).resolve().parent.parent / "notes" / "results" / "marker-subsets.json"


def _load_saved_payload() -> dict:
    return json.loads(RESULTS_JSON.read_text(encoding="utf-8"))


def test_config_and_constants():
    cfg = j202.protocol_config()
    assert cfg["seeds"] == [223, 224, 225]
    assert cfg["internal_fit_sequences"] == 896
    assert cfg["internal_val_sequences"] == 128
    assert cfg["avg_sample_count"] == 200
    assert cfg["trainable_param_count"] == 16832
    assert cfg["min_novel_count"] == 350
    assert cfg["min_novel_success"] == 0.90
    assert len(j202._sorted_subsets(j202.SEED_SPECS[223]["markers"])) == 7
    assert len(j202._sorted_subsets(j202.SEED_SPECS[224]["markers"])) == 15
    assert len(j202._sorted_subsets(j202.SEED_SPECS[225]["markers"])) == 31


@pytest.mark.parametrize("seed", [223, 224, 225])
def test_synthetic_rule_recovery_two_relevant(seed):
    """Exact (relevant_subset, offset) is recovered from internal val MSE across 3, 4, 5 markers."""
    spec = j202.SEED_SPECS[seed]
    markers = spec["markers"]
    rel_xy = spec["relevant_xy"]
    nuisance = tuple(m for m in markers if m not in rel_xy)
    marker_first = seed % 2 == 0
    expected_offset = 1 if marker_first else -1
    all_orders = tuple(itertools.permutations(markers))

    rng = np.random.default_rng(100 + seed)
    n = 600
    fit_frames = 480
    q = j171.make_projection(rng, j195.STATE_DIM)
    xs = rng.uniform(0.0, 2.0 * np.pi, size=n)
    ys = rng.uniform(0.0, 2.0 * np.pi, size=n)
    z = j171.project_angles(xs, ys, q)
    bx = np.asarray(j191.angle_to_bin(xs, j195.N_BINS), dtype=np.int64)
    by = np.asarray(j191.angle_to_bin(ys, j195.N_BINS), dtype=np.int64)
    fillers = rng.integers(0, j195.N_BINS, size=(n, len(nuisance)))
    ord_idxs = rng.integers(0, len(all_orders), size=n)

    descs = [
        j202.render_multi_marker_state(
            int(bx[i]),
            int(by[i]),
            {m: int(fillers[i, j]) for j, m in enumerate(nuisance)},
            all_orders[int(ord_idxs[i])],
            rel_xy,
            marker_first,
        )
        for i in range(n)
    ]

    # Equal frequencies: every marker appears exactly once per frame
    for m in markers:
        assert all(d.split().count(m) == 1 for d in descs)

    cand = j202.fit_subset_candidates(
        descs, z, tuple(sorted(markers)), ridge_lambda=j195.RIDGE_LAMBDA, fit_frames=fit_frames
    )
    assert cand["chosen_key"] == (tuple(sorted(rel_xy)), expected_offset)
    best_mse = cand["candidates"][cand["chosen_key"]]["val_mse"]
    for key, info in cand["candidates"].items():
        if key != cand["chosen_key"]:
            assert info["val_mse"] > best_mse


def test_synthetic_rule_recovery_non_two_relevant_and_val_isolation():
    """Fitter handles 1 relevant marker out of 3 and keeps validation frames out of fit vocab."""
    rng = np.random.default_rng(777)
    markers = ("a", "b", "c")
    all_orders = tuple(itertools.permutations(markers))
    n = 400
    fit_frames = 320
    # 1D signal encoded only on marker "b", offset +1 (marker_first=True)
    x_bins = rng.integers(0, 16, size=n)
    z = np.zeros((n, j195.STATE_DIM), dtype=np.float64)
    z[:, 0] = np.sin(2.0 * np.pi * x_bins / 16.0)
    z[:, 1] = np.cos(2.0 * np.pi * x_bins / 16.0)

    descs = []
    for i in range(n):
        order = all_orders[int(rng.integers(0, len(all_orders)))]
        vals = {
            "a": f"v{int(rng.integers(0, 16)):03d}",
            "b": f"v{int(x_bins[i]):03d}",
            "c": f"v{int(rng.integers(0, 16)):03d}",
        }
        # Inject a validation-only unseen token in marker "a" to test isolation
        if i >= fit_frames:
            vals["a"] = "v999"
        descs.append(" ".join(f"{m} {vals[m]}" for m in order))

    cand = j202.fit_subset_candidates(
        descs, z, markers, ridge_lambda=1e-3, fit_frames=fit_frames
    )
    assert cand["chosen_key"] == (("b",), 1)
    # All-marker fit vocab in the internal split must not contain the val-only token
    all_info = cand["candidates"][(markers, 1)]
    assert all_info["fit_vocab_size"] <= 3 * 16


def test_mocked_training_and_word_only_arm_wiring(monkeypatch):
    """Verify run_seed calls J198 _fit_arm_with_tail_avg once and uses word-only arms."""
    fit_calls = []

    def fake_fit(init_model, z_traj, actions, batch_key, arm, **kwargs):
        fit_calls.append((arm, kwargs))
        v = jnp.zeros((2 * j195.STATE_DIM,), dtype=jnp.float32)
        losses = np.linspace(0.1, 0.001, j195.TRAIN_STEPS, dtype=np.float64)
        return ("TERM_MODEL", v, "AVG_MODEL", v + 1.0, losses, j195.TRAINABLE_PARAM_COUNT, 200)

    def fake_fp(model, v):
        return hashlib.sha256(f"{model}:{float(v[0])}".encode()).hexdigest()

    values = iter(range(10, 19))

    def sentinel(strings, *args):
        return np.full((len(strings), 64), next(values), dtype=np.float32), 0

    monkeypatch.setattr(j202, "encode_subset_descriptions", sentinel)
    pred_calls = []

    def fake_predict(model, v, starts_enc, goals_enc, label):
        expected = {
            "selected_primary": (10, 11),
            "selected_reordered": (12, 13),
            "selected_redrawn": (14, 15),
            "swapped_goal_primary": (10, 16),
            "all_markers_primary": (17, 18),
        }
        start, goal = expected[label.split()[-1]]
        assert np.all(starts_enc == start) and np.all(goals_enc == goal)
        pred_calls.append((model, label, starts_enc.shape, goals_enc.shape))
        rng = np.random.default_rng(len(pred_calls))
        return rng.uniform(0.0, 1.0, size=(j195.TEST_TOTAL, j195.NUM_PLANS))

    monkeypatch.setattr(j202.j198, "_fit_arm_with_tail_avg", fake_fit)
    monkeypatch.setattr(j202.j183, "predictor_and_action_fingerprint", fake_fp)
    monkeypatch.setattr(j202.j195, "_predict_arm_sq_dists", fake_predict)

    rec = j202.run_seed(223)
    assert len(fit_calls) == 1
    assert fit_calls[0][0] == j202.ARM
    assert fit_calls[0][1]["avg_start_step"] == 1800
    assert fit_calls[0][1]["avg_end_step"] == 2000

    assert len(pred_calls) == 5
    assert all(c[0] == "AVG_MODEL" for c in pred_calls)
    assert rec["planner"]["avg_sample_count"] == 200


@pytest.mark.parametrize("suffix", ["", "-repeat"])
def test_real_replay(suffix):
    payload = json.loads(RESULTS_JSON.with_name(f"marker-subsets{suffix}.json").read_text())

    def bins(values, n):
        return np.floor((values % (2 * np.pi)) * n / (2 * np.pi))

    assert j202.evaluate_payload(payload) == payload["summary"]
    rows = np.arange(512)
    for seed, rec, report in zip(
        j202.SEEDS, payload["seeds"], payload["summary"]["per_seed"], strict=True
    ):
        rng = np.random.default_rng(seed * 1000 + 3)
        x, y = rng.uniform(0, 2 * np.pi, size=(2, 512, 1))
        hidden = np.repeat(np.arange(16), 32)
        rng.shuffle(hidden)
        np.testing.assert_array_equal(hidden, rec["hidden_plans"])

        # Independent novel mask check
        tr_rng = np.random.default_rng(seed * 1000 + 2)
        tr_x0 = tr_rng.uniform(0, 2 * np.pi, size=1024)
        tr_y0 = tr_rng.uniform(0, 2 * np.pi, size=1024)
        tr_pids = np.repeat(np.arange(16), 64)
        tr_rng.shuffle(tr_pids)
        tr_xs, tr_ys = [tr_x0], [tr_y0]
        cx, cy = tr_x0.copy(), tr_y0.copy()
        for shift in (3, 2, 1, 0):
            a = (2 * ((tr_pids >> shift) & 1) - 1).astype(np.float32)
            cx, cy = (
                cx + 0.65 + 0.35 * np.sin(cy) + 0.4 * a,
                cy + 0.45 + 0.30 * np.cos(cx) - 0.3 * a,
            )
            tr_xs.append(cx)
            tr_ys.append(cy)
        tr_bx = np.asarray(bins(np.stack(tr_xs, axis=1).reshape(-1), 256), dtype=np.int64)
        tr_by = np.asarray(bins(np.stack(tr_ys, axis=1).reshape(-1), 256), dtype=np.int64)
        tr_pairs = set(zip(tr_bx.tolist(), tr_by.tolist()))

        tx, ty = x.copy(), y.copy()
        for shift in (3, 2, 1, 0):
            a = (2 * ((np.arange(16) >> shift) & 1) - 1).astype(np.float32)
            tx, ty = (
                tx + 0.65 + 0.35 * np.sin(ty) + 0.4 * a,
                ty + 0.45 + 0.30 * np.cos(tx) - 0.3 * a,
            )
        sx = np.asarray(bins(x[:, 0], 256), dtype=np.int64)
        sy = np.asarray(bins(y[:, 0], 256), dtype=np.int64)
        gx = np.asarray(bins(tx[rows, hidden], 256), dtype=np.int64)
        gy = np.asarray(bins(ty[rows, hidden], 256), dtype=np.int64)
        expected_novel = [
            bool(((int(sx[i]), int(sy[i])) not in tr_pairs) and ((int(gx[i]), int(gy[i])) not in tr_pairs))
            for i in range(512)
        ]
        assert len(tr_pairs) == rec["binding"]["train_xy_unique_pairs"]
        assert expected_novel == rec["novel_mask"]

        q = np.linalg.qr(np.random.default_rng(seed * 1000 + 1).normal(size=(64, 4)))[0]
        xy = np.stack([np.sin(tx), np.cos(tx), np.sin(ty), np.cos(ty)], axis=-1)
        ends = (xy @ q.T).astype(np.float32).astype(float)
        truth = ((ends - ends[rows, hidden][:, None]) ** 2).sum(-1)
        np.testing.assert_allclose(truth, rec["true_sq_dists"], atol=5.1e-9, rtol=0)

        rng = np.random.default_rng(seed * 1000 + 8)
        order = np.array([rng.permutation(16) for _ in rows])
        np.testing.assert_array_equal(order, rec["candidate_order"])

        choices, ok = {}, {}
        for arm, scores in dict(rec["pred_sq_dists"], oracle=truth).items():
            d = np.asarray(scores)
            choices[arm] = order[rows, d[rows[:, None], order].argmin(1)]
            ok[arm] = truth[rows, choices[arm]] <= 0.1 ** 2
            assert ok[arm].sum() == report["arms"][arm]["success_count"]
            tied = (d == d.min(axis=1, keepdims=True)).sum(axis=1) > 1
            assert tied.sum() == report["arms"][arm]["ties"]

        assert ok["oracle"].all()
        alt = choices["all_markers_primary"]
        assert (alt == choices["selected_primary"]).sum() == report["arms"]["all_markers_primary"]["primary_agreement_count"]
        assert ok["all_markers_primary"].tolist() == ok["selected_primary"].tolist()
        primary = ok["selected_primary"]
        for arm in ("selected_reordered", "selected_redrawn"):
            np.testing.assert_array_equal(choices[arm], choices["selected_primary"])
        assert primary.sum() - ok["swapped_goal_primary"].sum() >= 0.20 * 512
        for arm in ("swapped_goal_primary", "all_markers_primary"):
            assert report["paired_vs_controls"][arm] == {
                "wins": int((primary & ~ok[arm]).sum()),
                "losses": int((~primary & ok[arm]).sum()),
            }

        b = rec["binding"]
        spec = j202.SEED_SPECS[seed]
        assert b["chosen_subset"] == sorted(spec["relevant_xy"])
        assert b["chosen_offset"] == (1 if seed % 2 == 0 else -1)
        assert b["chosen_vocab_size"] == 512 and rec["split_check"]["passed"]
        assert rec["planner"]["avg_sample_count"] == 200
        assert sum(expected_novel) >= 350
        assert primary.mean() >= 0.90
        assert primary[expected_novel].sum() == report["arms"]["selected_primary"]["novel_success_count"]
        assert primary[np.asarray(expected_novel)].mean() >= 0.90
        assert report["passed"]

    for field in ("final_fingerprint", "averaged_fingerprint"):
        assert len({r["planner"][field] for r in payload["seeds"]}) == 3
    assert payload["summary"]["passed"] is True


def test_mutation_rejection():
    payload = _load_saved_payload()

    bad = copy.deepcopy(payload)
    bad["summary"]["passed"] = not bad["summary"]["passed"]
    with pytest.raises(ValueError, match="inconsistent summary"):
        j202.evaluate_payload(bad)

    bad = copy.deepcopy(payload)
    bad["seeds"][0]["binding"]["chosen_subset"] = ["dax"]
    with pytest.raises(ValueError, match="chosen rule contradicts"):
        j202.evaluate_payload(bad)

    bad = copy.deepcopy(payload)
    bad["seeds"][0]["planner"]["avg_sample_count"] = 199
    del bad["summary"]
    ev = j202.evaluate_payload(bad)
    assert ev["per_seed"][0]["gates"]["avg_sample_count_200"] is False
    assert ev["passed"] is False

    bad = copy.deepcopy(payload)
    bad["seeds"][0]["binding"]["all_markers_offset"] = -bad["seeds"][0]["binding"]["all_markers_offset"]
    with pytest.raises(ValueError, match="inconsistent all_markers_offset"):
        j202.evaluate_payload(bad)

    bad = copy.deepcopy(payload)
    del bad["seeds"][0]["binding"]["candidates"]["dax:+1"]
    with pytest.raises(ValueError, match="incomplete candidates dict"):
        j202.evaluate_payload(bad)

@pytest.mark.parametrize("field,value", [
    ("chosen_train_mse", -1.0), ("all_markers_train_mse", float("nan")),
    ("missing_all_markers_tokens", 1), ("all_markers_vocab_size", 1),
])
def test_refit_metadata(field, value):
    rec = _load_saved_payload()["seeds"][0]
    rec["binding"][field] = value
    with pytest.raises(ValueError):
        j202.evaluate_seed_record(rec)

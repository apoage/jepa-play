"""CPU tests for J201-unknown-marker. No training in tests."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import latent_time as j171
from experiments import role_binding as j195
from experiments import unknown_marker as j201
from experiments import word_resolution as j191

RESULTS_JSON = Path(__file__).resolve().parent.parent / "notes" / "results" / "unknown-marker.json"


def _load_saved_payload() -> dict:
    return json.loads(RESULTS_JSON.read_text(encoding="utf-8"))


def test_config_and_constants():
    cfg = j201.protocol_config()
    assert cfg["seeds"] == [220, 221, 222]
    assert cfg["markers"] == ["dax", "wug", "zup"]
    assert cfg["supplied_assumption"] == "exactly_one_irrelevant_marker"
    assert cfg["avg_sample_count"] == 200
    assert cfg["trainable_param_count"] == 16832
    assert cfg["min_novel_count"] == 350
    assert cfg["min_novel_success"] == 0.90
    assert len(j201.ALL_ORDERS) == 6
    assert len(j201.CANDIDATE_RULES) == 6


@pytest.mark.parametrize("filler_marker", ["dax", "wug", "zup"])
@pytest.mark.parametrize("marker_first", [True, False])
def test_synthetic_rule_recovery_all_six_cases(filler_marker, marker_first):
    """All 6 (dropped_marker, offset) combinations must be recovered from paired train states alone."""
    rng = np.random.default_rng(123)
    others = [m for m in j201.MARKERS if m != filler_marker]
    assignment = (others[0], others[1], filler_marker)
    expected_offset = 1 if marker_first else -1

    n = 600
    q = j171.make_projection(rng, j195.STATE_DIM)
    xs = rng.uniform(0.0, 2.0 * np.pi, size=n)
    ys = rng.uniform(0.0, 2.0 * np.pi, size=n)
    z = j171.project_angles(xs, ys, q)
    bx = np.asarray(j191.angle_to_bin(xs, j195.N_BINS), dtype=np.int64)
    by = np.asarray(j191.angle_to_bin(ys, j195.N_BINS), dtype=np.int64)
    fillers = rng.integers(0, j195.N_BINS, size=n)
    ord_idxs = rng.integers(0, len(j201.ALL_ORDERS), size=n)

    descs = [
        j201.render_six_token_state(
            int(bx[i]), int(by[i]), int(fillers[i]), j201.ALL_ORDERS[int(ord_idxs[i])], assignment, marker_first
        )
        for i in range(n)
    ]

    # Verify all three markers appear equally often (once per frame)
    for m in j201.MARKERS:
        assert all(d.split().count(m) == 1 for d in descs)

    cand = j201.fit_all_candidates(descs, z, j201.MARKERS, ridge_lambda=j195.RIDGE_LAMBDA)
    assert cand["chosen_key"] == (filler_marker, expected_offset)
    best_mse = cand["fits"][cand["chosen_key"]]["train_mse"]
    for key, fit in cand["fits"].items():
        if key != cand["chosen_key"]:
            assert fit["train_mse"] > best_mse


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

    values = iter(range(10, 21))

    def sentinel(strings, *args):
        return np.full((len(strings), 64), next(values), dtype=np.float32), 0

    monkeypatch.setattr(j201, "encode_candidate_descriptions", sentinel)
    pred_calls = []

    def fake_predict(model, v, starts_enc, goals_enc, label):
        expected = {
            "selected_primary": (10, 11),
            "selected_reordered": (12, 13),
            "selected_redrawn": (14, 15),
            "swapped_goal_primary": (10, 16),
            "alt_drop_first": (17, 18),
            "alt_drop_second": (19, 20),
        }
        start, goal = expected[label.split()[-1]]
        assert np.all(starts_enc == start) and np.all(goals_enc == goal)
        pred_calls.append((model, label, starts_enc.shape, goals_enc.shape))
        rng = np.random.default_rng(len(pred_calls))
        return rng.uniform(0.0, 1.0, size=(j195.TEST_TOTAL, j195.NUM_PLANS))

    monkeypatch.setattr(j201.j198, "_fit_arm_with_tail_avg", fake_fit)
    monkeypatch.setattr(j201.j183, "predictor_and_action_fingerprint", fake_fp)
    monkeypatch.setattr(j201.j195, "_predict_arm_sq_dists", fake_predict)

    rec = j201.run_seed(220)
    assert len(fit_calls) == 1
    assert fit_calls[0][0] == j201.ARM
    assert fit_calls[0][1]["avg_start_step"] == 1800
    assert fit_calls[0][1]["avg_end_step"] == 2000

    assert len(pred_calls) == 6
    assert all(c[0] == "AVG_MODEL" for c in pred_calls)
    assert rec["planner"]["avg_sample_count"] == 200


@pytest.mark.parametrize("suffix", ["", "-repeat"])
def test_real_replay(suffix):
    payload = json.loads(RESULTS_JSON.with_name(f"unknown-marker{suffix}.json").read_text())

    def bins(values, n):
        return np.floor((values % (2*np.pi)) * n / (2*np.pi))

    assert j201.evaluate_payload(payload) == payload["summary"]
    rows = np.arange(512)
    for seed, rec, report in zip(
        j201.SEEDS, payload["seeds"], payload["summary"]["per_seed"], strict=True
    ):
        # Independent simulator replay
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
        sx = np.asarray(bins(x[:, 0, 0] if x.ndim == 3 else x[:, 0], 256), dtype=np.int64)
        sy = np.asarray(bins(y[:, 0, 0] if y.ndim == 3 else y[:, 0], 256), dtype=np.int64)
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
        primary = ok["selected_primary"]
        for arm in ("selected_reordered", "selected_redrawn"):
            np.testing.assert_array_equal(choices[arm], choices["selected_primary"])
        for arm in j201.CONTROL_ARMS:
            assert primary.sum() - ok[arm].sum() >= 0.20 * 512
            assert report["paired_vs_controls"][arm] == {
                "wins": int((primary & ~ok[arm]).sum()),
                "losses": int((~primary & ok[arm]).sum()),
            }
        b = rec["binding"]
        assert b["chosen_dropped_marker"] == j201.SEED_ROLE_ASSIGNMENTS[seed][2]
        assert b["chosen_offset"] == (1 if seed % 2 == 0 else -1)
        assert b["chosen_vocab_size"] == 512 and rec["split_check"]["passed"]
        assert rec["planner"]["avg_sample_count"] == 200
        assert sum(expected_novel) >= 350
        assert primary.mean() >= .90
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
        j201.evaluate_payload(bad)

    bad = copy.deepcopy(payload)
    bad["seeds"][0]["binding"]["chosen_dropped_marker"] = "wug"
    with pytest.raises(ValueError, match="chosen rule contradicts"):
        j201.evaluate_payload(bad)

    bad = copy.deepcopy(payload)
    bad["seeds"][0]["planner"]["avg_sample_count"] = 199
    del bad["summary"]
    ev = j201.evaluate_payload(bad)
    assert ev["per_seed"][0]["gates"]["avg_sample_count_200"] is False
    assert ev["passed"] is False

    bad = copy.deepcopy(payload)
    bad["seeds"][0]["binding"]["train_order_counts"]["dax,wug,zup"] += 1
    with pytest.raises(ValueError, match="invalid train_order_counts"):
        j201.evaluate_payload(bad)

@pytest.mark.parametrize("field,value", [
    ("alt_drop_first_rule", "wrong"),
    ("alt_drop_second_vocab_size", -1),
    ("missing_alt_drop_first_tokens", -1),
    ("missing_alt_drop_second_tokens", 2049),
])
def test_control_metadata(field, value):
    rec = _load_saved_payload()["seeds"][0]
    rec["binding"][field] = value
    with pytest.raises(ValueError, match="alt_drop"):
        j201.evaluate_seed_record(rec)

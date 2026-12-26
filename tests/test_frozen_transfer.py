"""CPU-only unit tests and independent replay verification for J190."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import frozen_transfer as j190
from experiments import view_alignment as j189

ROOT = Path(__file__).resolve().parent.parent
RESULTS_JSON = ROOT / "notes" / "results" / "frozen-transfer.json"


def _independent_select(sq_dists: np.ndarray, cand_order: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Select nearest plan using candidate tie order without producer helpers."""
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


def test_apply_map_and_cast_transforms_both_and_returns_float32() -> None:
    rng = np.random.default_rng(7)
    q, _ = np.linalg.qr(rng.standard_normal((8, 8)))
    starts = rng.standard_normal((5, 8))
    goals = rng.standard_normal((5, 8))

    s_out = j190.apply_map_and_cast(starts, q)
    g_out = j190.apply_map_and_cast(goals, q)

    assert s_out.dtype == np.float32
    assert g_out.dtype == np.float32
    np.testing.assert_allclose(s_out, (starts @ q).astype(np.float32), rtol=0, atol=0)
    np.testing.assert_allclose(g_out, (goals @ q).astype(np.float32), rtol=0, atol=0)
    assert not np.allclose(s_out, starts)
    assert not np.allclose(g_out, goals)


def test_apply_map_and_cast_rejects_bad_inputs() -> None:
    x = np.ones((3, 4), dtype=np.float64)
    with pytest.raises(ValueError):
        j190.apply_map_and_cast(x, np.eye(3))
    bad = np.eye(4)
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        j190.apply_map_and_cast(x, bad)


def test_shuffled_control_is_orthogonal_and_distinct_from_aligned() -> None:
    rng = np.random.default_rng(11)
    src = rng.standard_normal((40, 6))
    tgt = src @ np.linalg.qr(rng.standard_normal((6, 6)))[0]
    perm = np.random.default_rng(19).permutation(src.shape[0])

    r_aligned = j189.fit_orthogonal_procrustes(src, tgt)
    r_perm = j189.fit_orthogonal_procrustes(src, tgt[perm])

    assert j189.orthogonality_error(r_aligned) <= j190.ORTHO_TOL
    assert j189.orthogonality_error(r_perm) <= j190.ORTHO_TOL
    assert not np.allclose(src @ r_aligned, src @ r_perm)
    assert np.linalg.norm(src @ r_aligned - tgt) < 1e-10
    assert np.linalg.norm(src @ r_perm - tgt) > 1.0


@pytest.mark.parametrize("suffix", ["", "-repeat"])
def test_saved_results_independent_replay(suffix) -> None:
    RESULTS_JSON = ROOT / "notes" / "results" / f"frozen-transfer{suffix}.json"
    assert RESULTS_JSON.exists(), f"Missing {RESULTS_JSON}"
    payload = json.loads(RESULTS_JSON.read_text())

    assert payload["experiment"] == "J190-frozen-transfer"
    assert payload["config"]["seeds"] == [202, 203, 204]
    assert len(payload["seeds"]) == 3

    saved_summary = payload["summary"]
    fps = [r["planner"]["final_fingerprint"] for r in payload["seeds"]]
    assert len(set(fps)) == 3
    assert saved_summary["gates"]["distinct_fits_across_seeds"] is True

    tol_sq = float(payload["config"]["endpoint_tol"]) ** 2
    idx = np.arange(j190.TEST_TOTAL)

    for rec, saved_seed in zip(payload["seeds"], saved_summary["per_seed"]):
        fp = rec["planner"]["final_fingerprint"]
        assert all(v == fp for v in rec["planner"]["arm_fingerprints"].values())
        assert rec["planner"]["trainable_param_count"] == 16832
        assert rec["planner"]["losses"]["all_losses_finite"] is True

        hidden = np.asarray(rec["hidden_plans"], dtype=np.int32)
        assert hidden.shape == (512,)
        assert all(int(np.sum(hidden == p)) == 32 for p in range(16))

        seed = rec["seed"]
        rng = np.random.default_rng(seed * 1000 + 3)
        x, y = rng.uniform(0, 2 * np.pi, size=(2, 512, 1))
        hidden = np.repeat(np.arange(16, dtype=np.int32), 32)
        rng.shuffle(hidden)
        np.testing.assert_array_equal(hidden, rec["hidden_plans"])

        for shift in (3, 2, 1, 0):
            action = (2 * ((np.arange(16) >> shift) & 1) - 1).astype(np.float32)
            x, y = (x + 0.65 + 0.35 * np.sin(y) + 0.4 * action, y + 0.45 + 0.30 * np.cos(x) - 0.3 * action)
        xy = np.stack([np.sin(x), np.cos(x), np.sin(y), np.cos(y)], axis=-1)
        q = np.linalg.qr(np.random.default_rng(seed * 1000 + 1).standard_normal((64, 4)))[0]
        endpoints = (xy @ q.T).astype(np.float32).astype(np.float64)
        idx = np.arange(512)
        truth = ((endpoints - endpoints[idx, hidden][:, None]) ** 2).sum(axis=-1)
        np.testing.assert_allclose(truth, rec["true_sq_dists"], rtol=0, atol=5.1e-9)
        assert rec["split_check"]["passed"]
        assert max(rec["diagnostics"]["orthogonality_errors"].values()) <= 1e-10
        co = np.asarray(rec["candidate_order"], dtype=np.int32)
        true_sq = np.asarray(rec["true_sq_dists"], dtype=np.float64)
        clean_sq = np.asarray(rec["pred_sq_dists"]["clean"], dtype=np.float64)
        clean_ch, clean_t = _independent_select(clean_sq, co)

        counts = {}
        for method in j190.METHODS:
            if method == "oracle":
                ch, t = _independent_select(true_sq, co)
            else:
                sq = np.asarray(rec["pred_sq_dists"][method], dtype=np.float64)
                ch, t = _independent_select(sq, co)

            succ = int(np.sum(true_sq[idx, ch] <= tol_sq))
            agree = int(np.sum(ch == clean_ch))
            ties = int(np.sum(t))
            sm = saved_seed["methods"][method]
            assert sm["success_count"] == succ
            assert sm["clean_agreement_count"] == agree
            assert sm["ties"] == ties
            counts[method] = succ
            if method.startswith("aligned"):
                assert agree >= 0.99 * 512
                assert succ >= 0.95 * counts.get("clean", saved_seed["methods"]["clean"]["success_count"])
                assert succ >= 0.90 * 512
        assert counts["oracle"] == 512
        assert counts["clean"] >= 0.90 * 512
        for control in ("identity_shifted", "permuted_shifted"):
            assert counts["aligned_shifted"] - counts[control] >= 0.30 * 512
    assert saved_summary["overall_pass"] is True


def test_mutation_rejections() -> None:
    payload = json.loads(RESULTS_JSON.read_text())

    # Fingerprint drift across arms
    mut = copy.deepcopy(payload)
    mut["seeds"][0]["planner"]["arm_fingerprints"]["aligned_shifted"] = "0" * 64
    with pytest.raises(ValueError, match="fingerprint drift"):
        j190.summarize_and_gate(mut)

    # Unbalanced hidden plans
    mut = copy.deepcopy(payload)
    mut["seeds"][0]["hidden_plans"][0] = (mut["seeds"][0]["hidden_plans"][0] + 1) % 16
    with pytest.raises(ValueError, match="unbalanced hidden plan"):
        j190.summarize_and_gate(mut)

    # Inconsistent split_check verdict
    mut = copy.deepcopy(payload)
    mut["seeds"][0]["split_check"]["passed"] = not mut["seeds"][0]["split_check"]["passed"]
    with pytest.raises(ValueError, match="inconsistent split_check"):
        j190.summarize_and_gate(mut)

    # Missing arm in pred_sq_dists
    mut = copy.deepcopy(payload)
    del mut["seeds"][0]["pred_sq_dists"]["permuted_shifted"]
    with pytest.raises(ValueError, match="incomplete pred_sq_dists"):
        j190.summarize_and_gate(mut)

    # Negative predicted distance
    mut = copy.deepcopy(payload)
    mut["seeds"][0]["pred_sq_dists"]["clean"][0][0] = -1.0
    with pytest.raises(ValueError, match="bad pred_sq_dists"):
        j190.summarize_and_gate(mut)

    # Duplicate final_fingerprint across seeds fails overall gate
    mut = copy.deepcopy(payload)
    fp0 = mut["seeds"][0]["planner"]["final_fingerprint"]
    mut["seeds"][1]["planner"]["final_fingerprint"] = fp0
    for k in mut["seeds"][1]["planner"]["arm_fingerprints"]:
        mut["seeds"][1]["planner"]["arm_fingerprints"][k] = fp0
    res = j190.summarize_and_gate(mut)
    assert res["gates"]["distinct_fits_across_seeds"] is False
    assert res["overall_pass"] is False


def test_mapped_prediction_path(monkeypatch):
    x, goal = np.random.default_rng(42).normal(size=(2, 5, 64))
    rotation = np.roll(np.eye(64), 7, axis=1)
    endpoints = np.ones((5, 16, 64), np.float32)

    def predict(model, v, starts, arm):
        assert starts.dtype == np.float32
        np.testing.assert_array_equal(starts, (x @ rotation).astype(np.float32))
        return endpoints

    monkeypatch.setattr(j190.j185, "predict_all_plans", predict)
    distances = j190._predict_arm_sq_dists(None, None, x, goal, rotation, "stub")
    mapped = (goal @ rotation).astype(np.float32).astype(np.float64)
    np.testing.assert_array_equal(distances, ((endpoints - mapped[:, None]) ** 2).sum(-1))


def test_training_isolation_and_noisy_arm_wiring(monkeypatch):
    rng, encode = np.random.default_rng, j190.j188.encode_obs
    fit = j189.fit_orthogonal_procrustes
    encoder_fit = j190.j188.fit_paired_view_encoder
    captured, held_out, noisy, arms = [], [], [], []

    def spy(fn):
        def wrapped(x, y):
            captured.extend([x.copy(), y.copy()])
            return fn(x, y)
        return wrapped

    def sentinel(obs, proj, lift):
        if len(obs) != 512:
            return encode(obs, proj, lift)
        noisy.append(np.full((512, 64), 10.0 + len(noisy)))
        return noisy[-1]

    def mock_arm(model, v, starts, goals, mat, label):
        arms.append((label.split()[-1], starts, goals))
        return np.zeros((512, 16))

    def predict(model, v, starts, arm):
        held_out.append(np.asarray(starts))
        return np.zeros((512, 16, 64))

    monkeypatch.setattr(j190.j188, "fit_paired_view_encoder", spy(encoder_fit))
    monkeypatch.setattr(j189, "fit_orthogonal_procrustes", spy(fit))
    monkeypatch.setattr(j190.j188, "encode_obs", sentinel)
    monkeypatch.setattr(j190.j185, "_fit_arm", lambda m, *args: (m, np.zeros(128), [0.0], 16832))
    monkeypatch.setattr(j190.j185, "predict_all_plans", predict)
    monkeypatch.setattr(j190, "_predict_arm_sq_dists", mock_arm)
    monkeypatch.setattr(j190.j183, "check_split_disjoint", lambda *args: {})
    for offset in (0, 100):
        def generator(seed=None):
            return rng(seed + offset if seed == 202003 else seed)
        monkeypatch.setattr(np.random, "default_rng", generator)
        arms.clear()
        noisy.clear()
        record = j190.run_seed(202)
        assert [a[0] for a in arms] == [
            "aligned_nominal", "aligned_shifted", "identity_shifted", "permuted_shifted"
        ]
        for (_, starts, goals), i in zip(arms, (0, 2, 2, 2), strict=True):
            np.testing.assert_array_equal(starts, noisy[i])
            np.testing.assert_array_equal(goals, noisy[i + 1])
        if offset == 0:
            original = record
    assert not np.array_equal(*held_out)
    assert original["true_sq_dists"] != record["true_sq_dists"]
    assert len(captured) == 12
    for before, after in zip(captured[:6], captured[6:], strict=True):
        assert len(before) == 5120
        np.testing.assert_array_equal(before, after)

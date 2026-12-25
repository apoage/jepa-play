"""Independent tests for J174 subspace diagnostic (no training, no producer scoring helpers)."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import subspace
from jepa_play import core

ROOT = Path(__file__).resolve().parent.parent
SUBSPACE_JSON = ROOT / "notes" / "results" / "subspace.json"
J171_JSON = ROOT / "notes" / "results" / "latent-time.json"


def _indep_select_time(curves: np.ndarray) -> np.ndarray:
    """Independent 1-indexed argmin returning -1 on exact ties at minimum."""
    out = np.empty(curves.shape[0], dtype=np.int32)
    for i in range(curves.shape[0]):
        row = curves[i]
        m = np.min(row)
        hits = np.where(row == m)[0]
        out[i] = int(hits[0] + 1) if len(hits) == 1 else -1
    return out


def _indep_kendall_tau_b(a: np.ndarray, b: np.ndarray) -> float:
    n = len(a)
    conc = disc = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            sa = 1 if a[j] > a[i] else (-1 if a[j] < a[i] else 0)
            sb = 1 if b[j] > b[i] else (-1 if b[j] < b[i] else 0)
            if sa == 0:
                tx += 1
            if sb == 0:
                ty += 1
            if sa * sb > 0:
                conc += 1
            elif sa * sb < 0:
                disc += 1
    n0 = n * (n - 1) // 2
    d = math.sqrt((n0 - tx) * (n0 - ty))
    return 0.0 if d == 0.0 else (conc - disc) / d


def _indep_check_payload(payload: dict, j171_payload: dict) -> None:
    """Validate parity, decomposition, metrics, and gates independently from raw JSON."""
    assert payload["parity_passed"] is True
    assert [s["seed"] for s in payload["seeds"]] == [171, 172, 173]
    j171_by_seed = {s["seed"]: s for s in j171_payload["seeds"]}

    pooled_exact_late = {a: 0 for a in ("free_64d", "score_4d", "proj_4d_step", "oracle")}
    pooled_free_mse_t8 = []
    pooled_out_mse_t8 = []
    pooled_score_mse_t8 = []
    pooled_proj_mse_t8 = []
    s171_score_late = None

    for s_rec, s_sum in zip(payload["seeds"], payload["summary"]["per_seed"]):
        seed = s_rec["seed"]
        j_rec = j171_by_seed[seed]
        assert s_rec["trainable_param_count"] == 16704
        assert s_rec["parity"]["passed"] is True
        assert s_rec["leakage"]["passed"] is True
        assert s_rec["orthogonal_check"]["passed"] is True

        tt = np.asarray(s_rec["true_times"], dtype=np.int32)
        assert np.array_equal(tt, np.asarray(j_rec["true_times"], dtype=np.int32))
        assert len(tt) == 512
        for t in range(1, 9):
            assert int(np.sum(tt == t)) == 64

        mask_1_4 = (tt >= 1) & (tt <= 4)
        mask_5_8 = (tt >= 5) & (tt <= 8)

        free_d = np.asarray(s_rec["sq_dist_curves"]["free_64d"], dtype=np.float64)
        score_d = np.asarray(s_rec["sq_dist_curves"]["score_4d"], dtype=np.float64)
        out_d = np.asarray(s_rec["free_outside_sq_dist"], dtype=np.float64)
        assert np.max(np.abs(free_d - (score_d + out_d))) <= 1e-4

        free_e = np.asarray(s_rec["step_sq_errors"]["free_64d"], dtype=np.float64)
        score_e = np.asarray(s_rec["step_sq_errors"]["score_4d"], dtype=np.float64)
        out_e = np.asarray(s_rec["free_outside_mse"], dtype=np.float64)
        assert np.max(np.abs(free_e - (score_e + out_e))) <= 1e-4

        # Baseline decision parity with J171
        j_core_d = np.asarray(j_rec["sq_dist_curves"]["core"], dtype=np.float64)
        assert np.array_equal(_indep_select_time(free_d), _indep_select_time(j_core_d))

        oracle_d = np.asarray(s_rec["sq_dist_curves"]["oracle"], dtype=np.float64)
        for arm in ("free_64d", "score_4d", "proj_4d_step", "oracle"):
            curves = np.asarray(s_rec["sq_dist_curves"][arm], dtype=np.float64)
            errs = np.asarray(s_rec["step_sq_errors"][arm], dtype=np.float64)
            pred = _indep_select_time(curves)
            ok = pred == tt
            m = s_sum["methods"][arm]
            assert m["exact_all"] == int(np.sum(ok))
            assert m["exact_1_4"] == int(np.sum(ok[mask_1_4]))
            assert m["exact_5_8"] == int(np.sum(ok[mask_5_8]))
            assert m["ties"] == int(np.sum(pred == -1))
            assert math.isclose(m["per_time_mse"][-1], float(np.mean(errs[:, 7])), rel_tol=1e-9, abs_tol=1e-9)
            tau = float(np.mean([_indep_kendall_tau_b(curves[i], oracle_d[i]) for i in range(len(curves))]))
            assert math.isclose(m["mean_kendall_tau_b"], tau, rel_tol=1e-9, abs_tol=1e-9)
            pooled_exact_late[arm] += m["exact_5_8"]

        if seed == 171:
            s171_score_late = s_sum["methods"]["score_4d"]["exact_5_8"]
        pooled_free_mse_t8.append(float(np.mean(free_e[:, 7])))
        pooled_out_mse_t8.append(float(np.mean(out_e[:, 7])))
        pooled_score_mse_t8.append(float(np.mean(score_e[:, 7])))
        pooled_proj_mse_t8.append(float(np.mean(np.asarray(s_rec["step_sq_errors"]["proj_4d_step"])[:, 7])))

    summary = payload["summary"]
    times = np.concatenate([s["true_times"] for s in payload["seeds"]])
    hits = {}
    for arm in pooled_exact_late:
        curves = np.vstack([s["sq_dist_curves"][arm] for s in payload["seeds"]])
        errors = np.vstack([s["step_sq_errors"][arm] for s in payload["seeds"]])
        hits[arm] = _indep_select_time(curves) == times
        np.testing.assert_allclose(errors.mean(axis=0), summary["pooled"][arm]["per_time_mse"])
        np.testing.assert_allclose(curves[np.arange(len(times)), times-1] / 64,
                                   errors[np.arange(len(times)), times-1], atol=6e-9)
        assert hits[arm].sum() == summary["pooled"][arm]["exact_all"]
        assert pooled_exact_late[arm] == summary["pooled"][arm]["exact_5_8"]
    assert hits["oracle"].all()
    for pair in ("proj_4d_step_vs_free_64d", "proj_4d_step_vs_score_4d", "score_4d_vs_free_64d"):
        a, b = (hits[arm] for arm in pair.split("_vs_"))
        for label, mask in (("all", times > 0), ("t_1_4", times <= 4), ("t_5_8", times > 4)):
            assert summary["paired_pooled"][pair][label] == dict(
                wins=(a & ~b & mask).sum(), losses=(b & ~a & mask).sum())

    g = payload["summary"]["gates"]
    out_share = float(np.mean(pooled_out_mse_t8) / np.mean(pooled_free_mse_t8))
    want_scoring = (
        pooled_exact_late["score_4d"] >= 734
        and s171_score_late >= 231
        and out_share > 0.50
    )
    assert g["scoring_effect"] is want_scoring

    score_errs = 768 - pooled_exact_late["score_4d"]
    proj_errs = 768 - pooled_exact_late["proj_4d_step"]
    want_feedback = (
        proj_errs < score_errs
        and proj_errs <= 0.5 * score_errs
        and float(np.mean(pooled_proj_mse_t8)) <= 0.5 * float(np.mean(pooled_score_mse_t8))
    )
    assert g["feedback_effect"] is want_feedback


def test_synthetic_orthogonal_projection_and_tie() -> None:
    rng = np.random.default_rng(42)
    q, _ = np.linalg.qr(rng.standard_normal((16, 4)), mode="reduced")
    q = q.T
    v = rng.standard_normal((10, 16))
    g = rng.standard_normal((10, 4)) @ q
    pv = subspace.project_subspace_np(v, q)
    out = v - pv
    # Idempotence and orthogonality
    assert np.allclose(subspace.project_subspace_np(pv, q), pv, atol=1e-12)
    assert np.allclose(np.sum(pv * out, axis=-1), 0.0, atol=1e-12)
    # Distance decomposition
    d_full = np.sum((v - g) ** 2, axis=-1)
    d_in = np.sum((pv - g) ** 2, axis=-1)
    d_out = np.sum(out ** 2, axis=-1)
    assert np.allclose(d_full, d_in + d_out, atol=1e-12)
    # Exact tie counted wrong (-1)
    tied = np.array([[0.5, 0.2, 0.2, 0.9], [0.5, 0.2, 0.3, 0.9]])
    assert np.array_equal(_indep_select_time(tied), np.array([-1, 2]))


def test_synthetic_feedback_projection() -> None:
    cfg = core.Config(state=16)
    model = core.Core(cfg, jax.random.key(0))
    rng = np.random.default_rng(7)
    q, _ = np.linalg.qr(rng.standard_normal((16, 4)), mode="reduced")
    q = q.T.astype(np.float32)
    z0 = jnp.asarray((rng.standard_normal((3, 4)) @ q).astype(np.float32))
    out = np.asarray(subspace.rollout_proj_step(model, z0, jnp.asarray(q), horizon=4))
    # Compare each feedback step to the real predictor, including reuse of its projected state.
    state = z0
    for t in range(4):
        state = (jax.vmap(lambda z: model.think(z, 1)[0])(state) @ q.T) @ q
        np.testing.assert_allclose(out[:, t], state, atol=1e-5)
    proj_out = (out @ q.T) @ q
    assert np.allclose(out, proj_out, atol=1e-5)


def test_saved_replay_independent_and_tamper_rejected() -> None:
    if not SUBSPACE_JSON.exists():
        pytest.skip("notes/results/subspace.json not yet generated")
    payload = json.loads(SUBSPACE_JSON.read_text())
    j171_payload = json.loads(J171_JSON.read_text())
    _indep_check_payload(payload, j171_payload)

    # No absolute paths or raw state vectors in saved JSON
    raw_text = SUBSPACE_JSON.read_text()
    assert "/home/" not in raw_text
    assert "/run/media/" not in raw_text

    # Tamper rejection: perturbing one distance breaks orthogonal decomposition
    tampered = copy.deepcopy(payload)
    tampered["seeds"][0]["sq_dist_curves"]["free_64d"][0][0] += 0.01
    with pytest.raises(AssertionError):
        _indep_check_payload(tampered, j171_payload)


def test_archive_retains_failed_replication():
    data = json.loads(SUBSPACE_JSON.read_text())
    audit = data["audit"]
    assert audit["verdict"] == "inconclusive"
    assert audit["shared_consecutive_passes"] == [True, False]
    assert audit["original_verification_passes"] == [False, False]
    assert audit["seed_order"] == [s["seed"] for s in data["seeds"]] == [171, 172, 173]
    checks = audit["failed_shared_parity"]
    assert [s["decisions_match"] for s in checks] == [False, False, True]
    assert [s["free_exact_all"] for s in checks] == [482, 490, 493]
    assert [s["j171_exact_all"] for s in checks] == [483, 491, 493]
    assert subspace.OUT_JSON != SUBSPACE_JSON

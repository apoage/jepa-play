"""Independent tests for J175 observed-span projection (no training, no producer scoring helpers)."""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import observed_span
from jepa_play import core

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "notes" / "results" / "observed-span.json"
ARMS = ("free", "score_obs", "proj_obs", "proj_rand", "oracle")


def _indep_select_time(curves: np.ndarray) -> np.ndarray:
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


def _indep_verify_payload(payload: dict) -> None:
    assert [s["seed"] for s in payload["seeds"]] == [174, 175, 176]
    assert payload["config"]["identity_tol"] == 1e-4
    assert [s["seed"] for s in payload["summary"]["per_seed"]] == [174, 175, 176]
    fps = set()
    pooled_mse8 = {a: [] for a in ARMS}
    pooled_tau = {a: [] for a in ARMS}
    all_seeds_ok = True

    for s_rec, s_sum in zip(payload["seeds"], payload["summary"]["per_seed"]):
        assert s_rec["trainable_param_count"] == 16704
        assert s_rec["leakage"]["passed"] is True
        check = s_rec["identity_check"]
        assert check["tolerance"] == 1e-4
        delta = check["max_abs_state_delta"]
        assert math.isfinite(delta) and delta >= 0
        identity_ok = delta <= 1e-4
        assert check["passed"] is identity_ok
        assert s_sum["gates"]["identity_ok"] is identity_ok
        assert s_sum["predictor_fingerprint"] == s_rec["predictor_fingerprint"]
        assert s_sum["fitted_rank"] == s_rec["fitted_rank"] == 4
        fps.add(s_rec["predictor_fingerprint"])

        tt = np.asarray(s_rec["true_times"], dtype=np.int32)
        assert len(tt) == 512
        for t in range(1, 9):
            assert int(np.sum(tt == t)) == 64
        m14 = (tt >= 1) & (tt <= 4)
        m58 = (tt >= 5) & (tt <= 8)

        ora_d = np.asarray(s_rec["sq_dist_curves"]["oracle"], dtype=np.float64)
        correct = {}
        for arm in ARMS:
            c = np.asarray(s_rec["sq_dist_curves"][arm], dtype=np.float64)
            e = np.asarray(s_rec["step_sq_errors"][arm], dtype=np.float64)
            assert np.all(np.isfinite(c)) and np.all(np.isfinite(e))
            assert c.shape == e.shape == (512, 8)
            assert np.min(c) >= 0 and np.min(e) >= 0
            np.testing.assert_allclose(c[np.arange(512), tt-1]/64, e[np.arange(512), tt-1], atol=6e-9)
            pred = _indep_select_time(c)
            ok = pred == tt
            correct[arm] = ok
            ms = s_sum["methods"][arm]
            assert ms["exact_all"] == int(np.sum(ok))
            assert ms["exact_1_4"] == int(np.sum(ok[m14]))
            assert ms["exact_5_8"] == int(np.sum(ok[m58]))
            assert ms["ties"] == int(np.sum(pred == -1))
            assert ms["acc_1_4"] == float(ok[m14].mean())
            assert ms["acc_5_8"] == float(ok[m58].mean())
            np.testing.assert_allclose(ms["per_time_mse"], e.mean(axis=0))
            mse8 = float(np.mean(e[:, 7]))
            assert math.isclose(ms["per_time_mse"][7], mse8, rel_tol=1e-9, abs_tol=1e-9)
            tau = float(np.mean([_indep_kendall_tau_b(c[i], ora_d[i]) for i in range(len(c))]))
            assert math.isclose(ms["mean_kendall_tau_b"], tau, rel_tol=1e-9, abs_tol=1e-9)
            pooled_mse8[arm].append(mse8)
            pooled_tau[arm].append(tau)

        assert bool(correct["oracle"].all())
        for a, b in (("proj_obs", "free"), ("proj_obs", "score_obs"), ("proj_obs", "proj_rand"), ("score_obs", "free")):
            p = s_sum["paired"][f"{a}_vs_{b}"]
            assert p["all"] == {"wins": int(np.sum(correct[a] & ~correct[b])), "losses": int(np.sum(~correct[a] & correct[b]))}
            assert p["t_1_4"] == {"wins": int(np.sum(correct[a][m14] & ~correct[b][m14])), "losses": int(np.sum(~correct[a][m14] & correct[b][m14]))}
            assert p["t_5_8"] == {"wins": int(np.sum(correct[a][m58] & ~correct[b][m58])), "losses": int(np.sum(~correct[a][m58] & correct[b][m58]))}

        po = s_sum["methods"]["proj_obs"]
        fr = s_sum["methods"]["free"]
        rn = s_sum["methods"]["proj_rand"]
        gates = dict(coverage_disjoint_ok=True, oracle_perfect=True, identity_ok=identity_ok,
                     proj_obs_early_ge_95=po["acc_1_4"] >= .95,
                     proj_obs_late_ge_95=po["acc_5_8"] >= .95,
                     proj_obs_late_gain_free_ge_5pp=po["acc_5_8"]-fr["acc_5_8"] >= .05,
                     proj_obs_late_gain_rand_ge_15pp=po["acc_5_8"]-rn["acc_5_8"] >= .15)
        want_seed_ok = all(gates.values())
        assert s_sum["gates"] == dict(gates, passed=want_seed_ok)
        all_seeds_ok = all_seeds_ok and want_seed_ok

    g = payload["summary"]["gates"]
    assert g["distinct_fits"] is (len(fps) == 3)
    want_mse = float(np.mean(pooled_mse8["proj_obs"])) <= 0.5 * float(np.mean(pooled_mse8["free"]))
    want_tau = float(np.mean(pooled_tau["proj_obs"])) > float(np.mean(pooled_tau["free"]))
    assert g["pooled_step8_mse_le_half_free"] is want_mse
    assert g["pooled_tau_b_better_than_free"] is want_tau
    assert payload["summary"]["overall_pass"] is (len(fps) == 3 and all_seeds_ok and want_mse and want_tau)


def test_synthetic_rank_recovery_and_ties() -> None:
    rng = np.random.default_rng(123)
    q, _ = np.linalg.qr(rng.standard_normal((16, 4)), mode="reduced")
    z = rng.standard_normal((256, 4)) @ q.T
    basis, rank, explained = observed_span.fit_observed_span(z, 0.9999)
    assert rank == 4
    assert explained >= 0.9999
    assert basis.shape == (4, 16)
    assert np.allclose(basis @ basis.T, np.eye(4), atol=1e-12)
    # Exact tie returns -1
    assert np.array_equal(_indep_select_time(np.array([[0.3, 0.1, 0.1], [0.3, 0.1, 0.2]])), np.array([-1, 2]))


def test_synthetic_identity_feedback_check() -> None:
    cfg = core.Config(state=16)
    model = core.Core(cfg, jax.random.key(0))
    rng = np.random.default_rng(9)
    z0 = jnp.asarray(rng.standard_normal((4, 16)).astype(np.float32))
    free = np.asarray(jax.vmap(lambda z: model.think(z, 4))(z0))
    from experiments import subspace
    eye_out = np.asarray(subspace.rollout_proj_step(model, z0, jnp.eye(16, dtype=jnp.float32), horizon=4))
    assert float(np.max(np.abs(eye_out - free))) <= 1e-4


def test_saved_replay_and_tamper_rejection() -> None:
    if not OUT_JSON.exists():
        pytest.skip("notes/results/observed-span.json not yet generated")
    raw_text = OUT_JSON.read_text()
    assert "/home/" not in raw_text
    assert "/run/media/" not in raw_text
    assert hashlib.sha256(OUT_JSON.read_bytes()).hexdigest() in OUT_JSON.with_suffix(".md").read_text()
    payload = json.loads(raw_text)
    _indep_verify_payload(payload)

    tampered = copy.deepcopy(payload)
    tampered["seeds"][0]["identity_check"]["passed"] = not payload["seeds"][0]["identity_check"]["passed"]
    with pytest.raises(AssertionError):
        _indep_verify_payload(tampered)

    tampered = copy.deepcopy(payload)
    # Even edits that leave the rank order unchanged must break the published digest.
    tampered["seeds"][0]["sq_dist_curves"]["proj_obs"][0][0] += 0.5
    changed = (json.dumps(tampered, separators=(",", ":"), sort_keys=True) + "\n").encode()
    assert hashlib.sha256(changed).hexdigest() not in OUT_JSON.with_suffix(".md").read_text()

    # Separately verify that replay rejects a physically inconsistent goal distance.
    row = tampered["seeds"][0]
    row["sq_dist_curves"]["proj_obs"][0][row["true_times"][0] - 1] += 0.5
    with pytest.raises(AssertionError):
        _indep_verify_payload(tampered)

"""Tests for J178 stable-span experiment (no J178 training)."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import dense_roundtrip as j177
from experiments import observed_span as j175
from experiments import stable_span as j178
from jepa_play import core

ROOT = Path(__file__).resolve().parent.parent
RESULT_JSON = ROOT / "notes" / "results" / "stable-span.json"


def _independent_select_time(sq_dists: np.ndarray) -> np.ndarray:
    """Exact tie-wrong 1-indexed argmin along axis=-1 (independent of producer)."""
    out = np.empty(sq_dists.shape[0], dtype=np.int32)
    for i, row in enumerate(sq_dists):
        m = np.min(row)
        hits = np.flatnonzero(row == m)
        out[i] = int(hits[0] + 1) if len(hits) == 1 else -1
    return out


def _independent_kendall_tau_b(x: np.ndarray, y: np.ndarray) -> float:
    n = len(x)
    conc = disc = tx = ty = 0
    for i in range(n - 1):
        for j in range(i + 1, n):
            sx = 0 if x[j] == x[i] else (1 if x[j] > x[i] else -1)
            sy = 0 if y[j] == y[i] else (1 if y[j] > y[i] else -1)
            if sx == 0:
                tx += 1
            if sy == 0:
                ty += 1
            if sx * sy > 0:
                conc += 1
            elif sx * sy < 0:
                disc += 1
    n0 = n * (n - 1) // 2
    dx = n0 - tx
    dy = n0 - ty
    if dx <= 0 or dy <= 0:
        return 0.0
    return float((conc - disc) / math.sqrt(dx * dy))


def test_synthetic_rank_recovery() -> None:
    rng = np.random.default_rng(42)
    q, _ = np.linalg.qr(rng.standard_normal((64, 4)))
    coeffs = rng.standard_normal((256, 4))
    z_obs = coeffs @ q.T
    basis, rank, energy = j175.fit_observed_span(z_obs, 0.9999)
    assert rank == 4
    assert energy >= 0.9999
    assert basis.dtype == np.float64
    assert basis.shape == (4, 64)
    np.testing.assert_allclose(basis @ basis.T, np.eye(4), atol=1e-12)


def test_exact_tie_counted_wrong() -> None:
    curves = np.array([
        [1.0, 1.0, 2.0, 3.0],
        [5.0, 2.0, 3.0, 4.0],
        [4.0, 3.0, 3.0, 3.0],
    ], dtype=np.float64)
    pred = _independent_select_time(curves)
    assert pred.tolist() == [-1, 2, -1]


def test_f64_feedback_identity_and_dense_controls() -> None:
    model = core.Core(core.Config(state=64), jax.random.key(99))
    rng = np.random.default_rng(99)
    z0 = rng.standard_normal((8, 64)).astype(np.float32)
    z0_j = jnp.asarray(z0, dtype=jnp.float32)
    free = np.asarray(jax.vmap(lambda z: model.think(z, 8))(z0_j)).astype(np.float64)

    eye = np.eye(64, dtype=np.float64)
    dense = j178.make_dense_ortho_f64(99, 64)
    rank4 = dense[:4].copy()

    with jax.enable_x64():
        id_out = np.asarray(j177.rollout_proj_step_f64(model, z0_j, jnp.asarray(eye, jnp.float64), 8))
        dn_out = np.asarray(j177.rollout_proj_step_f64(model, z0_j, jnp.asarray(dense, jnp.float64), 8))
        r4_out = np.asarray(j177.rollout_proj_step_f64(model, z0_j, jnp.asarray(rank4, jnp.float64), 8))

    assert np.max(np.abs(id_out.astype(np.float64) - free)) <= 1e-4
    assert np.max(np.abs(dn_out.astype(np.float64) - free)) <= 1e-4
    assert np.max(np.abs(r4_out.astype(np.float64) - free)) > 0.1


def test_tamper_rejection() -> None:
    if not RESULT_JSON.exists():
        pytest.skip("stable-span.json not generated yet")
    payload = json.loads(RESULT_JSON.read_text())

    # 1. Missing seed
    bad = copy.deepcopy(payload)
    bad["seeds"].pop()
    with pytest.raises(ValueError):
        j178.validate_payload(bad)

    # 2. Duplicate seed
    bad = copy.deepcopy(payload)
    bad["seeds"][1]["seed"] = bad["seeds"][0]["seed"]
    with pytest.raises(ValueError):
        j178.validate_payload(bad)

    # 3. Missing arm
    bad = copy.deepcopy(payload)
    del bad["seeds"][0]["sq_dist_curves"]["proj_rand"]
    with pytest.raises(ValueError):
        j178.validate_payload(bad)

    # 4. Nonfinite curve entry
    bad = copy.deepcopy(payload)
    bad["seeds"][0]["sq_dist_curves"]["free"][0][0] = float("nan")
    with pytest.raises(ValueError):
        j178.validate_payload(bad)

    # 5. Tampered identity check: passed=True in raw record, but dense delta > 1e-4
    bad = copy.deepcopy(payload)
    bad["seeds"][0]["identity_check"]["dense_rand_max_abs_state_delta"] = 1e-3
    bad["seeds"][0]["identity_check"]["passed"] = True
    summary = j178.summarize_and_gate(bad)
    assert summary["per_seed"][0]["gates"]["identity_ok"] is False
    assert summary["per_seed"][0]["gates"]["passed"] is False
    assert summary["overall_pass"] is False


    payload["seeds"][0]["leakage"]["min_train_test_linf"] = 0
    with pytest.raises(ValueError):
        j178.validate_payload(payload)


@pytest.mark.parametrize("filename", ["stable-span.json", "stable-span-repeat.json"])
def test_independent_saved_replay(filename) -> None:
    payload = json.loads(RESULT_JSON.with_name(filename).read_text())
    j178.validate_payload(payload)
    saved = payload["summary"]

    assert payload["experiment"] == "J178-stable-span"
    seeds = payload["seeds"]
    assert [s["seed"] for s in seeds] == [178, 179, 180]
    fps = [s["predictor_fingerprint"] for s in seeds]
    assert len(set(fps)) == 3
    assert saved["gates"]["distinct_fits"] is True

    arms = ("free", "score_obs", "proj_obs", "proj_rand", "oracle")
    pooled_exact = {a: {"all": 0, "early": 0, "late": 0} for a in arms}
    pooled_mse8 = {a: [] for a in arms}
    pooled_tau = {a: [] for a in arms}
    pooled_paired = {
        ("proj_obs", "free"): {"w_early": 0, "l_early": 0, "w_late": 0, "l_late": 0},
        ("proj_obs", "score_obs"): {"w_early": 0, "l_early": 0, "w_late": 0, "l_late": 0},
        ("proj_obs", "proj_rand"): {"w_early": 0, "l_early": 0, "w_late": 0, "l_late": 0},
        ("score_obs", "free"): {"w_early": 0, "l_early": 0, "w_late": 0, "l_late": 0},
    }

    for s, sr in zip(seeds, saved["per_seed"]):
        assert s["leakage"]["passed"] is True
        tt = np.asarray(s["true_times"], dtype=np.int32)
        assert len(tt) == 512
        for t in range(1, 9):
            assert int(np.sum(tt == t)) == 64

        early = (tt >= 1) & (tt <= 4)
        late = (tt >= 5) & (tt <= 8)
        oracle_curves = np.asarray(s["sq_dist_curves"]["oracle"], dtype=np.float64)
        correct_map: dict[str, np.ndarray] = {}

        for a in arms:
            curves = np.asarray(s["sq_dist_curves"][a], dtype=np.float64)
            errs = np.asarray(s["step_sq_errors"][a], dtype=np.float64)
            assert np.all(np.isfinite(curves)) and np.all(np.isfinite(errs))
            pred = _independent_select_time(curves)
            corr = pred == tt
            correct_map[a] = corr

            ex_all = int(np.sum(corr))
            ex_e = int(np.sum(corr[early]))
            ex_l = int(np.sum(corr[late]))
            assert ex_all == sr["methods"][a]["exact_all"]
            assert ex_e == sr["methods"][a]["exact_1_4"]
            assert ex_l == sr["methods"][a]["exact_5_8"]

            mse8 = float(np.mean(errs[:, 7]))
            assert math.isclose(mse8, sr["methods"][a]["per_time_mse"][7], rel_tol=1e-9, abs_tol=1e-9)

            tau = float(np.mean([_independent_kendall_tau_b(curves[i], oracle_curves[i]) for i in range(512)]))
            assert math.isclose(tau, sr["methods"][a]["mean_kendall_tau_b"], rel_tol=1e-9, abs_tol=1e-9)

            pooled_exact[a]["all"] += ex_all
            pooled_exact[a]["early"] += ex_e
            pooled_exact[a]["late"] += ex_l
            pooled_mse8[a].append(mse8)
            pooled_tau[a].append(tau)

        assert int(np.sum(correct_map["oracle"])) == 512
        idc = s["identity_check"]
        worse = max(idc["eye_max_abs_state_delta"], idc["dense_rand_max_abs_state_delta"])
        assert sr["gates"]["identity_ok"] is (worse <= 1e-4)

        assert idc["max_abs_state_delta"] == worse
        assert idc["passed"] is (worse <= 1e-4)
        counts = {a: int(c[late].sum()) for a, c in correct_map.items()}
        gates = {
            "coverage_disjoint_ok": True, "oracle_perfect": True, "identity_ok": worse <= 1e-4,
            "proj_obs_early_ge_95": int(correct_map["proj_obs"][early].sum()) >= 244,
            "proj_obs_late_ge_95": counts["proj_obs"] >= 244,
            "proj_obs_late_gain_free_ge_5pp": counts["proj_obs"] - counts["free"] >= 13,
            "proj_obs_late_gain_rand_ge_15pp": counts["proj_obs"] - counts["proj_rand"] >= 39,
        }
        assert sr["gates"] == dict(gates, passed=all(gates.values()))

        for a, b in pooled_paired:
            ca, cb = correct_map[a], correct_map[b]
            key = f"{a}_vs_{b}"
            we, le = int(np.sum(ca[early] & ~cb[early])), int(np.sum(~ca[early] & cb[early]))
            wl, ll = int(np.sum(ca[late] & ~cb[late])), int(np.sum(~ca[late] & cb[late]))
            assert sr["paired"][key]["t_1_4"] == {"wins": we, "losses": le}
            assert sr["paired"][key]["t_5_8"] == {"wins": wl, "losses": ll}
            pooled_paired[(a, b)]["w_early"] += we
            pooled_paired[(a, b)]["l_early"] += le
            pooled_paired[(a, b)]["w_late"] += wl
            pooled_paired[(a, b)]["l_late"] += ll

    for a in arms:
        assert saved["pooled"][a]["exact_all"] == pooled_exact[a]["all"]
        assert saved["pooled"][a]["exact_1_4"] == pooled_exact[a]["early"]
        assert saved["pooled"][a]["exact_5_8"] == pooled_exact[a]["late"]

    g = saved["gates"]
    mse8_po = float(np.mean(pooled_mse8["proj_obs"]))
    mse8_fr = float(np.mean(pooled_mse8["free"]))
    tau_po = float(np.mean(pooled_tau["proj_obs"]))
    tau_fr = float(np.mean(pooled_tau["free"]))
    assert g["pooled_step8_mse_le_half_free"] is (mse8_po <= 0.5 * mse8_fr)
    assert g["pooled_tau_b_better_than_free"] is (tau_po > tau_fr)
    expected_pass = (
        g["distinct_fits"]
        and all(sr["gates"]["passed"] for sr in saved["per_seed"])
        and g["pooled_step8_mse_le_half_free"]
        and g["pooled_tau_b_better_than_free"]
    )
    assert saved["overall_pass"] is expected_pass
    gain = (pooled_exact["proj_obs"]["late"] - pooled_exact["score_obs"]["late"]) / 768
    assert g["feedback_late_gain_vs_score_obs"] == pytest.approx(gain)
    assert g["feedback_late_gain_vs_score_obs_ge_2pp"] is (gain >= 0.02)
    for (a, b), totals in pooled_paired.items():
        paired = saved["paired_pooled"][f"{a}_vs_{b}"]
        for span, part in [("t_1_4", "early"), ("t_5_8", "late")]:
            assert paired[span] == {"wins": totals["w_"+part], "losses": totals["l_"+part]}

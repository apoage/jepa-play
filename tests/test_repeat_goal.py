"""Unit tests for J37 repeated-observation endpoint calibration."""
from __future__ import annotations

import json
from pathlib import Path

import jax
import numpy as np
import pytest

from experiments.horizon import ABSTAIN, TIE
from experiments.repeat_goal import (
    ARM_NAMES,
    apply_endpoint_veto,
    generate_repeated_observations,
    score_and_gate_repeat_goal,
    unit_normalize_jax,
)


def test_unit_normalize_jax_scoped_x64():
    with jax.enable_x64(True):
        raw = np.array([[3.0, 4.0, 0.0], [1.0, -2.0, 2.0]], dtype=np.float64)
        out = np.asarray(unit_normalize_jax(raw, axis=-1))
        assert out.dtype == np.float64
        np.testing.assert_allclose(np.linalg.norm(out, axis=-1), 1.0, atol=1e-14)


def test_veto_boundary_and_never_revives_refusal():
    thr = 0.04
    # Exact boundary is NOT vetoed (strictly greater than threshold)
    assert apply_endpoint_veto("e0:0:1", 0.04, thr) == "e0:0:1"
    # Slightly above boundary IS vetoed
    assert apply_endpoint_veto("e0:0:1", 0.0400001, thr) == ABSTAIN
    # Below boundary stays accepted
    assert apply_endpoint_veto("e0:0:1", 0.039, thr) == "e0:0:1"
    # Refusals are never revived even with 0 residual
    assert apply_endpoint_veto(ABSTAIN, 0.0, thr) == ABSTAIN
    assert apply_endpoint_veto(TIE, 0.0, thr) == TIE


def test_repeated_observations_shape_norm_and_matched_noise():
    with jax.enable_x64(True):
        dim = 12
        n_triplets = 4
        rng = np.random.default_rng(123)
        noiseless = []
        obs1 = []
        triplet_ids = []
        for t in range(n_triplets):
            base = rng.standard_normal(dim)
            base /= np.linalg.norm(base)
            noise1 = 0.01 * rng.standard_normal(dim)
            for _ in range(3):
                noiseless.append(base)
                g1 = base + noise1
                obs1.append(g1 / np.linalg.norm(g1))
                triplet_ids.append(t)
        queries = {
            "noiseless_goals": np.asarray(noiseless, dtype=np.float64),
            "goals": np.asarray(obs1, dtype=np.float64),
            "triplet_ids": triplet_ids,
        }
        rep = generate_repeated_observations(seed=47, queries=queries, n_extra=3, noise_std=0.01)
        assert rep["extra_obs"].shape == (12, 3, dim)
        assert rep["obs4_mean"].shape == (12, dim)
        np.testing.assert_allclose(np.linalg.norm(rep["extra_obs"], axis=-1), 1.0, atol=1e-14)
        np.testing.assert_allclose(np.linalg.norm(rep["obs4_mean"], axis=-1), 1.0, atol=1e-14)
        # Same triplet shares identical matched noise, so identical extra_obs & obs4_mean here
        for t in range(n_triplets):
            s = t * 3
            np.testing.assert_allclose(rep["extra_obs"][s], rep["extra_obs"][s + 1], atol=1e-15)
            np.testing.assert_allclose(rep["extra_obs"][s], rep["extra_obs"][s + 2], atol=1e-15)
            np.testing.assert_allclose(rep["obs4_mean"][s], rep["obs4_mean"][s + 1], atol=1e-15)
        # Obs1 is preserved exactly
        np.testing.assert_allclose(rep["obs1"], queries["goals"], atol=1e-15)


def test_paired_gains_and_losses_synthetic():
    rows = [
        # positive: gain (obs1 vetoed, obs4 exact)
        {
            "triplet_id": 0, "class": "positive", "truth": "e0:0:1", "pos_truth": "e0:0:1",
            "obs1_calls": 1, "obs4_calls": 1,
            "obs1_raw_pick": "e0:0:1", "obs1_veto_pick": ABSTAIN,
            "obs4_raw_pick": "e0:0:1", "obs4_veto_pick": "e0:0:1",
        },
        # near_absent: gain (obs1 accepted wrong, obs4 vetoed)
        {
            "triplet_id": 0, "class": "near_absent", "truth": "n0:0:1", "pos_truth": "e0:0:1",
            "obs1_calls": 1, "obs4_calls": 1,
            "obs1_raw_pick": "e0:0:1", "obs1_veto_pick": "e0:0:1",
            "obs4_raw_pick": "e0:0:1", "obs4_veto_pick": ABSTAIN,
        },
        # far_absent: both good (both refused)
        {
            "triplet_id": 0, "class": "far_absent", "truth": "x:0:1", "pos_truth": "e0:0:1",
            "obs1_calls": 2, "obs4_calls": 2,
            "obs1_raw_pick": ABSTAIN, "obs1_veto_pick": ABSTAIN,
            "obs4_raw_pick": ABSTAIN, "obs4_veto_pick": ABSTAIN,
        },
    ]
    res = score_and_gate_repeat_goal(rows, {"obs1": 4, "obs4": 4}, data_checks_pass=True)
    p = res["paired_obs4_veto_vs_obs1_veto"]
    assert p["positive"] == {"gains": 1, "losses": 0, "both_good": 0, "both_bad": 0}
    assert p["near_absent"] == {"gains": 1, "losses": 0, "both_good": 0, "both_bad": 0}
    assert p["far_absent"] == {"gains": 0, "losses": 0, "both_good": 1, "both_bad": 0}
    # Not 48/48 so gates fail as expected
    assert not res["arms"]["obs4_veto"]["pass"]


def test_saved_results_gate_reconstruction_and_no_leakage():
    path = Path("notes/results/repeat-goal.json")
    if not path.exists():
        pytest.skip("repeat-goal.json not yet generated")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["experiment"] == "J37-repeat-goal"
    assert data["seeds"] == [47, 48, 49]
    for r in data["results"]:
        assert r["data_checks_pass"] is True
        assert not any(r["disjoint_check"].values())
        assert not any(r["alternative_check"].values())
        assert len(r["rows"]) == 144
        # Verify veto boundary matches saved unrounded residuals & base_q95
        thr = r["base_q95_rad"]
        for row in r["rows"]:
            assert apply_endpoint_veto(row["obs1_raw_pick"], row["obs1_res"], thr) == row["obs1_veto_pick"]
            assert apply_endpoint_veto(row["obs4_raw_pick"], row["obs4_res"], thr) == row["obs4_veto_pick"]
        # Reconstruct gates independently
        for arm in ARM_NAMES:
            summary = r["arms"][arm]
            wrong = 0
            valid = True
            for kind in ("positive", "near_absent", "far_absent"):
                rows = [x for x in r["rows"] if x["class"] == kind]
                assert len(rows) == 48
                exact = sum(x[arm + "_pick"] == x["truth"] for x in rows)
                refused = sum(x[arm + "_pick"] in (ABSTAIN, TIE) for x in rows)
                counts = summary["by_class"][kind]
                assert (exact, refused, 48 - exact - refused) == (
                    counts["exact"], counts["refused"], counts["wrong"])
                wrong += 48 - exact - refused
                valid &= (exact >= 44 if kind == "positive" else refused == 48)
            calls = sum(x[arm[:4] + "_calls"] for x in r["rows"])
            assert calls == r["physical_lookup_calls"][arm[:4]]
            assert summary["pass"] == (valid and wrong == 0)
        # No weights or vectors saved
        assert "local_maps" not in r
        assert "goals" not in r["rows"][0]
        assert "starts" not in r["rows"][0]

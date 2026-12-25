"""Unit tests for J32 horizon recognition (no full benchmark, no global x64 change)."""
from __future__ import annotations

import json
from pathlib import Path

import jax
import pytest
import jax.numpy as jnp
import numpy as np

from experiments.horizon import (
    ABSTAIN,
    TIE,
    check_gates,
    compute_cutoffs,
    compute_loo_residuals,
    plan_horizon,
    remap_plan_str,
    score_rows,
)


@pytest.fixture(autouse=True)
def local_precision():
    with jax.enable_x64():
        yield




def _explicit_loo_residuals(
    x: np.ndarray,
    y: np.ndarray,
    cluster_ids: np.ndarray,
    ridge: float = 0.01,
) -> np.ndarray:
    """Reference leave-one-out angular residuals by explicit refit."""
    dim = x.shape[1]
    eye = ridge * np.eye(dim, dtype=np.float64)
    out = np.empty(x.shape[0], dtype=np.float64)
    for i in range(x.shape[0]):
        k = cluster_ids[i]
        idx = np.array([j for j in range(x.shape[0]) if cluster_ids[j] == k and j != i])
        xk = x[idx].astype(np.float64)
        yk = y[idx].astype(np.float64)
        wk = np.linalg.solve(xk.T @ xk + eye, xk.T @ yk)
        pred = x[i].astype(np.float64) @ wk
        p_u = pred / np.linalg.norm(pred)
        y_u = y[i].astype(np.float64) / np.linalg.norm(y[i].astype(np.float64))
        cos_sim = float(np.clip(np.dot(p_u, y_u), -1.0, 1.0))
        out[i] = float(np.arccos(cos_sim))
    return out


def test_calibration_leverage_matches_explicit_loo() -> None:
    rng = np.random.default_rng(7)
    x = rng.standard_normal((12, 3))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = x @ np.eye(3) + 0.02 * rng.standard_normal((12, 3))
    y /= np.linalg.norm(y, axis=1, keepdims=True)
    cids = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1], dtype=np.int32)

    fast = compute_loo_residuals(x, y, cids, ridge=0.05)
    ref = _explicit_loo_residuals(x, y, cids, ridge=0.05)
    np.testing.assert_allclose(fast, ref, atol=1e-4)

    q95, cutoffs = compute_cutoffs(fast, max_horizon=3)
    assert np.isclose(q95, np.quantile(fast, 0.95, method="higher"))
    assert np.isclose(cutoffs[3], np.sqrt(3.0) * q95)


def test_toy_order_sensitive_planning() -> None:
    # 90-degree rotation around z, and swap y<->z (non-commuting in 3D).
    rot_z = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    swap_yz = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    maps = jnp.asarray(np.stack([rot_z, swap_yz], axis=0))

    start = np.array([[0.6, 0.8, 0.0]])
    goal_01 = (start @ rot_z) @ swap_yz
    goal_10 = (start @ swap_yz) @ rot_z
    assert not np.allclose(goal_01, goal_10)

    res_01 = plan_horizon(start, goal_01, maps, max_horizon=2, cutoffs=None)
    res_10 = plan_horizon(start, goal_10, maps, max_horizon=2, cutoffs=None)
    assert res_01["accepted_picks"] == ["01"]
    assert res_10["accepted_picks"] == ["10"]


def test_tie_and_abstain_behavior() -> None:
    # Two identical maps create an exact tie.
    eye = np.eye(3)
    maps = jnp.asarray(np.stack([eye, eye], axis=0))
    start = np.array([[0.6, 0.8, 0.0]])
    goal = np.array([[1.0, 0.0, 0.0]])
    tied = plan_horizon(start, goal, maps, max_horizon=1, cutoffs=None)
    assert tied["forced_picks"] == [TIE]
    assert tied["accepted_picks"] == [TIE]

    # Orthogonal goal exceeds small cutoff -> ABSTAIN.
    rot_z = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    swap_yz = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    maps2 = jnp.asarray(np.stack([rot_z, swap_yz], axis=0))
    far_goal = np.array([[0.2, 0.3, 0.93]])
    far_goal /= np.linalg.norm(far_goal, axis=-1, keepdims=True)
    cutoffs = {1: 0.01, 2: 0.01}
    abstained = plan_horizon(start, far_goal, maps2, max_horizon=2, cutoffs=cutoffs)
    assert abstained["accepted_picks"] == [ABSTAIN]
    assert abstained["forced_picks"] != [ABSTAIN]


def test_anonymous_permutation_remap() -> None:
    rot_z = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    swap_yz = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    maps = jnp.asarray(np.stack([rot_z, swap_yz], axis=0))
    maps_swapped = jnp.asarray(np.stack([swap_yz, rot_z], axis=0))

    start = np.array([[0.6, 0.8, 0.0]])
    goal = (start @ rot_z) @ swap_yz
    p0 = plan_horizon(start, goal, maps, max_horizon=2, cutoffs=None)["accepted_picks"][0]
    p1 = plan_horizon(start, goal, maps_swapped, max_horizon=2, cutoffs=None)[
        "accepted_picks"
    ][0]
    assert p0 == remap_plan_str(p1, swap=1)
    assert remap_plan_str(ABSTAIN, swap=1) == ABSTAIN
    assert remap_plan_str(TIE, swap=1) == TIE


def test_saved_results_recalculate_gates() -> None:
    path = Path("notes/results/horizon.json")
    assert path.exists(), "Run experiments.horizon first"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["seeds"] == [32, 33, 34]
    assert data["all_seeds_pass"] is True

    for r in data["results"]:
        rows = r["rows"]
        assert len(rows) == 640
        for L in range(1, 6):
            assert sum(1 for row in rows if row["length"] == L) == 128

        recalc = score_rows(rows)
        assert recalc["summary"] == r["summary"]
        assert recalc["per_length"] == r["per_length"]

        gates = check_gates(recalc["summary"], r["disjoint_check"], r["shortest_check"])
        assert gates == r["gates"]
        assert all(gates.values())


def test_independent_horizon_decisions():
    from collections import Counter
    from math import sqrt

    path = Path(__file__).resolve().parents[1] / "notes/results/horizon.json"
    runs = json.loads(path.read_text())["results"]
    assert [r["seed"] for r in runs] == [32, 33, 34]
    for run in runs:
        rows = run["rows"]
        assert Counter(r["truth"] for r in rows) == {
            format(i, f"0{n}b"): 128 // (2**n)
            for n in range(1, 6) for i in range(2**n)
        }
        for r in rows:
            assert len(r["truth"]) == r["length"]
            for h in (4, 5):
                forced = r[f"h{h}_forced_pick"]
                assert 1 <= len(forced) <= h and set(forced) <= {"0", "1"}
                limit = sqrt(len(forced)) * run["base_q95_rad"]
                assert limit == pytest.approx(run["cutoffs_rad"][str(len(forced))])
                residual = r[f"h{h}_residual"]
                # Saved residuals are rounded to eight decimals.
                assert abs(residual - limit) > 5e-9
                assert r[f"h{h}_pick"] == (forced if residual <= limit else ABSTAIN)
        short = [r for r in rows if r["length"] <= 4]
        long = [r for r in rows if r["length"] == 5]
        for h in (4, 5):
            assert sum(r[f"h{h}_pick"] == r["truth"] for r in short) >= 480
        assert sum(r["h4_pick"] not in (ABSTAIN, r["truth"]) for r in short) <= 3
        assert sum(r["h4_pick"] == ABSTAIN for r in long) >= 125
        assert sum(r["h5_pick"] == r["truth"] for r in long) >= 120
        assert sum(r["h4_pick"] == ABSTAIN and r["h5_pick"] == r["truth"] for r in long) >= 118
        assert not any(run["disjoint_check"].values())
        assert run["shortest_check"] == {"length5_checked": 128, "shorter_path_hits": 0}

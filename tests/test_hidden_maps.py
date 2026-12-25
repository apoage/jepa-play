"""CPU fixture tests for J21-hidden-maps."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import jax
import jax.numpy as jnp
import numpy as np

from experiments.hidden_maps import (
    MIXED_PLAN_INDICES,
    PLAN_NAMES,
    PLANS,
    check_gates,
    exact_join_absent,
    fit_ridge_maps,
    haar_orthogonal,
    plan_two_step,
    spectral_partition,
    unit_rows,
)


@pytest.fixture(autouse=True)
def local_precision():
    with jax.enable_x64():
        yield


def test_spectral_partition_permutation_invariance() -> None:
    """Reordering demo rows produces the same partition up to cluster swap."""
    rng = np.random.default_rng(7)
    m0 = haar_orthogonal(rng, 4)
    m1 = haar_orthogonal(rng, 4)
    x0 = unit_rows(rng.standard_normal((6, 4)))
    x1 = unit_rows(rng.standard_normal((6, 4)))
    x = np.concatenate([x0, x1], axis=0)
    y = np.concatenate([x0 @ m0, x1 @ m1], axis=0)

    c_orig = spectral_partition(x, y, sigma=0.05)
    c_rev = spectral_partition(x[::-1], y[::-1], sigma=0.05)[::-1]
    assert np.array_equal(c_orig, c_rev) or np.array_equal(c_orig, 1 - c_rev)


def test_plan_two_step_strict_ties() -> None:
    """Identical maps produce ties and are rejected (-1)."""
    eye = jnp.eye(4, dtype=jnp.float64)
    maps = jnp.stack([eye, eye], axis=0)
    starts = np.array([[1.0, 0.0, 0.0, 0.0]])
    goals = np.array([[1.0, 0.0, 0.0, 0.0]])
    picks, _ = plan_two_step(starts, goals, maps)
    assert picks[0] == -1


def test_plan_two_step_order_sensitive() -> None:
    """Non-commuting maps distinguish 01 from 10."""
    # Swap axes vs negate axis: non-commuting 2D orthogonal maps
    m0 = jnp.array([[0.0, 1.0], [1.0, 0.0]], dtype=jnp.float64)
    m1 = jnp.array([[1.0, 0.0], [0.0, -1.0]], dtype=jnp.float64)
    maps = jnp.stack([m0, m1], axis=0)
    start = np.array([[1.0, 0.0]])
    goal_01 = (start @ np.asarray(m0)) @ np.asarray(m1)
    goal_10 = (start @ np.asarray(m1)) @ np.asarray(m0)

    pick_01, _ = plan_two_step(start, goal_01, maps)
    pick_10, _ = plan_two_step(start, goal_10, maps)
    assert pick_01[0] == PLANS.index((0, 1))
    assert pick_10[0] == PLANS.index((1, 0))


def test_exact_join_absent_fixture() -> None:
    x_demo = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    y_demo = np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=np.float32)
    q_s = np.array([[0.6, 0.8]], dtype=np.float32)
    q_m = np.array([[-0.8, 0.6]], dtype=np.float32)
    q_g = np.array([[-0.6, -0.8]], dtype=np.float32)
    hits = exact_join_absent(x_demo, y_demo, q_s, q_m, q_g)
    path = exact_join_absent(x_demo, y_demo, x_demo[:1], y_demo[:1], y_demo[1:])
    assert path["exact_paths"] == 1
    assert hits == {"start_hits": 0, "mid_hits": 0, "goal_hits": 0, "exact_paths": 0}


def test_fit_ridge_maps_recovers_linear_map() -> None:
    rng = np.random.default_rng(11)
    m0 = haar_orthogonal(rng, 3)
    m1 = haar_orthogonal(rng, 3)
    x0 = unit_rows(rng.standard_normal((10, 3)))
    x1 = unit_rows(rng.standard_normal((10, 3)))
    x = np.concatenate([x0, x1], axis=0)
    y = np.concatenate([x0 @ m0, x1 @ m1], axis=0)
    c = np.array([0] * 10 + [1] * 10, dtype=np.int32)
    fitted = np.asarray(fit_ridge_maps(x, y, c, ridge=1e-6))
    assert np.allclose(fitted[0], m0, atol=1e-4)
    assert np.allclose(fitted[1], m1, atol=1e-4)


def test_saved_results_counts_and_gates() -> None:
    """Independently verify saved counts and gates from per-query truth/picks."""
    path = Path(__file__).resolve().parents[1] / "notes/results/hidden-maps.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["seeds"] == [21, 22, 23]
    assert [r["seed"] for r in data["results"]] == data["seeds"]
    for r in data["results"]:
        assert r["reversed_primary"]["partition_match"]
        assert r["reversed_primary"]["matches_primary_picks"]
        assert not any(r["join_check"].values())
        assert r["exact_join_control"] == {"plan_correct": 0, "plan_total": 128}
        primary = r["primary"]
        assert primary["cluster_correct"] >= 173
        assert primary["plan_correct"] >= 112
        assert primary["mixed_correct"] >= 56
        assert primary["plan_correct"] - r["random_control"]["plan_correct"] >= 32
        assert r["oracle"]["plan_correct"] >= 120
        for key in ("primary", "random_control", "oracle"):
            block = r[key]
            truth = block["truth"]
            picks = block["picks"]
            assert truth == primary["truth"]
            assert all(truth.count(plan) == 32 for plan in PLAN_NAMES)
            assert len(truth) == block["plan_total"] == 128
            assert len(picks) == 128
            recount = sum(1 for t, p in zip(truth, picks) if t == p)
            assert recount == block["plan_correct"]
            mixed_recount = sum(
                1 for t, p in zip(truth, picks)
                if t in (PLAN_NAMES[MIXED_PLAN_INDICES[0]], PLAN_NAMES[MIXED_PLAN_INDICES[1]]) and t == p
            )
            assert mixed_recount == block["mixed_correct"]
        assert r["gates"] == check_gates(r)
        assert r["all_gates_pass"] == all(r["gates"].values())

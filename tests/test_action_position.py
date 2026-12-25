"""Focused CPU unit tests for J34 action_position (no benchmark refit)."""
from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.action_position import (
    dedup_retrieved,
    placement_lookup_key,
    rerank_all_placements,
    run_position_arms,
    score_and_gate_positions,
    select_best_candidate,
)
from experiments.horizon import ABSTAIN, TIE
from experiments.missing_action import ActionStore


@pytest.fixture(autouse=True)
def _enable_x64():
    with jax.enable_x64():
        yield


def _rot2(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _noncommuting_3d() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Rotations about different axes do not commute.
    w_a = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    w_b = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    w_r = _rot2(0.37)
    return w_a, w_b, w_r


def test_endpoint_key_inversion_order_noncommuting() -> None:
    w_a, w_b, w_r = _noncommuting_3d()
    assert not np.allclose(w_a @ w_b, w_b @ w_a)
    s = np.array([1.0, 2.0, -0.5], dtype=np.float64)
    s /= np.linalg.norm(s)

    # First: g = s @ w_r @ w_a @ w_b => g @ w_b.T @ w_a.T == s @ w_r
    g_first = s @ w_r @ w_a @ w_b
    x_f, y_f = placement_lookup_key(s, g_first, w_a, w_b, "first")
    np.testing.assert_allclose(x_f, s, atol=1e-12)
    np.testing.assert_allclose(y_f, s @ w_r, atol=1e-12)
    # Wrong order (w_a.T @ w_b.T) should NOT match.
    wrong_y = g_first @ w_a.T @ w_b.T
    assert not np.allclose(wrong_y, s @ w_r, atol=1e-3)

    # Last: g = s @ w_a @ w_b @ w_r => s @ w_a @ w_b is input to w_r.
    g_last = s @ w_a @ w_b @ w_r
    x_l, y_l = placement_lookup_key(s, g_last, w_a, w_b, "last")
    np.testing.assert_allclose(x_l, s @ w_a @ w_b, atol=1e-12)
    np.testing.assert_allclose(y_l, g_last, atol=1e-12)
    np.testing.assert_allclose(x_l @ w_r, y_l, atol=1e-12)


def test_no_store_access_on_local_success() -> None:
    w_a, w_b, w_r = _noncommuting_3d()
    local_maps = jnp.asarray(np.stack([w_a, w_b], axis=0), dtype=jnp.float64)
    store = ActionStore(["op_0"], np.stack([w_r], axis=0))
    s = np.array([[1.0, 2.0, -0.5]], dtype=np.float64)
    s /= np.linalg.norm(s)
    g = s @ w_a @ w_b
    cutoffs = {1: 0.05, 2: 0.05, 3: 0.05, 4: 0.05, 5: 0.05}

    out = run_position_arms(s, g, local_maps, cutoffs, store=store)
    assert store.lookup_calls == 0
    assert out["primary"]["calls"] == [0]
    assert out["full_12"]["calls"] == [0]
    assert out["primary"]["picks"] == ["01"]


def test_repeated_id_dedup() -> None:
    w0 = np.eye(3, dtype=np.float64)
    w1 = _rot2(0.5)
    ids, maps = dedup_retrieved([("op_1", w1), ("op_0", w0), ("op_1", w1), ("op_0", w0)])
    assert ids == ["op_1", "op_0"]
    assert len(maps) == 2
    np.testing.assert_allclose(maps[0], w1)
    np.testing.assert_allclose(maps[1], w0)


def test_tie_refuses() -> None:
    pick, route, _ = select_best_candidate([("op_0:0:1", 0.01), ("0:op_0:1", 0.01)], cutoff=0.1)
    assert pick == TIE
    assert route == "EXT_TIE"


def test_unseen_rejection() -> None:
    w_a, w_b, w_r = _noncommuting_3d()
    local_maps = jnp.asarray(np.stack([w_a, w_b], axis=0), dtype=jnp.float64)
    s = np.array([1.0, 0.2, -0.3], dtype=np.float64)
    s /= np.linalg.norm(s)
    # Generic direction far from any rollout of w_r, w_a, w_b.
    g = np.array([0.4, -0.5, 0.75], dtype=np.float64)
    g /= np.linalg.norm(g)
    pick, route, res = rerank_all_placements(
        s, g, local_maps, ["op_0"], [w_r], cutoff_l3=0.01
    )
    assert pick == ABSTAIN
    assert route == "EXT_ABSTAIN"
    assert res > 0.01


def test_saved_results_independent_recalc() -> None:
    path = Path(__file__).resolve().parents[1] / "notes/results/action-position.json"
    assert path.stat().st_size < 800_000
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["seeds"] == [38, 39, 40]
    for r in data["results"]:
        rows = r["rows"]
        assert len(rows) == 448
        recalc = score_and_gate_positions(rows, r["physical_lookup_calls"])
        for arm in ("primary", "fixed_middle", "full_12"):
            assert recalc[arm]["by_set"] == r[arm]["by_set"]
            assert recalc[arm]["absent_abstain"] == r[arm]["absent_abstain"]
            assert recalc[arm]["total_wrong"] == r[arm]["total_wrong"]
            assert recalc[arm]["total_calls"] == r[arm]["total_calls"]
            assert recalc[arm]["gates"] == r[arm]["gates"]
        assert [x["seed"] for x in data["results"]] == data["seeds"]
        for prefix, arm, limit in (("primary", "primary", 4), ("mid", "fixed_middle", 4),
                                   ("c12", "full_12", 12)):
            calls = 0
            passes = True
            for name, stats in r[arm]["by_set"].items():
                group = [row for row in rows if row["set"] == name]
                assert len(group) == 64
                correct = recalled = 0
                for row in group:
                    pick = row[prefix + "_pick"]
                    ids = row[prefix + "_ret"]
                    n = row[prefix + "_calls"]
                    calls += n
                    assert len(set(ids)) == len(ids) <= n
                    assert n == (0 if row[prefix + "_route"] in ("H2", "H5") else limit)
                    assert row["primary_ret"] == row["mid_ret"]
                    truth = row["truth"]
                    ext = next((s for s in truth.split(":") if s.startswith("e")), None)
                    assert row["true_ext"] == ext
                    recalled += ext in ids
                    correct += pick == truth
                    if name.startswith("abs_"):
                        assert pick in (TIE, ABSTAIN)
                    if pick not in (TIE, ABSTAIN):
                        assert pick == truth
                        assert ext is None or ext in ids
                assert (correct, recalled) == (stats["exact"], stats["recalled"])
                if name.startswith("ext_"):
                    passes &= correct >= 58
                elif name == "local_l3":
                    passes &= correct >= 60
            assert calls == r["physical_lookup_calls"][prefix]
            assert passes == r[arm]["all_gates_pass"]

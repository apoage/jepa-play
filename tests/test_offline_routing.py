"""Tests for J42 offline-first routing with anonymous local maps."""
from __future__ import annotations

import inspect
import json
import math
from pathlib import Path

import jax
import numpy as np
import pytest

from experiments.offline_routing import (
    ANGLE_THRESHOLD_RAD,
    JSON_PATH,
    N_NONLOCAL,
    N_QUERIES,
    TIE_ATOL,
    evaluate_seed_verdict,
    run_connected_policy,
    run_offline_policy,
    select_local_plan_with_veto,
    select_retrieved_plan_with_veto,
)


@pytest.fixture(autouse=True)
def _scoped_x64():
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev)


class _DummyStore:
    def __init__(self, maps: dict[str, np.ndarray]):
        self._entries = list(maps.items())
        self.lookup_calls = 0

    def reset_counter(self) -> None:
        self.lookup_calls = 0

    def lookup(self, desired_in: np.ndarray, desired_out: np.ndarray):
        self.lookup_calls += 1
        x = desired_in / np.linalg.norm(desired_in)
        y = desired_out / np.linalg.norm(desired_out)
        best_oid, best_w, best_score = None, None, -2.0
        for oid, w in self._entries:
            pred = x @ w
            score = float(np.dot(pred / np.linalg.norm(pred), y))
            if score > best_score:
                best_oid, best_w, best_score = oid, w, score
        return best_oid, best_w


def test_offline_policy_has_no_store_access():
    sig = inspect.signature(run_offline_policy)
    assert "store" not in sig.parameters
    eye = np.eye(4, dtype=np.float64)
    starts = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    goals = np.array([[0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    out = run_offline_policy(starts, goals, (eye, eye))
    assert out["lookup_calls"] == 0
    assert len(out["decisions"]) == 1
    assert out["decisions"][0]["accepted"] is False


def test_local_tie_and_angle_boundaries():
    eye = np.eye(4, dtype=np.float64)
    start = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    # Identical maps W_0 == W_1 produce an exact 8-way tie -> abstain with reason "tie".
    res_tie = select_local_plan_with_veto(start, start, (eye, eye), tie_atol=TIE_ATOL)
    assert res_tie["accepted"] is False
    assert res_tie["reason"] == "tie"
    assert res_tie["pick"] is None

    # Distinct maps so (0, 0, 0) is a unique winner.
    w0 = np.eye(4, dtype=np.float64)
    theta = 0.5
    c, s = math.cos(theta), math.sin(theta)
    w1 = np.array(
        [
            [c, -s, 0.0, 0.0],
            [s, c, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    eps = 1e-3
    below = ANGLE_THRESHOLD_RAD - eps
    above = ANGLE_THRESHOLD_RAD + eps
    g_below = np.array([math.cos(below), math.sin(below), 0.0, 0.0], dtype=np.float64)
    g_above = np.array([math.cos(-above), math.sin(-above), 0.0, 0.0], dtype=np.float64)

    res_below = select_local_plan_with_veto(start, g_below, (w0, w1))
    assert res_below["accepted"] is True
    assert res_below["pick"] == [0, 0, 0]

    res_above = select_local_plan_with_veto(start, g_above, (w0, w1))
    assert res_above["accepted"] is False
    assert res_above["reason"] == "angle_veto"
    assert res_above["pick"] is None


def test_retrieved_tie_and_angle_boundaries():
    eye = np.eye(4, dtype=np.float64)
    start = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    # Empty candidates -> abstain.
    res_empty = select_retrieved_plan_with_veto(start, start, {}, (eye, eye))
    assert res_empty["accepted"] is False
    assert res_empty["reason"] == "no_candidates"

    # Identical local maps -> suffix tie.
    res_tie = select_retrieved_plan_with_veto(start, start, {"a": eye}, (eye, eye))
    assert res_tie["accepted"] is False
    assert res_tie["reason"] == "tie"

    # Unique winner with angle just above threshold -> angle_veto.
    theta = 0.5
    c, s = math.cos(theta), math.sin(theta)
    w1 = np.array(
        [
            [c, -s, 0.0, 0.0],
            [s, c, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    above = ANGLE_THRESHOLD_RAD + 1e-3
    g_above = np.array([math.cos(-above), math.sin(-above), 0.0, 0.0], dtype=np.float64)
    res_veto = select_retrieved_plan_with_veto(start, g_above, {"a": eye}, (eye, w1))
    assert res_veto["accepted"] is False
    assert res_veto["reason"] == "angle_veto"


def test_connected_preserves_local_picks_and_counts_calls():
    eye = np.eye(4, dtype=np.float64)
    store = _DummyStore({"op0": eye})
    starts = np.array(
        [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    goals = np.array(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    offline_decisions = [
        {"accepted": True, "pick": [0, 1, 0], "best_cosine": 0.999, "angle_rad": 0.02},
        {"accepted": False, "pick": None, "best_cosine": 0.0, "angle_rad": 1.57},
    ]
    out = run_connected_policy(
        store, starts, goals, (eye, eye), (eye, eye), offline_decisions
    )
    assert out["lookup_calls"] == 4
    assert out["decisions"][0]["route"] == "local_preserved"
    assert out["decisions"][0]["pick"] == ["local", 0, 1, 0]
    assert out["decisions"][0]["calls"] == 0
    assert out["decisions"][1]["calls"] == 4


def test_saved_json_independent_gate_reconstruction():
    path = Path(JSON_PATH)
    if not path.exists():
        pytest.skip("notes/results/offline-routing.json not yet generated")

    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["experiment"] == "J42-offline-routing"
    assert report["config"]["seeds"] == [62, 63, 64]
    assert report["config"]["angle_threshold_rad"] == ANGLE_THRESHOLD_RAD
    assert report["config"]["tie_atol"] == TIE_ATOL

    for s in report["seeds"]:
        cluster_map = s["em"]["cluster_alignment"]
        opaque_to_true = s["opaque_to_true"]
        queries = s["queries"]
        assert len(queries) == 384

        off_loc_exact = 0
        off_nonloc_ref = 0
        off_wrong = 0
        conn_idx_exact = 0
        conn_abs_ref = 0
        conn_wrong = 0
        conn_calls_sum = 0
        preserved = True
        calls_ok = True

        for q in queries:
            qtype = q["type"]
            t_first, t_a, t_b = q["truth"]
            off = q["offline"]
            conn = q["connected"]

            if off["accepted"]:
                p_c, p_a, p_b = [cluster_map[int(v)] for v in off["pick"]]
                if qtype == "local" and (p_c, p_a, p_b) == (t_first, t_a, t_b):
                    off_loc_exact += 1
                else:
                    off_wrong += 1
                expected = ["local", off["pick"][0], off["pick"][1], off["pick"][2]]
                if conn["route"] != "local_preserved" or conn["pick"] != expected:
                    preserved = False
                if conn["calls"] != 0:
                    calls_ok = False
            else:
                if qtype in ("indexed", "absent"):
                    off_nonloc_ref += 1
                if conn["calls"] != 4:
                    calls_ok = False

            conn_calls_sum += conn["calls"]

            if conn["accepted"]:
                if conn["pick"][0] == "local":
                    p_c, p_a, p_b = [cluster_map[int(v)] for v in conn["pick"][1:]]
                    if not (qtype == "local" and (p_c, p_a, p_b) == (t_first, t_a, t_b)):
                        conn_wrong += 1
                else:
                    p_e = opaque_to_true[str(conn["pick"][0])]
                    p_a = cluster_map[int(conn["pick"][1])]
                    p_b = cluster_map[int(conn["pick"][2])]
                    if qtype == "indexed" and (p_e, p_a, p_b) == (t_first, t_a, t_b):
                        conn_idx_exact += 1
                    else:
                        conn_wrong += 1
            else:
                if qtype == "absent":
                    conn_abs_ref += 1

        m = s["metrics"]
        assert off_loc_exact == m["offline_local_exact"]
        assert off_nonloc_ref == m["offline_nonlocal_refused"]
        assert off_wrong == m["offline_accepted_wrong"]
        assert conn_idx_exact == m["connected_indexed_exact"]
        assert conn_abs_ref == m["connected_absent_refused"]
        assert conn_wrong == m["connected_accepted_wrong"]
        assert conn_calls_sum == m["connected_lookup_calls"]
        assert m["offline_lookup_calls"] == 0
        assert preserved is m["local_acceptances_preserved"]
        assert calls_ok is m["fallback_calls_ok"]

        recomputed = evaluate_seed_verdict(
            m,
            {k: s["checks"][k] for k in ("start_hits", "inter1_hits", "inter2_hits", "goal_hits")},
            {
                k: s["checks"][k]
                for k in ("absent_vs_local_hits", "absent_vs_indexed_hits", "indexed_vs_local_hits")
            },
            all_invalid=False,
        )
        assert recomputed == s["verdict"]
        assert m["offline_nonlocal_refused"] <= N_NONLOCAL
        assert m["connected_absent_refused"] <= N_QUERIES
        assert s["verdict"]["pass"] == (
            off_loc_exact >= 120 and off_nonloc_ref == 256 and conn_idx_exact >= 120
            and conn_abs_ref == 128 and off_wrong == conn_wrong == 0
            and m["offline_lookup_calls"] == 0 and preserved and calls_ok
            and not any(s["checks"].values())
        )


def test_shuffled_triplets_and_veto():
    for s in json.loads(JSON_PATH.read_text())["seeds"]:
        order = np.random.default_rng(s["seed"] + 11000).permutation(384)
        combos = np.random.default_rng(s["seed"] + 8000).permutation(128)
        for q, index in zip(s["queries"], order, strict=True):
            group, triplet = divmod(int(index), 128)
            e, pair = divmod(int(combos[triplet]), 4)
            assert q["type"] == ("indexed", "local", "absent")[group]
            assert q["triplet"] == triplet
            assert q["truth"] == [(e, e % 2, -1)[group], *divmod(pair, 2)]
            for decision in (q["offline"], q["connected"]):
                if decision["accepted"]:
                    assert decision["angle_rad"] <= 0.1
                elif decision["reason"] == "angle_veto":
                    assert decision["angle_rad"] > 0.1


def test_second_intermediate_collision_alone_fails_reported_gate():
    from experiments.offline_routing import check_query_nodes

    states = np.eye(4)
    q = {key: states[i:i+1] for i, key in enumerate(("starts", "inter1", "inter2", "goals"))}
    counts = check_query_nodes(states[2:3], q)
    assert counts == dict(start_hits=0, inter1_hits=0, inter2_hits=1, goal_hits=0)
    metrics = json.loads(JSON_PATH.read_text())["seeds"][0]["metrics"]
    assert evaluate_seed_verdict(metrics, dict(counts, inter2_hits=0), {}, False)["pass"]
    verdict = evaluate_seed_verdict(metrics, counts, {}, False)
    assert not verdict["no_demo_collisions"] and not verdict["pass"]

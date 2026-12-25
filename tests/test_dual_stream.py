"""CPU-only unit tests and independent JSON replay for J122 dual_stream."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from experiments import checked_reads as cr
from experiments import dual_stream as ds
from jepa_play import expression as expr

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "notes/results"


def _make_dummy_system():
    codes = np.eye(3, dtype=np.float32)
    maps = np.zeros((4, 3, 3), dtype=np.float32)
    nav_obj = SimpleNamespace(codes=codes, maps=maps)
    renderer = expr.LatentVisualRenderer(latent_dim=3, size=16, seed=25)
    return SimpleNamespace(
        navigator=nav_obj,
        missing_state=2,
        local_familiar=None,
        local_vocab=set(),
        estimate_local=lambda _name: None,
        perm=np.arange(4),
        renderer=renderer,
    )


def test_goal_conflict_stage_isolation_and_visual():
    system = _make_dummy_system()
    action_candidates = {0: frozenset({0}), 1: frozenset({0}), 2: frozenset({1}), 3: frozenset({1})}
    inverse_map = {0: 1, 1: 0, 2: 3, 3: 2}
    store = {
        (0, "goalx"): "p0",
        (1, "p0"): "goalx",
        (2, "goalx"): "p1",
        (3, "p1"): "goalx",
        (0, "srcx"): "should_not_be_read",
    }
    calls: list[tuple[int, str]] = []

    def spy_lookup(action: int, name: str) -> str | None:
        calls.append((action, name))
        return store.get((action, name))

    emitted: list[expr.TextSegment] = []
    stream = expr.ExpressionStream(system.renderer.render, keep_tiles=False)
    try:
        ans, segs, _cache, checker, inf_src, inf_goal, info = ds.run_dual_stream_request(
            system,
            "srcx",
            "goalx",
            query_id=3,
            base_lookup=spy_lookup,
            inverse_map=inverse_map,
            base_plans_by_goal={0: [(1, (0,), 1)], 1: [(1, (2,), 0)]},
            action_candidates=action_candidates,
            suffix_index={},
            basis=np.eye(3, dtype=np.float32),
            n_actions=4,
            stream=stream,
            emit_text=emitted.append,
        )
    finally:
        tiles = stream.close()

    assert ans is None and inf_src is None and inf_goal is None
    assert info["conflict_stage"] == "goal"
    assert info["goal_status"] == "conflict"
    assert info["source_status"] == "skipped"
    assert info["source_base_calls"] == 0 and info["source_verify_calls"] == 0
    assert info["followup_base_calls"] == 0 and info["followup_verify_calls"] == 0
    assert all(name != "srcx" for _, name in calls)
    assert len(segs) == 1 and emitted == segs
    assert segs[0].text == ds.GOAL_CONFLICT_TEXT and segs[0].is_unknown is True
    assert len(tiles) == 1 and (tiles[0].query_id, tiles[0].segment_index) == (3, 0)
    expected_digest = expr.tile_digest(system.renderer.render(system.navigator.codes[2]))
    assert tiles[0].digest == expected_digest
    assert checker.total_calls == info["goal_base_calls"] + info["goal_verify_calls"]


def test_source_conflict_non_plan_stops_before_followup_and_emits_visual():
    system = _make_dummy_system()
    action_candidates = {0: frozenset({0}), 1: frozenset({0}), 2: frozenset({1}), 3: frozenset({1})}
    inverse_map = {0: 1, 1: 0, 2: 3, 3: 2}
    # Clean goal on owner 0 (action 0). Source has clean owner 0 (action 0) and competing non-plan owner 1 (action 2).
    store = {
        (0, "goalx"): "gp0",
        (1, "gp0"): "goalx",
        (0, "srcx"): "sp0",
        (1, "sp0"): "srcx",
        (2, "srcx"): "sp1",
        (3, "sp1"): "srcx",
    }
    calls: list[tuple[int, str]] = []

    def spy_lookup(action: int, name: str) -> str | None:
        calls.append((action, name))
        return store.get((action, name))

    emitted: list[expr.TextSegment] = []
    stream = expr.ExpressionStream(system.renderer.render, keep_tiles=False)
    try:
        ans, segs, _cache, checker, inf_src, inf_goal, info = ds.run_dual_stream_request(
            system,
            "srcx",
            "goalx",
            query_id=9,
            base_lookup=spy_lookup,
            inverse_map=inverse_map,
            base_plans_by_goal={0: [(1, (0,), 1)]},
            action_candidates=action_candidates,
            suffix_index={},
            basis=np.eye(3, dtype=np.float32),
            n_actions=4,
            stream=stream,
            emit_text=emitted.append,
        )
    finally:
        tiles = stream.close()

    assert ans is None and inf_src is None and inf_goal == 0
    assert info["conflict_stage"] == "source"
    assert info["goal_status"] == "ok" and info["source_status"] == "conflict"
    assert info["source_owners"] == [0, 1]
    assert info["followup_base_calls"] == 0 and info["followup_verify_calls"] == 0
    assert len(segs) == 1 and emitted == segs
    assert segs[0].text == ds.SOURCE_CONFLICT_TEXT and segs[0].is_unknown is True
    assert len(tiles) == 1 and (tiles[0].query_id, tiles[0].segment_index) == (9, 0)
    expected_digest = expr.tile_digest(system.renderer.render(system.navigator.codes[2]))
    assert tiles[0].digest == expected_digest
    assert checker.total_calls == (
        info["goal_base_calls"] + info["goal_verify_calls"]
        + info["source_base_calls"] + info["source_verify_calls"]
    )


def test_missing_plan_projection_does_not_authorize_non_plan_owner():
    system = _make_dummy_system()
    action_candidates = {0: frozenset({0}), 1: frozenset({0}), 2: frozenset({1}), 3: frozenset({1})}
    inverse_map = {0: 1, 1: 0, 2: 3, 3: 2}
    # Plan for goal 0 starts with action 0 (owner 0).
    # Source misses action 0, hits non-plan action 1 (same owner 0).
    store = {
        (0, "goalx"): "gp0",
        (1, "gp0"): "goalx",
        (1, "srcx"): "sp0",
        (0, "sp0"): "srcx",
    }

    ans, segs, _cache, _checker, inf_src, inf_goal, info = ds.run_dual_stream_request(
        system,
        "srcx",
        "goalx",
        query_id=5,
        base_lookup=lambda a, n: store.get((a, n)),
        inverse_map=inverse_map,
        base_plans_by_goal={0: [(1, (0,), 1)]},
        action_candidates=action_candidates,
        suffix_index={},
        basis=np.eye(3, dtype=np.float32),
        n_actions=4,
    )
    assert info["conflict_stage"] is None
    assert inf_goal == 0
    assert info["source_status"] == "ok"
    assert info["source_owner"] == 0
    assert inf_src is None  # Non-plan hit cannot authorize plan projection.
    assert len(segs) >= 1


def test_replay_saved_json_against_j120_and_j121():
    path = RESULTS / "dual-stream.json"
    raw = path.read_bytes()
    assert len(raw) <= 1_000_000
    text = raw.decode("utf-8")
    assert "/home/" not in text
    assert "/run/" not in text

    data = json.loads(text)
    assert data["gates"]["passed"] is True
    assert data["j119_comparison"]["exact_parity"] is True
    assert data["j120_comparison"]["exact_parity"] is True
    assert data["j121_comparison"]["exact_parity"] is True

    j120 = json.loads((RESULTS / "conflict-stream.json").read_text(encoding="utf-8"))
    j121 = json.loads((RESULTS / "source-conflict.json").read_text(encoding="utf-8"))
    j119 = json.loads((RESULTS / "owner-stop.json").read_text(encoding="utf-8"))

    clean = data["clean_cases"]
    g_faults = data["goal_fault_cases"]
    s_faults = data["source_fault_cases"]
    assert len(clean) == 330
    assert len(g_faults) == 682
    assert len(s_faults) == 536

    # Replay clean cases against J120 & J121.
    j121_clean_by_idx = {r[0]: (i, r) for i, r in enumerate(j121["clean_cases"])}
    total_clean_calls = 0
    for req_idx, (row, ref120) in enumerate(zip(clean, j120["clean_cases"], strict=True)):
        qid, j119_i, j121_i, outcome, gc, sb, sv, fb, fv, tot, ig, isrc, vis, td, tld, ans, facts, bi, gs, ss = row
        assert qid == ref120[0]
        assert j119_i == ref120[1]
        assert outcome == ref120[2]
        assert gc == ref120[3]
        assert (fb, fv) == (ref120[6], ref120[7])
        assert tot == gc + sb + sv + fb + fv
        total_clean_calls += tot
        assert (ig, isrc, vis, td, tld, ans, facts, bi, gs) == (
            ref120[9], ref120[10], True, ref120[12], ref120[13], ref120[14], ref120[15], 0, ref120[17]
        )
        assert ss != "conflict"
        if ig is not None:
            exp_i, ref121 = j121_clean_by_idx[req_idx]
            assert j121_i == exp_i
            assert sb + sv == ref121[12]
            assert ss == ref121[9]
            assert isrc == ref121[11]
    assert total_clean_calls == data["summary"]["clean"]["total_calls"] <= 2800

    # Replay goal faults against J119 / J120.
    missing_tile = data["config"]["missing_tile_digest"]
    goal_digest = cr._digest_list([ds.GOAL_CONFLICT_TEXT])
    src_digest = cr._digest_list([ds.SOURCE_CONFLICT_TEXT])
    for row in g_faults:
        qid, fact, j119_i, stage, gs, ss, is_none, is_abs, gc, sc, fc, nf, vis, td, tld = row
        ref119 = j119["fault_cases"][j119_i]
        assert (stage, gs, ss, is_none, is_abs, sc, fc, nf, vis) == (
            "goal", "conflict", "skipped", True, True, 0, 0, 0, True
        )
        assert fact == ref119[1] and gc == ref119[11]
        assert td == goal_digest and tld == missing_tile

    # Replay source faults against J121.
    req_idx_by_qid = {row[0]: i for i, row in enumerate(clean)}
    for row in s_faults:
        qid, fact, j121_i, stage, gs, ss, is_none, is_abs, gc, sc, fc, nf, vis, td, tld = row
        ref121 = j121["fault_cases"][j121_i]
        assert (stage, gs, ss, is_none, is_abs, fc, nf, vis) == (
            "source", "ok", "conflict", True, True, 0, 0, True
        )
        assert req_idx_by_qid[qid] == ref121[0] and fact == ref121[5] and sc == ref121[19]
        assert td == src_digest and tld == missing_tile
        assert gc == clean[ref121[0]][4]

    assert sorted(row[:3] for row in g_faults) == sorted(row[:3] for row in j120["fault_cases"])
    assert sorted(row[2] for row in s_faults) == list(range(len(j121["fault_cases"])))
    assert missing_tile == j120["config"]["missing_tile_digest"]
    assert data["j119_comparison"]["source_fault_checked"] == 536
    assert data["j119_comparison"]["source_fault_goal_mismatches"] == 0
    for row in clean:
        if row[10] is None:
            assert row[2] is None and row[19] == "skipped" and sum(row[5:9]) == 0
    for stage, cases in (("goal_fault", g_faults), ("source_fault", s_faults)):
        summary = data["summary"][stage]
        for idx, field in enumerate(("goal_calls", "source_calls", "followup_calls", "facts_emitted"), 8):
            assert sum(row[idx] for row in cases) == summary[field]
    assert all(data["gates"].values())

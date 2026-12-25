"""CPU-only unit tests and independent JSON replay for J124 middle_stream."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from experiments import dual_stream as ds
from experiments import live_expression as le
from experiments import middle_stream as ms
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


def test_middle_conflict_blocks_before_query_live_and_emits_visual(monkeypatch):
    system = _make_dummy_system()
    action_candidates = {0: frozenset({0}), 1: frozenset({0}), 2: frozenset({1}), 3: frozenset({1})}
    inverse_map = {0: 1, 1: 0, 2: 3, 3: 2}
    # Goal owner 1 (action 2), source owner 0 (action 0) -> two-hop plan (0, 2).
    # Intermediate "mid" has verified incoming witness on owner 0 (inv action 1)
    # and competing reciprocal link on owner 1 (action 2).
    store = {
        (2, "goalx"): "gp",
        (3, "gp"): "goalx",
        (0, "srcx"): "mid",
        (1, "mid"): "srcx",
        (2, "mid"): "comp",
        (3, "comp"): "mid",
    }
    base_plans_by_goal = {1: [(2, (0, 2), 0)]}
    guard_fn = ms.make_middle_guard(base_plans_by_goal, inverse_map, action_candidates, 4)

    query_live_called = False

    def spy_query_live(*_args, **_kwargs):
        nonlocal query_live_called
        query_live_called = True
        raise AssertionError("query_live must not be called on middle conflict")

    monkeypatch.setattr(le, "query_live", spy_query_live)

    emitted: list[expr.TextSegment] = []
    stream = expr.ExpressionStream(system.renderer.render, keep_tiles=False)
    try:
        ans, segs, _cache, _checker, inf_src, inf_goal, info = ds.run_dual_stream_request(
            system,
            "srcx",
            "goalx",
            query_id=7,
            base_lookup=lambda a, n: store.get((a, n)),
            inverse_map=inverse_map,
            base_plans_by_goal=base_plans_by_goal,
            action_candidates=action_candidates,
            suffix_index={},
            basis=np.eye(3, dtype=np.float32),
            n_actions=4,
            stream=stream,
            emit_text=emitted.append,
            middle_guard=guard_fn,
        )
    finally:
        tiles = stream.close()

    assert not query_live_called
    assert ans is None
    assert inf_src == 0 and inf_goal == 1
    assert info["conflict_stage"] == "middle"
    assert info["followup_base_calls"] == 0 and info["followup_verify_calls"] == 0
    assert info["middle_info"]["status"] == "conflict"
    assert info["middle_info"]["allow"] is False
    assert info["middle_info"]["intermediate"] == "mid"
    assert len(segs) == 1 and emitted == segs
    assert segs[0].text == ms.MIDDLE_CONFLICT_TEXT and segs[0].is_unknown is True
    assert len(tiles) == 1 and (tiles[0].query_id, tiles[0].segment_index) == (7, 0)
    expected_digest = expr.tile_digest(system.renderer.render(system.navigator.codes[2]))
    assert tiles[0].digest == expected_digest


def test_direct_one_hop_plan_bypasses_middle_guard():
    action_candidates = {0: frozenset({0}), 1: frozenset({0}), 2: frozenset({1}), 3: frozenset({1})}
    inverse_map = {0: 1, 1: 0, 2: 3, 3: 2}
    base_plans_by_goal = {1: [(1, (0,), 0)]}
    guard_fn = ms.make_middle_guard(base_plans_by_goal, inverse_map, action_candidates, 4)

    def fail_lookup(_a, _n):
        raise AssertionError("base_lookup must not be called for direct 1-hop plan")

    res = guard_fn("srcx", 0, 1, [], fail_lookup)
    assert res is None


def test_missing_witness_fails_closed():
    action_candidates = {0: frozenset({0}), 1: frozenset({0}), 2: frozenset({1}), 3: frozenset({1})}
    inverse_map = {0: 1, 1: 0, 2: 3, 3: 2}
    base_plans_by_goal = {1: [(2, (0, 2), 0)]}
    guard_fn = ms.make_middle_guard(base_plans_by_goal, inverse_map, action_candidates, 4)

    # Empty source_trace means the first action has no verified incoming witness.
    res = guard_fn("srcx", 0, 1, [], lambda _a, _n: None)
    assert res is not None
    assert res["status"] == "fail_closed"
    assert res["allow"] is False
    assert res["calls"] == 0


def test_replay_saved_json_against_j122_and_j123():
    path = RESULTS / "middle-stream.json"
    raw = path.read_bytes()
    assert len(raw) <= 1_000_000
    text = raw.decode("utf-8")
    assert "/home/" not in text
    assert "/run/" not in text

    data = json.loads(text)
    assert data["gates"]["passed"] is True
    assert data["j122_comparison"]["exact_parity"] is True
    assert data["j123_comparison"]["exact_parity"] is True

    j122 = json.loads((RESULTS / "dual-stream.json").read_text(encoding="utf-8"))
    j123 = json.loads((RESULTS / "middle-conflict.json").read_text(encoding="utf-8"))

    clean_schema = data["clean_schema"]
    clean_rows = [dict(zip(clean_schema, row)) for row in data["clean_cases"]]
    j122_schema = j122["clean_schema"]
    j122_rows = [dict(zip(j122_schema, row)) for row in j122["clean_cases"]]

    assert len(clean_rows) == len(j122_rows) == 330
    for rec, ref in zip(clean_rows, j122_rows, strict=True):
        assert rec["qid"] == ref["qid"]
        assert rec["answer"] == ref["answer"]
        assert rec["inferred_goal"] == ref["inferred_goal"]
        assert rec["inferred_source"] == ref["inferred_source"]
        assert rec["facts"] == ref["facts"]
        assert rec["text_digest"] == ref["text_digest"]
        assert rec["tile_digest"] == ref["tile_digest"]
        assert rec["non_guard_calls"] == ref["total_calls"]
        assert rec["visuals_ok"] is True

    clean_checked = [r for r in clean_rows if r["middle_checked"]]
    assert len(clean_checked) == 63
    assert sum(1 for r in clean_checked if r["answer"] is None) == 6
    assert sum(r["total_physical_calls"] for r in clean_rows) <= 2910

    j123_clean = j123["selected_clean_cases"]
    assert len(clean_checked) == len(j123_clean)
    for rec, ref in zip(clean_checked, j123_clean, strict=True):
        assert rec["qid"] == ref["qid"]
        assert rec["middle_status"] == ref["guard_status"]
        assert rec["middle_calls"] == ref["guard_calls"]
        assert rec["middle_base_calls"] == ref["guard_base_calls"]
        assert rec["middle_verify_calls"] == ref["guard_verify_calls"]
        assert rec["middle_trace"] == ref["guard_trace"]

    fault_schema = data["fault_schema"]
    fault_rows = [dict(zip(fault_schema, row)) for row in data["fault_cases"]]
    j123_fault = j123["fault_cases"]
    assert len(fault_rows) == len(j123_fault) == 126
    missing_tile_digest = data["summary"]["missing_tile_digest"]
    for rec, ref in zip(fault_rows, j123_fault, strict=True):
        assert rec["qid"] == ref["qid"]
        assert rec["fault_action"] == ref["fault_action"]
        assert rec["fault_partner"] == ref["fault_partner"]
        assert rec["conflict_stage"] == "middle"
        assert rec["answer"] is None
        assert rec["followup_base_calls"] == 0
        assert rec["followup_verify_calls"] == 0
        assert rec["facts"] == []
        assert rec["is_middle_abstention_text"] is True
        assert rec["visuals_ok"] is True
        assert rec["tile_digest"] == missing_tile_digest
        assert rec["middle_status"] == ref["guard_status"]
        assert rec["middle_competitor_owner"] == ref["guard_competitor_owner"]
        assert rec["middle_competitor_action"] == ref["guard_competitor_action"]
        assert rec["middle_calls"] == ref["guard_calls"]
        assert rec["middle_base_calls"] == ref["guard_base_calls"]
        assert rec["middle_verify_calls"] == ref["guard_verify_calls"]
        assert rec["middle_trace"] == ref["guard_trace"]

    assert all(data["gates"].values())
    assert missing_tile_digest == j122["config"]["missing_tile_digest"]
    for rec in clean_rows + fault_rows:
        ref = j122_rows[rec["req_idx"]]
        assert ref["qid"] == rec["qid"]
        assert rec["goal_base_calls"] + rec["goal_verify_calls"] == ref["goal_calls"]
        assert rec["source_base_calls"] == ref["source_base"]
        assert rec["source_verify_calls"] == ref["source_verify"]
        assert rec["non_guard_calls"] == sum(
            rec[f"{stage}_{kind}_calls"] for stage in ("goal", "source", "followup")
            for kind in ("base", "verify")
        )
        assert rec["total_physical_calls"] == rec["non_guard_calls"] + rec["middle_calls"]
        if rec["conflict_stage"] == "middle":
            assert rec["text_digest"] == ms.cr._digest_list([ms.MIDDLE_CONFLICT_TEXT])
        else:
            assert rec["conflict_stage"] is None
            assert rec["followup_base_calls"] == ref["followup_base"]
            assert rec["followup_verify_calls"] == ref["followup_verify"]

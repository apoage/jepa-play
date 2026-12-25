"""CPU-only unit tests and independent JSON replay for J126 answer_stream."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from experiments import answer_stream as ast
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


def test_answer_conflict_blocks_before_query_live_and_emits_visual(monkeypatch):
    system = _make_dummy_system()
    action_candidates = {0: frozenset({0}), 1: frozenset({0}), 2: frozenset({1}), 3: frozenset({1})}
    inverse_map = {0: 1, 1: 0, 2: 3, 3: 2}
    # Two-hop plan (0, 2): srcx -> mid -> ansx.
    # ansx has competing reciprocal link on owner 0 (action 0).
    store = {
        (2, "goalx"): "gp",
        (3, "gp"): "goalx",
        (0, "srcx"): "mid",
        (1, "mid"): "srcx",
        (2, "mid"): "ansx",
        (3, "ansx"): "mid",
        (0, "ansx"): "comp",
        (1, "comp"): "ansx",
    }
    base_plans_by_goal = {1: [(2, (0, 2), 0)]}
    mid_guard = ms.make_middle_guard(base_plans_by_goal, inverse_map, action_candidates, 4)
    ans_guard = ast.make_answer_guard(base_plans_by_goal, inverse_map, action_candidates, 4)

    query_live_called = False

    def spy_query_live(*_args, **_kwargs):
        nonlocal query_live_called
        query_live_called = True
        raise AssertionError("query_live must not be called on answer conflict")

    monkeypatch.setattr(le, "query_live", spy_query_live)

    emitted: list[expr.TextSegment] = []
    stream = expr.ExpressionStream(system.renderer.render, keep_tiles=False)
    try:
        ans, segs, _cache, _checker, _inf_src, _inf_goal, info = ds.run_dual_stream_request(
            system,
            "srcx",
            "goalx",
            query_id=11,
            base_lookup=lambda a, n: store.get((a, n)),
            inverse_map=inverse_map,
            base_plans_by_goal=base_plans_by_goal,
            action_candidates=action_candidates,
            suffix_index={},
            basis=np.eye(3, dtype=np.float32),
            n_actions=4,
            stream=stream,
            emit_text=emitted.append,
            middle_guard=None,
            answer_guard=ans_guard,
        )
    finally:
        tiles = stream.close()

    assert not query_live_called
    assert len(tiles) == 1 and (tiles[0].query_id, tiles[0].segment_index) == (11, 0)
    assert ans is None
    assert info["conflict_stage"] == "answer"
    assert len(segs) == 1
    assert segs[0].text == ast.ANSWER_CONFLICT_TEXT
    assert segs[0].is_unknown is True
    assert len(emitted) == 1
    assert emitted == segs and emitted[0].key == "srcx"
    assert emitted[0].returned is None and emitted[0].action is None
    assert info["followup_base_calls"] == 0
    assert info["followup_verify_calls"] == 0
    assert info["answer_info"]["allow"] is False
    assert info["answer_info"]["path_kind"] == "two_hop"


def test_middle_stop_prevents_answer_prefetch(monkeypatch):
    system = _make_dummy_system()
    action_candidates = {0: frozenset({0}), 1: frozenset({0}), 2: frozenset({1}), 3: frozenset({1})}
    inverse_map = {0: 1, 1: 0, 2: 3, 3: 2}
    store = {
        (2, "goalx"): "gp",
        (3, "gp"): "goalx",
        (0, "srcx"): "mid",
        (1, "mid"): "srcx",
        (2, "mid"): "comp",
        (3, "comp"): "mid",
    }
    base_plans_by_goal = {1: [(2, (0, 2), 0)]}
    mid_guard = ms.make_middle_guard(base_plans_by_goal, inverse_map, action_candidates, 4)

    answer_guard_called = False

    def spy_answer_guard(*_args, **_kwargs):
        nonlocal answer_guard_called
        answer_guard_called = True
        raise AssertionError("answer_guard must not run when middle_guard blocks")

    stream = expr.ExpressionStream(system.renderer.render, keep_tiles=False)
    try:
        ans, segs, _cache, _checker, _inf_src, _inf_goal, info = ds.run_dual_stream_request(
            system,
            "srcx",
            "goalx",
            query_id=12,
            base_lookup=lambda a, n: store.get((a, n)),
            inverse_map=inverse_map,
            base_plans_by_goal=base_plans_by_goal,
            action_candidates=action_candidates,
            suffix_index={},
            basis=np.eye(3, dtype=np.float32),
            n_actions=4,
            stream=stream,
            middle_guard=mid_guard,
            answer_guard=spy_answer_guard,
        )
    finally:
        tiles = stream.close()

    assert not answer_guard_called
    assert len(tiles) == 1 and (tiles[0].query_id, tiles[0].segment_index) == (12, 0)
    assert ans is None
    assert info["conflict_stage"] == "middle"
    assert len(segs) == 1
    assert segs[0].text == ds.MIDDLE_CONFLICT_TEXT


def test_missing_continuation_preserves_query_live(monkeypatch):
    system = _make_dummy_system()
    action_candidates = {0: frozenset({0}), 1: frozenset({0}), 2: frozenset({1}), 3: frozenset({1})}
    inverse_map = {0: 1, 1: 0, 2: 3, 3: 2}
    # Continuation (2, "mid") is missing.
    store = {
        (2, "goalx"): "gp",
        (3, "gp"): "goalx",
        (0, "srcx"): "mid",
        (1, "mid"): "srcx",
    }
    base_plans_by_goal = {1: [(2, (0, 2), 0)]}
    mid_guard = ms.make_middle_guard(base_plans_by_goal, inverse_map, action_candidates, 4)
    ans_guard = ast.make_answer_guard(base_plans_by_goal, inverse_map, action_candidates, 4)

    query_live_called = False

    def spy_query_live(_sys, _src, _ex, *, query_id, stream=None, **_kwargs):
        nonlocal query_live_called
        query_live_called = True
        seg = expr.TextSegment(
            query_id=query_id,
            segment_index=0,
            text="partial",
            action=0,
            key="srcx",
            returned="mid",
            is_unknown=False,
        )
        if stream is not None:
            stream.submit(query_id, 0, np.zeros(3, dtype=np.float32))
        return None, [seg]

    monkeypatch.setattr(le, "query_live", spy_query_live)

    stream = expr.ExpressionStream(system.renderer.render, keep_tiles=False)
    try:
        ans, segs, _cache, _checker, _inf_src, _inf_goal, info = ds.run_dual_stream_request(
            system,
            "srcx",
            "goalx",
            query_id=13,
            base_lookup=lambda a, n: store.get((a, n)),
            inverse_map=inverse_map,
            base_plans_by_goal=base_plans_by_goal,
            action_candidates=action_candidates,
            suffix_index={},
            basis=np.eye(3, dtype=np.float32),
            n_actions=4,
            stream=stream,
            middle_guard=None,
            answer_guard=ans_guard,
        )
    finally:
        tiles = stream.close()

    assert query_live_called
    assert len(tiles) == 1 and (tiles[0].query_id, tiles[0].segment_index) == (13, 0)
    assert ans is None
    assert info["conflict_stage"] is None
    assert len(segs) == 1
    assert segs[0].text == "partial"


def test_independent_json_replay():
    out_path = RESULTS / "answer-stream.json"
    j124_path = RESULTS / "middle-stream.json"
    j125_path = RESULTS / "answer-conflict.json"

    assert out_path.stat().st_size <= 1_000_000
    data = json.loads(out_path.read_text())
    j124 = json.loads(j124_path.read_text())
    j125 = json.loads(j125_path.read_text())

    def _unpack(doc, sk, rk):
        cols = doc[sk]
        return [dict(zip(cols, row)) for row in doc[rk]]

    assert all(data["gates"].values())
    assert data["passed"] is True
    clean = _unpack(data, "clean_schema", "clean_cases")
    fault = _unpack(data, "fault_schema", "fault_cases")
    j124_clean = _unpack(j124, "clean_schema", "clean_cases")
    j125_clean = _unpack(j125, "clean_schema", "clean_cases")
    j125_fault = _unpack(j125, "fault_schema", "fault_cases")

    assert len(clean) == len(j124_clean)
    assert len(fault) == len(j125_fault)

    j124_by_req = {int(r["req_idx"]): r for r in j124_clean}
    j125_by_req = {int(r["req_idx"]): r for r in j125_clean}
    for r in clean:
        r124 = j124_by_req[int(r["req_idx"])]
        assert r["answer"] == r124["answer"]
        assert r["text_digest"] == r124["text_digest"]
        assert r["tile_digest"] == r124["tile_digest"]
        assert r["inferred_goal"] == r124["inferred_goal"]
        assert r["inferred_source"] == r124["inferred_source"]
        assert r["facts"] == r124["facts"]
        assert r["goal_base_calls"] == r124["goal_base_calls"]
        assert r["goal_verify_calls"] == r124["goal_verify_calls"]
        assert r["source_base_calls"] == r124["source_base_calls"]
        assert r["source_verify_calls"] == r124["source_verify_calls"]
        assert r["middle_calls"] == r124["middle_calls"]
        assert r["followup_base_calls"] == r124["followup_base_calls"]
        assert r["followup_verify_calls"] == r124["followup_verify_calls"]
        assert r["visual_complete"] is True
        if r["answer_checked"]:
            r125 = j125_by_req[int(r["req_idx"])]
            assert r["answer_allow"] == r125["guard_allow"]
            assert r["answer_status"] == r125["guard_status"]
            assert r["answer_calls"] == r125["guard_calls"]

    j125_f_by_key = {(int(r["req_idx"]), int(r["fault_action"])): r for r in j125_fault}
    for r in fault:
        r125 = j125_f_by_key[(int(r["req_idx"]), int(r["fault_action"]))]
        assert r["conflict_stage"] == "answer"
        assert r["answer"] is None
        assert r["facts"] == []
        assert r["segment_count"] == 1
        assert r["is_answer_abstention_text"] is True
        assert r["visual_complete"] is True
        assert r["answer_allow"] == r125["guard_allow"]
        assert r["answer_status"] == r125["guard_status"]
        assert r["answer_calls"] == r125["guard_calls"]
        assert r["fault_partner"] == r125["fault_partner"]
        assert r["text_digest"] == ast.cr._digest_list([ast.ANSWER_CONFLICT_TEXT])
        assert r["tile_digest"] == j124["summary"]["missing_tile_digest"]

    assert sorted(r["req_idx"] for r in clean) == list(range(330))
    assert sorted((r["req_idx"], r["fault_action"]) for r in fault) == sorted(j125_f_by_key)
    for r in clean + fault:
        i = r["req_idx"]
        ref = j124_by_req[i]
        assert r["qid"] == ref["qid"]
        check = (j125_f_by_key[i, r["fault_action"]] if "fault_action" in r
                 else j125_by_req.get(i))
        assert r["guard_trace"] == (check["guard_trace"] if check else [])
        assert r["answer_calls"] == sum(1 + int(t[4] is not None) for t in r["guard_trace"])
        assert r["total_calls"] == ref["total_physical_calls"] + r["answer_calls"]
        for field in ("goal_base_calls", "goal_verify_calls", "source_base_calls",
                      "source_verify_calls", "middle_calls", "followup_base_calls", "followup_verify_calls"):
            assert r[field] == ref[field]
    for r in clean:
        assert r["prefetch_base_calls"] == r["followup_base_calls"]
        assert r["prefetch_verify_calls"] == r["followup_verify_calls"]
    assert sum(r["total_calls"] for r in clean) <= 3410

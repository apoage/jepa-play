"""CPU-only unit tests for J120 conflict_stream."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from experiments import checked_reads as cr
from experiments import conflict_stream as cs
from jepa_play import expression as expr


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


def test_conflict_stops_before_source_and_emits_missing_visual():
    system = _make_dummy_system()
    # Two competing owners: action 0 (owner 0) and action 2 (owner 1).
    action_candidates = {
        0: frozenset({0}),
        1: frozenset({0}),
        2: frozenset({1}),
        3: frozenset({1}),
    }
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
        ans, segs, _cache, checker, inf_src, inf_goal, info = cs.run_conflict_aware_request(
            system,
            "srcx",
            "goalx",
            query_id=7,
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

    assert ans is None
    assert inf_src is None
    assert inf_goal is None
    assert info["goal_status"] == "conflict"
    assert info["goal_owners"] == [0, 1]
    assert info["source_base_calls"] == 0
    assert info["source_verify_calls"] == 0
    assert info["followup_base_calls"] == 0
    assert info["followup_verify_calls"] == 0
    assert info["source_order"] == []
    # Spy verifies no source key was ever queried.
    assert all(name != "srcx" for _, name in calls)
    # Single abstention text segment + matching tile using missing latent.
    assert len(segs) == 1
    assert emitted == segs
    assert segs[0].text == cs.CONFLICT_TEXT
    assert segs[0].is_unknown is True
    assert len(tiles) == 1
    assert (tiles[0].query_id, tiles[0].segment_index) == (7, 0)
    expected_digest = expr.tile_digest(system.renderer.render(system.navigator.codes[2]))
    assert tiles[0].digest == expected_digest
    assert checker.total_calls == info["goal_base_calls"] + info["goal_verify_calls"]


def test_replay_saved_json_gates_and_size():
    path = Path(__file__).resolve().parents[1] / "notes/results/conflict-stream.json"
    raw = path.read_bytes()
    assert len(raw) <= 1_000_000
    data = json.loads(raw.decode("utf-8"))
    assert data["gates"]["passed"] is True
    assert data["j117_comparison"]["exact_parity"] is True
    assert data["j119_comparison"]["exact_parity"] is True
    assert data["summary"]["clean"]["total"] == 330
    assert data["summary"]["clean"]["total_calls"] <= 2200
    assert data["summary"]["fault"]["total"] == 682
    assert data["summary"]["fault"]["flagged"] == 682
    assert data["summary"]["fault"]["source_calls"] == 0
    assert data["summary"]["fault"]["facts_emitted"] == 0
    assert data["summary"]["fault"]["abstained_with_text"] == 682
    assert data["summary"]["fault"]["tile_matches_missing"] == 682
    assert data["summary"]["clean"]["visuals_all_ok"] is True
    assert data["summary"]["fault"]["visuals_all_ok"] is True

    baseline = json.loads(path.with_name("ordered-reads.json").read_text())["cases"]["both_adaptive"]
    goals = json.loads(path.with_name("owner-stop.json").read_text())
    clean, faults = data["clean_cases"], data["fault_cases"]
    assert len(clean) == 330 and len(faults) == 682
    by_exemplar = {}
    goal_index = {r[0]: i for i, r in enumerate(goals["clean_cases"])}
    for row, ref in zip(clean, baseline, strict=True):
        by_exemplar.setdefault(ref[17], []).append(ref[0])
        idx = goal_index[ref[17]]
        goal = goals["clean_cases"][idx]
        assert row[:4] == [ref[0], idx, ref[2], goal[6]]
        assert row[4:8] == ref[5:9]
        assert row[8] == sum(row[3:8])
        assert row[9:12] == [goal[3], ref[11], True]
        assert row[9] == ref[10] and goal[2] in ("missing", "ok")
        assert row[12:] == [*ref[14:16], ref[19], ref[22], False, goal[2]]
    assert len(by_exemplar) == 165 and all(len(ids) == 2 for ids in by_exemplar.values())
    assert sum(r[8] for r in clean) == data["summary"]["clean"]["total_calls"] <= 2200
    assert {r[15] for r in baseline if r[10] is None} == {data["config"]["missing_tile_digest"]}
    expected = []
    for idx, ref in enumerate(goals["fault_cases"]):
        assert ref[7] == "conflict"
        for qid in by_exemplar[ref[0]]:
            expected.append([qid, ref[1], idx, "conflict", True, True, ref[11], 0, 0,
                             True, cr._digest_list([cs.CONFLICT_TEXT]),
                             data["config"]["missing_tile_digest"], 0])
    assert sorted(faults) == sorted(expected)
    assert sum(r[6] for r in faults) == data["summary"]["fault"]["goal_calls"]
    assert all(data["gates"].values())

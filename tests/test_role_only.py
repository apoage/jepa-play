"""Unit and independent replay tests for J129 role_only (no .data required)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from experiments import dual_stream as ds
from experiments import live_expression as le
from experiments import role_only as r129
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]


def _make_tiny_system() -> tuple[le.LiveSystem, dict[int, int], dict[int, frozenset[int]], dict[int, dict[str, Any]], dict[int, list[tuple[int, tuple[int, ...], int]]], np.ndarray]:
    # 2 states (0=hub, 1=leaf), 2 actions (0=hub->leaf, 1=leaf->hub), missing_state=2
    codes = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    maps = np.array([
        [1, 2, 2],  # action 0: 0 -> 1
        [2, 0, 2],  # action 1: 1 -> 0
    ], dtype=np.int32)
    fake_nav = type("FakeNav", (), {"codes": codes, "maps": maps})()
    fake_renderer = type("FakeRenderer", (), {"render": staticmethod(lambda z: np.zeros((2, 2, 3), dtype=np.uint8))})()
    system = type(
        "FakeSystem",
        (),
        {
            "navigator": fake_nav,
            "missing_state": 2,
            "renderer": fake_renderer,
            "local_familiar": {},
            "local_vocab": set(),
            "estimate_local": staticmethod(lambda _name: codes[2]),
        },
    )()
    inverse_map = {0: 1, 1: 0}
    action_candidates = {0: frozenset({0}), 1: frozenset({1})}
    suffix_index = {0: {"counts": {}, "n_words": 0}, 1: {"counts": {}, "n_words": 0}}
    base_plans_by_goal = {
        0: [(1, (1,), 0)],
        1: [(0, (0,), 1)],
    }
    basis = np.eye(3, dtype=np.float32)
    return system, inverse_map, action_candidates, suffix_index, base_plans_by_goal, basis


def test_goal_lookup_isolation_and_unfiltered_reverse_verification() -> None:
    """Spy proves goal stage alone hits unfiltered lookup (with reverse check) and raw values never leak."""
    system, inverse_map, action_candidates, suffix_index, base_plans_by_goal, basis = _make_tiny_system()

    goal_calls: list[tuple[int, str]] = []
    fact_calls: list[tuple[int, str]] = []

    raw_goal_value = "RAW_GOAL_SECRET_VAL"
    # Same key ("shared") is queried in BOTH goal stage (exemplar) and source/followup stage (source).
    def goal_spy(act: int, name: str) -> str | None:
        goal_calls.append((int(act), nav.key(name)))
        if int(act) == 0 and nav.key(name) == "shared":
            return raw_goal_value
        if int(act) == 1 and nav.key(name) == nav.key(raw_goal_value):
            return "shared"
        return None

    def fact_spy(act: int, name: str) -> str | None:
        fact_calls.append((int(act), nav.key(name)))
        return None

    ans, segs, cache, checker, inf_src, inf_goal, info = ds.run_dual_stream_request(
        system,
        "shared",
        "shared",
        query_id=1,
        base_lookup=fact_spy,
        goal_base_lookup=goal_spy,
        inverse_map=inverse_map,
        base_plans_by_goal=base_plans_by_goal,
        action_candidates=action_candidates,
        suffix_index=suffix_index,
        basis=basis,
        n_actions=2,
    )

    # Goal stage accessed unfiltered lookup AND performed inverse verification.
    assert (0, "shared") in goal_calls
    assert (1, nav.key(raw_goal_value)) in goal_calls
    assert info["goal_base_calls"] == 2
    assert info["goal_verify_calls"] == 1
    assert inf_goal == 0
    assert info["goal_status"] == "ok"

    # Factual stages saw ONLY fact_spy even on the exact same key "shared".
    assert (0, "shared") in fact_calls
    assert checker.base_calls == len(fact_calls)
    assert cache.cache_hits == 0

    # Raw goal value never leaked into factual cache, answer, or emitted text.
    assert ans is None
    assert all(raw_goal_value not in s.text for s in segs)
    assert all(s.returned != raw_goal_value for s in segs)
    assert raw_goal_value not in repr(cache.__dict__)


def test_independent_json_replay_j129_vs_j127_j126() -> None:
    """Replay saved J129 JSON against J127/J126 without .data."""
    j129_path = ROOT / "notes/results/role-only.json"
    j127_path = ROOT / "notes/results/answer-swap.json"
    j126_path = ROOT / "notes/results/answer-stream.json"

    j129 = json.loads(j129_path.read_text(encoding="utf-8"))
    j127 = json.loads(j127_path.read_text(encoding="utf-8"))
    j126 = json.loads(j126_path.read_text(encoding="utf-8"))

    # Size and hygiene checks.
    assert j129_path.stat().st_size <= r129.MAX_JSON_BYTES
    raw_text = j129_path.read_text(encoding="utf-8")
    assert "/home/" not in raw_text
    assert "/run/media/" not in raw_text

    # Link IDs match J127 exactly.
    assert j129["clean_accepted_link_ids"] == j127["clean_accepted_link_ids"]
    assert j129["metrics"]["link_ids_match_j127"] is True

    # Replay clean coverage, wrong facts, and physical call sums from compact rows.
    cols = j129["record_schema"]
    clean_rows = [dict(zip(cols, row)) for row in j129["clean_role_only_cases"]]
    swap_rows = [dict(zip(cols, row)) for row in j129["swap_role_only_cases"]]

    assert len(clean_rows) == 330
    assert len(swap_rows) == 190
    assert sum(1 for r in clean_rows if r["answer"] is not None) == 144
    assert sum(1 for r in clean_rows if r["answer_wrong"]) == 0
    assert sum(r["wrong_facts"] for r in clean_rows) == 0
    assert sum(1 for r in clean_rows if r["visual_complete"]) == 330
    assert sum(r["goal_calls"] + r["factual_calls"] for r in clean_rows) == sum(r["total_calls"] for r in clean_rows)
    assert sum(r["total_calls"] for r in clean_rows) == j129["metrics"]["clean_role_only"]["total_physical_calls"]

    assert sum(1 for r in swap_rows if r["answer_wrong"]) == 0
    assert sum(r["wrong_facts"] for r in swap_rows) == 0
    assert sum(1 for r in swap_rows if r["visual_complete"]) == 190
    assert sum(r["goal_calls"] + r["factual_calls"] for r in swap_rows) == sum(r["total_calls"] for r in swap_rows)
    assert sum(r["total_calls"] for r in swap_rows) == j129["metrics"]["swap_role_only"]["total_physical_calls"]

    # Paired replay vs J127 clean filtered.
    j127_cols = j127["record_schema"]
    j127_cf = {int(r["req_idx"]): r for r in (dict(zip(j127_cols, row)) for row in j127["clean_filtered_cases"])}
    gained = sum(1 for r in clean_rows if r["answer"] is not None and j127_cf[int(r["req_idx"])]["answer"] is None)
    lost = sum(1 for r in clean_rows if r["answer"] is None and j127_cf[int(r["req_idx"])]["answer"] is not None)
    assert gained == j129["metrics"]["paired_vs_j127_clean"]["gained"]
    assert lost == j129["metrics"]["paired_vs_j127_clean"]["lost"] == 0

    # Gates & J126 parity.
    assert j129["metrics"]["clean_goal_mismatches_vs_j126"] == 0
    assert len(j126["clean_cases"]) == 330
    assert j129["passed"] is True
    assert all(j129["gates"].values())

    def saved(name):
        return json.loads(j129_path.with_name(name + ".json").read_text())

    refs = saved("ordered-reads")["cases"]["both_adaptive"]
    evidence = saved("outer-agreement")
    a, b, c, d = evidence["scorer_only"]["trusted_perm"]
    inverse = {a: b, b: a, c: d, d: c}

    def identity(action, x, y):
        if action in (b, d):
            action, x, y = inverse[action], y, x
        return f"{action}:{nav.key(x)}->{nav.key(y)}"

    truth = {identity(r["outer_veto_action"], *r["pair"]) for r in evidence["records"]
             if r["outer_veto_action"] is not None}
    links = saved("coherent-store")
    accepted = {identity(link["action"], *link["pair"]) for link, keep in
                zip(links["clean_links"], links["clean_decisions"]["primary"], strict=True) if keep}
    assert sorted(accepted) == j129["clean_accepted_link_ids"]
    assert j129["swaps"] == j127["swaps"]
    assert [r["req_idx"] for r in clean_rows] == list(range(330))
    assert [r["req_idx"] for r in swap_rows] == [s["req_idx"] for s in j127["swaps"]]
    dirty = {s["req_idx"]: accepted - set(s["removed_ids"]) for s in j127["swaps"]}
    for rows, pools in ((clean_rows, None), (swap_rows, dirty)):
        for r in rows:
            i = r["req_idx"]
            ref = dict(zip(j126["clean_schema"], j126["clean_cases"][i], strict=True))
            assert r["qid"] == ref["qid"] == refs[i][0]
            assert r["inferred_goal"] == ref["inferred_goal"]
            assert r["goal_calls"] == ref["goal_base_calls"] + ref["goal_verify_calls"]
            assert r["total_calls"] == r["goal_calls"] + r["factual_calls"]
            allowed = accepted if pools is None else pools[i]
            assert all(identity(*f) in allowed & truth for f in r["facts"])
            assert r["answer"] is None or r["answer"] == refs[i][18] == r["facts"][-1][2]
    assert all(r["answer"] is None for r in swap_rows)

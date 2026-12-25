"""Tests for J117 ordered_reads (synthetic + mandatory JSON replay)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from experiments import anonymous_store as a100
from experiments import blind_goals as bg
from experiments import goal_order as go
from experiments import ordered_reads as ord_r
from experiments import spelling_order as so
from jepa_play import expression as expr
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "notes/results/ordered-reads.json"
J107_JSON_PATH = ROOT / "notes/results/blind-goals.json"


class _DummyRenderer:
    def render(self, latent: np.ndarray, query_id: int, segment_index: int) -> np.ndarray:
        return np.zeros((2, 2, 3), dtype=np.uint8)


class _DummySystem:
    def __init__(self, missing_state: int = 3) -> None:
        self.local_vocab: set[str] = set()
        self.missing_state = missing_state
        self.renderer = _DummyRenderer()


def test_synthetic_goal_miss_and_no_source_probes(monkeypatch: Any) -> None:
    monkeypatch.setattr(ord_r.le, "query_live", lambda *a, **kw: (None, []))
    system = _DummySystem(missing_state=3)
    action_candidates = {
        0: frozenset({0}),
        1: frozenset({1}),
        2: frozenset({0}),
        3: frozenset({2}),
    }
    inverse_map = {0: 1, 1: 0, 2: 3, 3: 2}
    basis = np.eye(4, dtype=np.float32)
    plans = {0: [(1, (1,), 1)], 1: [(1, (0,), 0)]}
    calls: list[tuple[int, str]] = []

    def lookup(act: int, ent: str) -> str | None:
        calls.append((act, ent))
        return None

    ans, segs, cache, checker, inf_src, inf_goal, info = ord_r.run_ordered_goal_request(
        system,  # type: ignore[arg-type]
        "SomeSource",
        "MissingGoal",
        query_id=0,
        base_lookup=lookup,
        inverse_map=inverse_map,
        base_plans_by_goal=plans,
        action_candidates=action_candidates,
        suffix_index={},
        basis=basis,
        n_actions=4,
        goal_policy="adaptive",
        source_policy="adaptive",
        depth=2,
    )
    assert ans is None
    assert inf_goal is None
    assert inf_src is None
    assert info["source_base_calls"] == 0
    assert info["source_verify_calls"] == 0
    assert info["goal_base_calls"] == 4
    assert info["goal_verify_calls"] == 0
    assert checker.total_calls == 4
    assert all(ent == "MissingGoal" for _, ent in calls)


def test_synthetic_inverse_failure_fails_closed(monkeypatch: Any) -> None:
    monkeypatch.setattr(ord_r.le, "query_live", lambda *a, **kw: (None, []))
    system = _DummySystem(missing_state=3)
    action_candidates = {0: frozenset({0}), 1: frozenset({1})}
    inverse_map = {0: 1, 1: 0}
    basis = np.eye(4, dtype=np.float32)
    plans = {0: [(1, (0,), 0)]}
    raw_store = {
        (0, nav.key("Ex")): "BackWrong",
        (1, nav.key("BackWrong")): "NotEx",
    }

    ans, _segs, _cache, checker, _inf_src, inf_goal, info = ord_r.run_ordered_goal_request(
        system,  # type: ignore[arg-type]
        "Src",
        "Ex",
        query_id=1,
        base_lookup=a100.make_dict_lookup(raw_store),
        inverse_map=inverse_map,
        base_plans_by_goal=plans,
        action_candidates=action_candidates,
        suffix_index={},
        basis=basis,
        n_actions=2,
        goal_policy="ascending",
        source_policy="shortest_first",
        depth=2,
    )
    assert ans is None
    assert inf_goal is None
    assert checker.verify_mismatch == 1
    assert info["goal_base_calls"] == 2
    assert info["goal_verify_calls"] == 1
    assert info["source_base_calls"] == 0


def test_synthetic_request_cache_prevents_double_verify() -> None:
    raw_calls = 0

    def lookup(act: int, ent: str) -> str | None:
        nonlocal raw_calls
        raw_calls += 1
        if act == 0 and nav.key(ent) == nav.key("A"):
            return "B"
        if act == 1 and nav.key(ent) == nav.key("B"):
            return "A"
        return None

    from experiments import checked_reads as cr

    checker = cr.InverseCheckedLookup(lookup, {0: 1, 1: 0})
    cache = bg.GoalRequestLookupCache(checker)
    assert cache(0, "A") == "B"
    assert cache(0, "A") == "B"
    assert cache.cache_hits == 1
    assert checker.base_calls == 1
    assert checker.verify_calls == 1
    assert checker.total_calls == 2
    assert raw_calls == 2


def test_goal_order_isolated_from_source(monkeypatch: Any) -> None:
    monkeypatch.setattr(ord_r.le, "query_live", lambda *a, **kw: (None, []))
    action_candidates = {
        0: frozenset({0}),
        1: frozenset({1}),
        2: frozenset({0}),
        3: frozenset({2}),
    }
    suffix_index = {
        0: {"n_words": 2, "counts": {1: {"a": 2}, 2: {"ta": 2}, 3: {"eta": 2}}},
        1: {"n_words": 2, "counts": {1: {"o": 2}, 2: {"to": 2}, 3: {"oto": 2}}},
        2: {"n_words": 2, "counts": {1: {"e": 2}, 2: {"te": 2}, 3: {"ete": 2}}},
    }
    order1, _ = go.order_goal_actions("Zete", action_candidates, suffix_index, n_actions=4)
    order2, _ = go.order_goal_actions("Zete", action_candidates, suffix_index, n_actions=4)
    assert order1 == order2
    assert order1[0] == 3  # owner 2 matches "e"/"te"/"ete"

    # Also verify run_ordered_goal_request produces identical goal_order for different sources
    system = _DummySystem(missing_state=3)
    basis = np.eye(4, dtype=np.float32)
    _, _, _, _, _, _, info_a = ord_r.run_ordered_goal_request(
        system, "SourceOne", "Zete", query_id=0, base_lookup=lambda a, e: None,
        inverse_map={0: 1, 1: 0, 2: 3, 3: 2}, base_plans_by_goal={},
        action_candidates=action_candidates, suffix_index=suffix_index,
        basis=basis, n_actions=4, goal_policy="adaptive", source_policy="adaptive",
    )
    _, _, _, _, _, _, info_b = ord_r.run_ordered_goal_request(
        system, "CompletelyDifferentSource", "Zete", query_id=99, base_lookup=lambda a, e: None,
        inverse_map={0: 1, 1: 0, 2: 3, 3: 2}, base_plans_by_goal={},
        action_candidates=action_candidates, suffix_index=suffix_index,
        basis=basis, n_actions=4, goal_policy="adaptive", source_policy="adaptive",
    )
    assert info_a["goal_order"] == info_b["goal_order"] == order1


def test_mandatory_json_replay_and_gates() -> None:
    assert JSON_PATH.exists(), f"Missing {JSON_PATH}"
    raw = JSON_PATH.read_bytes()
    assert len(raw) <= ord_r.MAX_JSON_BYTES
    report = json.loads(raw.decode("utf-8"))

    assert report["gates"]["passed"] is True
    assert all(v is True for v in report["gates"].values())

    # No absolute paths in JSON payload
    text = raw.decode("utf-8")
    assert "/home/" not in text
    assert "/run/media/" not in text

    schema = report["schema"]
    idx = {name: i for i, name in enumerate(schema)}

    # Check summaries match per-request rows exactly
    for arm_name, _gp, _sp in ord_r.ARMS:
        rows = report["cases"][arm_name]
        s = report["summary"][arm_name]
        assert len(rows) == 330
        assert sum(r[idx["goal_base"]] for r in rows) == s["goal_base_calls"]
        assert sum(r[idx["goal_verify"]] for r in rows) == s["goal_verify_calls"]
        assert sum(r[idx["source_base"]] for r in rows) == s["source_base_calls"]
        assert sum(r[idx["source_verify"]] for r in rows) == s["source_verify_calls"]
        assert sum(r[idx["followup_base"]] for r in rows) == s["followup_base_calls"]
        assert sum(r[idx["followup_verify"]] for r in rows) == s["followup_verify_calls"]
        assert sum(r[idx["total_calls"]] for r in rows) == s["total_calls"]
        assert sum(1 for r in rows if r[idx["outcome"]] == "correct") == s["correct"]
        assert sum(1 for r in rows if r[idx["outcome"]] == "abstain") == s["abstain"]
        assert sum(1 for r in rows if r[idx["outcome"]] == "wrong") == s["wrong"]
        assert s["wrong"] == 0
        assert s["bad_intermediate"] == 0
        assert s["unsupported_source_probes"] == 0
        assert s["visuals_all_ok"] is True

        # Check trace physical call counts match total_calls
        for r in rows:
            trace = r[idx["trace"]]
            base_c = len(trace)
            ver_c = sum(1 for t in trace if t[4] is not None)
            assert base_c + ver_c == r[idx["total_calls"]]
            assert (
                r[idx["goal_base"]] + r[idx["source_base"]] + r[idx["followup_base"]]
                == base_c
            )
            assert (
                r[idx["goal_verify"]] + r[idx["source_verify"]] + r[idx["followup_verify"]]
                == ver_c
            )

    # Check factorial savings
    fixed = report["summary"]["both_fixed"]["total_calls"]
    goal_only = report["summary"]["goal_only"]["total_calls"]
    src_only = report["summary"]["source_only"]["total_calls"]
    prim = report["summary"]["both_adaptive"]["total_calls"]
    assert prim <= 1650
    assert fixed - prim >= 180
    assert prim < goal_only
    assert prim < src_only
    assert report["savings"]["primary_vs_both_fixed"] == fixed - prim
    assert report["savings"]["primary_vs_goal_only"] == goal_only - prim
    assert report["savings"]["primary_vs_source_only"] == src_only - prim
    assert report["j107_comparison"]["all_arms_exact"] is True


def test_replay_each_verified_read_and_response() -> None:
    def saved(name):
        return json.loads(JSON_PATH.with_name(name + ".json").read_text())

    evidence = saved("outer-agreement")
    a, b, c, d = evidence["scorer_only"]["trusted_perm"]
    inverse = {a: b, b: a, c: d, d: c}
    store = {}
    for item in evidence["records"]:
        action = item["outer_veto_action"]
        if action is not None:
            x, y = item["pair"]
            store[action, x] = y
            store[inverse[action], y] = x
    assert len(store) == 166

    refs = [r for r in saved("blind-goals")["cases"]["primary_clean"] if r[1] == "external"]
    goals = saved("goal-order")["requests"]
    sources = saved("spelling-order")["cases"]["clean_spelling_order"]
    cases = saved("ordered-reads")["cases"]
    assert set(cases) == {"both_fixed", "goal_only", "source_only", "both_adaptive"}
    for arm, rows in cases.items():
        for row, ref, goal, source in zip(rows, refs, goals, sources, strict=True):
            assert row[0] == ref[0] == goal["qid"] == source[0]
            assert row[1] == ref[2] == source[1]
            assert row[14:20] == ref[20:26]
            assert row[16] == source[13] and row[17] == goal["exemplar"]
            assert row[10] == ref[27] and row[13] and not row[12]
            order = goal["order"] if arm in ("goal_only", "both_adaptive") else list(range(4))
            assert row[20] == order
            trace, probes, facts = [], [], []
            costs = [0] * 6

            def read(action, key, stage):
                costs[stage] += 1
                value = store.get((action, key))
                if value is None:
                    trace.append([action, key, None, "miss", None, None])
                else:
                    back = inverse[action]
                    assert store[back, value] == key
                    costs[stage + 1] += 1
                    trace.append([action, key, value, "ok", back, key])
                return value

            supported = any(read(action, row[17], 0) is not None for action in order)
            assert supported == (row[10] is not None)
            if supported:
                plans = source[18]
                if arm in ("both_fixed", "goal_only"):
                    plans = sorted(plans)
                for _, path, _, _ in plans:
                    probes.append(path[0])
                    key = row[16]
                    for hop, action in enumerate(path):
                        value = read(action, key, 2 + 2 * hop)
                        if value is None:
                            break
                        facts.append([action, key, value])
                        key = value
                    if facts:
                        break
            assert row[3:9] == costs
            assert row[21:] == [probes, facts, trace]

"""Tests for J109 source witness (synthetic + JSON audit, no .data required)."""
from __future__ import annotations

import json
from itertools import permutations
from pathlib import Path

import numpy as np

from experiments import blind_reads as br
from experiments import live_expression as le
from experiments import source_witness as sw
from jepa_play import expression as expr
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "notes/results/source-witness.json"


def _dummy_system() -> le.LiveSystem:
    """Minimal synthetic 4-state, 4-action hub-and-leaf LiveSystem (state 3 = missing)."""
    codes = np.eye(4, dtype=np.float32)
    maps = np.zeros((4, 4, 4), dtype=np.float32)
    transitions = {
        0: {0: 1, 1: 3, 2: 3, 3: 3},
        1: {0: 3, 1: 0, 2: 3, 3: 3},
        2: {0: 2, 1: 3, 2: 3, 3: 3},
        3: {0: 3, 1: 3, 2: 0, 3: 3},
    }
    for act, mp in transitions.items():
        for src, dst in mp.items():
            maps[act, src, dst] = 1.0
    navigator = nav.Navigator(codes, maps)
    renderer = expr.LatentVisualRenderer(latent_dim=4, size=16, seed=1)
    local_map = {"loc0": 0, "loc1": 1, "loc2": 2}
    return le.LiveSystem(
        navigator=navigator,
        missing_state=3,
        local_familiar=nav.Familiar(np.zeros((1, 4), dtype=np.float32), {}, {}, {}),
        local_vocab=set(local_map.keys()),
        estimate_local=lambda w: local_map.get(w),
        perm=np.array([0, 1, 2, 3]),
        renderer=renderer,
    )


def test_witness_hit_asks_once_and_recovers_with_cache_reuse() -> None:
    system = _dummy_system()
    plans = br.precompute_goal_plans(system.navigator, missing_state=3, n_states=4, depth=2)
    cands = {0: frozenset({0}), 1: frozenset({1}), 2: frozenset({0}), 3: frozenset({2})}
    basis = np.eye(4, dtype=np.float32)
    store = {(1, "ex2"): "ex_hub", (3, "src2"): "hub2", (0, "hub2"): "dst1"}
    underlying_calls: list[tuple[int, str]] = []
    cb_calls = 0

    def tracked_lookup(a: int, e: str) -> str | None:
        underlying_calls.append((a, e))
        return store.get((a, e))

    def clarify() -> str | None:
        nonlocal cb_calls
        cb_calls += 1
        return "ex2"

    res = sw.run_source_witness_request(
        system,
        "src2",
        "missing_ex1",
        query_id=10,
        retry_query_id=1010,
        base_lookup=tracked_lookup,
        clarify=clarify,
        plans_by_goal=plans,
        action_candidates=cands,
        basis=basis,
        n_actions=4,
    )
    assert res["witness_probed"] is True
    assert res["witness_hit"] is True
    assert res["witness_action"] == 3
    assert cb_calls == 1
    assert res["callback_asked"] is True
    assert res["callback_exemplar"] == "ex2"
    assert res["answer"] == "dst1"
    assert len(res["attempts"]) == 2
    assert res["attempts"][0]["stream_id"] == 10
    assert res["attempts"][1]["stream_id"] == 1010
    assert res["underlying_total_calls"] == len(underlying_calls)
    assert len(set(underlying_calls)) == len(underlying_calls)
    assert res["underlying_cache_hits"] >= 1


def test_witness_miss_suppresses_callback() -> None:
    system = _dummy_system()
    plans = br.precompute_goal_plans(system.navigator, missing_state=3, n_states=4, depth=2)
    cands = {0: frozenset({0}), 1: frozenset({1}), 2: frozenset({0}), 3: frozenset({2})}
    basis = np.eye(4, dtype=np.float32)
    cb_calls = 0

    def clarify() -> str | None:
        nonlocal cb_calls
        cb_calls += 1
        return "ex2"

    res = sw.run_source_witness_request(
        system,
        "missing_src",
        "missing_ex1",
        query_id=1,
        retry_query_id=1001,
        base_lookup=lambda _a, _e: None,
        clarify=clarify,
        plans_by_goal=plans,
        action_candidates=cands,
        basis=basis,
        n_actions=4,
    )
    assert res["witness_probed"] is True
    assert res["witness_hit"] is False
    assert res["witness_calls"] == 4
    assert cb_calls == 0
    assert res["callback_asked"] is False
    assert res["answer"] is None
    assert len(res["attempts"]) == 1


def test_source_only_miss_never_probes_witness_or_asks() -> None:
    system = _dummy_system()
    plans = br.precompute_goal_plans(system.navigator, missing_state=3, n_states=4, depth=2)
    cands = {0: frozenset({0}), 1: frozenset({1}), 2: frozenset({0}), 3: frozenset({2})}
    basis = np.eye(4, dtype=np.float32)
    store = {(1, "ex1"): "ex_hub"}
    cb_calls = 0

    def clarify() -> str | None:
        nonlocal cb_calls
        cb_calls += 1
        return "ex2"

    res = sw.run_source_witness_request(
        system,
        "missing_src",
        "ex1",
        query_id=2,
        retry_query_id=1002,
        base_lookup=lambda a, e: store.get((a, e)),
        clarify=clarify,
        plans_by_goal=plans,
        action_candidates=cands,
        basis=basis,
        n_actions=4,
    )
    assert res["witness_probed"] is False
    assert res["witness_calls"] == 0
    assert cb_calls == 0
    assert res["callback_asked"] is False
    assert res["answer"] is None
    assert len(res["attempts"]) == 1


def test_no_retry_loop_when_second_exemplar_also_misses() -> None:
    system = _dummy_system()
    plans = br.precompute_goal_plans(system.navigator, missing_state=3, n_states=4, depth=2)
    cands = {0: frozenset({0}), 1: frozenset({1}), 2: frozenset({0}), 3: frozenset({2})}
    basis = np.eye(4, dtype=np.float32)
    store = {(3, "src2"): "hub2"}
    cb_calls = 0

    def clarify() -> str | None:
        nonlocal cb_calls
        cb_calls += 1
        return "missing_ex2"

    res = sw.run_source_witness_request(
        system,
        "src2",
        "missing_ex1",
        query_id=3,
        retry_query_id=1003,
        base_lookup=lambda a, e: store.get((a, e)),
        clarify=clarify,
        plans_by_goal=plans,
        action_candidates=cands,
        basis=basis,
        n_actions=4,
    )
    assert res["witness_probed"] is True
    assert res["witness_hit"] is True
    assert cb_calls == 1
    assert res["callback_asked"] is True
    assert res["callback_exemplar"] == "missing_ex2"
    assert res["answer"] is None
    assert len(res["attempts"]) == 2
    assert [a["stream_id"] for a in res["attempts"]] == [3, 1003]


def test_source_witness_json_reconstruction() -> None:
    assert JSON_PATH.exists(), "Run experiments.source_witness first"
    raw = JSON_PATH.read_bytes()
    assert len(raw) < sw.MAX_JSON_BYTES
    text = raw.decode("utf-8")
    assert "/home/" not in text and "/run/" not in text
    data = json.loads(text)

    def saved(name: str):
        return json.loads(JSON_PATH.with_name(name + ".json").read_text())

    atlas = saved("atlas-facts")
    external = set()
    n = len(atlas)
    for i, triple in enumerate(atlas):
        ex1 = atlas[(i + 1) % n]
        for src, dst in permutations(range(3), 2):
            external.add(("external", src, dst, triple[src], ex1[dst], triple[dst]))
    assert len(external) == 330

    evidence = saved("outer-agreement")
    cap, city_back, adj, adj_back = evidence["scorer_only"]["trusted_perm"]
    reverse = {cap: city_back, adj: adj_back}
    store: dict[tuple[int, str], str] = {}
    for rec in evidence["records"]:
        action = rec["outer_veto_action"]
        if action is not None:
            x, y = rec["pair"]
            store[(action, x.strip().lower())] = y
            store[(reverse[action], y.strip().lower())] = x
    assert len(store) == 166

    j108 = saved("goal-clarification")
    j108_clean_ext = [r for r in j108["cases"]["primary_clean"] if r[1] == "external"]

    for arm, rows in data["cases"].items():
        empty = arm == "empty_responding"
        assert len(rows) == 330
        assert {(r[1], *r[2], *r[4:7]) for r in rows} == external

        attempts = [a for r in rows for a in r[21]]
        assert len({a[1] for a in attempts}) == len(attempts)

        prior = [r for r in j108["cases"][arm] if r[1] == "external"]
        for r, old in zip(rows, prior, strict=True):
            assert r[:3] == old[:3] and r[4:7] == old[4:7]
            assert r[7] == old[7]
            def read(action, name):
                return None if empty else store.get((action, name.strip().lower()))

            missing = all(read(action, r[5]) is None for action in range(4))
            witness = []
            hit = None
            if missing:
                for action in range(4):
                    value = read(action, r[4])
                    witness.append(["w", action, r[4], value])
                    if value is not None:
                        hit = action
                        break
            assert r[10:13] == [missing, hit is not None, hit]
            assert r[16:19] == [0, witness, hit is not None]
            assert r[19] == (old[11] if hit is not None else None)
            assert len(r[21]) == 1 + int(hit is not None)
            for k, attempt in enumerate(r[21]):
                original = old[13][k]
                assert attempt[:6] == original[:6]
                assert attempt[17:24] == original[17:24]
                cached = {(a, x) for _, a, x, _ in witness} if k else set()
                trace = [t for t in original[24] if (t[1], t[2]) not in cached]
                assert attempt[24] == trace
                assert attempt[15] == len(original[24]) - len(trace)
            assert r[3] == ("abstain" if r[7] is None else "correct" if r[7] == r[6] else "wrong")
            assert r[7:10] == r[21][-1][3:6]
            assert r[20] == all(a[21] for a in r[21])
            seen_keys: set[tuple[int, str]] = set()
            for a in r[21]:
                assert a[19] == a[20] > 0
                assert a[16] == len(a[24])
                for phase, act, ent, res in a[24]:
                    assert phase in ("g", "s", "f")
                    ck = (act, ent.strip().lower())
                    assert ck not in seen_keys
                    seen_keys.add(ck)
                    expected_res = None if empty else store.get(ck)
                    assert res == expected_res
                for i, stage in enumerate("gsf"):
                    replies = [v for kind, _, _, v in a[24] if kind == stage]
                    misses = replies.count(None)
                    assert a[6 + 3 * i : 9 + 3 * i] == [len(replies), len(replies) - misses, misses]
            w_trace = r[17]
            assert r[13] == len(w_trace)
            w_misses = sum(1 for _, _, _, v in w_trace if v is None)
            assert r[14] == len(w_trace) - w_misses
            assert r[15] == w_misses
            for phase, act, ent, res in w_trace:
                assert phase == "w"
                ck = (act, ent.strip().lower())
                assert ck not in seen_keys
                seen_keys.add(ck)
                assert res == (None if empty else store.get(ck))
            assert r[18] == bool(r[10] and r[11])
            if empty:
                assert r[18] is False
                assert r[19] is None
                assert len(r[21]) == 1

        loc_check = [r for r in rows if r[1] == "external"]
        two = [r for r in loc_check if all(r[2])]
        retries = [r for r in loc_check if len(r[21]) == 2]
        assert data["summary"][arm]["external_correct"] == sum(r[3] == "correct" for r in loc_check)
        assert data["summary"][arm]["external_abstain"] == sum(r[3] == "abstain" for r in loc_check)
        assert data["summary"][arm]["external_wrong"] == sum(r[3] == "wrong" for r in loc_check)
        assert data["summary"][arm]["external_two_hop_correct"] == sum(r[3] == "correct" for r in two)
        assert data["summary"][arm]["callbacks_asked"] == sum(r[18] for r in loc_check)
        assert data["summary"][arm]["retries"] == len(retries)
        assert data["summary"][arm]["witness_probed"] == sum(r[10] for r in loc_check)
        assert data["summary"][arm]["witness_found"] == sum(r[11] for r in loc_check)
        assert data["summary"][arm]["witness_calls"] == sum(r[13] for r in loc_check)
        assert data["summary"][arm]["store_calls"] == (
            sum(a[16] for a in attempts) + sum(r[13] for r in loc_check)
        )
        assert data["summary"][arm]["visuals_all_ok"] == all(r[20] for r in loc_check)

        summary = data["summary"][arm]
        assert summary["total"] == summary["external_total"] == len(rows)
        assert summary["external_two_hop_total"] == len(two)
        assert summary["callbacks_with_response"] == len(retries)
        assert summary["retry_goal_supported"] == sum(r[9] is not None for r in retries)
        assert summary["retry_correct"] == sum(r[3] == "correct" for r in retries)
        for k in (*range(6, 16), 17, 18):
            assert summary[data["attempt_schema"][k]] == sum(a[k] for a in attempts)
        for field in ("hits", "misses"):
            assert summary["witness_" + field] == sum(r[14 if field == "hits" else 15] for r in rows)
            assert summary["store_" + field] == sum(summary[stage + "_" + field]
                for stage in ("goal", "source", "followup", "witness"))
        assert summary["max_ext_calls_per_request"] == max(
            r[13] + sum(a[16] for a in r[21]) for r in rows)

    unchanged = [(r, old) for r, old in zip(data["cases"]["primary_clean"], j108_clean_ext, strict=True)
                 if r[18] == old[10]]
    assert len(unchanged) == data["comparison"]["unchanged_callback_checked"]
    parity = all([a[22:24] for a in r[21]] == [a[22:24] for a in old[13]] for r, old in unchanged)
    assert parity == data["comparison"]["unchanged_outputs_match_j108"]
    for pr, jr in zip(data["cases"]["primary_clean"], j108_clean_ext, strict=True):
        assert pr[0] == jr[0]
        assert pr[7] == jr[7]

    p = data["summary"]["primary_clean"]
    e = data["summary"]["empty_responding"]
    gates = {
        "exact_answers_vs_j108_clean": p["external_correct"] == 228,
        "no_wrong_or_bad_intermediate": (
            p["external_wrong"] == 0 and p["bad_intermediate"] == 0
            and e["external_wrong"] == 0 and e["bad_intermediate"] == 0
        ),
        "unchanged_outputs_match_j108": parity,
        "fewer_clean_callbacks_than_72": p["callbacks_asked"] < 72,
        "empty_zero_callbacks_330_refused": (
            e["callbacks_asked"] == 0 and e["external_abstain"] == 330 and e["returned_facts"] == 0
        ),
        "visuals_complete_ordered_all_arms": p["visuals_all_ok"] and e["visuals_all_ok"],
        "clean_calls_le_1850": p["store_calls"] <= 1850,
        "empty_calls_le_2640": e["store_calls"] <= 2640,
    }
    assert data["gates"] == dict(gates, passed=all(gates.values()))

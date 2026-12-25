"""Tests for J107 blind goals (synthetic + JSON audit, no .data required)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments import blind_goals as bg
from experiments import blind_reads as br
from experiments import live_expression as le
from jepa_play import expression as expr
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "notes/results/blind-goals.json"


def _dummy_system() -> le.LiveSystem:
    """Minimal synthetic 4-state, 4-action hub-and-leaf LiveSystem (state 3 = missing)."""
    codes = np.eye(4, dtype=np.float32)
    maps = np.zeros((4, 4, 4), dtype=np.float32)
    # 0: 0->1, 1: 1->0, 2: 0->2, 3: 2->0; else -> 3 (missing)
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


def test_primary_goal_then_source_probe_order_and_cache() -> None:
    system = _dummy_system()
    plans = br.precompute_goal_plans(system.navigator, missing_state=3, n_states=4, depth=2)
    cands = {0: frozenset({0}), 1: frozenset({1}), 2: frozenset({0}), 3: frozenset({2})}
    basis = np.eye(4, dtype=np.float32)

    # ex1 is in state 1 (only action 1 hits); src2 is in state 2 (only action 3 hits).
    store = {(1, "ex1"): "ex_hub", (3, "src2"): "hub2", (0, "hub2"): "dst1"}
    calls: list[tuple[int, str]] = []

    def opaque(act: int, entity: str) -> str | None:
        calls.append((act, entity))
        return store.get((act, entity))

    ans, segs, cache, inf_src, inf_goal = bg.run_blind_goal_request(
        system,
        "src2",
        "ex1",
        query_id=5,
        base_lookup=opaque,
        plans_by_goal=plans,
        action_candidates=cands,
        basis=basis,
        mode="primary",
        n_actions=4,
    )
    assert ans == "dst1"
    assert inf_goal == 1
    assert inf_src == 2
    assert calls == [(0, "ex1"), (1, "ex1"), (0, "src2"), (3, "src2"), (0, "hub2")]
    assert cache.goal_calls == 2
    assert cache.goal_hits == 1
    assert cache.goal_misses == 1
    assert cache.source_calls == 2
    assert cache.source_hits == 1
    assert cache.source_misses == 1
    assert cache.followup_calls == 1
    assert cache.cache_hits == 1
    assert len(segs) == 2


def test_unsupported_exemplar_abstain_zero_source_probes() -> None:
    system = _dummy_system()
    plans = br.precompute_goal_plans(system.navigator, missing_state=3, n_states=4, depth=2)
    cands = {0: frozenset({0}), 1: frozenset({1}), 2: frozenset({0}), 3: frozenset({2})}
    basis = np.eye(4, dtype=np.float32)
    calls: list[tuple[int, str]] = []

    def opaque(act: int, entity: str) -> str | None:
        calls.append((act, entity))
        return "hub" if (act, entity) == (3, "src2") else None

    ans, _segs, cache, inf_src, inf_goal = bg.run_blind_goal_request(
        system,
        "src2",
        "missing_ex",
        query_id=0,
        base_lookup=opaque,
        plans_by_goal=plans,
        action_candidates=cands,
        basis=basis,
        mode="primary",
        n_actions=4,
    )
    assert ans is None
    assert inf_goal is None
    assert inf_src is None
    assert cache.goal_calls == 4
    assert cache.source_calls == 0
    assert cache.followup_calls == 0
    assert all(e == "missing_ex" for _, e in calls)


def test_ambiguous_goal_candidate_fails_closed_zero_source_probes() -> None:
    system = _dummy_system()
    plans = br.precompute_goal_plans(system.navigator, missing_state=3, n_states=4, depth=2)
    cands = {0: frozenset({0, 2}), 1: frozenset({1}), 2: frozenset({0}), 3: frozenset({2})}
    basis = np.eye(4, dtype=np.float32)

    ans, _segs, cache, inf_src, inf_goal = bg.run_blind_goal_request(
        system,
        "src2",
        "ex_ambig",
        query_id=1,
        base_lookup=lambda a, e: "y" if (a, e) == (0, "ex_ambig") else None,
        plans_by_goal=plans,
        action_candidates=cands,
        basis=basis,
        mode="primary",
        n_actions=4,
    )
    assert ans is None
    assert inf_goal is None
    assert inf_src is None
    assert cache.goal_calls == 1
    assert cache.source_calls == 0
    assert cache.followup_calls == 0


def test_cache_isolation_between_requests() -> None:
    system = _dummy_system()
    plans = br.precompute_goal_plans(system.navigator, missing_state=3, n_states=4, depth=2)
    cands = {0: frozenset({0}), 1: frozenset({1}), 2: frozenset({0}), 3: frozenset({2})}
    basis = np.eye(4, dtype=np.float32)
    seen: list[tuple[int, str]] = []

    def opaque(act: int, entity: str) -> str | None:
        seen.append((act, entity))
        return "dst" if (act, entity) in {(0, "same_ex"), (0, "same_src")} else None

    for qid in (0, 1):
        bg.run_blind_goal_request(
            system,
            "same_src",
            "same_ex",
            query_id=qid,
            base_lookup=opaque,
            plans_by_goal=plans,
            action_candidates=cands,
            basis=basis,
            mode="primary",
            n_actions=4,
        )
    assert seen == [
        (0, "same_ex"),
        (1, "same_src"),
        (3, "same_src"),
        (0, "same_ex"),
        (1, "same_src"),
        (3, "same_src"),
    ]


def test_blind_goals_json_reconstruction() -> None:
    assert JSON_PATH.exists(), "Run experiments.blind_goals first"
    raw = JSON_PATH.read_bytes()
    assert len(raw) < bg.MAX_JSON_BYTES
    data = json.loads(raw.decode("utf-8"))
    from itertools import permutations
    from tools.ro02_probe.probe import PAIRS
    from tools.ro02_probe.rows import DEMONYMS

    def saved(name: str):
        return json.loads(JSON_PATH.with_name(name + ".json").read_text())

    local = [[*p.split(), adj] for p, adj in zip(PAIRS, DEMONYMS, strict=True)]
    atlas = saved("atlas-facts")
    identities = set()
    for suite, triples in (("local", local), ("external", atlas)):
        n = len(triples)
        for i, triple in enumerate(triples):
            ex = triples[(i + 1) % n]
            for src, dst in permutations(range(3), 2):
                identities.add((suite, src, dst, triple[src], ex[dst], triple[dst]))
    external = {i for i in identities if i[0] == "external"}
    assert len(identities) == 570 and len(external) == 330

    evidence = saved("outer-agreement")
    cap, city_back, adj, adj_back = evidence["scorer_only"]["trusted_perm"]
    reverse = {cap: city_back, adj: adj_back}
    action_owner = {cap: 0, adj: 0, city_back: 1, adj_back: 2}
    probes = {0: sorted(reverse.values()), 1: [cap, adj_back], 2: [adj, city_back]}
    store: dict[tuple[int, str], str] = {}
    for rec in evidence["records"]:
        action = rec["outer_veto_action"]
        if action is not None:
            x, y = rec["pair"]
            store[(action, x)] = y
            store[(reverse[action], y)] = x
    assert len(store) == 166

    for arm, rows in data["cases"].items():
        empty = arm.endswith("_empty")
        primary = arm.startswith("primary")
        expected = external if empty else identities
        assert len(rows) == len(expected)
        assert {(r[1], *r[2], *r[22:25]) for r in rows} == expected
        for qid, r in enumerate(rows, 570 - len(rows)):
            assert r[0] == qid and r[17] == r[18] > 0
            assert r[3] == (
                "abstain" if r[25] is None else "correct" if r[25] == r[24] else "wrong"
            )
            src, dst = r[2]
            trace = []
            goal_hits: dict[int, str] = {}
            src_hits: dict[int, str] = {}
            if r[1] == "external":
                for a in range(4):
                    res = None if empty else store.get((a, r[23]))
                    trace.append(["g", a, r[23], res])
                    if res is not None:
                        goal_hits[a] = res
                        if primary:
                            break
                n_g = len(trace)
                inf_goal = None
                if goal_hits:
                    owners = {action_owner[a] for a in goal_hits}
                    if len(owners) == 1:
                        inf_goal = next(iter(owners))
                if (primary and inf_goal is not None) or not primary:
                    s_order = probes[inf_goal] if (primary and inf_goal is not None) else list(range(4))
                    for a in s_order:
                        res = None if empty else store.get((a, r[22]))
                        trace.append(["s", a, r[22], res])
                        if res is not None:
                            src_hits[a] = res
                            if primary:
                                break
                n_s = len(trace) - n_g
                answer = None
                if inf_goal is not None and src_hits:
                    first = {1: city_back, 2: adj_back}.get(src, cap if dst == 1 else adj)
                    answer = src_hits.get(first)
                    if src and dst and answer is not None:
                        second = cap if dst == 1 else adj
                        f_res = None if empty else store.get((second, answer))
                        trace.append(["f", second, answer, f_res])
                        answer = f_res
                assert (r[27] is not None) == (inf_goal is not None)
                assert (r[26] is not None) == bool(src_hits)
                assert r[25] == answer
                assert r[28] == trace
                n_f = len(trace) - n_g - n_s
                f_hit = int(n_f > 0 and trace[-1][-1] is not None)
                assert r[4:15] == [
                    n_g, len(goal_hits), n_g - len(goal_hits),
                    n_s, len(src_hits), n_s - len(src_hits),
                    n_f, f_hit, n_f - f_hit,
                    int(bool(src_hits) and inf_goal is not None),
                    len(trace),
                ]
            else:
                assert r[28] == []
                assert r[4:15] == [0] * 11

        loc = [r for r in rows if r[1] == "local"]
        ext = [r for r in rows if r[1] == "external"]
        two = [r for r in ext if all(r[2])]
        unsupp = [r for r in ext if r[27] is None]
        counts = dict(
            total=len(rows),
            local_total=len(loc),
            local_correct=sum(r[3] == "correct" for r in loc),
            local_external_calls=sum(r[14] for r in loc),
            external_total=len(ext),
            external_two_hop_total=len(two),
            external_two_hop_correct=sum(r[3] == "correct" for r in two),
            external_goal_supported=sum(r[27] is not None for r in ext),
            external_goal_unsupported=len(unsupp),
            unsupported_source_probes=sum(r[7] for r in unsupp),
            unsupported_non_abstain=sum(r[25] is not None for r in unsupp),
            max_ext_calls_per_request=max(r[14] for r in ext),
            visuals_all_ok=all(r[19] for r in rows),
        )
        for status in ("correct", "abstain", "wrong"):
            counts["external_" + status] = sum(r[3] == status for r in ext)
        for k in range(4, 17):
            name = data["case_schema"][k] if k != 14 else "store_calls"
            counts[name] = sum(r[k] for r in rows)
        counts["store_hits"] = counts["goal_hits"] + counts["source_hits"] + counts["followup_hits"]
        counts["store_misses"] = counts["store_calls"] - counts["store_hits"]
        assert counts == data["summary"][arm]

    j106_rows = saved("blind-reads")["cases"]["primary_clean"]
    pairs = list(zip(data["cases"]["primary_clean"], j106_rows, strict=True))
    assert all((a[0], a[1], a[2], a[22], a[24]) == (b[0], b[1], b[2], b[19], b[21]) for a, b in pairs)
    summaries = data["summary"]
    p = summaries["primary_clean"]
    exh = summaries["exhaustive_clean"]
    gates = dict(
        exact_answers_vs_j106_where_supported=all(
            a[25] == b[22] for a, b in pairs if a[1] == "external" and a[27] is not None
        ),
        unsupported_abstain_zero_source_probes=(
            p["unsupported_non_abstain"] == 0 and p["unsupported_source_probes"] == 0
        ),
        external_ge_170_two_hop_ge_40=(
            p["external_correct"] >= 170 and p["external_two_hop_correct"] >= 40
        ),
        no_wrong_or_bad_intermediate=all(
            not s["external_wrong"] and not s["bad_intermediate"] for s in summaries.values()
        ),
        all_empty_abstain_no_facts=all(
            summaries[k]["external_abstain"] == 330 and not summaries[k]["returned_facts"]
            for k in ("primary_empty", "exhaustive_empty")
        ),
        visuals_complete_ordered_all_arms=all(s["visuals_all_ok"] for s in summaries.values()),
        primary_le_7_calls_per_ext=p["max_ext_calls_per_request"] <= 7,
        primary_ge_25pct_fewer_calls_vs_exhaustive=4 * p["store_calls"] <= 3 * exh["store_calls"],
    )
    assert data["gates"] == dict(gates, passed=all(gates.values()))

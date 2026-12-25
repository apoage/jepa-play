"""Tests for J108 goal clarification (synthetic + JSON audit, no .data required)."""
from __future__ import annotations

import json
from itertools import permutations
from pathlib import Path

import numpy as np

from experiments import blind_reads as br
from experiments import goal_clarification as gc
from experiments import live_expression as le
from jepa_play import expression as expr
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "notes/results/goal-clarification.json"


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


def test_callback_recovers_after_four_goal_misses() -> None:
    system = _dummy_system()
    plans = br.precompute_goal_plans(system.navigator, missing_state=3, n_states=4, depth=2)
    cands = {0: frozenset({0}), 1: frozenset({1}), 2: frozenset({0}), 3: frozenset({2})}
    basis = np.eye(4, dtype=np.float32)
    store = {(1, "ex2"): "ex_hub", (3, "src2"): "hub2", (0, "hub2"): "dst1"}
    cb_calls = 0

    def clarify() -> str | None:
        nonlocal cb_calls
        cb_calls += 1
        return "ex2"

    res = gc.run_goal_clarification_request(
        system,
        "src2",
        "missing_ex1",
        query_id=10,
        retry_query_id=1010,
        base_lookup=lambda a, e: store.get((a, e)),
        clarify=clarify,
        plans_by_goal=plans,
        action_candidates=cands,
        basis=basis,
        n_actions=4,
    )
    assert cb_calls == 1
    assert res["callback_asked"] is True
    assert res["callback_exemplar"] == "ex2"
    assert res["answer"] == "dst1"
    assert len(res["attempts"]) == 2
    assert res["attempts"][0]["stream_id"] == 10
    assert res["attempts"][1]["stream_id"] == 1010
    assert res["attempts"][0]["answer"] is None
    assert res["attempts"][1]["answer"] == "dst1"


def test_source_only_miss_never_triggers_callback() -> None:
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

    res = gc.run_goal_clarification_request(
        system,
        "missing_src",
        "ex1",
        query_id=1,
        retry_query_id=1001,
        base_lookup=lambda a, e: store.get((a, e)),
        clarify=clarify,
        plans_by_goal=plans,
        action_candidates=cands,
        basis=basis,
        n_actions=4,
    )
    assert cb_calls == 0
    assert res["callback_asked"] is False
    assert res["answer"] is None
    assert len(res["attempts"]) == 1
    assert res["attempts"][0]["inferred_goal"] == 1
    assert res["attempts"][0]["inferred_source"] is None


def test_no_retry_loop_when_second_exemplar_also_misses() -> None:
    system = _dummy_system()
    plans = br.precompute_goal_plans(system.navigator, missing_state=3, n_states=4, depth=2)
    cands = {0: frozenset({0}), 1: frozenset({1}), 2: frozenset({0}), 3: frozenset({2})}
    basis = np.eye(4, dtype=np.float32)
    cb_calls = 0

    def clarify() -> str | None:
        nonlocal cb_calls
        cb_calls += 1
        return "missing_ex2"

    res = gc.run_goal_clarification_request(
        system,
        "src2",
        "missing_ex1",
        query_id=2,
        retry_query_id=1002,
        base_lookup=lambda _a, _e: None,
        clarify=clarify,
        plans_by_goal=plans,
        action_candidates=cands,
        basis=basis,
        n_actions=4,
    )
    assert cb_calls == 1
    assert res["callback_asked"] is True
    assert res["callback_exemplar"] == "missing_ex2"
    assert res["answer"] is None
    assert len(res["attempts"]) == 2
    assert [a["stream_id"] for a in res["attempts"]] == [2, 1002]


def test_declined_callback_keeps_single_attempt() -> None:
    system = _dummy_system()
    plans = br.precompute_goal_plans(system.navigator, missing_state=3, n_states=4, depth=2)
    cands = {0: frozenset({0}), 1: frozenset({1}), 2: frozenset({0}), 3: frozenset({2})}
    basis = np.eye(4, dtype=np.float32)
    cb_calls = 0

    def clarify() -> str | None:
        nonlocal cb_calls
        cb_calls += 1
        return None

    res = gc.run_goal_clarification_request(
        system,
        "src2",
        "missing_ex1",
        query_id=3,
        retry_query_id=1003,
        base_lookup=lambda _a, _e: None,
        clarify=clarify,
        plans_by_goal=plans,
        action_candidates=cands,
        basis=basis,
        n_actions=4,
    )
    assert cb_calls == 1
    assert res["callback_asked"] is True
    assert res["callback_exemplar"] is None
    assert res["answer"] is None
    assert len(res["attempts"]) == 1


def test_ambiguous_goal_hit_does_not_ask_callback() -> None:
    system = _dummy_system()
    plans = br.precompute_goal_plans(system.navigator, missing_state=3, n_states=4, depth=2)
    cands = {0: frozenset({0, 2}), 1: frozenset({1}), 2: frozenset({0}), 3: frozenset({2})}
    basis = np.eye(4, dtype=np.float32)
    cb_calls = 0

    def clarify() -> str | None:
        nonlocal cb_calls
        cb_calls += 1
        return "ex2"

    res = gc.run_goal_clarification_request(
        system,
        "src2",
        "ambig_ex",
        query_id=4,
        retry_query_id=1004,
        base_lookup=lambda a, e: "hit" if (a, e) == (0, "ambig_ex") else None,
        clarify=clarify,
        plans_by_goal=plans,
        action_candidates=cands,
        basis=basis,
        n_actions=4,
    )
    assert cb_calls == 0
    assert res["callback_asked"] is False
    assert res["answer"] is None
    assert len(res["attempts"]) == 1


def test_goal_clarification_json_reconstruction() -> None:
    assert JSON_PATH.exists(), "Run experiments.goal_clarification first"
    raw = JSON_PATH.read_bytes()
    assert len(raw) < gc.MAX_JSON_BYTES
    text = raw.decode("utf-8")
    assert "/home/" not in text and "/run/" not in text
    data = json.loads(text)

    from tools.ro02_probe.probe import PAIRS
    from tools.ro02_probe.rows import DEMONYMS

    def saved(name: str):
        return json.loads(JSON_PATH.with_name(name + ".json").read_text())

    local = [[*p.split(), adj] for p, adj in zip(PAIRS, DEMONYMS, strict=True)]
    atlas = saved("atlas-facts")
    identities = set()
    second_ex: dict[tuple[int, int, str, str], str] = {}
    for suite, triples in (("local", local), ("external", atlas)):
        n = len(triples)
        for i, triple in enumerate(triples):
            ex1 = triples[(i + 1) % n]
            ex2 = triples[(i + 2) % n]
            for src, dst in permutations(range(3), 2):
                identities.add((suite, src, dst, triple[src], ex1[dst], triple[dst]))
                if suite == "external":
                    second_ex[(src, dst, triple[src], ex1[dst])] = ex2[dst]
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

    def _sim_primary(src: int, dst: int, source: str, ex: str, empty: bool):
        trace = []
        goal_hits: dict[int, str] = {}
        src_hits: dict[int, str] = {}
        for a in range(4):
            res = None if empty else store.get((a, ex))
            trace.append(["g", a, ex, res])
            if res is not None:
                goal_hits[a] = res
                break
        inf_goal = None
        if goal_hits:
            owners = {action_owner[a] for a in goal_hits}
            if len(owners) == 1:
                inf_goal = next(iter(owners))
        if inf_goal is not None:
            for a in probes[inf_goal]:
                res = None if empty else store.get((a, source))
                trace.append(["s", a, source, res])
                if res is not None:
                    src_hits[a] = res
                    break
        answer = None
        if inf_goal is not None and src_hits:
            first = {1: city_back, 2: adj_back}.get(src, cap if dst == 1 else adj)
            answer = src_hits.get(first)
            if src and dst and answer is not None:
                second = cap if dst == 1 else adj
                f_res = None if empty else store.get((second, answer))
                trace.append(["f", second, answer, f_res])
                answer = f_res
        return answer, inf_goal, bool(src_hits), trace

    for arm, rows in data["cases"].items():
        empty = arm == "empty_responding"
        responding = arm in ("primary_clean", "empty_responding")
        expected = external if empty else identities
        assert len(rows) == len(expected)
        assert {(r[1], *r[2], *r[4:7]) for r in rows} == expected
        for qid, r in enumerate(rows, 570 - len(rows)):
            assert r[0] == qid
            assert r[3] == ("abstain" if r[7] is None else "correct" if r[7] == r[6] else "wrong")
            src, dst = r[2]
            atts = r[13]
            if r[1] == "external":
                ans1, g1, s1_ok, tr1 = _sim_primary(src, dst, r[4], r[5], empty)
                assert atts[0][1] == qid
                assert atts[0][2] == r[5]
                assert atts[0][3] == ans1
                assert (atts[0][5] is not None) == (g1 is not None)
                assert (atts[0][4] is not None) == s1_ok
                assert atts[0][24] == tr1
                ask = g1 is None and len([t for t in tr1 if t[0] == "g"]) == 4
                assert r[10] == ask
                if ask and responding:
                    ex2 = second_ex[(src, dst, r[4], r[5])]
                    ans2, g2, s2_ok, tr2 = _sim_primary(src, dst, r[4], ex2, empty)
                    assert r[11] == ex2
                    assert len(atts) == 2
                    assert atts[1][1] == qid + gc.RETRY_STREAM_OFFSET
                    assert atts[1][2] == ex2
                    assert atts[1][3] == ans2
                    assert (atts[1][5] is not None) == (g2 is not None)
                    assert (atts[1][4] is not None) == s2_ok
                    assert atts[1][24] == tr2
                    assert r[7] == ans2
                else:
                    assert r[11] is None
                    assert len(atts) == 1
                    assert r[7] == ans1
            else:
                assert len(atts) == 1
                assert r[10] is False and r[11] is None
                assert atts[0][24] == []

        attempts = [a for r in rows for a in r[13]]
        assert len({a[1] for a in attempts}) == len(attempts)
        for a in attempts:
            assert a[19] == a[20] > 0
            assert a[16] == len(a[24])
            for i, stage in enumerate("gsf"):
                replies = [v for kind, _, _, v in a[24] if kind == stage]
                misses = replies.count(None)
                assert a[6+3*i:9+3*i] == [len(replies), len(replies)-misses, misses]
            assert a[15] == int(any(t[0] == "s" and t[3] is not None for t in a[24]))
        for r in rows:
            assert r[7:10] == r[13][-1][3:6]
            assert r[12] == all(a[21] for a in r[13])
        loc = [r for r in rows if r[1] == "local"]
        ext = [r for r in rows if r[1] == "external"]
        two = [r for r in ext if all(r[2])]
        retries = [r for r in ext if len(r[13]) == 2]
        counts = dict(
            total=len(rows), local_total=len(loc), local_correct=sum(r[3] == "correct" for r in loc),
            local_external_calls=sum(a[16] for r in loc for a in r[13]),
            external_total=len(ext), external_two_hop_total=len(two),
            external_two_hop_correct=sum(r[3] == "correct" for r in two),
            callbacks_asked=sum(r[10] for r in rows),
            callbacks_with_response=sum(r[11] is not None for r in rows),
            retries=len(retries), retry_goal_supported=sum(r[9] is not None for r in retries),
            retry_correct=sum(r[3] == "correct" for r in retries),
            max_ext_calls_per_request=max(sum(a[16] for a in r[13]) for r in ext),
            visuals_all_ok=all(r[12] for r in rows))
        for status in ("correct", "abstain", "wrong"):
            counts["external_" + status] = sum(r[3] == status for r in ext)
        for i in range(6, 19):
            key = "store_calls" if i == 16 else data["attempt_schema"][i]
            counts[key] = sum(a[i] for a in attempts)
        counts["store_hits"] = sum(counts[k + "_hits"] for k in ("goal", "source", "followup"))
        counts["store_misses"] = counts["store_calls"] - counts["store_hits"]
        assert counts == data["summary"][arm]

    p = data["summary"]["primary_clean"]
    d = data["summary"]["declined_clean"]
    e = data["summary"]["empty_responding"]
    j107_rows = saved("blind-goals")["cases"]["primary_clean"]
    j107_pairs = list(zip(data["cases"]["primary_clean"], data["cases"]["declined_clean"], j107_rows, strict=True))
    gates = {
        "primary_ge_220_two_hop_ge_60": p["external_correct"] >= 220 and p["external_two_hop_correct"] >= 60,
        "no_wrong_or_bad_intermediate": all(
            s["external_wrong"] == 0 and s["bad_intermediate"] == 0 for s in (p, d, e)
        ),
        "exact_72_callbacks_only_unsupported": p["callbacks_asked"] == 72 and all(
            (pr[10] == (rr[27] is None)) for pr, _dr, rr in j107_pairs if pr[1] == "external"
        ),
        "no_changes_to_supported_vs_j107": all(
            len(pr[13]) == 1 and pr[7] == rr[25] and pr[13][0][22] == rr[20] and pr[13][0][23] == rr[21]
            for pr, _dr, rr in j107_pairs
            if pr[1] == "external" and rr[27] is not None
        ),
        "declined_reproduces_j107": all(dr[7] == rr[25] for _pr, dr, rr in j107_pairs),
        "empty_330_refuse_zero_facts": e["external_abstain"] == 330 and e["returned_facts"] == 0,
        "visuals_complete_ordered_all_arms": all(s["visuals_all_ok"] for s in (p, d, e)),
        "primary_calls_le_1800": p["store_calls"] <= 1800,
    }
    assert data["gates"] == dict(gates, passed=all(gates.values()))

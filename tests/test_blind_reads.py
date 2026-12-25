"""Tests for J106 blind reads (synthetic + JSON audit, no .data required)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments import blind_reads as br
from experiments import live_expression as le
from jepa_play import expression as expr
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "notes/results/blind-reads.json"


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
    local_map = {"ex0": 0, "ex1": 1, "ex2": 2}
    return le.LiveSystem(
        navigator=navigator,
        missing_state=3,
        local_familiar=nav.Familiar(np.zeros((1, 4), dtype=np.float32), {}, {}, {}),
        local_vocab=set(local_map.keys()),
        estimate_local=lambda w: local_map.get(w),
        perm=np.array([0, 1, 2, 3]),
        renderer=renderer,
    )


def test_precompute_goal_plans_order() -> None:
    system = _dummy_system()
    plans = br.precompute_goal_plans(system.navigator, missing_state=3, n_states=4, depth=2)
    # For goal=1 (ex1): state 0 -> (0,) length 1; state 2 -> (3, 0) length 2.
    assert plans[1] == [(1, (0,), 0), (2, (3, 0), 2)]
    # For goal=0 (ex0): state 1 -> (1,) and state 2 -> (3,), ordered by action tuple.
    assert plans[0] == [(1, (1,), 1), (1, (3,), 2)]


def test_primary_probe_order_and_cache_reuse() -> None:
    system = _dummy_system()
    plans = br.precompute_goal_plans(system.navigator, missing_state=3, n_states=4, depth=2)
    cands = {0: frozenset({0}), 1: frozenset({1}), 2: frozenset({0}), 3: frozenset({2})}
    basis = np.eye(4, dtype=np.float32)

    store = {(3, "src2"): "hub2", (0, "hub2"): "dst1"}
    calls: list[tuple[int, str]] = []

    def opaque(act: int, entity: str) -> str | None:
        calls.append((act, entity))
        return store.get((act, entity))

    ans, segs, cache, inferred = br.run_blind_request(
        system,
        "src2",
        "ex1",
        query_id=7,
        base_lookup=opaque,
        plans_by_goal=plans,
        action_candidates=cands,
        basis=basis,
        mode="primary",
        n_actions=4,
    )
    assert ans == "dst1"
    assert inferred == 2
    assert calls == [(0, "src2"), (3, "src2"), (0, "hub2")]
    assert cache.probe_calls == 2
    assert cache.probe_misses == 1
    assert cache.probe_hits == 1
    assert cache.followup_calls == 1
    assert cache.cache_hits == 1
    assert len(segs) == 2


def test_ambiguous_action_candidate_fails_closed() -> None:
    system = _dummy_system()
    plans = br.precompute_goal_plans(system.navigator, missing_state=3, n_states=4, depth=2)
    # Action 0 has two candidates -> ambiguous, must fail closed.
    cands = {0: frozenset({0, 2}), 1: frozenset({1}), 2: frozenset({0}), 3: frozenset({2})}
    basis = np.eye(4, dtype=np.float32)

    ans, _segs, cache, inferred = br.run_blind_request(
        system,
        "src0",
        "ex1",
        query_id=0,
        base_lookup=lambda a, e: "dst1" if (a, e) == (0, "src0") else None,
        plans_by_goal=plans,
        action_candidates=cands,
        basis=basis,
        mode="primary",
        n_actions=4,
    )
    assert ans is None
    assert inferred is None
    assert cache.followup_calls == 0


def test_cache_isolation_between_requests() -> None:
    system = _dummy_system()
    plans = br.precompute_goal_plans(system.navigator, missing_state=3, n_states=4, depth=2)
    cands = {0: frozenset({0}), 1: frozenset({1}), 2: frozenset({0}), 3: frozenset({2})}
    basis = np.eye(4, dtype=np.float32)
    seen: list[tuple[int, str]] = []

    def opaque(act: int, entity: str) -> str | None:
        seen.append((act, entity))
        return "dst" if (act, entity) == (0, "same") else None

    for qid in (0, 1):
        br.run_blind_request(
            system,
            "same",
            "ex1",
            query_id=qid,
            base_lookup=opaque,
            plans_by_goal=plans,
            action_candidates=cands,
            basis=basis,
            mode="primary",
            n_actions=4,
        )
    # Each request must call the underlying lookup independently (no cross-request cache).
    assert seen == [(0, "same"), (0, "same")]


def test_blind_reads_json_reconstruction() -> None:
    assert JSON_PATH.exists(), "Run experiments.blind_reads first"
    raw = JSON_PATH.read_bytes()
    assert len(raw) < br.MAX_JSON_BYTES
    data = json.loads(raw.decode("utf-8"))
    from itertools import permutations
    from tools.ro02_probe.probe import PAIRS
    from tools.ro02_probe.rows import DEMONYMS

    def saved(name):
        return json.loads(JSON_PATH.with_name(name + ".json").read_text())

    local = [[*p.split(), adj] for p, adj in zip(PAIRS, DEMONYMS, strict=True)]
    identities = set()
    for suite, triples in (("local", local), ("external", saved("atlas-facts"))):
        for i, triple in enumerate(triples):
            ex = local[(i + 1) % 40] if suite == "local" else local[0]
            for src, dst in permutations(range(3), 2):
                identities.add((suite, src, dst, triple[src], ex[dst], triple[dst]))
    external = {i for i in identities if i[0] == "external"}
    assert len(identities) == 570 and len(external) == 330
    evidence = saved("outer-agreement")
    cap, city_back, adj, adj_back = evidence["scorer_only"]["trusted_perm"]
    reverse = {cap: city_back, adj: adj_back}
    probes = {0: sorted(reverse.values()), 1: [cap, adj_back], 2: [adj, city_back]}
    store = {}
    for rec in evidence["records"]:
        action = rec["outer_veto_action"]
        if action is not None:
            x, y = rec["pair"]
            store[action, x] = y
            store[reverse[action], y] = x
    assert len(store) == 166

    for arm, rows in data["cases"].items():
        empty = arm.endswith("_empty")
        primary = arm.startswith("primary")
        expected = external if empty else identities
        assert len(rows) == len(expected)
        assert {(r[1], *r[2], *r[19:22]) for r in rows} == expected
        for qid, r in enumerate(rows, 570 - len(rows)):
            assert r[0] == qid and r[14] == r[15] > 0
            assert r[3] == ("abstain" if r[22] is None else
                            "correct" if r[22] == r[21] else "wrong")
            src, dst = r[2]
            trace = []
            hits = {}
            if r[1] == "external":
                for a in (probes[dst] if primary else range(4)):
                    result = None if empty else store.get((a, r[19]))
                    trace.append(["p", a, r[19], result])
                    if result is not None:
                        hits[a] = result
                        if primary:
                            break
            n = len(trace)
            if r[1] == "external":
                first = {1: city_back, 2: adj_back}.get(src, cap if dst == 1 else adj)
                answer = hits.get(first)
                if src and dst and answer is not None:
                    second = cap if dst == 1 else adj
                    trace.append(["f", second, answer, store.get((second, answer))])
                    answer = trace[-1][-1]
                assert r[22] == answer
            assert r[24] == trace
            follow = len(trace) - n
            hit = int(follow and trace[-1][-1] is not None)
            assert r[4:12] == [n, len(hits), n-len(hits), follow, hit, follow-hit,
                               int(bool(hits)), len(trace)]
        loc = [r for r in rows if r[1] == "local"]
        ext = [r for r in rows if r[1] == "external"]
        two = [r for r in ext if all(r[2])]
        counts = dict(total=len(rows), local_total=len(loc), local_correct=sum(r[3]=="correct" for r in loc),
                      local_external_calls=sum(r[11] for r in loc), external_total=len(ext),
                      external_two_hop_total=len(two), external_two_hop_correct=sum(r[3]=="correct" for r in two),
                      max_ext_calls_per_request=max(r[11] for r in ext), visuals_all_ok=all(r[16] for r in rows))
        for status in ("correct", "abstain", "wrong"):
            counts["external_"+status] = sum(r[3] == status for r in ext)
        for k in range(4, 14):
            name = data["case_schema"][k] if k != 11 else "store_calls"
            counts[name] = sum(r[k] for r in rows)
        counts["store_hits"] = counts["probe_hits"] + counts["followup_hits"]
        counts["store_misses"] = counts["store_calls"] - counts["store_hits"]
        assert counts == data["summary"][arm]

    old = saved("anonymous-store")["cases"]["primary_clean"]
    pairs = list(zip(data["cases"]["primary_clean"], old, strict=True))
    assert all(a[:3] == b[:3] and a[19:22] == b[16:19] for a,b in pairs)
    cmp = data["j100_comparison"]
    assert sum(a[17]!=b[14] for a,b in pairs) == cmp["text_digest_diffs"]
    assert sum(a[18]!=b[15] for a,b in pairs) == cmp["tile_digest_diffs"]
    summaries = data["summary"]
    p = summaries["primary_clean"]
    gates = dict(
        exact_answers_vs_j100_clean=all(a[22]==b[19] for a,b in pairs),
        local_240_zero_ext_calls=p["local_correct"]==240 and not p["local_external_calls"],
        external_240_two_hop_74=p["external_correct"]==240 and p["external_two_hop_correct"]==74,
        no_wrong_or_bad_intermediate=all(not s["external_wrong"] and not s["bad_intermediate"] for s in summaries.values()),
        all_empty_abstain_no_facts=all(summaries[k]["external_abstain"]==330 and not summaries[k]["returned_facts"]
                                       for k in ("primary_empty", "exhaustive_empty")),
        visuals_complete_ordered_all_arms=all(s["visuals_all_ok"] for s in summaries.values()),
        primary_le_3_calls_per_ext=p["max_ext_calls_per_request"]<=3,
        primary_ge_40pct_fewer_calls_vs_exhaustive=5*p["store_calls"]<=3*summaries["exhaustive_clean"]["store_calls"])
    assert data["gates"] == dict(gates, passed=all(gates.values()))

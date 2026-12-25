"""Tests for J116 goal_order (isolated unfamiliar-goal probing with suffix scores)."""
from __future__ import annotations

import itertools
import json
from collections import Counter
from pathlib import Path

from experiments import blind_goals as bg
from experiments import goal_order as go
from jepa_play import navigator as nav
from tools.ro02_probe.probe import PAIRS
from tools.ro02_probe.rows import DEMONYMS

ROOT = Path(__file__).resolve().parents[1]
J116_JSON = ROOT / "notes/results/goal-order.json"
J107_JSON = bg.OUT_JSON_PATH
J106_JSON = ROOT / "notes/results/blind-reads.json"
J98_JSON = ROOT / "notes/results/outer-agreement.json"


def _independent_suffix_score(word: str, state_words: list[str]) -> float:
    kw = nav.key(word)
    n = len(state_words)
    if n == 0:
        return 0.0
    total = 0.0
    for k in (1, 2, 3):
        if k > len(kw):
            continue
        suf = kw[-k:]
        cnt = sum(1 for w in state_words if len(nav.key(w)) >= k and nav.key(w)[-k:] == suf)
        total += cnt / n
    return total


def test_synthetic_order_goal_actions_ties_and_arbitrary_states() -> None:
    """One action per state first, then within-group index, -score, opaque action ID."""
    # Arbitrary non-contiguous state IDs: owner 12 has actions [0, 3], owner 7 has [2], owner 9 has [1]
    action_candidates = {
        0: frozenset({12}),
        1: frozenset({9}),
        2: frozenset({7}),
        3: frozenset({12}),
    }
    suffix_index = {
        7: {"n_words": 2, "counts": {1: {"a": 2}, 2: {"ta": 1}, 3: {}}},
        9: {"n_words": 2, "counts": {1: {"a": 1}, 2: {}, 3: {}}},
        12: {"n_words": 2, "counts": {1: {"a": 2}, 2: {"ta": 1}, 3: {}}},
    }

    # "pata" scores: state 7 = 1.5, state 12 = 1.5 (exact tie -> lower action ID first), state 9 = 0.5
    order, scores = go.order_goal_actions(
        "pata", action_candidates, suffix_index, n_actions=4, use_scores=True
    )
    assert scores[7] == 1.5
    assert scores[12] == 1.5
    assert scores[9] == 0.5
    # group_idx=0: action 0 (owner 12, 1.5), action 2 (owner 7, 1.5), action 1 (owner 9, 0.5)
    # group_idx=1: action 3 (owner 12, 1.5)
    assert order == [0, 2, 1, 3]

    # Diversity-only (scores=0): group_idx=0 sorted by action ID [0, 1, 2], then group_idx=1 [3]
    div_order, div_scores = go.order_goal_actions(
        "pata", action_candidates, suffix_index, n_actions=4, use_scores=False
    )
    assert div_scores == {7: 0.0, 9: 0.0, 12: 0.0}
    assert div_order == [0, 1, 2, 3]


def test_mandatory_json_identities_replay_fixed_orders_and_gates() -> None:
    assert J116_JSON.exists(), "Missing notes/results/goal-order.json"
    raw = J116_JSON.read_bytes()
    assert len(raw) <= go.MAX_JSON_BYTES
    text = raw.decode("utf-8")
    assert "/home/" not in text
    assert "/run/" not in text

    rep = json.loads(text)
    requests = rep["requests"]
    assert len(requests) == 330

    # Independently reconstruct familiar words per role from PAIRS/DEMONYMS.
    countries = [p.split()[0] for p in PAIRS]
    capitals = [p.split()[1] for p in PAIRS]
    demonyms = list(DEMONYMS)
    words_by_role = {0: countries, 1: capitals, 2: demonyms}
    assert len(countries) == len(capitals) == len(demonyms) == 40

    # Resolve anonymous state numbering from J106 local cases.
    j106 = json.loads(J106_JSON.read_text(encoding="utf-8"))
    states: dict[int, int] = {}
    for ref in j106["cases"]["primary_clean"]:
        if ref[1] == "local":
            role = ref[2][0]
            assert ref[19] in words_by_role[role]
            assert states.setdefault(role, ref[23]) == ref[23]
    assert len(set(states.values())) == 3

    # Reconstruct J100 store and action owners from J98 outer-agreement.json.
    j98 = json.loads(J98_JSON.read_text(encoding="utf-8"))
    cap, city_back, adj, adj_back = j98["scorer_only"]["trusted_perm"]
    inverse = {cap: city_back, city_back: cap, adj: adj_back, adj_back: adj}
    owner_of_action = {
        cap: states[0],
        adj: states[0],
        city_back: states[1],
        adj_back: states[2],
    }
    store: dict[tuple[int, str], str] = {}
    for record in j98["records"]:
        action = record["outer_veto_action"]
        if action is not None:
            x, y = record["pair"]
            store[(action, x)] = y
            store[(inverse[action], y)] = x
    assert len(store) == 166

    # Verify all identities and goal parity vs J107 primary_clean external.
    j107 = json.loads(J107_JSON.read_text(encoding="utf-8"))
    j107_ext = [row for row in j107["cases"]["primary_clean"] if row[1] == "external"]
    assert len(j107_ext) == 330

    total_calls = 0
    miss_mis = 0
    by_state_check: dict[str, dict[str, int]] = {}
    exemplar_counts: Counter[str] = Counter()

    for rec, ref in zip(requests, j107_ext, strict=True):
        assert (rec["qid"], rec["pair"], rec["exemplar"]) == (ref[0], ref[2], ref[23])
        assert rec["inferred_goal"] == ref[27]
        ex = rec["exemplar"]
        exemplar_counts[ex] += 1

        # Recompute expected suffix scores and expected order independently.
        expected_scores = {
            states[role]: round(_independent_suffix_score(ex, words_by_role[role]), 6)
            for role in (0, 1, 2)
        }
        assert rec["owner_scores"] == {str(k): v for k, v in sorted(expected_scores.items())}

        by_owner: dict[int, list[int]] = {}
        for act in range(4):
            by_owner.setdefault(owner_of_action[act], []).append(act)
        keyed = []
        for owner, acts in by_owner.items():
            for idx, act in enumerate(sorted(acts)):
                keyed.append((idx, -expected_scores[owner], act))
        keyed.sort()
        expected_order = [act for _, _, act in keyed]
        assert rec["order"] == expected_order

        # Replay trace against reconstructed J98 store.
        replay_trace = []
        inferred = None
        for act in expected_order:
            val = store.get((act, ex))
            replay_trace.append([act, val])
            if val is not None:
                inferred = owner_of_action[act]
                break
        assert rec["trace"] == replay_trace
        assert rec["calls"] == len(replay_trace) <= 4
        assert rec["inferred_goal"] == inferred
        if all(t[1] is None for t in replay_trace) and inferred is not None:
            miss_mis += 1

        total_calls += rec["calls"]
        st_key = "unknown" if inferred is None else str(inferred)
        entry = by_state_check.setdefault(st_key, {"count": 0, "calls": 0})
        entry["count"] += 1
        entry["calls"] += rec["calls"]

    # Replay all 24 fixed action orders independently.
    saved_fixed = {tuple(e["order"]): e for e in rep["all_fixed_orders"]}
    assert len(saved_fixed) == 24
    best_calls = None
    for perm in itertools.permutations(range(4)):
        calls = 0
        mismatches = 0
        for rec in requests:
            ex = rec["exemplar"]
            inf = None
            for act in perm:
                calls += 1
                val = store.get((act, ex))
                if val is not None:
                    inf = owner_of_action[act]
                    break
            if inf != rec["inferred_goal"]:
                mismatches += 1
        e = saved_fixed[perm]
        assert e["total_calls"] == calls
        assert e["parity_mismatches"] == mismatches
        if best_calls is None or calls < best_calls:
            best_calls = calls

    assert saved_fixed[(0, 1, 2, 3)]["total_calls"] == 876
    assert rep["summary"]["primary"]["total_calls"] == total_calls == 690
    assert rep["summary"]["best_fixed"]["total_calls"] == best_calls == 802
    assert rep["summary"]["savings_vs_best_fixed"] == best_calls - total_calls == 112
    assert rep["summary"]["by_state"] == by_state_check
    assert rep["exemplar_stats"]["unique_exemplars"] == len(exemplar_counts)

    g = rep["gates"]
    assert g == {
        "exact_parity_vs_j107_all_330": True,
        "zero_miss_misclassified": miss_mis == 0,
        "primary_ge_30_fewer_than_best_fixed": (best_calls - total_calls) >= 30,
        "primary_max_calls_le_4": max(r["calls"] for r in requests) <= 4,
        "ascending_reproduces_876": saved_fixed[(0, 1, 2, 3)]["total_calls"] == 876,
        "passed": True,
    }

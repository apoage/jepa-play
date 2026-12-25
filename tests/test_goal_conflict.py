"""Tests for J118 goal_conflict (synthetic + independent mandatory JSON replay)."""
from __future__ import annotations

import json
from pathlib import Path

from experiments import anonymous_store as a100
from experiments import goal_conflict as gc
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "notes/results/goal-conflict.json"
J98_JSON_PATH = ROOT / "notes/results/outer-agreement.json"
J106_JSON_PATH = ROOT / "notes/results/blind-reads.json"
J116_JSON_PATH = ROOT / "notes/results/goal-order.json"


def test_synthetic_same_owner_multi_hit() -> None:
    """Two reciprocal hits owned by the same state return that sole owner."""
    action_candidates = {
        0: frozenset({10}),
        1: frozenset({20}),
        2: frozenset({10}),
        3: frozenset({30}),
    }
    inverse_map = {0: 1, 1: 0, 2: 3, 3: 2}
    store = {
        (0, nav.key("Ex")): "A",
        (1, nav.key("A")): "Ex",
        (2, nav.key("Ex")): "B",
        (3, nav.key("B")): "Ex",
    }
    lookup = a100.make_dict_lookup(store)
    order = [0, 1, 2, 3]

    fh = gc.probe_first_hit("Ex", order, lookup, inverse_map, action_candidates)
    ao = gc.probe_all_owners("Ex", order, lookup, inverse_map, action_candidates)

    assert fh["status"] == "ok" and fh["owner"] == 10 and fh["calls"] == 2
    assert ao["status"] == "ok" and ao["owner"] == 10
    assert ao["owners"] == [10] and ao["hit_count"] == 2 and ao["calls"] == 6


def test_synthetic_different_owner_conflict() -> None:
    """Two reciprocal hits owned by different states trigger explicit conflict + abstention."""
    action_candidates = {
        0: frozenset({10}),
        1: frozenset({20}),
        2: frozenset({10}),
        3: frozenset({30}),
    }
    inverse_map = {0: 1, 1: 0, 2: 3, 3: 2}
    store = {
        (0, nav.key("Ex")): "A",
        (1, nav.key("A")): "Ex",
        (3, nav.key("Ex")): "B",
        (2, nav.key("B")): "Ex",
    }
    lookup = a100.make_dict_lookup(store)

    # Probe fault action 3 first -> first_hit silently accepts wrong owner 30.
    order = [3, 0, 1, 2]
    fh = gc.probe_first_hit("Ex", order, lookup, inverse_map, action_candidates)
    ao = gc.probe_all_owners("Ex", order, lookup, inverse_map, action_candidates)

    assert fh["status"] == "ok" and fh["owner"] == 30
    assert ao["status"] == "conflict" and ao["owner"] is None
    assert ao["owners"] == [10, 30] and ao["hit_count"] == 2 and ao["calls"] == 6


def test_synthetic_inverse_mismatch_ignored() -> None:
    """A forward hit whose inverse does not return the exemplar is rejected by J111."""
    action_candidates = {0: frozenset({10}), 1: frozenset({20})}
    inverse_map = {0: 1, 1: 0}
    store = {
        (0, nav.key("Ex")): "WrongBack",
        (1, nav.key("WrongBack")): "Other",
    }
    lookup = a100.make_dict_lookup(store)

    fh = gc.probe_first_hit("Ex", [0, 1], lookup, inverse_map, action_candidates)
    ao = gc.probe_all_owners("Ex", [0, 1], lookup, inverse_map, action_candidates)

    assert fh["status"] == "missing" and fh["owner"] is None and fh["calls"] == 3
    assert ao["status"] == "missing" and ao["owner"] is None and ao["owners"] == [] and ao["calls"] == 3


def _replay_trace(
    exemplar: str,
    order: list[int],
    store: dict[tuple[int, str], str],
    inverse_map: dict[int, int],
    owner_of: dict[int, int],
    *,
    stop_on_first: bool,
) -> tuple[str, int | None, list[int], int, int, list[list]]:
    ex_k = nav.key(exemplar)
    trace: list[list] = []
    owners: set[int] = set()
    hit_count = 0
    calls = 0
    for act in order:
        calls += 1
        val = store.get((act, ex_k))
        if val is None:
            trace.append([act, exemplar, None, "miss", None, None])
            continue
        back = inverse_map[act]
        calls += 1
        back_val = store.get((back, nav.key(val)))
        if back_val is None or nav.key(back_val) != ex_k:
            trace.append([act, exemplar, val, "mismatch", back, back_val])
            continue
        trace.append([act, exemplar, val, "ok", back, back_val])
        hit_count += 1
        owners.add(owner_of[act])
        if stop_on_first:
            break
    owners_sorted = sorted(owners)
    if not owners_sorted:
        return "missing", None, [], 0, calls, trace
    if len(owners_sorted) == 1:
        return "ok", owners_sorted[0], owners_sorted, hit_count, calls, trace
    return "conflict", None, owners_sorted, hit_count, calls, trace


def test_mandatory_json_independent_replay_and_gates() -> None:
    assert JSON_PATH.exists(), f"Missing {JSON_PATH}"
    raw = JSON_PATH.read_bytes()
    assert len(raw) <= gc.MAX_JSON_BYTES
    text = raw.decode("utf-8")
    assert "/home/" not in text
    assert "/run/media/" not in text

    rep = json.loads(text)

    # Reconstruct J98 store and active spellings.
    j98 = json.loads(J98_JSON_PATH.read_text(encoding="utf-8"))
    cap, city_back, adj, adj_back = j98["scorer_only"]["trusted_perm"]
    inverse = {cap: city_back, city_back: cap, adj: adj_back, adj_back: adj}
    store: dict[tuple[int, str], str] = {}
    spellings: set[str] = set()
    for rec in j98["records"]:
        act = rec["outer_veto_action"]
        if act is not None:
            x, y = rec["pair"]
            store[(act, nav.key(x))] = y
            store[(inverse[act], nav.key(y))] = x
            spellings.add(x)
            spellings.add(y)
    assert len(store) == 166
    active_sorted = sorted(spellings, key=lambda s: (nav.key(s), s))

    # Resolve action owners via J106 local cases.
    j106 = json.loads(J106_JSON_PATH.read_text(encoding="utf-8"))
    states: dict[int, int] = {}
    for ref in j106["cases"]["primary_clean"]:
        if ref[1] == "local":
            role = ref[2][0]
            assert states.setdefault(role, ref[23]) == ref[23]
    owner_of = {
        cap: states[0],
        adj: states[0],
        city_back: states[1],
        adj_back: states[2],
    }

    # Load J116 orders and clean states deduplicated by nav.key.
    j116 = json.loads(J116_JSON_PATH.read_text(encoding="utf-8"))
    j116_by_key: dict[str, tuple[list[int], int | None]] = {}
    for req in j116["requests"]:
        k = nav.key(req["exemplar"])
        if k not in j116_by_key:
            j116_by_key[k] = (req["order"], req["inferred_goal"])
        else:
            assert j116_by_key[k] == (req["order"], req["inferred_goal"])
    assert len(j116_by_key) == 165

    # Replay clean cases.
    clean_rows = rep["clean_cases"]
    assert len(clean_rows) == 165
    assert {nav.key(row[0]) for row in clean_rows} == set(j116_by_key)
    expected_fault_keys = []
    clean_fh_calls = clean_ao_calls = 0
    clean_supported = clean_missing = clean_false_conflicts = clean_multi_hit = 0
    clean_parity = 0
    clean_fh_max = clean_ao_max = 0

    for row in clean_rows:
        ex, order = row[0], row[1]
        k = nav.key(ex)
        ref_order, ref_goal = j116_by_key[k]
        assert order == ref_order

        fh_s, fh_o, _fh_os, _fh_hc, fh_c, fh_t = _replay_trace(
            ex, order, store, inverse, owner_of, stop_on_first=True
        )
        ao_s, ao_o, ao_os, ao_hc, ao_c, ao_t = _replay_trace(
            ex, order, store, inverse, owner_of, stop_on_first=False
        )
        assert row[2:6] == [fh_s, fh_o, fh_c, fh_t]
        assert row[6:12] == [ao_s, ao_o, ao_os, ao_hc, ao_c, ao_t]
        assert ao_o == ref_goal
        if ao_o == fh_o:
            clean_parity += 1
        if ao_o is not None:
            clean_supported += 1
            for act in range(4):
                if owner_of[act] != ao_o:
                    expected_fault_keys.append((ex, act, inverse[act], owner_of[act], ao_o, order))
        elif ao_s == "missing":
            clean_missing += 1
        else:
            clean_false_conflicts += 1
        if ao_s == "ok" and ao_hc > 1:
            clean_multi_hit += 1
        clean_fh_calls += fh_c
        clean_ao_calls += ao_c
        clean_fh_max = max(clean_fh_max, fh_c)
        clean_ao_max = max(clean_ao_max, ao_c)

    assert rep["summary"]["clean"] == {
        "total": 165,
        "supported": clean_supported,
        "missing": clean_missing,
        "false_conflicts": clean_false_conflicts,
        "multi_hit_same_owner": clean_multi_hit,
        "parity_vs_first_hit": clean_parity,
        "first_hit_calls": clean_fh_calls,
        "all_owners_calls": clean_ao_calls,
        "first_hit_max_calls": clean_fh_max,
        "all_owners_max_calls": clean_ao_max,
    }

    # Replay all fault cases.
    fault_rows = rep["fault_cases"]
    assert len(fault_rows) == len(expected_fault_keys)
    fault_fh_calls = fault_ao_calls = 0
    fault_fh_wrong = fault_ao_flagged = fault_ao_abstained = fault_ao_missed = fault_ao_wrong = 0
    fault_fh_max = fault_ao_max = 0

    for row, (ex, act, inv, f_owner, c_owner, order) in zip(fault_rows, expected_fault_keys, strict=True):
        ex_k = nav.key(ex)
        partner = next(
            cand for cand in active_sorted
            if nav.key(cand) != ex_k and (inv, nav.key(cand)) not in store
        )
        assert row[:7] == [ex, act, inv, f_owner, c_owner, partner, order]

        fstore = dict(store)
        fstore[(act, ex_k)] = partner
        fstore[(inv, nav.key(partner))] = ex

        fh_s, fh_o, _fh_os, _fh_hc, fh_c, fh_t = _replay_trace(
            ex, order, fstore, inverse, owner_of, stop_on_first=True
        )
        ao_s, ao_o, ao_os, ao_hc, ao_c, ao_t = _replay_trace(
            ex, order, fstore, inverse, owner_of, stop_on_first=False
        )
        assert row[7:11] == [fh_s, fh_o, fh_c, fh_t]
        assert row[11:17] == [ao_s, ao_o, ao_os, ao_hc, ao_c, ao_t]

        if fh_o == f_owner:
            fault_fh_wrong += 1
        if ao_s == "conflict":
            fault_ao_flagged += 1
            if ao_o is None:
                fault_ao_abstained += 1
        else:
            fault_ao_missed += 1
        if ao_o is not None:
            fault_ao_wrong += 1
        fault_fh_calls += fh_c
        fault_ao_calls += ao_c
        fault_fh_max = max(fault_fh_max, fh_c)
        fault_ao_max = max(fault_ao_max, ao_c)

    assert rep["summary"]["fault"] == {
        "total": len(fault_rows),
        "all_owners_flagged": fault_ao_flagged,
        "all_owners_abstained": fault_ao_abstained,
        "all_owners_missed": fault_ao_missed,
        "all_owners_wrong": fault_ao_wrong,
        "first_hit_wrong": fault_fh_wrong,
        "first_hit_calls": fault_fh_calls,
        "all_owners_calls": fault_ao_calls,
        "first_hit_max_calls": fault_fh_max,
        "all_owners_max_calls": fault_ao_max,
    }

    max_any = max(clean_fh_max, clean_ao_max, fault_fh_max, fault_ao_max)
    assert rep["summary"]["max_calls_any_case"] == max_any
    assert rep["gates"] == {
        "clean_exact_parity_all_165": (
            clean_parity == 165 and clean_false_conflicts == 0
        ),
        "all_faults_flagged_and_abstained": (
            fault_ao_flagged == len(fault_rows)
            and fault_ao_abstained == len(fault_rows)
            and fault_ao_missed == 0
            and fault_ao_wrong == 0
        ),
        "first_hit_accepts_wrong_owner_ge_1": fault_fh_wrong >= 1,
        "max_calls_le_8": max_any <= 8,
        "passed": True,
    }

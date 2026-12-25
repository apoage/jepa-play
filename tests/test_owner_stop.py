"""Tests for J119 owner_stop (synthetic + independent mandatory JSON replay)."""
from __future__ import annotations

import json
from pathlib import Path

from experiments import anonymous_store as a100
from experiments import owner_stop as os119
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "notes/results/owner-stop.json"
J98_JSON_PATH = ROOT / "notes/results/outer-agreement.json"
J106_JSON_PATH = ROOT / "notes/results/blind-reads.json"
J118_JSON_PATH = ROOT / "notes/results/goal-conflict.json"


def test_synthetic_same_owner_skip() -> None:
    """After one verified owner hit, untried actions of that same owner are skipped."""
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
    res = os119.probe_owner_stop("Ex", [0, 1, 2, 3], lookup, inverse_map, action_candidates)

    assert res["status"] == "ok"
    assert res["owner"] == 10
    assert res["owners"] == [10]
    assert res["hit_count"] == 1
    assert res["skipped_actions"] == [2]
    # action 0: forward+inverse (2), action 1: miss (1), action 2: skipped (0), action 3: miss (1)
    assert res["calls"] == 4


def test_synthetic_different_owner_early_conflict() -> None:
    """Second distinct verified owner immediately flags conflict and stops probing."""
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
    # Order puts conflicting owners at positions 0 and 1 -> stops before actions 2 and 1.
    res = os119.probe_owner_stop("Ex", [0, 3, 2, 1], lookup, inverse_map, action_candidates)

    assert res["status"] == "conflict"
    assert res["owner"] is None
    assert res["owners"] == [10, 30]
    assert res["hit_count"] == 2
    assert res["skipped_actions"] == []
    # action 0: forward+inverse (2), action 3: forward+inverse (2) -> stop
    assert res["calls"] == 4


def test_synthetic_inverse_failure_then_same_owner_success() -> None:
    """Inverse failure does not skip the next action of the same owner."""
    action_candidates = {
        0: frozenset({10}),
        1: frozenset({20}),
        2: frozenset({10}),
        3: frozenset({30}),
    }
    inverse_map = {0: 1, 1: 0, 2: 3, 3: 2}
    store = {
        (0, nav.key("Ex")): "BadBack",
        (1, nav.key("BadBack")): "Other",
        (2, nav.key("Ex")): "GoodBack",
        (3, nav.key("GoodBack")): "Ex",
    }
    lookup = a100.make_dict_lookup(store)
    res = os119.probe_owner_stop("Ex", [0, 2, 1, 3], lookup, inverse_map, action_candidates)

    assert res["status"] == "ok"
    assert res["owner"] == 10
    assert res["owners"] == [10]
    assert res["hit_count"] == 1
    assert res["skipped_actions"] == []
    # action 0: fwd+inv mismatch (2), action 2: fwd+inv ok (2), action 1: miss (1), action 3: miss (1)
    assert res["calls"] == 6


def _replay_owner_stop(
    full_trace: list[list],
    order: list[int],
    owner_of: dict[int, int],
) -> tuple[str, int | None, list[int], int, int, list[int], list[list]]:
    by_act = {int(entry[0]): entry for entry in full_trace}
    owners_seen: list[int] = []
    owners_set: set[int] = set()
    skipped: list[int] = []
    trace: list[list] = []
    hit_count = 0
    calls = 0

    for act in order:
        a = int(act)
        owner = owner_of[a]
        if len(owners_set) == 1 and owner in owners_set:
            skipped.append(a)
            continue
        entry = by_act[a]
        calls += 1 if entry[3] == "miss" else 2
        trace.append(entry)
        if entry[3] != "ok":
            continue
        hit_count += 1
        if owner not in owners_set:
            owners_set.add(owner)
            owners_seen.append(owner)
            if len(owners_set) >= 2:
                return "conflict", None, sorted(owners_seen), hit_count, calls, skipped, trace

    owners = sorted(owners_seen)
    if not owners:
        return "missing", None, [], 0, calls, skipped, trace
    return "ok", owners[0], owners, hit_count, calls, skipped, trace


def test_mandatory_json_independent_replay_and_gates() -> None:
    assert JSON_PATH.exists(), f"Missing {JSON_PATH}"
    raw = JSON_PATH.read_bytes()
    assert len(raw) <= os119.MAX_JSON_BYTES
    text = raw.decode("utf-8")
    assert "/home/" not in text
    assert "/run/media/" not in text

    rep = json.loads(text)

    # Resolve action owners via J98 + J106.
    j98 = json.loads(J98_JSON_PATH.read_text(encoding="utf-8"))
    cap, city_back, adj, adj_back = j98["scorer_only"]["trusted_perm"]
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

    j118 = json.loads(J118_JSON_PATH.read_text(encoding="utf-8"))
    assert len(j118["clean_cases"]) == 165
    assert len(j118["fault_cases"]) == 341

    # Replay clean cases from J118 full traces.
    clean_rows = rep["clean_cases"]
    assert len(clean_rows) == 165
    clean_os_calls = clean_ao_calls = clean_fh_calls = clean_lb_calls = 0
    clean_skipped_cases = clean_skipped_actions = clean_lb_excess_cases = 0
    clean_os_max = clean_ao_max = clean_fh_max = 0
    clean_supported = clean_missing = clean_false_conflicts = 0

    for row, ref in zip(clean_rows, j118["clean_cases"], strict=True):
        ex, order = ref[0], ref[1]
        assert row[0] == ex and row[1] == order
        ao_status, ao_owner, ao_calls, ao_trace = ref[6], ref[7], ref[10], ref[11]
        fh_calls = ref[4]

        s, o, os_list, hc, c, sk, tr = _replay_owner_stop(ao_trace, order, owner_of)
        assert row[2:9] == [s, o, os_list, hc, c, sk, tr]
        assert s == ao_status and o == ao_owner
        assert c <= ao_calls

        lb = 4 if ao_owner is None else 2 + sum(x != ao_owner for x in owner_of.values())
        if c > lb:
            assert c == lb + 1 and any(owner_of[t[0]] == ao_owner and t[3] == "miss" for t in tr)
        assert row[9] == lb
        assert row[10] == ao_calls
        assert row[11] == fh_calls

        clean_os_calls += c
        clean_ao_calls += ao_calls
        clean_fh_calls += fh_calls
        clean_lb_calls += lb
        clean_os_max = max(clean_os_max, c)
        clean_ao_max = max(clean_ao_max, ao_calls)
        clean_fh_max = max(clean_fh_max, fh_calls)
        if sk:
            clean_skipped_cases += 1
            clean_skipped_actions += len(sk)
        if c > lb:
            clean_lb_excess_cases += 1
        if o is not None:
            clean_supported += 1
        elif s == "missing":
            clean_missing += 1
        else:
            clean_false_conflicts += 1

    assert rep["summary"]["clean"] == {
        "total": 165,
        "supported": clean_supported,
        "missing": clean_missing,
        "false_conflicts": clean_false_conflicts,
        "parity_vs_all_owners": 165,
        "parity_vs_first_hit": 165,
        "skipped_cases": clean_skipped_cases,
        "skipped_actions": clean_skipped_actions,
        "first_hit_calls": clean_fh_calls,
        "all_owners_calls": clean_ao_calls,
        "owner_stop_calls": clean_os_calls,
        "lower_bound_calls": clean_lb_calls,
        "lower_bound_excess": clean_os_calls - clean_lb_calls,
        "lower_bound_excess_cases": clean_lb_excess_cases,
        "first_hit_max_calls": clean_fh_max,
        "all_owners_max_calls": clean_ao_max,
        "owner_stop_max_calls": clean_os_max,
        "saved_vs_all_owners": clean_ao_calls - clean_os_calls,
    }

    # Replay fault cases from J118 full traces.
    fault_rows = rep["fault_cases"]
    assert len(fault_rows) == 341
    fault_os_calls = fault_ao_calls = fault_fh_calls = 0
    fault_os_max = fault_ao_max = fault_fh_max = 0
    fault_skipped_cases = fault_skipped_actions = 0
    fault_fh_wrong = 0

    for row, ref in zip(fault_rows, j118["fault_cases"], strict=True):
        assert row[:7] == ref[:7]
        order = ref[6]
        ao_calls, ao_trace = ref[15], ref[16]
        fh_owner, fh_calls = ref[8], ref[9]

        s, o, os_list, hc, c, sk, tr = _replay_owner_stop(ao_trace, order, owner_of)
        assert row[7:14] == [s, o, os_list, hc, c, sk, tr]
        assert s == "conflict" and o is None
        assert c <= ao_calls
        assert row[14] == ao_calls
        assert row[15] == fh_calls
        assert row[16] == fh_owner

        fault_os_calls += c
        fault_ao_calls += ao_calls
        fault_fh_calls += fh_calls
        fault_os_max = max(fault_os_max, c)
        fault_ao_max = max(fault_ao_max, ao_calls)
        fault_fh_max = max(fault_fh_max, fh_calls)
        if sk:
            fault_skipped_cases += 1
            fault_skipped_actions += len(sk)
        if fh_owner == ref[3]:
            fault_fh_wrong += 1

    assert rep["summary"]["fault"] == {
        "total": 341,
        "owner_stop_flagged": 341,
        "owner_stop_abstained": 341,
        "owner_stop_missed": 0,
        "owner_stop_wrong": 0,
        "all_owners_flagged": 341,
        "first_hit_wrong": fault_fh_wrong,
        "skipped_cases": fault_skipped_cases,
        "skipped_actions": fault_skipped_actions,
        "first_hit_calls": fault_fh_calls,
        "all_owners_calls": fault_ao_calls,
        "owner_stop_calls": fault_os_calls,
        "first_hit_max_calls": fault_fh_max,
        "all_owners_max_calls": fault_ao_max,
        "owner_stop_max_calls": fault_os_max,
        "saved_vs_all_owners": fault_ao_calls - fault_os_calls,
    }

    assert clean_os_calls <= 770 and fault_os_calls <= 1850
    assert rep["gates"] == {
        "clean_exact_parity_all_165": True,
        "all_faults_flagged_and_abstained": True,
        "no_case_more_calls_than_exhaustive": True,
        "clean_calls_le_770": clean_os_calls <= 770,
        "fault_calls_le_1850": fault_os_calls <= 1850,
        "passed": True,
    }

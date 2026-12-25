"""Tests for J121 source_conflict (synthetic + independent mandatory JSON replay)."""
from __future__ import annotations

import json
from pathlib import Path

from experiments import anonymous_store as a100
from experiments import source_conflict as sc
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "notes/results/source-conflict.json"
J120_JSON_PATH = ROOT / "notes/results/conflict-stream.json"


def test_synthetic_non_plan_only_conflict() -> None:
    """A competing owner outside plan_first_actions is caught by guarded, missed by baseline."""
    action_candidates = {
        0: frozenset({10}),
        1: frozenset({20}),
        2: frozenset({30}),
        3: frozenset({10}),
    }
    inverse_map = {0: 3, 3: 0, 1: 2, 2: 1}
    store = {
        (0, nav.key("Src")): "A",
        (3, nav.key("A")): "Src",
        (2, nav.key("Src")): "B",
        (1, nav.key("B")): "Src",
    }
    lookup = a100.make_dict_lookup(store)
    plan_first = [0]
    full_order = [0, 1, 2, 3]

    fp = sc.probe_first_plan("Src", plan_first, lookup, inverse_map, action_candidates)
    gs = sc.probe_source_owner_stop("Src", plan_first, full_order, lookup, inverse_map, action_candidates)

    assert fp["status"] == "ok"
    assert fp["owner"] == 10
    assert fp["usable_source"] == 10
    assert fp["calls"] == 2

    assert gs["status"] == "conflict"
    assert gs["owner"] is None
    assert gs["usable_source"] is None
    assert gs["owners"] == [10, 30]
    assert gs["calls"] == 5  # act 0: fwd+inv(2), act 1: miss(1), act 2: fwd+inv(2) -> stop
    assert gs["skipped_actions"] == []


def test_synthetic_missing_plan_with_same_owner_alternative() -> None:
    """If plan probe misses, a later non-plan hit of the same owner cannot authorize the plan."""
    action_candidates = {
        0: frozenset({10}),
        1: frozenset({20}),
        2: frozenset({10}),
        3: frozenset({30}),
    }
    inverse_map = {0: 1, 1: 0, 2: 3, 3: 2}
    store = {
        # Action 0 (plan-first for owner 10) misses; action 2 (non-plan for owner 10) hits.
        (2, nav.key("Src")): "B",
        (3, nav.key("B")): "Src",
    }
    lookup = a100.make_dict_lookup(store)
    plan_first = [0]
    full_order = [0, 1, 2, 3]

    fp = sc.probe_first_plan("Src", plan_first, lookup, inverse_map, action_candidates)
    gs = sc.probe_source_owner_stop("Src", plan_first, full_order, lookup, inverse_map, action_candidates)

    assert fp["status"] == "missing"
    assert fp["usable_source"] is None

    assert gs["status"] == "ok"
    assert gs["owner"] == 10
    assert gs["usable_source"] is None  # Cannot authorize plan via non-plan hit.
    assert gs["plan_hit_owners"] == []
    assert gs["calls"] == 5  # 0: miss(1), 1: miss(1), 2: fwd+inv(2), 3: miss(1)


def test_synthetic_inverse_failure_does_not_skip_same_owner() -> None:
    """Inverse failure on an action must not skip the next action of the same owner."""
    action_candidates = {
        0: frozenset({10}),
        1: frozenset({20}),
        2: frozenset({10}),
        3: frozenset({30}),
    }
    inverse_map = {0: 1, 1: 0, 2: 3, 3: 2}
    store = {
        (0, nav.key("Src")): "BadBack",
        (1, nav.key("BadBack")): "Other",
        (2, nav.key("Src")): "GoodBack",
        (3, nav.key("GoodBack")): "Src",
    }
    lookup = a100.make_dict_lookup(store)
    plan_first = [0, 2]
    full_order = [0, 2, 1, 3]

    gs = sc.probe_source_owner_stop("Src", plan_first, full_order, lookup, inverse_map, action_candidates)

    assert gs["status"] == "ok"
    assert gs["owner"] == 10
    assert gs["usable_source"] == 10  # Action 2 IS in plan_first.
    assert gs["plan_hit_owners"] == [10]
    assert gs["skipped_actions"] == []
    assert gs["calls"] == 6


def _trace_calls(trace: list[list]) -> int:
    return sum(1 if entry[3] == "miss" else 2 for entry in trace)


def _replay_guarded_from_trace(
    trace: list[list],
    plan_first: list[int],
    owner_of: dict[int, int],
) -> tuple[str, int | None, int | None, int]:
    plan_set = {int(a) for a in plan_first}
    owners_seen: set[int] = set()
    plan_hit_owners: set[int] = set()
    calls = 0
    for entry in trace:
        act = int(entry[0])
        kind = entry[3]
        calls += 1 if kind == "miss" else 2
        if kind != "ok":
            continue
        owner = owner_of[act]
        owners_seen.add(owner)
        if act in plan_set:
            plan_hit_owners.add(owner)
        if len(owners_seen) >= 2:
            return "conflict", None, None, calls
    if not owners_seen:
        return "missing", None, None, calls
    sole = next(iter(owners_seen))
    usable = sole if sole in plan_hit_owners else None
    return "ok", sole, usable, calls


def test_replay_mandatory_json_and_j120_parity() -> None:
    raw = JSON_PATH.read_bytes()
    assert len(raw) <= 1_000_000
    text = raw.decode("utf-8")
    assert "/home/" not in text
    assert "/run/" not in text

    data = json.loads(text)
    assert data["gates"]["passed"] is True
    assert data["j120_comparison"]["exact_parity"] is True

    owner_of = {int(k): int(v) for k, v in data["owner_of"].items()}
    clean = data["clean_cases"]
    fault = data["fault_cases"]

    assert len(clean) == 258
    assert len(fault) == data["summary"]["fault"]["total"]
    assert len(fault) > 0

    j120 = json.loads(J120_JSON_PATH.read_text(encoding="utf-8"))
    j120_schema = j120["clean_schema"]
    idx_goal = j120_schema.index("inferred_goal")
    idx_src = j120_schema.index("inferred_source")

    clean_fp_calls = 0
    clean_gs_calls = 0
    for row in clean:
        req_idx, _src, _ex, inf_goal, plan_first = row[0], row[1], row[2], row[3], row[4]
        fp_status, fp_owner, fp_calls, fp_trace = row[5], row[6], row[7], row[8]
        gs_status, gs_owner, gs_usable, gs_calls, _gs_skip, gs_trace = (
            row[9], row[10], row[11], row[12], row[13], row[14]
        )
        assert _trace_calls(fp_trace) == fp_calls
        r_status, r_owner, r_usable, r_calls = _replay_guarded_from_trace(gs_trace, plan_first, owner_of)
        assert (r_status, r_owner, r_usable, r_calls) == (gs_status, gs_owner, gs_usable, gs_calls)
        assert gs_calls <= 8
        assert gs_status != "conflict"
        clean_fp_calls += fp_calls
        clean_gs_calls += gs_calls

        ref = j120["clean_cases"][req_idx]
        assert ref[idx_goal] == inf_goal
        assert ref[idx_src] == gs_usable

    assert clean_fp_calls == data["summary"]["clean"]["first_plan_calls"]
    assert clean_gs_calls == data["summary"]["clean"]["guarded_calls"]

    fault_fp_calls = 0
    fault_gs_calls = 0
    fp_wrong = 0
    for row in fault:
        clean_owner = row[4]
        plan_first = row[11]
        goal_unchanged = row[10]
        fp_owner, fp_calls, fp_trace = row[13], row[14], row[15]
        gs_status, gs_owner, gs_usable, gs_calls, _gs_skip, gs_trace = (
            row[16], row[17], row[18], row[19], row[20], row[21]
        )
        assert goal_unchanged is True
        assert _trace_calls(fp_trace) == fp_calls
        r_status, r_owner, r_usable, r_calls = _replay_guarded_from_trace(gs_trace, plan_first, owner_of)
        assert (r_status, r_owner, r_usable, r_calls) == (gs_status, gs_owner, gs_usable, gs_calls)
        assert gs_status == "conflict"
        assert gs_usable is None
        assert gs_calls <= 8
        fault_fp_calls += fp_calls
        fault_gs_calls += gs_calls
        if fp_owner is not None and fp_owner != clean_owner:
            fp_wrong += 1

    assert fault_fp_calls == data["summary"]["fault"]["first_plan_calls"]
    assert fault_gs_calls == data["summary"]["fault"]["guarded_calls"]
    assert fp_wrong == data["summary"]["fault"]["first_plan_wrong_owner"]
    assert fp_wrong >= 1


def test_rebuild_every_source_world():
    def saved(name):
        return json.loads(JSON_PATH.with_name(name + ".json").read_text())

    report = saved("source-conflict")
    evidence = saved("outer-agreement")
    a, b, c, d = evidence["scorer_only"]["trusted_perm"]
    inverse = {a: b, b: a, c: d, d: c}
    states = {}
    for ref in saved("blind-reads")["cases"]["primary_clean"]:
        if ref[1] == "local":
            assert states.setdefault(ref[2][0], ref[23]) == ref[23]
    owner = {a: states[0], b: states[1], c: states[0], d: states[2]}
    assert {str(k): v for k, v in owner.items()} == report["owner_of"]
    store = {}
    for record in evidence["records"]:
        action = record["outer_veto_action"]
        if action is not None:
            x, y = record["pair"]
            store[action, x] = y
            store[inverse[action], y] = x
    active = sorted(set(store.values()), key=nav.key)
    assert len(active) == 129 and len(store) == 166

    def replay(world, src, plans):
        trace, skips, hits = [], [], []
        first = None
        for act in plans + sorted(set(owner) - set(plans)):
            if owner[act] in hits:
                skips.append(act)
                continue
            value = world.get((act, src))
            if value is None:
                trace.append([act, src, None, "miss", None, None])
            else:
                back = inverse[act]
                assert world[back, value] == src
                trace.append([act, src, value, "ok", back, src])
                hits.append(owner[act])
                if act in plans and first is None:
                    first = ["ok", owner[act], len(trace) + 1, trace.copy()]
                if len(hits) == 2:
                    break
        if first is None:
            first = ["missing", None, len(plans), trace[:len(plans)]]
        sole = hits[0] if len(hits) == 1 else None
        return first + [["missing", "ok", "conflict"][len(hits)], sole,
                        first[1] if sole is not None else None, len(trace) + len(hits), skips, trace]

    clean, faults = [], []
    refs = saved("ordered-reads")["cases"]["both_adaptive"]
    orders = saved("spelling-order")["cases"]["clean_spelling_order"]
    results = saved("conflict-stream")["clean_cases"]
    for i, (ref, order, result) in enumerate(zip(refs, orders, results, strict=True)):
        assert ref[0] == order[0] == result[0]
        if result[9] is None:
            continue
        src, ex = ref[16:18]
        plans = list(dict.fromkeys(p[1][0] for p in order[18]))
        ident = [i, src, ex, result[9]]
        base = replay(store, src, plans)
        assert base[1] == base[6] == result[10]
        clean.append(ident + [plans] + base)
        role = base[5]
        for act in range(4):
            if role is None or owner[act] == role:
                continue
            back = inverse[act]
            partner = next(p for p in active if p not in (src, ex) and (back, p) not in store)
            assert (act, src) not in store and src != ex
            world = store | {(act, src): partner, (back, partner): src}
            faults.append(ident + [role, act, back, owner[act], partner, act in plans, True, plans]
                          + replay(world, src, plans))
    assert clean == report["clean_cases"]
    assert faults == report["fault_cases"]
    assert sum(not row[9] for row in faults) == report["summary"]["fault"]["non_plan_only"]
    assert all(report["gates"].values())

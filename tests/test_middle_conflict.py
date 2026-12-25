"""CPU-only unit tests and independent JSON replay for J123 middle_conflict."""
from __future__ import annotations

import json
from pathlib import Path

from experiments import middle_conflict as mc

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "notes/results"


def test_absent_witness_fails_closed():
    store = {(2, "mid"): "other", (3, "other"): "mid"}
    res = mc.check_middle_conflict(
        intermediate_name="mid",
        witness_owner=None,
        base_lookup=lambda a, n: store.get((a, n)),
        inverse_map={0: 1, 1: 0, 2: 3, 3: 2},
        action_candidates={0: frozenset({0}), 1: frozenset({0}), 2: frozenset({1}), 3: frozenset({1})},
        n_actions=4,
    )
    assert res["status"] == "fail_closed"
    assert res["allow"] is False
    assert res["calls"] == 0
    assert res["trace"] == []


def test_same_owner_alternative_never_queried():
    # Witness owner is 0 (actions 0, 1). Competing actions are 2, 3 (owner 1).
    calls: list[tuple[int, str]] = []
    store = {(0, "mid"): "same_owner_target", (1, "same_owner_target"): "mid"}

    def spy_lookup(action: int, name: str) -> str | None:
        calls.append((action, name))
        return store.get((action, name))

    res = mc.check_middle_conflict(
        intermediate_name="mid",
        witness_owner=0,
        base_lookup=spy_lookup,
        inverse_map={0: 1, 1: 0, 2: 3, 3: 2},
        action_candidates={0: frozenset({0}), 1: frozenset({0}), 2: frozenset({1}), 3: frozenset({1})},
        n_actions=4,
    )
    assert res["status"] == "ok"
    assert res["allow"] is True
    assert res["probe_order"] == [2, 3]
    assert calls == [(2, "mid"), (3, "mid")]
    assert res["calls"] == 2


def test_inverse_failure_does_not_trigger_conflict():
    # Action 2 returns a target with no reciprocal back-link on action 3.
    store = {(2, "mid"): "dangling"}
    res = mc.check_middle_conflict(
        intermediate_name="mid",
        witness_owner=0,
        base_lookup=lambda a, n: store.get((a, n)),
        inverse_map={0: 1, 1: 0, 2: 3, 3: 2},
        action_candidates={0: frozenset({0}), 1: frozenset({0}), 2: frozenset({1}), 3: frozenset({1})},
        n_actions=4,
    )
    assert res["status"] == "ok"
    assert res["allow"] is True
    assert res["base_calls"] == 2
    assert res["verify_calls"] == 1
    assert res["calls"] == 3
    assert res["trace"][0][3] == "missing_back"


def test_verified_conflict_stops_at_first_competitor():
    calls: list[tuple[int, str]] = []
    store = {
        (2, "mid"): "comp_a",
        (3, "comp_a"): "mid",
        (3, "mid"): "comp_b",
        (2, "comp_b"): "mid",
    }

    def spy_lookup(action: int, name: str) -> str | None:
        calls.append((action, name))
        return store.get((action, name))

    res = mc.check_middle_conflict(
        intermediate_name="mid",
        witness_owner=0,
        base_lookup=spy_lookup,
        inverse_map={0: 1, 1: 0, 2: 3, 3: 2},
        action_candidates={0: frozenset({0}), 1: frozenset({0}), 2: frozenset({1}), 3: frozenset({1})},
        n_actions=4,
    )
    assert res["status"] == "conflict"
    assert res["allow"] is False
    assert res["witness_owner"] == 0
    assert res["competitor_owner"] == 1
    assert res["competitor_action"] == 2
    assert res["competitor_target"] == "comp_a"
    assert res["calls"] == 2
    assert calls == [(2, "mid"), (3, "comp_a")]


def test_replay_saved_json_against_j122():
    path = RESULTS / "middle-conflict.json"
    raw = path.read_bytes()
    assert len(raw) <= 1_000_000
    text = raw.decode("utf-8")
    assert "/home/" not in text
    assert "/run/" not in text

    data = json.loads(text)
    assert data["gates"]["passed"] is True
    assert data["j122_comparison"]["exact_parity"] is True

    j122 = json.loads((RESULTS / "dual-stream.json").read_text(encoding="utf-8"))
    j122_schema = j122["clean_schema"]
    j122_by_qid = {
        row[0]: dict(zip(j122_schema, row)) for row in j122["clean_cases"]
    }

    selected = data["selected_clean_cases"]
    faults = data["fault_cases"]
    assert len(selected) == 63
    assert data["summary"]["clean_extra_calls_total"] <= 126
    assert data["summary"]["fault_max_extra_calls"] <= 3
    assert data["summary"]["baseline_silent_answers"] >= 1

    # Verify full identity coverage, witness, costs, and traces against J122.
    clean_calls_sum = 0
    for c in selected:
        ref = j122_by_qid[c["qid"]]
        assert c["clean_answer"] == ref["answer"]
        assert c["clean_text_digest"] == ref["text_digest"]
        assert c["clean_total_calls"] == ref["total_calls"]
        assert c["inferred_source"] == ref["inferred_source"]
        assert c["inferred_goal"] == ref["inferred_goal"]
        assert c["guard_allow"] is True
        assert c["guard_status"] == "ok"
        assert c["witness_owner"] is not None
        assert len(c["guard_trace"]) >= 1
        clean_calls_sum += c["guard_calls"]
    assert clean_calls_sum == data["summary"]["clean_extra_calls_total"]

    fault_calls_sum = 0
    for f in faults:
        assert f["guard_status"] == "conflict"
        assert f["guard_allow"] is False
        assert f["guard_calls"] <= 3
        assert f["endpoints_unchanged"] is True
        assert f["fault_partner"] not in {f["source"], f["exemplar"], f["intermediate"]}
        fault_calls_sum += f["guard_calls"]
    assert fault_calls_sum == data["summary"]["fault_extra_calls_total"]


def test_reconstruct_middle_worlds():
    from jepa_play.navigator import key

    def saved(name):
        return json.loads((RESULTS / (name + ".json")).read_text())

    report = saved("middle-conflict")
    evidence = saved("outer-agreement")
    a, b, c, d = evidence["scorer_only"]["trusted_perm"]
    inverse = {a: b, b: a, c: d, d: c}
    states = {}
    for row in saved("blind-reads")["cases"]["primary_clean"]:
        if row[1] == "local":
            assert states.setdefault(row[2][0], row[23]) == row[23]
    owner = {a: states[0], b: states[1], c: states[0], d: states[2]}
    assert len(set(owner.values())) == 3
    store = {}
    for record in evidence["records"]:
        act = record["outer_veto_action"]
        if act is not None:
            x, y = record["pair"]
            store[act, x] = y
            store[inverse[act], y] = x
    active = sorted(set(store.values()), key=key)
    refs = saved("ordered-reads")["cases"]["both_adaptive"]
    selected = [(i, r) for i, r in enumerate(saved("dual-stream")["clean_cases"]) if r[7]]
    faults = iter(report["fault_cases"])
    silent = 0
    for (i, ref), clean in zip(selected, report["selected_clean_cases"], strict=True):
        act, src, mid = ref[16][0]
        ex = refs[i][17]
        assert store[act, src] == mid and store[inverse[act], mid] == src
        role = owner[inverse[act]]
        assert (clean["qid"], clean["req_idx"], clean["source"], clean["exemplar"],
                clean["intermediate"], clean["witness_owner"], clean["incoming_action"],
                clean["incoming_inverse_action"]) == (ref[0], i, src, ex, mid, role, act, inverse[act])
        order = sorted(k for k in owner if owner[k] != role)
        assert clean["probe_order"] == order
        assert all((k, mid) not in store for k in order)
        misses = [[k, mid, None, "miss", None, None] for k in order]
        assert clean["guard_trace"] == misses and clean["guard_calls"] == len(order)
        for pos, k in enumerate(order):
            f = next(faults)
            back = inverse[k]
            partner = next(p for p in active if p not in (ex, src, mid, ref[15])
                           and (back, p) not in store)
            assert (f["qid"], f["req_idx"], f["intermediate"], f["fault_action"],
                    f["fault_inverse_action"], f["fault_partner"], f["guard_competitor_owner"]) == (
                        ref[0], i, mid, k, back, partner, owner[k])
            assert f["guard_trace"] == misses[:pos] + [[k, mid, partner, "ok", back, mid]]
            assert f["guard_calls"] == pos + 2
            assert f["baseline_answer"] == ref[15] and f["baseline_text_digest"] == ref[13]
            assert f["baseline_followup_trace"] == clean["clean_followup_trace"]
            silent += ref[15] is not None
    assert next(faults, None) is None
    assert silent == report["summary"]["baseline_silent_answers"]

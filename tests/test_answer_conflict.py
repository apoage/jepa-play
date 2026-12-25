"""CPU-only unit tests and independent JSON replay for J125 answer_conflict."""
from __future__ import annotations

import json
from pathlib import Path

from experiments import answer_conflict as ac

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "notes/results"


def test_absent_witness_fails_closed():
    action_candidates = {0: frozenset({0}), 1: frozenset({0}), 2: frozenset({1}), 3: frozenset({1})}
    inverse_map = {0: 1, 1: 0, 2: 3, 3: 2}

    w = ac.derive_answer_witness("srcx", (0,), [], [], action_candidates)
    assert w is None

    res = ac.check_answer_conflict("ansx", None, lambda _a, _n: None, inverse_map, action_candidates, 4)
    assert res["status"] == "fail_closed"
    assert res["allow"] is False
    assert res["calls"] == 0


def test_direct_vs_two_hop_trace_selection_and_verified_conflict():
    action_candidates = {0: frozenset({0}), 1: frozenset({0}), 2: frozenset({1}), 3: frozenset({1})}
    inverse_map = {0: 1, 1: 0, 2: 3, 3: 2}

    # Direct (1-hop) uses source_trace.
    source_trace_direct = [[0, "srcx", "ans_dir", "ok", 1, "srcx"]]
    w_dir = ac.derive_answer_witness("srcx", (0,), source_trace_direct, [], action_candidates)
    assert w_dir is not None
    assert w_dir["path_kind"] == "direct"
    assert w_dir["answer"] == "ans_dir"
    assert w_dir["intermediate"] is None
    assert w_dir["incoming_action"] == 0
    assert w_dir["incoming_inverse_action"] == 1
    assert w_dir["witness_owner"] == 0

    # Two-hop uses source_trace for intermediate and followup_trace for final answer.
    source_trace_2h = [[0, "srcx", "midx", "ok", 1, "srcx"]]
    followup_trace_2h = [[2, "midx", "ans_2h", "ok", 3, "midx"]]
    w_2h = ac.derive_answer_witness("srcx", (0, 2), source_trace_2h, followup_trace_2h, action_candidates)
    assert w_2h is not None
    assert w_2h["path_kind"] == "two_hop"
    assert w_2h["answer"] == "ans_2h"
    assert w_2h["intermediate"] == "midx"
    assert w_2h["incoming_action"] == 2
    assert w_2h["incoming_inverse_action"] == 3
    assert w_2h["witness_owner"] == 1

    # Verified conflict on final answer Entity with differently owned reciprocal link.
    store = {
        (0, "srcx"): "ans_dir",
        (1, "ans_dir"): "srcx",
        (2, "ans_dir"): "comp",
        (3, "comp"): "ans_dir",
    }
    res = ac.check_answer_conflict(
        w_dir["answer"],
        w_dir["witness_owner"],
        lambda a, n: store.get((a, n)),
        inverse_map,
        action_candidates,
        4,
    )
    assert res["status"] == "conflict"
    assert res["allow"] is False
    assert res["competitor_owner"] == 1
    assert res["competitor_action"] == 2
    assert res["competitor_target"] == "comp"
    assert res["calls"] == 2


def test_replay_saved_json_against_j124():
    path = RESULTS / "answer-conflict.json"
    raw = path.read_bytes()
    assert len(raw) <= 1_000_000
    text = raw.decode("utf-8")
    assert "/home/" not in text
    assert "/run/" not in text

    data = json.loads(text)
    assert data["gates"]["passed"] is True
    assert data["j124_comparison"]["exact_parity"] is True
    assert all(data["gates"].values())

    j124 = json.loads((RESULTS / "middle-stream.json").read_text(encoding="utf-8"))
    j124_schema = j124["clean_schema"]
    j124_rows = [dict(zip(j124_schema, row)) for row in j124["clean_cases"]]
    j124_completed = [r for r in j124_rows if r["answer"] is not None]
    assert len(j124_completed) == 190

    clean_schema = data["clean_schema"]
    clean_rows = [dict(zip(clean_schema, row)) for row in data["clean_cases"]]
    assert len(clean_rows) == 190

    clean_extra_sum = 0
    for rec, ref in zip(clean_rows, j124_completed, strict=True):
        assert rec["qid"] == ref["qid"]
        assert rec["req_idx"] == ref["req_idx"]
        assert rec["answer"] == ref["answer"]
        assert rec["inferred_source"] == ref["inferred_source"]
        assert rec["inferred_goal"] == ref["inferred_goal"]
        assert rec["clean_text_digest"] == ref["text_digest"]
        assert rec["clean_non_guard_calls"] == ref["non_guard_calls"]
        assert rec["clean_middle_calls"] == ref["middle_calls"]
        assert rec["guard_status"] == "ok"
        assert rec["guard_allow"] is True
        assert rec["witness_owner"] is not None
        assert rec["guard_calls"] == rec["guard_base_calls"] + rec["guard_verify_calls"]
        assert len(rec["guard_trace"]) == rec["guard_base_calls"]
        clean_extra_sum += rec["guard_calls"]

    assert clean_extra_sum == data["summary"]["clean_extra_calls_total"]
    assert clean_extra_sum <= 570

    fault_schema = data["fault_schema"]
    fault_rows = [dict(zip(fault_schema, row)) for row in data["fault_cases"]]
    assert len(fault_rows) == data["summary"]["n_fault_cases"] == clean_extra_sum

    silent_direct = 0
    silent_two_hop = 0
    fault_extra_sum = 0
    for rec in fault_rows:
        assert rec["guard_status"] == "conflict"
        assert rec["guard_allow"] is False
        assert rec["guard_calls"] <= 4
        assert rec["guard_calls"] == rec["guard_base_calls"] + rec["guard_verify_calls"]
        assert len(rec["guard_trace"]) == rec["guard_base_calls"]
        assert rec["baseline_unchanged"] is True
        assert rec["baseline_silent_answer"] is True
        assert rec["baseline_conflict_stage"] is None
        assert rec["fault_partner"] not in {rec["answer"]}
        fault_extra_sum += rec["guard_calls"]
        if rec["path_kind"] == "direct":
            silent_direct += 1
        elif rec["path_kind"] == "two_hop":
            silent_two_hop += 1

    assert fault_extra_sum == data["summary"]["fault_extra_calls_total"]
    assert silent_direct == data["summary"]["baseline_silent_direct"] >= 1
    assert silent_two_hop == data["summary"]["baseline_silent_two_hop"] >= 1


def test_reconstruct_answer_worlds():
    from jepa_play.navigator import key

    def saved(name):
        return json.loads((RESULTS / (name + ".json")).read_text())

    report = saved("answer-conflict")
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
    faults = iter(report["fault_cases"])
    paths = saved("middle-stream")
    completed = [dict(zip(paths["clean_schema"], row, strict=True))
                 for row in paths["clean_cases"] if row[2] is not None]
    for ref, row in zip(completed, report["clean_cases"], strict=True):
        i = ref["req_idx"]
        src, ex = refs[i][16:18]
        facts = ref["facts"]
        kind = "direct" if len(facts) == 1 else "two_hop"
        mid = None if kind == "direct" else facts[0][2]
        act, origin, ans = facts[-1]
        assert origin == (mid or src) and ans == ref["answer"]
        assert store[act, origin] == ans and store[inverse[act], ans] == origin
        role = owner[inverse[act]]
        assert row[:7] == [ref["qid"], i, src, ex, ans, kind, mid]
        assert row[9:12] == [act, inverse[act], role]
        order = sorted(k for k in owner if owner[k] != role)
        assert all((k, ans) not in store for k in order)
        misses = [[k, ans, None, "miss", None, None] for k in order]
        assert row[14:19] == [order, len(order), len(order), 0, misses]
        for pos, k in enumerate(order):
            back = inverse[k]
            partner = next(p for p in active if p not in (ex, src, mid, ans)
                           and (back, p) not in store)
            trace = misses[:pos] + [[k, ans, partner, "ok", back, ans]]
            assert next(faults) == [
                ref["qid"], i, kind, ans, role, k, back, partner, "conflict", False,
                owner[k], k, pos + 2, pos + 1, 1, trace, ans, None,
                ref["non_guard_calls"], ref["middle_calls"], True, True,
            ]
    assert next(faults, None) is None

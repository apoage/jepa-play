"""Unit tests and JSON replay checks for J127 answer_swap."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from experiments import answer_swap as a127
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "notes/results/answer-swap.json"
J126_JSON = ROOT / "notes/results/answer-stream.json"


def _make_sample_store() -> tuple[dict[tuple[int, str], str], dict[int, int]]:
    inv = {0: 2, 2: 0, 1: 3, 3: 1}
    store = {
        (0, "a"): "X",
        (2, "x"): "A",
        (0, "b"): "Y",
        (2, "y"): "B",
        (0, "c"): "Z",
        (2, "z"): "C",
    }
    return store, inv


def test_select_swap_partner_lex_first_and_forbidden() -> None:
    store, inv = _make_sample_store()
    # Skipping "a"->"X" and forbidden "b" leaves "c"->"Z".
    partner = a127.select_swap_partner(store, inv, 0, "A", "X", {"b"})
    assert partner == ("C", "Z")
    # If all other pairs hit forbidden endpoints, returns None.
    assert a127.select_swap_partner(store, inv, 0, "A", "X", {"b", "c"}) is None


def test_apply_reciprocal_swap_closure_and_replacement() -> None:
    store, inv = _make_sample_store()
    swapped = a127.apply_reciprocal_swap(store, inv, 0, "A", "X", "B", "Y")
    assert set(swapped.keys()) == set(store.keys())
    assert swapped[(0, "a")] == "Y"
    assert swapped[(0, "b")] == "X"
    assert swapped[(2, "x")] == "B"
    assert swapped[(2, "y")] == "A"
    # Unrelated entry untouched.
    assert swapped[(0, "c")] == "Z"
    assert swapped[(2, "z")] == "C"
    # Full inverse closure.
    for (act, sk), dr in swapped.items():
        assert nav.key(swapped[(inv[act], nav.key(dr))]) == sk


def test_apply_reciprocal_swap_rejects_same_endpoint() -> None:
    store, inv = _make_sample_store()
    with pytest.raises(AssertionError):
        a127.apply_reciprocal_swap(store, inv, 0, "A", "X", "A", "Y")


def test_filter_store_j102_removes_both_directions() -> None:
    store, inv = _make_sample_store()
    # Vectors: a~X (1,0), b~Y (0,1), c~Z (1,0.1) — swap a->Y, b->X so neither is mutual top-1.
    by_key = {
        "a": np.array([1.0, 0.0], dtype=np.float64),
        "x": np.array([1.0, 0.0], dtype=np.float64),
        "b": np.array([0.0, 1.0], dtype=np.float64),
        "y": np.array([0.0, 1.0], dtype=np.float64),
    }
    sub_store = {
        (0, "a"): "Y",
        (2, "y"): "A",
        (0, "b"): "X",
        (2, "x"): "B",
    }
    filtered, accepted_ids, stats = a127.filter_store_j102(sub_store, inv, [0], by_key, {})
    assert filtered == {}
    assert accepted_ids == []
    assert stats["rejected_fwd_links"] == 2


def test_classify_record_distinguishes_modes() -> None:
    true_edges = {(0, "a", "x")}
    # Silent wrong via wrong answer
    r1 = {"answer": "Y", "expected": "X", "facts": [[0, "A", "Y"]], "conflict_stage": None}
    c1 = a127.classify_record(r1, {}, true_edges)
    assert c1["silent_wrong"] and c1["answer_wrong"] and c1["wrong_facts"] == 1
    # Explicit conflict
    r2 = {"answer": None, "expected": "X", "facts": [], "conflict_stage": "answer"}
    c2 = a127.classify_record(r2, {}, true_edges)
    assert c2["explicit_conflict"] and not c2["missing"] and not c2["silent_wrong"]
    # Missing (no answer, no conflict)
    r3 = {"answer": None, "expected": "X", "facts": [], "conflict_stage": None}
    c3 = a127.classify_record(r3, {}, true_edges)
    assert c3["missing"] and not c3["explicit_conflict"] and not c3["silent_wrong"]


def test_json_replay_against_j126_and_gates() -> None:
    doc = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    j126 = json.loads(J126_JSON.read_text(encoding="utf-8"))

    assert OUT_JSON.stat().st_size <= 1_000_000
    assert doc["experiment"] == "J127-answer-swap"
    assert doc["metrics"]["clean_mismatches_vs_j126"] == 0
    assert doc["config"]["selected_completed"] == 190
    assert len(doc["swaps"]) == 190
    assert len(doc["swap_unfiltered_cases"]) == 190
    assert len(doc["swap_filtered_cases"]) == 190
    assert len(doc["clean_filtered_cases"]) == 330

    # Verify J126 completed count matches selected_completed.
    cols = j126["clean_schema"]
    j126_completed = sum(1 for row in j126["clean_cases"] if dict(zip(cols, row))["answer"] is not None)
    assert j126_completed == 190

    # Unfiltered swaps silently wrong on both direct and two-hop.
    su = doc["metrics"]["swap_unfiltered"]
    assert su["silent_wrong_direct"] >= 1
    assert su["silent_wrong_two_hop"] >= 1

    # Filtered retains exact count recorded in gate.
    cf = doc["metrics"]["clean_filtered"]
    assert cf["retained_of_190"] + cf["coverage_lost_of_190"] == 190
    assert doc["gates"]["filtered_clean_retained_ge_140"] == (cf["retained_of_190"] >= 140)
    assert doc["passed"] == all(doc["gates"].values())


def test_reconstruct_clean_links_swaps_and_scores():
    def saved(name):
        return json.loads(OUT_JSON.with_name(name + ".json").read_text())

    report = saved("answer-swap")
    links = saved("coherent-store")
    refs = saved("ordered-reads")["cases"]["both_adaptive"]
    baseline = saved("answer-stream")
    clean = [dict(zip(baseline["clean_schema"], row, strict=True)) for row in baseline["clean_cases"]]
    a, b, c, d = saved("outer-agreement")["scorer_only"]["trusted_perm"]
    inverse = {a: b, b: a, c: d, d: c}
    store, accepted = {}, set()

    def link_id(act, x, y):
        if act in (b, d):
            act, x, y = inverse[act], y, x
        return f"{act}:{nav.key(x)}->{nav.key(y)}"

    for link, keep in zip(links["clean_links"], links["clean_decisions"]["primary"], strict=True):
        act, (x, y) = link["action"], link["pair"]
        store[act, x] = y
        store[inverse[act], y] = x
        if keep:
            accepted.add(link_id(act, x, y))
    assert len(store) == 166 and sorted(accepted) == report["clean_accepted_link_ids"]
    assert not a127.is_wrong_fact([a, "A", "B"], {a: 0}, {(0, "a", "b")})
    completed = [r for r in clean if r["answer"] is not None]
    for rec, swap, raw, safe in zip(completed, report["swaps"], report["swap_unfiltered_cases"],
                                    report["swap_filtered_cases"], strict=True):
        i = rec["req_idx"]
        act, x, y = rec["facts"][-1]
        forbidden = set(refs[i][16:18]) | {p for _, s, t in rec["facts"] for p in (s, t)}
        u, v = min(((s, t) for (k, s), t in store.items() if k == act and
                    s not in forbidden and t not in forbidden), key=lambda p: tuple(map(nav.key, p)))
        assert [swap[k] for k in ("req_idx", "action", "x", "y", "u", "v")] == [i, act, x, y, u, v]
        removed = accepted & {link_id(act, x, y), link_id(act, u, v)}
        assert sorted(removed) == swap["removed_ids"] and not swap["added_ids"]
        assert swap["accepted_fwd_links"] == len(accepted - removed)
        assert raw[1] == safe[1] == i and raw[2] == v and safe[2] is None
        assert raw[4] == rec["facts"][:-1] + [[act, x, v]]
        assert all(link_id(*fact) in accepted - removed for fact in safe[4])
    assert [r[1] for r in report["clean_filtered_cases"]] == list(range(330))
    for arm in ("clean_filtered", "swap_filtered", "swap_unfiltered"):
        rows = report[arm + "_cases"]
        summary = report["metrics"][arm]
        for row in rows:
            _, i, answer, stage, facts = row[:5]
            assert row[0] == refs[i][0] and row[9]
            wrong = sum(store.get((k, s)) != t for k, s, t in facts)
            bad = answer is not None and answer != refs[i][18]
            assert row[5:9] == [answer == refs[i][18], bad, wrong, bool((bad or wrong) and stage is None)]
        assert sum(r[12] for r in rows) == summary["total_physical_calls"]
        assert sum(r[7] for r in rows) == summary["total_wrong_facts"]
        assert sum(r[6] for r in rows) == summary["wrong_answers"]
    retained = sum(report["clean_filtered_cases"][r["req_idx"]][2] == r["answer"] for r in completed)
    assert retained == report["metrics"]["clean_filtered"]["retained_of_190"]
    assert [k for k, v in report["gates"].items() if not v] == ["filtered_clean_retained_ge_140"]

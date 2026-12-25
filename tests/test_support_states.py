"""Unit tests for J94 support-derived external state inference."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from experiments import action_support as a93
from experiments import support_states as s94

ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "notes/results/support-states.json"


def test_strip_state_ids_removes_only_state_ids() -> None:
    ev = {
        "perm": [2, 0, 3, 1],
        "state_ids": {"Alpha": 1, "Beta": 2},
        "accepted_cap_pairs": [["Alpha", "Beta"]],
        "accepted_adj_pairs": [],
    }
    stripped = s94.strip_state_ids(ev)
    assert "state_ids" not in stripped
    assert stripped["perm"] == [2, 0, 3, 1]
    assert stripped["accepted_cap_pairs"] == [["Alpha", "Beta"]]
    assert "state_ids" in ev


def test_infer_states_from_support_unique_ambiguous_empty_absent() -> None:
    action_candidates = {
        0: frozenset({1, 2}),
        1: frozenset({2, 3}),
        2: frozenset({4}),
        3: frozenset({1, 2}),
    }
    support_mask = {
        "unique": (1 << 0) | (1 << 1),     # {1,2} & {2,3} = {2}
        "ambiguous": (1 << 0) | (1 << 3),  # {1,2} & {1,2} = {1,2}
        "empty": (1 << 1) | (1 << 2),      # {2,3} & {4} = {}
        "absent": 0,                       # no supported actions
    }
    inferred, stats = s94.infer_states_from_support(
        support_mask, action_candidates, n_actions=4
    )
    assert inferred == {"unique": 2}
    assert stats == {
        "total_names": 4,
        "inferred": 1,
        "absent_abstain": 1,
        "empty_abstain": 1,
        "ambiguous_abstain": 1,
    }


def test_make_support_state_adapters_rejects_state_ids() -> None:
    ev = {
        "state_ids": {"Alpha": 0},
        "accepted_cap_pairs": [["Alpha", "Beta"]],
        "accepted_adj_pairs": [],
    }
    mask = {"alpha": 1, "beta": 2}
    cands = {0: frozenset({0}), 1: frozenset({1})}
    with pytest.raises(ValueError, match="state_ids"):
        s94.make_support_state_adapters(ev, mask, cands, n_states=3, n_actions=2)


def test_make_support_state_adapters_exact_spellings_and_one_hot() -> None:
    ev = {
        "accepted_cap_pairs": [["Alpha", "Beta City"]],
        "accepted_adj_pairs": [["Alpha", "Alphan"]],
    }
    mask = {"alpha": 1 | 4, "beta city": 2, "alphan": 8}
    cands = {
        0: frozenset({0, 1}),
        1: frozenset({1}),
        2: frozenset({0}),
        3: frozenset({2}),
    }
    vecs, basis, inferred, stats = s94.make_support_state_adapters(
        ev, mask, cands, n_states=4, n_actions=4
    )
    assert inferred == {"alpha": 0, "beta city": 1, "alphan": 2}
    assert stats["inferred"] == 3
    assert set(vecs.keys()) == {"Alpha", "Beta City", "Alphan"}
    assert basis.shape == (4, 4)
    np.testing.assert_array_equal(vecs["Alpha"], basis[0])
    np.testing.assert_array_equal(vecs["Beta City"], basis[1])
    np.testing.assert_array_equal(vecs["Alphan"], basis[2])


def _reconstruct_summary(rows: list[list]) -> dict:
    local_rows = [r for r in rows if r[1] == "local"]
    ext_rows = [r for r in rows if r[1] == "external"]
    two_hop = [r for r in ext_rows if tuple(r[2]) in a93.TWO_HOP]
    return {
        "total": len(rows),
        "local_total": len(local_rows),
        "local_correct": sum(1 for r in local_rows if r[3] == "correct"),
        "local_external_calls": sum(r[6] for r in local_rows),
        "external_total": len(ext_rows),
        "external_correct": sum(1 for r in ext_rows if r[3] == "correct"),
        "external_abstain": sum(1 for r in ext_rows if r[3] == "abstain"),
        "external_wrong": sum(1 for r in ext_rows if r[3] == "wrong"),
        "external_two_hop_total": len(two_hop),
        "external_two_hop_correct": sum(1 for r in two_hop if r[3] == "correct"),
        "mask_checks": sum(r[4] for r in rows),
        "bypasses": sum(r[5] for r in rows),
        "store_calls": sum(r[6] for r in rows),
        "store_hits": sum(r[7] for r in rows),
        "store_misses": sum(r[8] for r in rows),
        "returned_facts": sum(r[9] for r in rows),
        "bad_intermediate": sum(1 for r in rows if r[10]),
        "visuals_all_ok": all(bool(r[13]) for r in rows),
    }


def test_saved_json_reconstructs_summaries_paired_and_gates() -> None:
    assert JSON_PATH.exists(), "Run experiments.support_states first"
    raw = JSON_PATH.read_bytes()
    assert len(raw) < s94.MAX_JSON_BYTES
    data = json.loads(raw.decode("utf-8"))

    assert data["alignment"]["primary_state_ids_stripped"] is True
    assert data["evidence_bytes"]["after_dropping_state_ids"] < data["evidence_bytes"]["before_dropping_state_ids"]

    cases = data["cases"]
    _audit_queries(cases)
    # Exact Cartesian identities across control/primary clean (570) and empty (330).
    for arm_c, arm_p in (("control_clean", "primary_clean"), ("control_empty", "primary_empty")):
        rc, rp = cases[arm_c], cases[arm_p]
        assert len(rc) == len(rp)
        for c, p in zip(rc, rp, strict=True):
            assert (c[0], c[1], c[2], c[16], c[17], c[18]) == (
                p[0], p[1], p[2], p[16], p[17], p[18]
            )

    # Reconstruct summaries independently from per-case rows.
    for arm_name, rows in cases.items():
        assert _reconstruct_summary(rows) == data["summary"][arm_name]

    # Reconstruct paired gains/losses/regressions.
    for split, arm_c, arm_p in (
        ("clean", "control_clean", "primary_clean"),
        ("empty", "control_empty", "primary_empty"),
    ):
        gains = losses = regressions = 0
        for c, p in zip(cases[arm_c], cases[arm_p], strict=True):
            if c[3] != "correct" and p[3] == "correct":
                gains += 1
            elif c[3] == "correct" and p[3] != "correct":
                losses += 1
                regressions += 1
        assert data["paired"][split]["gains"] == gains
        assert data["paired"][split]["losses"] == losses
        assert data["paired"][split]["control_correct_regressions"] == regressions

    # Reconstruct gates independently.
    s = data["summary"]
    p = data["paired"]
    expected_gates = {
        "control_reproduces_j93": data["j93_reproduction"]["reproduced"],
        "primary_local_240_zero_ext": (
            s["primary_clean"]["local_correct"] == 240
            and s["primary_clean"]["local_external_calls"] == 0
        ),
        "primary_ext_ge_245": s["primary_clean"]["external_correct"] >= 245,
        "primary_two_hop_ge_74": s["primary_clean"]["external_two_hop_correct"] >= 74,
        "no_regressions_on_control_correct": (
            p["clean"]["control_correct_regressions"] == 0
            and p["empty"]["control_correct_regressions"] == 0
        ),
        "empty_both_330_abstain_zero_facts": (
            s["control_empty"]["external_abstain"] == 330
            and s["control_empty"]["returned_facts"] == 0
            and s["primary_empty"]["external_abstain"] == 330
            and s["primary_empty"]["returned_facts"] == 0
        ),
        "zero_wrong_or_bad_intermediate": all(
            v["external_wrong"] == 0 and v["bad_intermediate"] == 0 for v in s.values()
        ),
        "unique_ordered_visuals_both": all(v["visuals_all_ok"] for v in s.values()),
    }
    expected_gates["passed"] = all(expected_gates.values())
    assert data["gates"] == expected_gates


def _audit_queries(cases):
    from itertools import permutations
    from jepa_play.navigator import key
    from tools.ro02_probe.probe import PAIRS
    from tools.ro02_probe.rows import DEMONYMS

    local = [[*p.split(), adj] for p, adj in zip(PAIRS, DEMONYMS, strict=True)]
    atlas = json.loads((ROOT / "notes/results/atlas-facts.json").read_text())
    expected = set()
    for suite, triples in (("local", local), ("external", atlas)):
        for i, triple in enumerate(triples):
            ex = local[(i + 1) % 40] if suite == "local" else local[0]
            for src, dst in permutations(range(3), 2):
                expected.add((suite, src, dst, triple[src], ex[dst], triple[dst]))
    external = {item for item in expected if item[0] == "external"}
    assert len(expected) == 570 and len(external) == 330
    for arm in ("control", "primary"):
        clean = cases[arm + "_clean"]
        empty = cases[arm + "_empty"]
        for rows, start, identities in ((clean, 0, expected), (empty, 240, external)):
            assert len(rows) == len(identities)
            assert {(r[1], *r[2], *r[16:19]) for r in rows} == identities
            for qid, row in enumerate(rows, start):
                assert row[0] == qid
                assert row[6] == row[7] + row[8]
                assert row[11] == row[12] > 0
                ans = row[19]
                assert row[3] == ("abstain" if ans is None else
                                  "correct" if key(ans) == key(row[18]) else "wrong")
        for a, b in zip(clean[240:], empty, strict=True):
            assert a[:3] == b[:3] and a[16:19] == b[16:19]


def test_both_arms_with_same_wrong_source_fail():
    cases = json.loads(JSON_PATH.read_text())["cases"]
    for arm in ("control_clean", "primary_clean"):
        cases[arm][0][16] = "NOT_A_BENCHMARK_SOURCE"
    with pytest.raises(AssertionError):
        _audit_queries(cases)

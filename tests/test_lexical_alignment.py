"""Unit tests for J95 lexical alignment of the two relation groups."""
from __future__ import annotations

from itertools import permutations
import json
from pathlib import Path

import pytest

from experiments import action_support as a93
from experiments import lexical_alignment as l95
from jepa_play.navigator import key
from tools.ro02_probe.probe import PAIRS
from tools.ro02_probe.rows import DEMONYMS

ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "notes/results/lexical-alignment.json"


def test_strip_for_primary_keeps_only_pair_fields() -> None:
    ev = {
        "perm": [2, 3, 1, 0],
        "state_ids": {"France": 0},
        "accepted_cap_pairs": [["France", "Paris"]],
        "accepted_adj_pairs": [["France", "French"]],
        "extra": "ignored",
    }
    stripped = l95.strip_for_primary(ev)
    assert set(stripped.keys()) == {"accepted_cap_pairs", "accepted_adj_pairs"}
    assert "perm" not in stripped
    assert "state_ids" not in stripped


def test_normalized_lcp_score_and_empty_rejection() -> None:
    assert l95.normalized_lcp_score([("France", "French")]) == pytest.approx(2 / 6)
    assert l95.normalized_lcp_score([("Alpha", "Alpha City")]) == pytest.approx(5 / 10)
    assert l95.normalized_lcp_score([("a", "b")]) == pytest.approx(0.0)
    with pytest.raises(ValueError, match="empty"):
        l95.normalized_lcp_score([])


def test_align_bags_lexically_rejects_ties() -> None:
    bag = [("Alpha", "Alphan")]
    with pytest.raises(ValueError, match="Ambiguous external"):
        l95.align_bags_lexically((bag, bag), ([("a", "b")], [("a", "ab")]))
    with pytest.raises(ValueError, match="Ambiguous local"):
        l95.align_bags_lexically(([("a", "b")], [("a", "ab")]), (bag, bag))


def test_align_bags_lexically_equivariance() -> None:
    ext_low = [("France", "Paris"), ("Japan", "Tokyo")]
    ext_high = [("France", "French"), ("Japan", "Japanese")]
    loc_high = [("Spain", "Spanish"), ("Italy", "Italian")]
    loc_low = [("Spain", "Madrid"), ("Italy", "Rome")]

    res = l95.align_bags_lexically((ext_low, ext_high), (loc_high, loc_low))
    assert res["assignment"] == {0: 1, 1: 0}
    assert l95.verify_alignment_invariance(
        (ext_low, ext_high), (loc_high, loc_low), res["assignment"]
    )
    assert l95.assignment_to_perm(res["assignment"], (1, 2), (0, 3)) == (2, 3, 1, 0)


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


def _audit_queries(cases: dict[str, list[list]]) -> None:
    local = [[*p.split(), adj] for p, adj in zip(PAIRS, DEMONYMS, strict=True)]
    atlas = json.loads((ROOT / "notes/results/atlas-facts.json").read_text(encoding="utf-8"))
    expected = set()
    for suite, triples in (("local", local), ("external", atlas)):
        for i, triple in enumerate(triples):
            ex = local[(i + 1) % 40] if suite == "local" else local[0]
            for src, dst in permutations(range(3), 2):
                expected.add((suite, src, dst, triple[src], ex[dst], triple[dst]))
    external = {item for item in expected if item[0] == "external"}
    assert len(expected) == 570 and len(external) == 330
    for arm in ("primary", "opposite"):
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
                assert row[3] == (
                    "abstain" if ans is None
                    else "correct" if key(ans) == key(row[18])
                    else "wrong"
                )
        for a, b in zip(clean[240:], empty, strict=True):
            assert a[:3] == b[:3] and a[16:19] == b[16:19]


def test_saved_json_reconstructs_summaries_and_gates() -> None:
    assert JSON_PATH.exists(), "Run experiments.lexical_alignment first"
    raw = JSON_PATH.read_bytes()
    assert len(raw) < l95.MAX_JSON_BYTES
    data = json.loads(raw.decode("utf-8"))

    cases = data["cases"]
    _audit_queries(cases)
    # Reversing both action groups changes the meaning of every external read.
    for row in cases["opposite_clean"]:
        assert bool(row[10]) == (row[1] == "external" and row[9] > 0)
    previous = json.loads((ROOT / "notes/results/support-states.json").read_text())
    for mode in ("primary_clean", "primary_empty"):
        assert cases[mode] == previous["cases"][mode]

    for arm_name, rows in cases.items():
        assert _reconstruct_summary(rows) == data["summary"][arm_name]

    s = data["summary"]
    al = data["alignment"]
    margin = s["primary_clean"]["external_correct"] - s["opposite_clean"]["external_correct"]
    assert data["opposite_silent_errors"] == {
        "clean_external_wrong": s["opposite_clean"]["external_wrong"],
        "clean_bad_intermediate": s["opposite_clean"]["bad_intermediate"],
        "clean_external_correct": s["opposite_clean"]["external_correct"],
        "clean_external_abstain": s["opposite_clean"]["external_abstain"],
        "margin_vs_primary": margin,
    }

    expected_gates = {
        "primary_recovers_j31_perm": al["primary_perm"] == al["trusted_perm_scorer_only"],
        "alignment_invariance_ok": al["invariance_ok"],
        "primary_reproduces_j94": data["j94_reproduction"]["reproduced"],
        "primary_local_240_zero_ext": (
            s["primary_clean"]["local_correct"] == 240
            and s["primary_clean"]["local_external_calls"] == 0
        ),
        "primary_ext_254": s["primary_clean"]["external_correct"] == 254,
        "primary_two_hop_76": s["primary_clean"]["external_two_hop_correct"] == 76,
        "primary_zero_wrong_or_bad_intermediate": (
            s["primary_clean"]["external_wrong"] == 0
            and s["primary_clean"]["bad_intermediate"] == 0
            and s["primary_empty"]["external_wrong"] == 0
            and s["primary_empty"]["bad_intermediate"] == 0
        ),
        "empty_both_330_abstain_zero_facts": (
            s["primary_empty"]["external_abstain"] == 330
            and s["primary_empty"]["returned_facts"] == 0
            and s["opposite_empty"]["external_abstain"] == 330
            and s["opposite_empty"]["returned_facts"] == 0
        ),
        "visuals_all_ok_both_arms": all(v["visuals_all_ok"] for v in s.values()),
        "primary_beats_opposite_by_100": margin >= 100,
    }
    expected_gates["passed"] = all(expected_gates.values())
    assert data["gates"] == expected_gates

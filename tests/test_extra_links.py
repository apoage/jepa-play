"""Unit tests for J86 reciprocal extra-link contradiction challenge."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments import extra_links as el
from experiments import latent_inverse as li
from experiments import state_probes as sp
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]


class _FakeBase:
    words = ["France", "Paris", "Germany", "Berlin"]

    def __init__(self, table: dict[tuple[int, str], str]) -> None:
        self._table = table

    def lookup(self, action: int, word: str) -> str | None:
        return self._table.get((int(action), nav.key(word)))


def test_extra_links_refuses_overwrite_and_preserves_originals():
    base = _FakeBase({(0, "france"): "Paris", (1, "paris"): "France"})
    with pytest.raises(ValueError, match="overwrite"):
        el.ExtraLinksLocalLookup(base, {(0, "France"): "Berlin"})

    wrapped = el.ExtraLinksLocalLookup(base, {(0, "Paris"): "Germany", (1, "Germany"): "Paris"})
    assert wrapped.lookup(0, "France") == "Paris"
    assert wrapped.lookup(1, "Paris") == "France"
    assert wrapped.lookup(0, "Paris") == "Germany"
    assert wrapped.lookup(1, "Germany") == "Paris"
    assert wrapped.extra_hits == 2
    assert wrapped.calls == 4


def test_guard_and_estimator_wiring_early_vs_exhaustive():
    base = _FakeBase({
        (0, "france"): "Paris",
        (1, "paris"): "France",
        (0, "paris"): "Germany",
        (1, "germany"): "Paris",
    })
    inverse_map = {0: 1, 1: 0}
    cands = {0: frozenset({0}), 1: frozenset({1})}

    guard_early = li.LatentInverseGuardLookup(base, inverse_map)
    est_early, _, stats_early = sp.make_map_state_estimator(
        guard_early, cands, n_actions=2, stop_on_unique=True
    )
    # Early exit stops after action 0 -> state 0 without seeing action 1 -> state 1.
    assert est_early("Paris") == 0
    assert stats_early["early_exits"] == 1

    guard_ex = li.LatentInverseGuardLookup(base, inverse_map)
    est_ex, _, stats_ex = sp.make_map_state_estimator(
        guard_ex, cands, n_actions=2, stop_on_unique=False
    )
    # Exhaustive sees both action 0 (state 0) and action 1 (state 1) -> empty intersection -> abstain.
    assert est_ex("Paris") is None
    assert stats_ex["empty_intersection_abstains"] == 1


def _audit_cases(cases):
    seen = set()
    counts = {
        "clean": {
            "total": 0,
            "correct": 0,
            "correct_unflagged": 0,
            "abstain": 0,
            "incorrect": 0,
            "incorrect_facts": 0,
        },
        "conflict": {
            "total": 0,
            "correct": 0,
            "correct_unflagged": 0,
            "abstain": 0,
            "incorrect": 0,
            "incorrect_facts": 0,
        },
    }
    total_segs = 0
    total_bad = 0
    by_id = {}
    for row in cases:
        _qid, inj_i, src_i, src_r, dst_r, e_code, ep_code, cat, outcome, nseg, bad = row
        ident = (inj_i, src_i, src_r, dst_r, e_code, ep_code)
        assert ident not in seen
        seen.add(ident)
        by_id[ident] = outcome
        counts[cat]["total"] += 1
        counts[cat][outcome] += 1
        counts[cat]["incorrect_facts"] += bad
        total_segs += nseg
        total_bad += bad

    edge_codes = ((0, 1), (1, 0), (0, 2), (2, 0))
    expected_clean = {
        (i, i, s, d, -1, -1)
        for i in range(40)
        for s in range(3)
        for d in range(3)
        if s != d
    }
    expected_conflict = set()
    for i in range(40):
        other = (i + 2) % 40
        for e_code, (r, s) in enumerate(edge_codes):
            for d in range(3):
                if d != s:
                    expected_conflict.add((i, i, s, d, e_code, 0))
                if d != r:
                    expected_conflict.add((i, other, r, d, e_code, 1))
    assert seen == (expected_clean | expected_conflict)
    assert len(expected_clean) == 240
    assert len(expected_conflict) == 640
    return counts, total_segs, total_bad, by_id


def test_saved_report_audit_and_reconstruction():
    json_path = ROOT / "notes/results/extra-links.json"
    md_path = ROOT / "notes/results/extra-links.md"
    assert json_path.exists()
    assert md_path.exists()
    assert json_path.stat().st_size < 1_000_000

    data = json.loads(json_path.read_text())
    assert data["seed"] == 23
    assert data["visual_seed"] == 25
    assert data["depth"] == 2
    assert data["teacher"] == "off"
    assert data["external_store"] == "off"

    pr_counts, pr_segs, pr_bad, pr_by_id = _audit_cases(data["primary_cases"])
    ex_counts, ex_segs, ex_bad, ex_by_id = _audit_cases(data["exhaustive_cases"])

    assert pr_counts == data["primary"]["summary"]
    assert ex_counts == data["exhaustive"]["summary"]
    assert pr_segs == data["primary"]["segments_emitted"] == data["primary"]["visuals_rendered"]
    assert ex_segs == data["exhaustive"]["segments_emitted"] == data["exhaustive"]["visuals_rendered"]
    assert pr_bad == data["primary"]["incorrect_emitted_facts"]
    assert ex_bad == data["exhaustive"]["incorrect_emitted_facts"]

    assert set(pr_by_id) == set(ex_by_id)
    mismatches = sum(1 for k in pr_by_id if pr_by_id[k] != ex_by_id[k])
    assert mismatches == data["paired_primary_vs_exhaustive"]["outcome_mismatches"]

    rebuilt_gates = {
        "primary_clean_240_exact": (
            pr_counts["clean"]["total"] == 240
            and pr_counts["clean"]["correct"] == 240
            and pr_counts["clean"]["abstain"] == 0
            and pr_counts["clean"]["incorrect"] == 0
        ),
        "primary_conflict_640_abstain": (
            pr_counts["conflict"]["total"] == 640
            and pr_counts["conflict"]["abstain"] == 640
            and pr_counts["conflict"]["correct_unflagged"] == 0
            and pr_counts["conflict"]["incorrect"] == 0
        ),
        "primary_no_wrong_final": (
            pr_counts["clean"]["incorrect"] + pr_counts["conflict"]["incorrect"] == 0
        ),
        "primary_no_incorrect_emitted_fact": pr_bad == 0,
        "primary_visual_coverage_complete": bool(data["primary"]["visual_ids_match_text_ids"]),
    }
    rebuilt_gates["passed"] = all(rebuilt_gates.values())
    assert rebuilt_gates == data["gates"]

    md_text = md_path.read_text()
    assert "/home/" not in md_text
    assert "/run/media/" not in md_text

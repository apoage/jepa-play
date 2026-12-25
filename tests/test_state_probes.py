"""Unit tests for J85 map-derived state probes experiment."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments import state_probes as sp

ROOT = Path(__file__).resolve().parents[1]


def _make_clean_codes_and_maps():
    # 4 states: 0, 1, 2 valid; 3 missing. Dim 4.
    codes = np.eye(4, dtype=np.float32)
    maps = np.zeros((4, 4, 4), dtype=np.float32)
    # 0: 0 -> 1, 1: 1 -> 0, 2: 1 -> 2, 3: 2 -> 1
    maps[0, 0, 1] = 1.0
    maps[1, 1, 0] = 1.0
    maps[2, 1, 2] = 1.0
    maps[3, 2, 1] = 1.0
    return codes, maps


def test_derive_candidates_missing_and_ambiguous():
    codes, maps = _make_clean_codes_and_maps()
    cands, _ = sp.derive_action_source_candidates(codes, maps, missing_state=3, tol=0.1)
    assert cands == {
        0: frozenset({0}),
        1: frozenset({1}),
        2: frozenset({1}),
        3: frozenset({2}),
    }

    # Transition only into missing state (3) yields empty candidate set.
    maps_missing = maps.copy()
    maps_missing[0] = 0.0
    maps_missing[0, 0, 3] = 1.0
    cands_m, _ = sp.derive_action_source_candidates(codes, maps_missing, missing_state=3, tol=0.1)
    assert cands_m[0] == frozenset()

    # Action with two valid source states yields ambiguous candidate set.
    maps_amb = maps.copy()
    maps_amb[0, 2, 1] = 1.0
    cands_a, _ = sp.derive_action_source_candidates(codes, maps_amb, missing_state=3, tol=0.1)
    assert cands_a[0] == frozenset({0, 2})


def test_action_permutation_equivariance():
    codes, maps = _make_clean_codes_and_maps()
    cands_orig, _ = sp.derive_action_source_candidates(codes, maps, missing_state=3, tol=0.1)

    perm = [3, 1, 0, 2]
    perm_maps = maps[perm]
    cands_perm, _ = sp.derive_action_source_candidates(codes, perm_maps, missing_state=3, tol=0.1)

    for new_a, old_a in enumerate(perm):
        assert cands_perm[new_a] == cands_orig[old_a]


def test_spy_early_exit_vs_exhaustive_and_costs():
    class _SpyGuard:
        words = ["France", "Paris", "Unknown"]

        def __init__(self, table):
            self.table = table
            self.calls = []

        def lookup(self, action, word):
            self.calls.append((int(action), word))
            return self.table.get((int(action), word))

    cands = {
        0: frozenset({0}),
        1: frozenset({1}),
        2: frozenset({1}),
        3: frozenset({2}),
    }
    table = {
        (0, "France"): "Paris",
        (1, "Paris"): "France",
        (2, "Paris"): "EUR",
    }

    # Early exit on "France" stops at action 0 (1 probe vs 4).
    g_early = _SpyGuard(table)
    est_early, _, stats_early = sp.make_map_state_estimator(
        g_early, cands, n_actions=4, stop_on_unique=True
    )
    assert est_early("France") == 0
    assert g_early.calls == [(0, "France")]
    assert stats_early["probes"] == 1
    assert stats_early["early_exits"] == 1

    # Exhaustive on "France" probes all 4 actions.
    g_ex = _SpyGuard(table)
    est_ex, _, stats_ex = sp.make_map_state_estimator(
        g_ex, cands, n_actions=4, stop_on_unique=False
    )
    assert est_ex("France") == 0
    assert g_ex.calls == [(0, "France"), (1, "France"), (2, "France"), (3, "France")]
    assert stats_ex["probes"] == 4
    assert stats_ex["early_exits"] == 0

    # Disjoint successful actions -> empty intersection -> abstain in exhaustive mode.
    g_disj = _SpyGuard({(0, "France"): "Paris", (3, "France"): "X"})
    est_disj, _, stats_disj = sp.make_map_state_estimator(
        g_disj, cands, n_actions=4, stop_on_unique=False
    )
    assert est_disj("France") is None
    assert stats_disj["empty_intersection_abstains"] == 1

    # No successes -> abstain.
    g_none = _SpyGuard({})
    est_none, _, stats_none = sp.make_map_state_estimator(
        g_none, cands, n_actions=4, stop_on_unique=True
    )
    assert est_none("France") is None
    assert stats_none["no_success_abstains"] == 1

    # Remaining ambiguity -> abstain.
    amb_cands = {0: frozenset({0, 1})}
    g_amb = _SpyGuard({(0, "France"): "Paris"})
    est_amb, _, stats_amb = sp.make_map_state_estimator(
        g_amb, amb_cands, n_actions=1, stop_on_unique=True
    )
    assert est_amb("France") is None
    assert stats_amb["ambiguous_abstains"] == 1


def _audit_cases(cases, edge_codes):
    seen = set()
    counts = {
        c: {"total": 0, "correct": 0, "abstain": 0, "silent_wrong": 0, "incorrect_facts": 0}
        for c in ("clean", "affected", "inverse", "independent")
    }
    total_segs = 0
    total_bad = 0
    by_id = {}
    for _qid, t_idx, src, dst, e_code, cat, outcome, nseg, bad_facts in cases:
        ident = (t_idx, src, dst, e_code)
        seen.add(ident)
        by_id[ident] = outcome
        c_edge = None if e_code == -1 else tuple(edge_codes[e_code])
        path = [src, dst] if 0 in (src, dst) else [src, 0, dst]
        steps = list(zip(path, path[1:]))
        expected = (
            "clean" if c_edge is None
            else "affected" if c_edge in steps
            else "inverse" if c_edge[::-1] in steps
            else "independent"
        )
        assert expected == cat
        counts[cat]["total"] += 1
        counts[cat][outcome] += 1
        counts[cat]["incorrect_facts"] += bad_facts
        total_segs += nseg
        total_bad += bad_facts
    assert seen == {
        (i, a, b, m) for i in range(40) for a in range(3) for b in range(3)
        if a != b for m in range(-1, 4)
    }
    return counts, total_segs, total_bad, by_id


def test_saved_report_audit_and_reconstruction():
    json_path = ROOT / "notes/results/state-probes.json"
    md_path = ROOT / "notes/results/state-probes.md"
    j84_path = ROOT / "notes/results/latent-inverse.json"
    assert json_path.exists()
    assert md_path.exists()
    assert j84_path.exists()
    assert json_path.stat().st_size < 1_000_000

    data = json.loads(json_path.read_text())
    j84 = json.loads(j84_path.read_text())
    assert data["seed"] == 23
    assert data["visual_seed"] == 25
    assert data["depth"] == 2
    assert data["teacher"] == "off"
    assert data["external_store"] == "off"

    pr_counts, pr_segs, pr_bad, pr_by_id = _audit_cases(data["primary_cases"], data["edge_codes"])
    ex_counts, ex_segs, ex_bad, ex_by_id = _audit_cases(data["exhaustive_cases"], data["edge_codes"])

    assert pr_counts == data["primary"]["summary"]
    assert ex_counts == data["exhaustive"]["summary"]
    assert pr_segs == data["primary"]["segments_emitted"] == data["primary"]["visuals_rendered"]
    assert ex_segs == data["exhaustive"]["segments_emitted"] == data["exhaustive"]["visuals_rendered"]
    assert pr_bad == data["primary"]["incorrect_emitted_facts"]
    assert ex_bad == data["exhaustive"]["incorrect_emitted_facts"]

    old_by_id = {(r[1], r[2], r[3], r[4]): r[6] for r in j84["cases"]}
    assert set(old_by_id) == set(pr_by_id) == set(ex_by_id)
    pr_mismatches = sum(1 for k, v in pr_by_id.items() if old_by_id[k] != v)
    ex_mismatches = sum(1 for k, v in ex_by_id.items() if old_by_id[k] != v)
    assert pr_mismatches == data["paired_primary_vs_j84"]["outcome_mismatches"]
    assert ex_mismatches == data["paired_exhaustive_vs_j84"]["outcome_mismatches"]

    j84_reads = int(j84["latent_inverse"]["raw_read_calls_incl_probes"])
    pr_reads = int(data["primary"]["raw_read_calls_incl_probes"])
    ex_reads = int(data["exhaustive"]["raw_read_calls_incl_probes"])
    rebuilt_gates = {
        "primary_clean_240_exact": pr_counts["clean"]["correct"] == 240 and pr_counts["clean"]["abstain"] == 0,
        "primary_affected_320_abstain": pr_counts["affected"]["abstain"] == 320 and pr_counts["affected"]["silent_wrong"] == 0,
        "primary_independent_320_correct": pr_counts["independent"]["correct"] == 320 and pr_counts["independent"]["abstain"] == 0,
        "primary_inverse_320_correct": pr_counts["inverse"]["correct"] == 320 and pr_counts["inverse"]["abstain"] == 0,
        "primary_total_880_correct": sum(b["correct"] for b in pr_counts.values()) == 880,
        "exhaustive_total_880_correct": sum(b["correct"] for b in ex_counts.values()) == 880,
        "primary_matches_all_j84": pr_mismatches == 0,
        "exhaustive_matches_all_j84": ex_mismatches == 0,
        "no_wrong_final": (
            sum(b["silent_wrong"] for b in pr_counts.values()) == 0
            and sum(b["silent_wrong"] for b in ex_counts.values()) == 0
        ),
        "no_incorrect_emitted_fact": pr_bad == 0 and ex_bad == 0,
        "exhaustive_raw_reads_eq_17280": ex_reads == 17280,
        "primary_raw_reads_le_85pct_j84": pr_reads <= int(0.85 * j84_reads),
        "visual_coverage_complete": (
            bool(data["primary"]["visual_ids_match_text_ids"])
            and bool(data["exhaustive"]["visual_ids_match_text_ids"])
        ),
    }
    rebuilt_gates["passed"] = all(rebuilt_gates.values())
    assert rebuilt_gates == data["gates"]

    md_text = md_path.read_text()
    assert "/home/" not in md_text
    assert "/run/media/" not in md_text

"""Unit tests for J84 latent-inverse guard experiment."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments import latent_inverse as li

ROOT = Path(__file__).resolve().parents[1]


def _make_clean_codes_and_maps():
    # 4 states: 0, 1, 2 valid; 3 missing. Dim 4.
    codes = np.eye(4, dtype=np.float32)
    maps = np.zeros((4, 4, 4), dtype=np.float32)
    # 0: 0 -> 1, 1: 1 -> 0
    maps[0, 0, 1] = 1.0
    maps[1, 1, 0] = 1.0
    # 2: 0 -> 2, 3: 2 -> 0
    maps[2, 0, 2] = 1.0
    maps[3, 2, 0] = 1.0
    return codes, maps


def test_action_permutation_equivariance():
    codes, maps = _make_clean_codes_and_maps()
    inv_orig, _ = li.select_latent_inverses(codes, maps, missing_state=3, tol=0.1)
    assert inv_orig == {0: 1, 1: 0, 2: 3, 3: 2}

    perm = [2, 0, 3, 1]  # new_action i corresponds to old_action perm[i]
    inv_old = {old: new for new, old in enumerate(perm)}
    perm_maps = maps[perm]
    inv_perm, _ = li.select_latent_inverses(codes, perm_maps, missing_state=3, tol=0.1)

    for new_a, old_a in enumerate(perm):
        assert inv_perm[new_a] == inv_old[inv_orig[old_a]]


def test_ambiguous_and_missing_abstention():
    codes, maps = _make_clean_codes_and_maps()

    # Case 1: Forward transition only touches missing_state (3) -> abstain.
    maps_missing = maps.copy()
    maps_missing[0] = 0.0
    maps_missing[0, 0, 3] = 1.0  # 0 -> 3 (missing)
    inv_m, rec_m = li.select_latent_inverses(codes, maps_missing, missing_state=3, tol=0.1)
    assert inv_m[0] is None
    assert rec_m[0]["reason"] == "no_forward_match"
    # Action 1 maps 1 -> 0, whose reverse (0 -> 1) was removed.
    assert inv_m[1] is None
    assert rec_m[1]["reason"] == "no_reverse_match"

    # Case 2: Ambiguous forward match (action 0 maps both 0 -> 1 and 1 -> 2).
    maps_amb_fwd = maps.copy()
    maps_amb_fwd[0, 1, 2] = 1.0
    inv_af, rec_af = li.select_latent_inverses(codes, maps_amb_fwd, missing_state=3, tol=0.1)
    assert inv_af[0] is None
    assert rec_af[0]["reason"] == "ambiguous_forward_match"

    # Case 3: Ambiguous reverse match (two actions b != 0 both map 1 -> 0).
    maps_amb_rev = np.concatenate([maps, maps[1:2]], axis=0)
    inv_ar, rec_ar = li.select_latent_inverses(codes, maps_amb_rev, missing_state=3, tol=0.1)
    assert inv_ar[0] is None
    assert rec_ar[0]["reason"] == "ambiguous_reverse_match"


def test_spy_read_sequence_and_costs():
    class _SpyRaw:
        words = ["France", "Paris", "Germany", "Berlin"]

        def __init__(self, table):
            self.table = table
            self.calls = []

        def lookup(self, action, word):
            self.calls.append((int(action), word))
            return self.table.get((int(action), word))

    table = {
        (0, "France"): "Berlin",   # corrupted
        (1, "Paris"): "France",    # valid reverse
        (0, "Germany"): "Berlin",  # clean
        (1, "Berlin"): "Germany",  # clean
    }
    raw = _SpyRaw(table)
    guard = li.LatentInverseGuardLookup(raw, {0: 1, 1: 0, 2: None})

    # 1. No inverse chosen -> abstain immediately with zero raw reads.
    assert guard.lookup(2, "France") is None
    assert raw.calls == []
    assert guard.abstain_no_inverse == 1

    # 2. Reciprocal accept: exactly 2 raw reads (0, Germany) and (1, Berlin).
    raw.calls.clear()
    assert guard.lookup(0, "Germany") == "Berlin"
    assert raw.calls == [(0, "Germany"), (1, "Berlin")]
    assert guard.reciprocal_accepts == 1

    # 3. Witness accept reusing z: Paris -1-> France, France -0-> Berlin (reused z),
    #    Berlin -1-> Germany, Germany -0-> Berlin. Exactly 4 raw reads!
    raw.calls.clear()
    assert guard.lookup(1, "Paris") == "France"
    assert raw.calls == [
        (1, "Paris"),
        (0, "France"),
        (1, "Berlin"),
        (0, "Germany"),
    ]
    assert guard.witness_accepts == 1

    # 4. Corrupted forward edge fails witness (w == y == Berlin): 3 raw reads.
    raw.calls.clear()
    assert guard.lookup(0, "France") is None
    assert raw.calls == [
        (0, "France"),
        (1, "Berlin"),
        (0, "Germany"),
    ]
    assert guard.rejections == 2  # includes the no-inverse abstain


def test_saved_report_audit_and_reconstruction():
    json_path = ROOT / "notes/results/latent-inverse.json"
    md_path = ROOT / "notes/results/latent-inverse.md"
    j83_path = ROOT / "notes/results/inverse-witness.json"
    assert json_path.exists()
    assert md_path.exists()
    assert j83_path.exists()
    assert json_path.stat().st_size < 1_000_000

    data = json.loads(json_path.read_text())
    j83 = json.loads(j83_path.read_text())
    assert data["seed"] == 23
    assert data["visual_seed"] == 25
    assert data["depth"] == 2
    assert data["teacher"] == "off"
    assert data["external_store"] == "off"

    cases = data["cases"]
    assert len(cases) == 1200
    seen = set()
    counts = {
        c: {"total": 0, "correct": 0, "abstain": 0, "silent_wrong": 0, "incorrect_facts": 0}
        for c in ("clean", "affected", "inverse", "independent")
    }
    total_segs = 0
    total_bad = 0
    new_by_id = {}
    for _qid, t_idx, src, dst, e_code, cat, outcome, nseg, bad_facts in cases:
        ident = (t_idx, src, dst, e_code)
        seen.add(ident)
        new_by_id[ident] = outcome
        c_edge = None if e_code == -1 else tuple(data["edge_codes"][e_code])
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

    # Full unique Cartesian coverage: 40*6 clean + 40*4*6 corrupted = 1200
    assert seen == {
        (i, a, b, m) for i in range(40) for a in range(3) for b in range(3)
        if a != b for m in range(-1, 4)
    }
    assert counts == data["latent_inverse"]["summary"]
    assert total_segs == data["latent_inverse"]["segments_emitted"] == data["latent_inverse"]["visuals_rendered"]
    assert total_bad == data["latent_inverse"]["incorrect_emitted_facts"]

    # Independent paired comparison against J83 cases
    old_by_id = {(r[1], r[2], r[3], r[4]): r[6] for r in j83["cases"]}
    assert set(old_by_id) == set(new_by_id)
    matches = sum(1 for k, v in new_by_id.items() if old_by_id[k] == v)
    mismatches = len(new_by_id) - matches
    assert matches == data["paired_vs_j83"]["exact_outcome_matches"]
    assert mismatches == data["paired_vs_j83"]["outcome_mismatches"]

    j83_reads = int(j83["witness"]["raw_read_calls_incl_probes"])
    new_reads = int(data["latent_inverse"]["raw_read_calls_incl_probes"])
    correct_total = sum(b["correct"] for b in counts.values())
    wrong_total = sum(b["silent_wrong"] for b in counts.values())
    rebuilt_gates = dict(
        clean_240_exact=counts["clean"]["correct"] == 240 and counts["clean"]["abstain"] == 0,
        affected_320_abstain=counts["affected"]["abstain"] == 320 and counts["affected"]["silent_wrong"] == 0,
        independent_320_correct=counts["independent"]["correct"] == 320 and counts["independent"]["abstain"] == 0,
        inverse_320_correct=counts["inverse"]["correct"] == 320 and counts["inverse"]["abstain"] == 0,
        total_880_correct=correct_total == 880,
        reproduces_all_j83_outcomes=mismatches == 0,
        no_wrong_final=wrong_total == 0,
        no_incorrect_emitted_fact=total_bad == 0,
        raw_reads_le_70pct_j83=new_reads <= int(0.7 * j83_reads),
        visual_coverage_complete=bool(data["latent_inverse"]["visual_ids_match_text_ids"]),
    )
    rebuilt_gates["passed"] = all(rebuilt_gates.values())
    assert rebuilt_gates == data["gates"]

    md_text = md_path.read_text()
    assert "/home/" not in md_text
    assert "/run/media/" not in md_text

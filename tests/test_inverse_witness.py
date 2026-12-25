"""Unit tests for J83 inverse-witness guard experiment."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments import inverse_witness as iw
from experiments import live_expression as le
from experiments import local_conflict as lc
from jepa_play import expression as expr

ROOT = Path(__file__).resolve().parents[1]


def test_corruption_and_inverse_witness_wiring():
    class _StubFamiliar:
        words = ["France", "Paris", "French", "Germany", "Berlin"]

        def lookup(self, action, word):
            table = {
                (0, "France"): "Paris",
                (1, "Paris"): "France",
                (2, "France"): "French",
                (3, "French"): "France",
                (0, "Germany"): "Berlin",
                (1, "Berlin"): "Germany",
            }
            return table.get((int(action), word))

    class _StubNavigator:
        codes = np.eye(4, 8, dtype=np.float32)
        maps = np.broadcast_to(np.eye(8, dtype=np.float32), (4, 8, 8)).copy()

    base = _StubFamiliar()
    unique_sigs = [(0, 2), (1,), (3,)]
    stub_sys = le.LiveSystem(
        navigator=_StubNavigator(),
        missing_state=3,
        local_familiar=base,
        local_vocab=set(base.words),
        estimate_local=lambda _w: 0,
        perm=np.arange(4),
        renderer=expr.LatentVisualRenderer(latent_dim=8, size=16, seed=25),
    )

    corrupted = lc.CorruptedLocalLookup(base, (0, "France"), "Berlin")
    witness_sys, guard, sig_probes = iw.make_witness_system(stub_sys, unique_sigs, corrupted)

    # Corrupted forward edge France -0-> Berlin fails reciprocity and witness (w == y == Berlin).
    assert witness_sys.local_familiar.lookup(0, "France") is None
    assert corrupted.corrupted_hits == 1
    assert guard.rejections == 1

    # Valid reverse edge Paris -1-> France fails reciprocity, passes inverse witness:
    # b=0 != 1: France -0-> Berlin, Berlin -1-> Germany, Germany -0-> Berlin (all 4 distinct).
    assert witness_sys.local_familiar.lookup(1, "Paris") == "France"
    assert guard.witness_accepts == 1

    # Reciprocal edges still pass directly.
    assert witness_sys.local_familiar.lookup(0, "Germany") == "Berlin"
    assert witness_sys.local_familiar.lookup(1, "Berlin") == "Germany"
    assert witness_sys.local_familiar.lookup(2, "France") == "French"
    assert guard.reciprocal_accepts == 3

    # Estimator uses the same guarded lookup: Paris is now identified as state 1 via action 1.
    assert witness_sys.estimate_local("France") == 0
    assert witness_sys.estimate_local("Paris") == 1
    assert sig_probes["calls"] == 2


def test_witness_rejects_repeated_nodes():
    # x=A, y=B, a=0, b=1 (no reciprocal from B to A).
    # Case 1: w == y (B -1-> C, C -0-> B) must be rejected.
    class _WEqualsY:
        words = ["A", "B", "C"]

        def lookup(self, action, word):
            return {
                (0, "A"): "B",
                (1, "B"): "C",
                (0, "C"): "B",
            }.get((int(action), word))

    g1 = iw.InverseWitnessGuardLookup(_WEqualsY(), 2)
    assert g1.lookup(0, "A") is None
    assert g1.rejections == 1
    assert g1.witness_accepts == 0

    # Case 2: w == x (B -1-> C, C -0-> A, A -1-> C) must be rejected.
    class _WEqualsX:
        words = ["A", "B", "C"]

        def lookup(self, action, word):
            return {
                (0, "A"): "B",
                (1, "B"): "C",
                (0, "C"): "A",
                (1, "A"): "C",
            }.get((int(action), word))

    g2 = iw.InverseWitnessGuardLookup(_WEqualsX(), 2)
    assert g2.lookup(0, "A") is None
    assert g2.rejections == 1
    assert g2.witness_accepts == 0


def test_saved_report_audit_and_reconstruction():
    json_path = ROOT / "notes/results/inverse-witness.json"
    md_path = ROOT / "notes/results/inverse-witness.md"
    j82_path = ROOT / "notes/results/local-conflict.json"
    assert json_path.exists()
    assert md_path.exists()
    assert j82_path.exists()
    assert json_path.stat().st_size < 1_000_000

    data = json.loads(json_path.read_text())
    j82 = json.loads(j82_path.read_text())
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
    assert counts == data["witness"]["summary"]
    assert total_segs == data["witness"]["segments_emitted"] == data["witness"]["visuals_rendered"]
    assert total_bad == data["witness"]["incorrect_emitted_facts"]

    # Independent paired comparison against J82 guarded cases
    old_by_id = {(r[1], r[2], r[3], r[4]): r[6] for r in j82["guarded_cases"]}
    assert set(old_by_id) == set(new_by_id)
    a2c = sum(1 for k, v in new_by_id.items() if old_by_id[k] == "abstain" and v == "correct")
    reg = sum(
        1 for k, v in new_by_id.items()
        if (old_by_id[k] == "correct" and v != "correct")
        or (old_by_id[k] == "abstain" and v == "silent_wrong")
    )
    assert a2c == data["paired_vs_j82"]["abstain_to_correct"]
    assert reg == data["paired_vs_j82"]["regressions"]

    wrong_total = sum(b["silent_wrong"] for b in counts.values())
    rebuilt_gates = dict(
        clean_240_exact=counts["clean"]["correct"] == 240 and counts["clean"]["abstain"] == 0,
        affected_320_abstain=counts["affected"]["abstain"] == 320 and counts["affected"]["silent_wrong"] == 0,
        independent_320_correct=counts["independent"]["correct"] == 320 and counts["independent"]["abstain"] == 0,
        inverse_320_correct=counts["inverse"]["correct"] == 320 and counts["inverse"]["abstain"] == 0,
        exactly_320_abstain_to_correct_no_regressions=a2c == 320 and reg == 0,
        no_wrong_final=wrong_total == 0,
        no_incorrect_emitted_fact=total_bad == 0,
        visual_coverage_complete=bool(data["witness"]["visual_ids_match_text_ids"]),
    )
    rebuilt_gates["passed"] = all(rebuilt_gates.values())
    assert rebuilt_gates == data["gates"]

    md_text = md_path.read_text()
    assert "/home/" not in md_text
    assert "/run/media/" not in md_text

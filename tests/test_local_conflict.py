"""Unit tests for J82 local conflict reciprocal-guard experiment."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments import live_expression as le
from experiments import local_conflict as lc
from jepa_play import expression as expr

ROOT = Path(__file__).resolve().parents[1]


def test_gold_categories_and_cartesian_counts():
    counts = {"affected": 0, "inverse": 0, "independent": 0}
    for c_edge in lc.ADJ_EDGES:
        for src, dst in lc.PAIRS_6:
            counts[lc.gold_category(src, dst, c_edge)] += 1
    assert counts == {"affected": 8, "inverse": 8, "independent": 8}
    assert counts["affected"] * 40 == 320
    assert counts["inverse"] * 40 == 320
    assert counts["independent"] * 40 == 320
    for src, dst in lc.PAIRS_6:
        assert lc.gold_category(src, dst, None) == "clean"
    # Specific checks for corrupted edge (0, 1)
    assert lc.gold_category(0, 1, (0, 1)) == "affected"
    assert lc.gold_category(2, 1, (0, 1)) == "affected"
    assert lc.gold_category(1, 0, (0, 1)) == "inverse"
    assert lc.gold_category(1, 2, (0, 1)) == "inverse"
    assert lc.gold_category(0, 2, (0, 1)) == "independent"
    assert lc.gold_category(2, 0, (0, 1)) == "independent"


def test_corruption_and_reciprocal_guard_wiring():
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
    guarded_sys, guard, sig_probes = lc.make_arm_system(
        stub_sys, unique_sigs, corrupted, guarded=True
    )
    # Corrupted forward edge France -> Berlin is rejected (Berlin maps back to Germany, not France).
    assert guarded_sys.local_familiar.lookup(0, "France") is None
    assert corrupted.corrupted_hits == 1
    # Reverse edge Paris -> France is ALSO rejected because France no longer returns Paris.
    assert guarded_sys.local_familiar.lookup(1, "Paris") is None
    # Unrelated reciprocal edge Germany <-> Berlin still works.
    assert guarded_sys.local_familiar.lookup(0, "Germany") == "Berlin"
    assert guarded_sys.local_familiar.lookup(1, "Berlin") == "Germany"
    # Unaffected edge France -> French still works.
    assert guarded_sys.local_familiar.lookup(2, "France") == "French"
    # Estimator probes the same guarded lookup: action 2 alone uniquely identifies state 0.
    assert guarded_sys.estimate_local("France") == 0
    assert sig_probes["calls"] == 1
    assert guarded_sys.estimate_local("Paris") is None
    assert guard.reciprocal_rejections >= 2


def test_saved_report_audit_and_reconstruction():
    json_path = ROOT / "notes/results/local-conflict.json"
    md_path = ROOT / "notes/results/local-conflict.md"
    assert json_path.exists()
    assert md_path.exists()
    assert json_path.stat().st_size < 1_000_000

    data = json.loads(json_path.read_text())
    assert data["seed"] == 23
    assert data["visual_seed"] == 25
    assert data["depth"] == 2
    assert data["teacher"] == "off"
    assert data["external_store"] == "off"

    rebuilt = {}
    for arm_name, cases_key in (("unguarded", "unguarded_cases"), ("guarded", "guarded_cases")):
        cases = data[cases_key]
        assert len(cases) == 1200
        seen = set()
        counts = {
            c: {"total": 0, "correct": 0, "abstain": 0, "silent_wrong": 0, "incorrect_facts": 0}
            for c in lc.CATEGORIES
        }
        total_segs = 0
        total_bad = 0
        for _qid, t_idx, src, dst, e_code, cat, outcome, nseg, bad_facts in cases:
            seen.add((t_idx, src, dst, e_code))
            c_edge = None if e_code == -1 else tuple(data["edge_codes"][e_code])
            path = [src, dst] if 0 in (src, dst) else [src, 0, dst]
            steps = list(zip(path, path[1:]))
            expected = ("clean" if c_edge is None else "affected" if c_edge in steps
                        else "inverse" if c_edge[::-1] in steps else "independent")
            assert expected == cat
            counts[cat]["total"] += 1
            counts[cat][outcome] += 1
            counts[cat]["incorrect_facts"] += bad_facts
            total_segs += nseg
            total_bad += bad_facts
        # Full unique Cartesian coverage: 40*6 clean + 40*4*6 corrupted = 1200
        assert seen == {(i, a, b, m) for i in range(40) for a in range(3)
                        for b in range(3) if a != b for m in range(-1, 4)}
        assert counts == data[arm_name]["summary"]
        assert total_segs == data[arm_name]["segments_emitted"] == data[arm_name]["visuals_rendered"]
        assert total_bad == data[arm_name]["incorrect_emitted_facts"]
        rebuilt[arm_name] = counts

    g = rebuilt["guarded"]
    wrong = {arm: sum(b["silent_wrong"] for b in counts.values())
             for arm, counts in rebuilt.items()}
    delta = wrong["unguarded"] - wrong["guarded"]
    assert delta == data["wrong_finals_prevented"]
    rebuilt_gates = dict(
        guarded_clean_240_exact=g["clean"]["correct"] == 240,
        guarded_affected_all_abstain=g["affected"]["abstain"] == 320,
        guarded_independent_320_correct=g["independent"]["correct"] == 320,
        guarded_no_wrong_final=wrong["guarded"] == 0,
        guarded_no_incorrect_emitted_fact=not any(b["incorrect_facts"] for b in g.values()),
        fewer_wrong_finals_ge_240=delta >= 240,
        visual_coverage_complete_both_arms=all(data[a]["visual_ids_match_text_ids"] for a in rebuilt),
    )
    rebuilt_gates["passed"] = all(rebuilt_gates.values())
    assert rebuilt_gates == data["gates"]

    md_text = md_path.read_text()
    assert "/home/" not in md_text
    assert "/run/media/" not in md_text

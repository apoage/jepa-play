"""Tests for experiments.pair_control."""
import json
from pathlib import Path

import numpy as np

from experiments import anonymous_axis, pair_control
from tools.ro02_harvest import cues

ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = ROOT / "notes/results/pair-control.json"
J73_PATH = ROOT / "notes/results/neutral-anchors.json"


def _synthetic_vecs(training, eval_groups, zero_eval=False):
    vecs = {}
    for g in training:
        cty, cap, _, oth = g
        vecs[cues.prompt(cty, cap, "association")] = np.array([1.0, 0.0], dtype=np.float32)
        vecs[cues.prompt(cty, oth, "association")] = np.array([-1.0, 0.0], dtype=np.float32)
    for g in eval_groups:
        cty, cap, _, oth = g
        if zero_eval:
            vecs[cues.prompt(cty, cap, "association")] = np.array([0.0, 0.0], dtype=np.float32)
            vecs[cues.prompt(cty, oth, "association")] = np.array([0.0, 0.0], dtype=np.float32)
        else:
            vecs[cues.prompt(cty, cap, "association")] = np.array([1.0, 0.0], dtype=np.float32)
            vecs[cues.prompt(cty, oth, "association")] = np.array([-1.0, 0.0], dtype=np.float32)
    return vecs


def test_every_vector_once_and_disjoint_regrouping():
    training = [("A", "CapA", "adj", "OthA"), ("B", "CapB", "adj", "OthB"), ("C", "CapC", "adj", "OthC")]
    unordered = anonymous_axis.build_unordered_pairs(training, seed=71)
    n = len(unordered)
    left = [c for c, _, _, _ in unordered]
    right = [c for c, _, _, _ in unordered]
    for shift in range(n):
        idx_right = [(i + shift) % n for i in range(n)]
        # Every right vector index used exactly once.
        assert sorted(idx_right) == list(range(n))
        matched = sum(left[i] == right[idx_right[i]] for i in range(n))
        if shift == 0:
            assert matched == n
        else:
            assert matched == 0


def test_unchanged_orientation_anchors_and_ties():
    training = [("A", "CapA", "adj", "OthA"), ("B", "CapB", "adj", "OthB"), ("C", "CapC", "adj", "OthC")]
    eval_groups = [("D", "CapD", "adj", "OthD"), ("E", "CapE", "adj", "OthE")]
    vecs = _synthetic_vecs(training, eval_groups, zero_eval=True)
    res = pair_control.evaluate(vecs, training, eval_groups, seed=71)

    assert res["n_shifts"] == 3
    assert res["n_anchors"] == 3
    assert res["n_eval_pairs"] == 2
    assert res["total_observations"] == 6
    assert res["shift_matched_pairs"] == [3, 0, 0]
    for s in range(3):
        assert res["shift_totals"][s] == 0
        assert res["shift_per_anchor_counts"][s] == [0, 0, 0]
        assert all(row == "--" for row in res["shift_picks"][s])


def test_saved_report_reconstruction_and_gates():
    assert RESULTS_PATH.stat().st_size < 1_000_000
    report = json.loads(RESULTS_PATH.read_text())
    j73 = json.loads(J73_PATH.read_text())

    assert report["seed"] == 71
    assert report["goal_rule"] == "none"
    assert report["deterministic"] is True
    assert report["planning"] is False
    assert report["cue"] == "association_only"
    assert report["disjoint_full_names"] is True
    assert report["export_file_sha256"] == j73["export_file_sha256"]

    assert report["n_shifts"] == 40
    assert report["n_anchors"] == 40
    assert report["n_eval_pairs"] == 46
    assert report["total_observations"] == 1840

    # Shift 0 matches all 40 pairs; shifts 1..39 match 0 pairs.
    assert report["shift_matched_pairs"][0] == 40
    assert all(m == 0 for m in report["shift_matched_pairs"][1:])

    # Full coverage and count reconstruction from pick strings.
    cap_idx = [e["capital_idx"] for e in report["eval_pairs"]]
    assert len(cap_idx) == 46
    reconstructed_totals = []
    for s in range(40):
        rows = report["shift_picks"][s]
        assert len(rows) == 40
        anchor_counts = []
        for a in range(40):
            row = rows[a]
            assert len(row) == 46
            assert set(row) <= {"0", "1", "-"}
            cnt = sum(1 for e in range(46) if row[e] == str(cap_idx[e]))
            anchor_counts.append(cnt)
        assert anchor_counts == report["shift_per_anchor_counts"][s]
        total = sum(anchor_counts)
        assert total == report["shift_totals"][s]
        reconstructed_totals.append(total)

    # Shift 0 matches J73 primary picks identically.
    j73_strings = pair_control._picks_matrix_to_strings(j73["picks"]["primary"])
    assert report["shift_picks"][0] == j73_strings
    assert report["shift_totals"][0] == j73["totals"]["primary"]

    # Broken stats and gates.
    s0 = reconstructed_totals[0]
    broken = reconstructed_totals[1:]
    assert len(broken) == 39
    mean_broken = float(np.mean(broken))
    assert report["broken_stats"]["count"] == 39
    assert report["broken_stats"]["min"] == min(broken)
    assert report["broken_stats"]["max"] == max(broken)
    assert np.isclose(report["broken_stats"]["mean"], mean_broken)
    assert np.isclose(report["broken_stats"]["median"], float(np.median(broken)))
    strictly_beats = sum(s0 > t for t in broken)
    assert report["broken_stats"]["shift0_strictly_beats"] == strictly_beats

    expected_checks = {
        "matches_j73_picks": report["shift_picks"][0] == j73_strings,
        "exceeds_broken_mean_by_80": (s0 - mean_broken) >= 80.0,
        "strictly_beats_at_least_36_of_39": strictly_beats >= 36,
    }
    assert report["gates"]["checks"] == expected_checks
    assert report["gates"]["passed"] == all(expected_checks.values())

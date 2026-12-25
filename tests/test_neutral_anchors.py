"""Tests for experiments.neutral_anchors."""
import json
from pathlib import Path

import numpy as np

from experiments import neutral_anchors
from tools.ro02_harvest import cues

ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = ROOT / "notes/results/neutral-anchors.json"
J72_PATH = ROOT / "notes/results/anchor-sweep.json"


def _make_assoc_only_vecs(training, eval_groups, zero_assoc=False):
    vecs = {}
    for g in training + eval_groups:
        cty, cap, _, oth = g
        if zero_assoc:
            vecs[cues.prompt(cty, cap, "association")] = np.array([0.0, 1.0], dtype=np.float32)
            vecs[cues.prompt(cty, oth, "association")] = np.array([0.0, 1.0], dtype=np.float32)
        else:
            vecs[cues.prompt(cty, cap, "association")] = np.array([1.0, 0.0], dtype=np.float32)
            vecs[cues.prompt(cty, oth, "association")] = np.array([-1.0, 0.0], dtype=np.float32)
    return vecs


def test_association_only_inputs_and_orientation_independence():
    training = [("A", "CapA", "adj", "OthA"), ("B", "CapB", "adj", "OthB")]
    eval_groups = [("C", "CapC", "adj", "OthC"), ("D", "CapD", "adj", "OthD")]
    lengths = {w: 1 for g in training + eval_groups for w in g}

    # No capital cue keys exist in vecs at all.
    vecs = _make_assoc_only_vecs(training, eval_groups)
    res0 = neutral_anchors.evaluate(vecs, lengths, training, eval_groups, seed=71)
    assert res0["totals"]["primary"] == 4
    assert res0["totals"]["single_anchor"] == 4

    # Swapping one training anchor's labels in eval-independent way must not
    # affect the other anchor's row.
    vecs_flip = dict(vecs)
    vecs_flip[cues.prompt("A", "CapA", "association")] = np.array([-1.0, 0.0], dtype=np.float32)
    vecs_flip[cues.prompt("A", "OthA", "association")] = np.array([1.0, 0.0], dtype=np.float32)
    res1 = neutral_anchors.evaluate(vecs_flip, lengths, training, eval_groups, seed=71)

    # Anchor B (index 1) should be completely unchanged.
    assert res1["picks"]["primary"][1] == res0["picks"]["primary"][1]
    assert res1["picks"]["single_anchor"][1] == res0["picks"]["single_anchor"][1]
    assert res1["margins"]["primary"][1] == res0["margins"]["primary"][1]
    assert res1["margins"]["single_anchor"][1] == res0["margins"]["single_anchor"][1]
    # Anchor A (index 0) flips its orientation.
    assert res1["anchors"][0]["neutral_flipped"] != res0["anchors"][0]["neutral_flipped"]


def test_strict_ties_fail_on_zero_projection():
    training = [("A", "CapA", "adj", "OthA"), ("B", "CapB", "adj", "OthB")]
    eval_groups = [("C", "CapC", "adj", "OthC"), ("D", "CapD", "adj", "OthD")]
    lengths = {w: 1 for g in training + eval_groups for w in g}

    vecs = _make_assoc_only_vecs(training, eval_groups, zero_assoc=True)
    res = neutral_anchors.evaluate(vecs, lengths, training, eval_groups, seed=71)

    assert res["n_anchors"] == 2
    assert res["n_eval_pairs"] == 2
    assert res["total_observations"] == 4
    assert res["sign_consistency"]["neutral"]["zero_projection"] == 2
    for arm in neutral_anchors.ARMS:
        assert res["totals"][arm] == 0
        assert all(p == -1 for row in res["picks"][arm] for p in row)


def test_saved_report_independent_reconstruction_and_j72_match():
    assert RESULTS_PATH.stat().st_size < 1_000_000
    report = json.loads(RESULTS_PATH.read_text())
    j72 = json.loads(J72_PATH.read_text())

    assert report["seed"] == 71
    assert report["goal_rule"] == "none"
    assert report["deterministic"] is True
    assert report["planning"] is False
    assert report["cue"] == "association_only"
    assert report["disjoint_full_names"] is True
    assert report["n_anchors"] == 40
    assert report["n_eval_pairs"] == 46
    assert report["total_observations"] == 1840
    assert report["exact_lookup"] == {"hits": 0, "total": 46}
    assert report["export_file_sha256"] == j72["export_file_sha256"]

    # Coverage check
    cap_idx = [e["capital_idx"] for e in report["eval_pairs"]]
    assert len(cap_idx) == 46
    correct = {}
    for arm in neutral_anchors.ARMS:
        picks_mat = report["picks"][arm]
        margins_mat = report["margins"][arm]
        assert len(picks_mat) == 40 and len(margins_mat) == 40
        assert all(len(r) == 46 for r in picks_mat)
        assert all(len(r) == 46 for r in margins_mat)
        c = np.array([[picks_mat[a][e] == cap_idx[e] for e in range(46)] for a in range(40)], dtype=bool)
        correct[arm] = c
        assert report["totals"][arm] == int(c.sum())
        counts = c.sum(axis=1)
        assert report["per_anchor_stats"][arm] == {
            "min": int(counts.min()),
            "median": float(np.median(counts)),
            "max": int(counts.max()),
        }

    # Exact match with J72 neutral picks and total
    assert report["picks"]["primary"] == j72["picks"]["neutral"]
    assert report["totals"]["primary"] == j72["totals"]["neutral"]

    # Paired gains/losses and anchor comparisons
    prim = correct["primary"]
    ctrl = correct["single_anchor"]
    prim_counts = prim.sum(axis=1)
    ctrl_counts = ctrl.sum(axis=1)
    gains = int((prim & ~ctrl).sum())
    losses = int((ctrl & ~prim).sum())
    assert report["paired_primary_vs"]["single_anchor"] == {"gains": gains, "losses": losses, "net": gains - losses}
    assert report["anchor_comparisons"]["single_anchor"] == {
        "improving": int((prim_counts > ctrl_counts).sum()),
        "tied": int((prim_counts == ctrl_counts).sum()),
        "regressing": int((prim_counts < ctrl_counts).sum()),
    }

    # Gates
    expected_checks = {
        "matches_j72_neutral_picks": report["picks"]["primary"] == j72["picks"]["neutral"],
        "beats_single_by_80": (gains - losses) >= 80,
        "improves_on_at_least_24_anchors": int((prim_counts > ctrl_counts).sum()) >= 24,
    }
    assert report["gates"]["checks"] == expected_checks
    assert report["gates"]["passed"] == all(expected_checks.values())

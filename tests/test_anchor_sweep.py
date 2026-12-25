"""Tests for experiments.anchor_sweep."""
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from experiments import anchor_sweep

ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = ROOT / "notes/results/anchor-sweep.json"
J71_PATH = ROOT / "notes/results/anonymous-axis.json"


def test_unoriented_axis_row_permutation_and_side_flips():
    rng = np.random.default_rng(0)
    axis = np.array([1.0, 0.2, -0.3, 0.1], dtype=np.float32)
    axis /= np.linalg.norm(axis)

    n = 12
    diffs = np.outer(rng.normal(2.0, 0.2, size=n), axis) + rng.normal(0.0, 0.05, size=(n, 4))
    left = diffs / 2.0
    right = -diffs / 2.0

    d0, ev0 = anchor_sweep.fit_unoriented_axis(left, right)

    perm = rng.permutation(n)
    flips = rng.integers(0, 2, size=n).astype(bool)
    left_p = np.where(flips[:, None], right, left)[perm]
    right_p = np.where(flips[:, None], left, right)[perm]
    d1, ev1 = anchor_sweep.fit_unoriented_axis(left_p, right_p)

    assert np.isclose(ev0, ev1, atol=1e-5)
    assert np.isclose(abs(float(jnp.dot(d0, d1))), 1.0, atol=1e-5)


def test_orient_axis_zero_projection_and_flip():
    raw_dir = jnp.array([1.0, 0.0], dtype=jnp.float32)
    pos = jnp.array([0.0, 1.0], dtype=jnp.float32)
    neg = jnp.array([0.0, -1.0], dtype=jnp.float32)

    d_zero, flipped, is_zero, margin = anchor_sweep.orient_axis(raw_dir, pos, neg)
    assert is_zero is True
    assert flipped is False
    assert margin == 0.0
    assert jnp.all(d_zero == 0.0)

    d_neg, flipped, is_zero, margin = anchor_sweep.orient_axis(raw_dir, jnp.array([-2.0, 0.0]), jnp.array([0.0, 0.0]))
    assert is_zero is False
    assert flipped is True
    assert np.isclose(margin, 2.0)
    assert np.allclose(d_neg, -raw_dir)


def test_strict_ties_fail_on_zero_projection():
    from tools.ro02_harvest import cues

    training = [("A", "CapA", "adj", "OthA"), ("B", "CapB", "adj", "OthB")]
    eval_groups = [("C", "CapC", "adj", "OthC"), ("D", "CapD", "adj", "OthD")]

    vecs = {}
    for g in training:
        cty, cap, _, oth = g
        vecs[cues.prompt(cty, cap, "capital")] = np.array([1.0, 0.0], dtype=np.float32)
        vecs[cues.prompt(cty, oth, "capital")] = np.array([-1.0, 0.0], dtype=np.float32)
        # Identical vectors for association -> zero projection -> strict ties fail.
        vecs[cues.prompt(cty, cap, "association")] = np.array([0.0, 1.0], dtype=np.float32)
        vecs[cues.prompt(cty, oth, "association")] = np.array([0.0, 1.0], dtype=np.float32)
    wrong = cues.wrong_countries(eval_groups)
    for cty, cap, _, oth in eval_groups:
        for cue in ("capital", "association"):
            vecs[cues.prompt(cty, cap, cue)] = np.array([0.0, 1.0], dtype=np.float32)
            vecs[cues.prompt(cty, oth, cue)] = np.array([0.0, 1.0], dtype=np.float32)
        vecs[cues.prompt(wrong[cty], cap, "capital")] = np.array([0.0, 1.0], dtype=np.float32)
        vecs[cues.prompt(wrong[cty], oth, "capital")] = np.array([0.0, 1.0], dtype=np.float32)

    lengths = {w: 1 for g in training + eval_groups for w in g}
    res = anchor_sweep.evaluate(vecs, lengths, training, eval_groups, seed=71)

    assert res["n_anchors"] == 2
    assert res["n_eval_pairs"] == 2
    assert res["total_observations"] == 4
    assert res["sign_consistency"]["neutral"]["zero_projection"] == 2
    for arm in anchor_sweep.ARMS:
        assert res["totals"][arm] == 0
        assert all(p == -1 for row in res["picks"][arm] for p in row)


def test_saved_report_independent_reconstruction_and_j71_match():
    assert RESULTS_PATH.stat().st_size < 1_000_000
    report = json.loads(RESULTS_PATH.read_text())
    j71 = json.loads(J71_PATH.read_text())

    assert report["seed"] == 71
    assert report["goal_rule"] == "none"
    assert report["deterministic"] is True
    assert report["planning"] is False
    assert report["disjoint_full_names"] is True
    assert report["n_anchors"] == 40
    assert report["n_eval_pairs"] == 46
    assert report["total_observations"] == 1840
    assert report["exact_lookup"] == {"hits": 0, "total": 46}
    assert report["export_file_sha256"] == j71["export_file_sha256"]

    # Coverage check
    cap_idx = [e["capital_idx"] for e in report["eval_pairs"]]
    assert len(cap_idx) == 46
    correct = {}
    for arm in anchor_sweep.ARMS:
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

    # Paired gains/losses and anchor comparisons
    prim = correct["primary"]
    prim_counts = prim.sum(axis=1)
    for ctrl in anchor_sweep.CONTROLS:
        cm = correct[ctrl]
        cc = cm.sum(axis=1)
        gains = int((prim & ~cm).sum())
        losses = int((cm & ~prim).sum())
        assert report["paired_primary_vs"][ctrl] == {"gains": gains, "losses": losses, "net": gains - losses}
        assert report["anchor_comparisons"][ctrl] == {
            "improving": int((prim_counts > cc).sum()),
            "tied": int((prim_counts == cc).sum()),
            "regressing": int((prim_counts < cc).sum()),
        }

    # Gates
    totals = report["totals"]
    paired = report["paired_primary_vs"]
    expected_checks = {
        "primary_at_least_1680": totals["primary"] >= 1680,
        "beats_single_anchor_by_40": paired["single_anchor"]["net"] >= 40,
        "beats_neutral_by_120": paired["neutral"]["net"] >= 120,
        "beats_wrong_country_by_120": paired["wrong_country"]["net"] >= 120,
    }
    assert report["gates"]["checks"] == expected_checks
    assert report["gates"]["passed"] == all(expected_checks.values())

    # Australia reproduces J71
    aus = next(a for a in report["anchors"] if a["country"] == "Australia")
    assert aus["country"] == j71["anchor"]["country"]
    assert aus["capital_flipped"] == j71["anchor"]["capital_flipped"]
    assert aus["neutral_flipped"] == j71["anchor"]["neutral_flipped"]
    assert np.isclose(aus["capital_anchor_margin"], j71["anchor"]["capital_anchor_margin"], atol=1e-6)
    assert np.isclose(aus["neutral_anchor_margin"], j71["anchor"]["neutral_anchor_margin"], atol=1e-6)
    for arm in anchor_sweep.ARMS:
        assert aus["totals"][arm] == j71["totals"][arm]

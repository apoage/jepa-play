"""Tests for experiments.anonymous_axis."""
import json
from math import comb
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import anonymous_axis

ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = ROOT / "notes/results/anonymous-axis.json"


def _independent_sign_p(gains, losses):
    n = gains + losses
    if n == 0:
        return 1.0
    k = min(gains, losses)
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) * (0.5 ** n))


def test_fit_anonymous_axis_row_permutation_and_side_flips():
    rng = np.random.default_rng(0)
    axis = np.array([1.0, 0.2, -0.3, 0.1], dtype=np.float32)
    axis /= np.linalg.norm(axis)

    n = 12
    diffs = np.outer(rng.normal(2.0, 0.2, size=n), axis) + rng.normal(0.0, 0.05, size=(n, 4))
    left = diffs / 2.0
    right = -diffs / 2.0
    anc_pos = axis.copy()
    anc_neg = -axis.copy()

    d0, ev0, _, _ = anonymous_axis.fit_anonymous_axis(left, right, anc_pos, anc_neg)

    # Permute rows and flip arbitrary sides.
    perm = rng.permutation(n)
    flips = rng.integers(0, 2, size=n).astype(bool)
    left_p = np.where(flips[:, None], right, left)[perm]
    right_p = np.where(flips[:, None], left, right)[perm]
    d1, ev1, _, _ = anonymous_axis.fit_anonymous_axis(left_p, right_p, anc_pos, anc_neg)

    assert np.isclose(ev0, ev1, atol=1e-5)
    assert np.allclose(d0, d1, atol=1e-5)


def test_fit_anonymous_axis_orientation():
    left = np.array([[0.0, -1.0], [0.0, -2.0]], dtype=np.float32)
    right = np.array([[0.0, 1.0], [0.0, 2.0]], dtype=np.float32)
    # Anchor points along +y, so fit must orient to +y regardless of input order.
    anc_pos = np.array([0.0, 1.0], dtype=np.float32)
    anc_neg = np.array([0.0, -1.0], dtype=np.float32)

    d, _, _, anc_margin = anonymous_axis.fit_anonymous_axis(left, right, anc_pos, anc_neg)
    assert float(jnp.dot(d, anc_pos)) > 0.99
    assert anc_margin > 0.0


def test_strict_ties_fail():
    training = [("A", "CapA", "adj", "OthA"), ("B", "CapB", "adj", "OthB")]
    eval_groups = [("C", "CapC", "adj", "OthC"), ("D", "CapD", "adj", "OthD")]
    from tools.ro02_harvest import cues

    vecs = {}
    for g in training:
        cty, cap, _, oth = g
        vecs[cues.prompt(cty, cap, "capital")] = np.array([1.0, 0.0], dtype=np.float32)
        vecs[cues.prompt(cty, oth, "capital")] = np.array([-1.0, 0.0], dtype=np.float32)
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
    res = anonymous_axis.evaluate(vecs, lengths, training, eval_groups, seed=71)
    pred = res["predictions"][0]
    for arm in anonymous_axis.ARMS:
        assert pred["picks"][arm] is None
        assert pred["correct"][arm] is False
        assert res["totals"][arm] == 0


def test_saved_report_independent_reconstruction():
    report = json.loads(RESULTS_PATH.read_text())

    assert report["seed"] == 71
    assert report["goal_rule"] == "none"
    assert report["deterministic"] is True
    assert report["planning"] is False
    assert report["disjoint_full_names"] is True
    assert report["n_train_pairs"] == 40
    assert report["n_eval_pairs"] == 46
    assert report["n_prompts"] == 516
    assert report["exact_lookup"] == {"hits": 0, "total": 46}

    preds = report["predictions"]
    assert len(preds) == 46
    for p in preds:
        assert p["candidates"] == sorted([p["capital"], p["other"]])
        c0, c1 = p["candidates"]
        for arm in anonymous_axis.ARMS:
            s0, s1 = p["scores"][c0][arm], p["scores"][c1][arm]
            pick = c0 if s0 > s1 else (c1 if s1 > s0 else None)
            assert p["picks"][arm] == pick
            assert p["correct"][arm] == (pick == p["capital"])
            assert np.isclose(p["margins"][arm], p["scores"][p["capital"]][arm] - p["scores"][p["other"]][arm])

    totals = {arm: sum(p["correct"][arm] for p in preds) for arm in anonymous_axis.ARMS}
    assert report["totals"] == totals

    for ctrl in anonymous_axis.CONTROLS:
        gains = sum(p["correct"]["primary"] and not p["correct"][ctrl] for p in preds)
        losses = sum(p["correct"][ctrl] and not p["correct"]["primary"] for p in preds)
        expected = dict(
            gains=gains,
            losses=losses,
            net=gains - losses,
            discordances=gains + losses,
            sign_test_p=_independent_sign_p(gains, losses),
        )
        assert report["paired_primary_vs"][ctrl] == expected

    checks = dict(
        primary_at_least_42=totals["primary"] >= 42,
        beats_neutral_by_3=report["paired_primary_vs"]["neutral"]["net"] >= 3,
        beats_wrong_country_by_3=report["paired_primary_vs"]["wrong_country"]["net"] >= 3,
        beats_single_anchor_by_1=report["paired_primary_vs"]["single_anchor"]["net"] >= 1,
        within_2_of_supervised=report["paired_primary_vs"]["supervised"]["net"] >= -2,
    )
    assert report["gates"]["checks"] == checks
    assert report["gates"]["passed"] == all(checks.values())

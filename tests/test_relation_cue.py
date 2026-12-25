"""Tests for experiments.relation_cue."""
import inspect
import json
from math import comb
from pathlib import Path

import numpy as np
import pytest

from experiments import capital_axis, relation_cue
from tools.ro02_harvest import cues

ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = ROOT / "notes/results/relation-cue.json"
J19_PATH = ROOT / "notes/results/capital-axis.json"


def _independent_sign_p(gains, losses):
    n = gains + losses
    if n == 0:
        return 1.0
    k = min(gains, losses)
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) * (0.5 ** n))


def test_rank_pair_no_labels_tie_and_reversal():
    sig = inspect.signature(capital_axis.rank_pair)
    assert list(sig.parameters) == ["score_a", "score_b"]
    assert capital_axis.rank_pair(0.7, 0.2) == 0
    assert capital_axis.rank_pair(0.2, 0.7) == 1
    assert capital_axis.rank_pair(0.5, 0.5) == -1


def test_load_prompts_validation(tmp_path):
    p = tmp_path / "bad.npz"
    np.savez(p, names=["a", "a"], vectors=np.ones((2, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="duplicate"):
        relation_cue.load_prompts_npz(p, ["a", "b"])

    np.savez(p, names=["a", "b"], vectors=np.array([[1.0, np.nan], [0.0, 1.0]], dtype=np.float32))
    with pytest.raises(ValueError, match="nonfinite"):
        relation_cue.load_prompts_npz(p, ["a", "b"])


def test_synthetic_fixed_direction_and_tie():
    training = [("A", "CapA", "adj", "OthA"), ("B", "CapB", "adj", "OthB")]
    eval_groups = [("C", "CapC", "adj", "OthC"), ("D", "CapD", "adj", "OthD")]
    vecs = {}
    for g in training + eval_groups:
        cty, cap, _, oth = g
        vecs[cues.prompt(cty, cap, "capital")] = np.array([1.0, 0.0], dtype=np.float32)
        vecs[cues.prompt(cty, oth, "capital")] = np.array([-1.0, 0.0], dtype=np.float32)
        vecs[cues.prompt(cty, cap, "association")] = np.array([0.0, 1.0], dtype=np.float32)
        vecs[cues.prompt(cty, oth, "association")] = np.array([0.0, 1.0], dtype=np.float32)
    wrong = cues.wrong_countries(eval_groups)
    for g in eval_groups:
        cty, cap, _, oth = g
        vecs[cues.prompt(wrong[cty], cap, "capital")] = np.array([0.0, 1.0], dtype=np.float32)
        vecs[cues.prompt(wrong[cty], oth, "capital")] = np.array([0.0, 1.0], dtype=np.float32)
    # Force a tie on D for primary.
    vecs[cues.prompt("D", "CapD", "capital")] = np.array([0.0, 1.0], dtype=np.float32)
    vecs[cues.prompt("D", "OthD", "capital")] = np.array([0.0, 1.0], dtype=np.float32)

    lengths = {w: 1 for g in training + eval_groups for w in g}
    j19 = {
        g[0]: dict(
            capital=g[1],
            other=g[3],
            picks=dict(s_only=g[3], primary=g[1]),
            correct=dict(s_only=False, primary=True),
        )
        for g in eval_groups
    }
    res = relation_cue.evaluate(vecs, lengths, training, eval_groups, j19, seed=20)
    assert res["totals"]["primary"] == 1
    assert res["totals"]["association"] == 0
    assert res["totals"]["wrong_country"] == 0
    assert res["predictions"][1]["picks"]["primary"] is None
    assert res["predictions"][1]["correct"]["primary"] is False


def test_saved_report_independent_reconstruction():
    from tools.ro02_probe.fresh import FRESH

    report = json.loads(RESULTS_PATH.read_text())
    j19 = json.loads(J19_PATH.read_text())
    j19_by_c = {p["country"]: p for p in j19["predictions"]}

    assert report["seed"] == 20
    assert report["goal_rule"] == "none"
    assert report["deterministic"] is True
    assert report["planning"] is False
    assert report["n_train_pairs"] == 40
    assert report["n_eval_pairs"] == 46
    assert report["n_prompts"] == 516

    preds = report["predictions"]
    assert len(preds) == 46
    reference = {c: (cap, other) for c, cap, _, other in map(str.split, FRESH) if other != "-"}
    assert {p["country"]: (p["capital"], p["other"]) for p in preds} == reference

    for p in preds:
        assert p["candidates"] == sorted([p["capital"], p["other"]])
        c0, c1 = p["candidates"]
        for arm in ("primary", "association", "wrong_country", "shuffled"):
            s0, s1 = p["scores"][c0][arm], p["scores"][c1][arm]
            pick = c0 if s0 > s1 else (c1 if s1 > s0 else None)
            assert p["picks"][arm] == pick
            assert p["correct"][arm] == (pick == p["capital"])
        j = j19_by_c[p["country"]]
        assert p["picks"]["j19_s_only"] == j["picks"]["s_only"]
        assert p["correct"]["j19_s_only"] == j["correct"]["s_only"]
        assert p["picks"]["j19_primary"] == j["picks"]["primary"]
        assert p["correct"]["j19_primary"] == j["correct"]["primary"]

    totals = {arm: sum(p["correct"][arm] for p in preds) for arm in relation_cue.ARMS}
    assert report["totals"] == totals
    assert totals["j19_s_only"] == 36
    assert totals["j19_primary"] == 39

    for ctrl in relation_cue.CONTROLS:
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

    wrong_s = [p for p in preds if not p["correct"]["j19_s_only"]]
    assert len(wrong_s) == 10
    fixed = sum(p["correct"]["primary"] for p in wrong_s)
    assert report["j19_s_only_wrong"] == {"correct": fixed, "total": 10}

    checks = dict(
        primary_at_least_42=totals["primary"] >= 42,
        beats_association_by_3=report["paired_primary_vs"]["association"]["net"] >= 3,
        beats_wrong_country_by_3=report["paired_primary_vs"]["wrong_country"]["net"] >= 3,
        beats_shuffled_by_3=report["paired_primary_vs"]["shuffled"]["net"] >= 3,
        beats_j19_s_only_by_3=report["paired_primary_vs"]["j19_s_only"]["net"] >= 3,
        beats_j19_primary_by_3=report["paired_primary_vs"]["j19_primary"]["net"] >= 3,
        fixes_7_of_10_j19_s_only_wrong=fixed >= 7,
    )
    assert report["gates"]["checks"] == checks
    assert report["gates"]["passed"] == all(checks.values())

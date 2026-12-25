"""Tests for experiments.capital_axis."""
import inspect
import json
from math import comb
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from experiments import capital_axis, multitoken

ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = ROOT / "notes/results/capital-axis.json"


def _independent_sign_p(gains, losses):
    n = gains + losses
    if n == 0:
        return 1.0
    k = min(gains, losses)
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) * (0.5 ** n))


def test_rank_pair_has_no_label_arg_and_handles_ties():
    sig = inspect.signature(capital_axis.rank_pair)
    assert list(sig.parameters) == ["score_a", "score_b"]
    assert capital_axis.rank_pair(1.0, 0.5) == 0
    assert capital_axis.rank_pair(0.5, 1.0) == 1
    assert capital_axis.rank_pair(0.5, 0.5) == -1
    assert capital_axis.rank_pair((-2, -5), (-2, -5)) == -1
    assert capital_axis.rank_pair((-1, -5), (-2, -1)) == 0


def test_reversal_equivariance():
    assert capital_axis.rank_pair(2.0, 1.0) == 0
    assert capital_axis.rank_pair(1.0, 2.0) == 1
    assert capital_axis.rank_pair((-1, -4), (-2, -3)) == 0
    assert capital_axis.rank_pair((-2, -3), (-1, -4)) == 1


def test_synthetic_direction_known_result():
    rng = np.random.default_rng(0)
    # 4 training pairs along +e0
    u_table = {
        "cty": np.array([0.0, 1.0, 0.0], dtype=np.float32),
        "cap": np.array([0.0, 1.0, 0.0], dtype=np.float32),
        "oth": np.array([0.0, 1.0, 0.0], dtype=np.float32),
    }
    ctx_table = {
        "cty": np.array([0.0, 0.0, 1.0], dtype=np.float32),
        "cap": np.array([1.0, 0.0, 0.0], dtype=np.float32),
        "oth": np.array([-1.0, 0.0, 0.0], dtype=np.float32),
    }
    lengths = {"cty": 1, "cap": 2, "oth": 1}
    training = [("cty", "cap", "adj", "oth")] * 4
    eval_groups = [("cty", "cap", "adj", "oth")]
    res = capital_axis.evaluate(u_table, ctx_table, lengths, training, eval_groups, seed=19)
    # S ties (both 1.0), so s_only is wrong; T strictly favors cap, so primary & t_only are right.
    assert res["totals"]["s_only"] == 0
    assert res["totals"]["t_only"] == 1
    assert res["totals"]["primary"] == 1
    assert res["totals"]["shorter"] == 0
    assert np.isclose(res["scales"]["s"], capital_axis.SCALE_FLOOR, rtol=1e-6)
    assert np.isclose(res["scales"]["t"], 2.0, atol=1e-6)
    _ = rng


def test_fit_direction_unit_norm():
    caps = jnp.array([[2.0, 0.0], [4.0, 0.0]], dtype=jnp.float32)
    oths = jnp.array([[0.0, 0.0], [0.0, 0.0]], dtype=jnp.float32)
    d = capital_axis.fit_direction(caps, oths)
    assert np.isclose(float(jnp.linalg.norm(d)), 1.0, atol=1e-6)
    np.testing.assert_allclose(np.asarray(d), [1.0, 0.0], atol=1e-6)


def test_saved_report_independent_reconstruction():
    report = json.loads(RESULTS_PATH.read_text())
    assert report["seed"] == 19
    assert report["goal_rule"] == "none"
    assert report["deterministic"] is True
    assert report["planning"] is False
    assert report["n_train_pairs"] == 40
    assert report["n_eval_pairs"] == 46
    assert report["shared_subwords"] == 7

    preds = report["predictions"]
    assert len(preds) == 46

    arm_names = ("primary", "s_only", "t_only", "shorter", "shuffled")
    for p in preds:
        # Candidates must be sorted before scoring.
        assert p["candidates"] == sorted([p["capital"], p["other"]])
        assert p["capital"] != "-" and p["other"] != "-"
        c0, c1 = p["candidates"]
        for arm in arm_names:
            s0 = p["scores"][c0][arm]
            s1 = p["scores"][c1][arm]
            if isinstance(s0, list):
                s0, s1 = tuple(s0), tuple(s1)
            if s0 > s1:
                expected_pick = c0
            elif s1 > s0:
                expected_pick = c1
            else:
                expected_pick = None
            assert p["picks"][arm] == expected_pick
            assert p["correct"][arm] == (expected_pick == p["capital"])
        assert p["equal_token_count"] == (
            p["token_counts"][p["capital"]] == p["token_counts"][p["other"]]
        )

    # Reconstruct totals and subgroup sizes.
    n_eq = sum(p["equal_token_count"] for p in preds)
    n_un = len(preds) - n_eq
    assert report["subgroups"] == {"equal_token_count": n_eq, "unequal_token_count": n_un}

    totals = {arm: sum(p["correct"][arm] for p in preds) for arm in arm_names}
    assert report["totals"] == totals
    assert totals["s_only"] == 36

    eq_totals = {
        arm: sum(p["correct"][arm] for p in preds if p["equal_token_count"])
        for arm in arm_names
    }
    un_totals = {
        arm: sum(p["correct"][arm] for p in preds if not p["equal_token_count"])
        for arm in arm_names
    }
    assert report["equal_token_totals"] == eq_totals
    assert report["unequal_token_totals"] == un_totals

    # Reconstruct paired counts and sign tests.
    for ctrl in ("s_only", "t_only", "shorter", "shuffled"):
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

    eq_preds = [p for p in preds if p["equal_token_count"]]
    eq_gains = sum(p["correct"]["primary"] and not p["correct"]["s_only"] for p in eq_preds)
    eq_losses = sum(p["correct"]["s_only"] and not p["correct"]["primary"] for p in eq_preds)
    assert report["paired_primary_vs_s_equal_tokens"] == dict(
        gains=eq_gains,
        losses=eq_losses,
        net=eq_gains - eq_losses,
        discordances=eq_gains + eq_losses,
        sign_test_p=_independent_sign_p(eq_gains, eq_losses),
    )

    # Reconstruct pass criteria.
    checks = dict(
        primary_at_least_41=totals["primary"] >= 41,
        beats_s_only_by_3=report["paired_primary_vs"]["s_only"]["net"] >= 3,
        beats_t_only_by_3=report["paired_primary_vs"]["t_only"]["net"] >= 3,
        beats_shorter_by_3=report["paired_primary_vs"]["shorter"]["net"] >= 3,
        beats_shuffled_by_3=report["paired_primary_vs"]["shuffled"]["net"] >= 3,
        beats_s_only_equal_tokens_by_2=report["paired_primary_vs_s_equal_tokens"]["net"] >= 2,
    )
    assert report["gates"]["checks"] == checks
    assert report["gates"]["passed"] == all(checks.values())


def test_pairs_and_scores_against_original_labels():
    from tools.ro02_probe.fresh import FRESH
    report = json.loads(RESULTS_PATH.read_text())
    lengths = json.loads(RESULTS_PATH.with_name("multitoken.json").read_text())["lengths"]
    reference = {c: (cap, other) for c, cap, _, other in map(str.split, FRESH) if other != "-"}
    assert {p["country"]: (p["capital"], p["other"]) for p in report["predictions"]} == reference
    for p in report["predictions"]:
        for name, scores in p["scores"].items():
            assert p["token_counts"][name] == lengths[name]
            assert scores["shorter"] == [-lengths[name], -len(name)]
            expected = scores["s_only"]/report["scales"]["s"] + scores["t_only"]/report["scales"]["t"]
            assert np.isclose(scores["primary"], expected)

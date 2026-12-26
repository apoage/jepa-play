"""CPU-only unit tests and independent replay verification for J191."""
from __future__ import annotations

import copy
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import word_resolution as j191

ROOT = Path(__file__).resolve().parent.parent
RESULTS_JSON = ROOT / "notes" / "results" / "word-resolution.json"
TWO_PI = 2.0 * np.pi


def _independent_select(sq_dists: np.ndarray, cand_order: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = sq_dists.shape[0]
    choices = np.empty(n, dtype=np.int32)
    ties = np.empty(n, dtype=bool)
    for i in range(n):
        order = cand_order[i]
        ordered = sq_dists[i, order]
        best = float(np.min(ordered))
        ties[i] = int(np.sum(ordered == best)) > 1
        choices[i] = int(order[int(np.argmin(ordered))])
    return choices, ties


def test_wrap_and_boundaries() -> None:
    n = 256
    assert j191.angle_to_bin(0.0, n) == 0
    assert j191.angle_to_bin(TWO_PI, n) == 0
    assert j191.angle_to_bin(-1e-12, n) == n - 1
    assert j191.angle_to_bin(TWO_PI - 1e-12, n) == n - 1
    assert j191.angle_to_bin(TWO_PI + 1e-12, n) == 0
    assert j191.angle_to_bin(np.pi, n) == n // 2

    lex = j191.make_lexicon(n)
    assert len(lex) == 2 * n
    for i in (0, 127, 255):
        c = j191.bin_to_center(i, n)
        assert lex[f"x_{i:03d}"] == ("x", c)
        assert lex[f"y_{i:03d}"] == ("y", c)
        assert 0.0 < c < TWO_PI

    fwd = j191.describe_state(0.01, 6.20, n, reverse=False)
    rev = j191.describe_state(0.01, 6.20, n, reverse=True)
    assert fwd != rev
    assert j191.decode_state(fwd, lex) == j191.decode_state(rev, lex)

    with pytest.raises(ValueError):
        j191.decode_state("x_000 x_001", lex)
    with pytest.raises(ValueError):
        j191.decode_state("x_000", lex)
    with pytest.raises(ValueError):
        j191.decode_state("unknown y_000", lex)


def test_input_isolation_and_counterfactual_same_bin() -> None:
    sig = inspect.signature(j191.pick_plan_from_words)
    assert list(sig.parameters.keys()) == [
        "start_desc",
        "goal_desc",
        "lexicon",
        "dynamics_fn",
        "action_strings",
        "tie_order",
    ]

    n = 64
    lex = j191.make_lexicon(n)
    width = TWO_PI / n
    # Two distinct points strictly inside the same bin for both start and goal
    s1 = (0.1 * width, 2.1 * width)
    s2 = (0.9 * width, 2.9 * width)
    g1 = (10.1 * width, 20.1 * width)
    g2 = (10.9 * width, 20.9 * width)

    sd1 = j191.describe_state(*s1, n)
    sd2 = j191.describe_state(*s2, n)
    gd1 = j191.describe_state(*g1, n)
    gd2 = j191.describe_state(*g2, n)
    assert sd1 == sd2
    assert gd1 == gd2

    acts = j191.j183.ALL_PLANS.astype(np.float64)
    order = np.arange(16, dtype=np.int32)
    c1, t1 = j191.pick_plan_from_words(sd1, gd1, lex, j191._step_angles_f64, acts, order)
    c2, t2 = j191.pick_plan_from_words(sd2, gd2, lex, j191._step_angles_f64, acts, order)
    assert (c1, t1) == (c2, t2)

    # Reverse word order gives identical decision
    sr = j191.describe_state(*s1, n, reverse=True)
    gr = j191.describe_state(*g1, n, reverse=True)
    cr, tr = j191.pick_plan_from_words(sr, gr, lex, j191._step_angles_f64, acts, order)
    assert (cr, tr) == (c1, t1)


def test_saved_results_independent_replay() -> None:
    assert RESULTS_JSON.exists(), f"Missing {RESULTS_JSON}"
    payload = json.loads(RESULTS_JSON.read_text())

    assert payload["experiment"] == "J191-word-resolution"
    assert payload["config"]["seeds"] == [205, 206, 207]
    assert len(payload["seeds"]) == 3

    tol_sq = float(payload["config"]["endpoint_tol"]) ** 2
    saved_summary = payload["summary"]

    for rec, saved_seed in zip(payload["seeds"], saved_summary["per_seed"]):
        seed = rec["seed"]
        rng = np.random.default_rng(seed * 1000 + 3)
        x, y = rng.uniform(0.0, TWO_PI, size=(2, 512, 1))
        hidden = np.repeat(np.arange(16, dtype=np.int32), 32)
        rng.shuffle(hidden)
        np.testing.assert_array_equal(hidden, rec["hidden_plans"])

        starts = np.stack([x, y])
        for shift in (3, 2, 1, 0):
            action = (2 * ((np.arange(16) >> shift) & 1) - 1).astype(np.float32)
            x, y = (
                x + 0.65 + 0.35 * np.sin(y) + 0.4 * action,
                y + 0.45 + 0.30 * np.cos(x) - 0.3 * action,
            )
        xy = np.stack([np.sin(x), np.cos(x), np.sin(y), np.cos(y)], axis=-1)
        q = np.linalg.qr(np.random.default_rng(seed * 1000 + 1).standard_normal((64, 4)))[0]
        endpoints = (xy @ q.T).astype(np.float32).astype(np.float64)
        idx = np.arange(512)
        truth = ((endpoints - endpoints[idx, hidden][:, None]) ** 2).sum(axis=-1)
        np.testing.assert_allclose(truth, rec["true_sq_dists"], rtol=0, atol=5.1e-9)

        co = np.asarray(rec["candidate_order"], dtype=np.int32)
        order_rng = np.random.default_rng(seed * 1000 + 8)
        np.testing.assert_array_equal(co, [order_rng.permutation(16) for _ in idx])
        goals = np.stack([x[idx, hidden], y[idx, hidden]])[:, :, None]
        for name in ("bins_32", "bins_64", "bins_128", "bins_256", "rolled_256"):
            width = TWO_PI / int(name.split("_")[1])
            u, v = (np.floor(starts % TWO_PI / width) + 0.5) * width
            target = (np.floor(goals % TWO_PI / width) + 0.5) * width
            if name == "rolled_256":
                target = np.roll(target, 1, axis=1)
            for shift in (3, 2, 1, 0):
                a = (2 * ((np.arange(16) >> shift) & 1) - 1).astype(float)
                u, v = (u + 0.65 + 0.35*np.sin(v) + 0.4*a,
                        v + 0.45 + 0.30*np.cos(u) - 0.3*a)
            # Squared chord distance via angular differences.
            d = (2 - 2*np.cos(np.stack([u, v]) - target)).sum(axis=0)
            choices, tied = _independent_select(d, co)
            np.testing.assert_array_equal(choices, rec["selected"][name])
            assert tied.sum() == rec["ties"][name]
        true_sq = np.asarray(rec["true_sq_dists"], dtype=np.float64)
        oracle_ch, oracle_t = _independent_select(true_sq, co)
        np.testing.assert_array_equal(oracle_ch, rec["selected"]["oracle"])
        assert int(np.sum(oracle_t)) == rec["ties"]["oracle"]

        for m in j191.METHODS:
            ch = np.asarray(rec["selected"][m], dtype=np.int32)
            succ = int(np.sum(true_sq[idx, ch] <= tol_sq))
            sm = saved_seed["methods"][m]
            assert sm["success_count"] == succ
            assert sm["miss_count"] == 512 - succ
            assert sm["hidden_top1_count"] == int(np.sum(ch == hidden))

        assert saved_seed["methods"]["oracle"]["success_count"] == 512
        assert all(rec["reverse_agreements"][f"bins_{b}"] == 512 for b in (32, 64, 128, 256))
        p_rate = saved_seed["methods"]["bins_256"]["success_rate"]
        r_rate = saved_seed["methods"]["rolled_256"]["success_rate"]
        assert p_rate == saved_seed["methods"]["bins_256"]["success_count"] / 512
        assert r_rate == saved_seed["methods"]["rolled_256"]["success_count"] / 512
        assert p_rate >= .95 and p_rate - r_rate >= .30
        assert saved_seed["gates"]["primary_ge_95"] is (p_rate >= 0.95)
        assert saved_seed["gates"]["primary_beats_rolled_30pp"] is ((p_rate - r_rate) >= 0.30)


def test_mutation_rejections() -> None:
    payload = json.loads(RESULTS_JSON.read_text())

    mut = copy.deepcopy(payload)
    mut["seeds"][0]["hidden_plans"][0] = (mut["seeds"][0]["hidden_plans"][0] + 1) % 16
    with pytest.raises(ValueError, match="unbalanced hidden plan"):
        j191.summarize_and_gate(mut)

    mut = copy.deepcopy(payload)
    del mut["seeds"][0]["selected"]["rolled_256"]
    with pytest.raises(ValueError, match="incomplete selected"):
        j191.summarize_and_gate(mut)

    mut = copy.deepcopy(payload)
    mut["seeds"][0]["ties"]["bins_256"] = -1
    with pytest.raises(ValueError, match="invalid ties"):
        j191.summarize_and_gate(mut)

    mut = copy.deepcopy(payload)
    mut["seeds"][0]["reverse_agreements"]["bins_256"] = 999
    with pytest.raises(ValueError, match="invalid reverse_agreements"):
        j191.summarize_and_gate(mut)

    mut = copy.deepcopy(payload)
    mut["seeds"][0]["true_sq_dists"][0][mut["seeds"][0]["hidden_plans"][0]] = 0.5
    with pytest.raises(ValueError, match="hidden plan must reach"):
        j191.summarize_and_gate(mut)

    mut = copy.deepcopy(payload)
    mut["config"]["primary_bins"] = 128
    with pytest.raises(ValueError, match="wrong or missing protocol"):
        j191.summarize_and_gate(mut)

    mut = copy.deepcopy(payload)
    mut["summary"]["overall_pass"] = False
    with pytest.raises(ValueError, match="inconsistent saved summary"):
        j191.summarize_and_gate(mut)


@pytest.mark.parametrize("damage", ["oracle_ties", "oracle_choices", "distinct_pairs"])
def test_reject_inconsistent_record_without_summary(damage):
    payload = json.loads(RESULTS_JSON.read_text())
    del payload["summary"]
    row = payload["seeds"][0]
    if damage == "oracle_ties":
        row["ties"]["oracle"] += 1
    elif damage == "oracle_choices":
        row["selected"]["oracle"] = row["selected"]["bins_256"].copy()
    else:
        row["pair_stats"]["bins_256"]["distinct_input_pairs"] -= 1
    with pytest.raises(ValueError, match="inconsistent deterministic replay"):
        j191.summarize_and_gate(payload)

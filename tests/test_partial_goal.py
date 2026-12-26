"""CPU unit tests for J222 partial-goal recovery (no training)."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from experiments import partial_goal as pg


def test_select_min_sq_dist_synthetic_ties() -> None:
    pred = np.array(
        [
            [[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]],  # tie between plan 1 and 2 -> choose 1
            [[2.0, 2.0], [1.0, 0.0], [0.0, 0.0]],  # plan 2 unique best, gap = 1.0
        ],
        dtype=np.float64,
    )
    obs = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
    chosen, sq, gaps = pg.select_min_sq_dist(pred, obs)
    assert chosen.tolist() == [1, 2]
    assert np.allclose(sq[0], [2.0, 0.0, 0.0])
    assert gaps.tolist() == [0.0, 1.0]


def test_isolation_from_unobserved_coordinates() -> None:
    rng = np.random.default_rng(7)
    n, p = 16, 16
    q = np.linalg.qr(rng.standard_normal((64, 4)), mode="reduced")[0].T
    pred_64 = rng.standard_normal((n, p, 64))
    goal_64 = rng.standard_normal((n, 64))

    # Perturb along a direction orthogonal to Q[0:2] (the x-only pair)
    x_cols = q[0:2].T
    delta_raw = rng.standard_normal((n, 64))
    delta_orth = delta_raw - (delta_raw @ x_cols) @ x_cols.T
    goal_64_perturbed = goal_64 + 100.0 * delta_orth

    ch1, sq1, gap1 = pg.select_min_sq_dist(pred_64 @ x_cols, goal_64 @ x_cols)
    ch2, sq2, gap2 = pg.select_min_sq_dist(pred_64 @ x_cols, goal_64_perturbed @ x_cols)
    assert np.array_equal(ch1, ch2)
    assert np.allclose(sq1, sq2, rtol=0.0, atol=1e-10)
    assert np.allclose(gap1, gap2, rtol=0.0, atol=1e-10)


def _make_synthetic_seed_record(seed: int) -> dict:
    n = pg.TEST_TOTAL
    p = pg.NUM_PLANS
    rng = np.random.default_rng(seed)
    hidden = np.repeat(np.arange(p, dtype=np.int32), pg.TEST_PER_PLAN)
    rng.shuffle(hidden)

    # Construct true_sq_dists where only hidden plan has distance 0, others have 1.0
    true_sq = np.ones((n, p), dtype=np.float64)
    true_sq[np.arange(n), hidden] = 0.0

    # Full predictions match hidden plan exactly
    full_sq = np.ones((n, p), dtype=np.float64)
    full_sq[np.arange(n), hidden] = 0.0
    full_ch = np.argmin(full_sq, axis=1).astype(np.int32)
    full_sorted = np.sort(full_sq, axis=1)
    full_gaps = full_sorted[:, 1] - full_sorted[:, 0]

    # Distinct unit-circle-like points per plan so rolled controls miss
    angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    obs_pairs = np.stack([np.sin(angles), np.cos(angles)], axis=1)
    pred_pairs = np.zeros((n, p, 2), dtype=np.float64)
    for i in range(n):
        other_angles = angles[i] + np.linspace(0.3, 2.0 * np.pi - 0.3, p)
        pred_pairs[i] = np.stack([np.sin(other_angles), np.cos(other_angles)], axis=1)
        pred_pairs[i, hidden[i]] = obs_pairs[i]
        # Place the previous row's target on a wrong plan so goal_roll reliably misses
        wrong_plan = (hidden[i] + 1) % p
        pred_pairs[i, wrong_plan] = obs_pairs[(i - 1) % n]

    def _pack(pp, op):
        ch, sq, gap = pg.select_min_sq_dist(pp, op)
        return {"choices": ch.tolist(), "sq_dists": sq.tolist(), "gaps": gap.tolist()}

    views = {}
    for v in pg.VIEWS:
        views[v] = {
            "pred_pairs": pred_pairs.tolist(),
            "obs_pairs": obs_pairs.tolist(),
            "sim_pairs": pred_pairs.tolist(),
            "observed": _pack(pred_pairs, obs_pairs),
            "goal_roll": _pack(pred_pairs, np.roll(obs_pairs, 1, axis=0)),
            "plan_roll": _pack(np.roll(pred_pairs, 1, axis=1), obs_pairs),
            "sim_ceiling": _pack(pred_pairs, obs_pairs),
        }

    fp_init = f"{seed:064x}"
    fp_final = f"{seed + 100:064x}"
    fp_avg = f"{seed + 200:064x}"
    return {
        "seed": seed,
        "train_sequences": pg.TRAIN_SEQUENCES,
        "train_plan_counts": [pg.TRAIN_PER_PLAN] * p,
        "split_check": {
            "tolerance": pg.LEAK_TOL,
            "train_frames": pg.HORIZON + 1,
            "test_plans": p,
            "test_frames": pg.HORIZON + 1,
            "min_train_test_linf": 0.01,
            "min_train_start_dup_linf": 0.01,
            "min_test_start_dup_linf": 0.01,
            "passed": True,
        },
        "planner": {
            "trainable_param_count": pg.TRAINABLE_PARAM_COUNT,
            "avg_sample_count": pg.AVG_COUNT,
            "init_fingerprint": fp_init,
            "final_fingerprint": fp_final,
            "averaged_fingerprint": fp_avg,
            "averaged_fingerprint_after_eval": fp_avg,
            "loss_first": 0.5,
            "loss_last": 0.01,
            "loss_min": 0.009,
            "loss_tail_mean": 0.01,
            "all_losses_finite": True,
        },
        "hidden_plans": hidden.tolist(),
        "true_sq_dists": true_sq.tolist(),
        "full": {"choices": full_ch.tolist(), "sq_dists": full_sq.tolist(), "gaps": full_gaps.tolist()},
        "views": views,
    }


def _make_synthetic_payload() -> dict:
    payload = {
        "experiment": pg.EXPERIMENT_NAME,
        "config": pg.protocol_config(),
        "seeds": [_make_synthetic_seed_record(s) for s in pg.SEEDS],
    }
    payload["summary"] = pg.evaluate_payload(payload)
    return payload


def test_evaluate_payload_and_mutations_rejected() -> None:
    payload = _make_synthetic_payload()
    assert payload["summary"]["main_passed"] is True
    assert payload["summary"]["stronger_passed"] is True

    # Mutate a choice -> rejected
    bad_choice = copy.deepcopy(payload)
    bad_choice["seeds"][0]["views"]["x_only"]["observed"]["choices"][0] = (
        bad_choice["seeds"][0]["views"]["x_only"]["observed"]["choices"][0] + 1
    ) % pg.NUM_PLANS
    with pytest.raises(ValueError, match="choices mismatch"):
        pg.evaluate_payload(bad_choice)

    # Mutate fingerprint drift -> rejected
    bad_fp = copy.deepcopy(payload)
    bad_fp["seeds"][0]["planner"]["averaged_fingerprint_after_eval"] = "0" * 64
    with pytest.raises(ValueError, match="drifted"):
        pg.evaluate_payload(bad_fp)

    # Duplicate averaged fingerprint across seeds -> main_passed False
    dup_fp = copy.deepcopy(payload)
    dup_fp["seeds"][1]["planner"]["averaged_fingerprint"] = dup_fp["seeds"][0]["planner"]["averaged_fingerprint"]
    dup_fp["seeds"][1]["planner"]["averaged_fingerprint_after_eval"] = dup_fp["seeds"][0]["planner"]["averaged_fingerprint"]
    dup_fp.pop("summary")
    assert pg.evaluate_payload(dup_fp)["main_passed"] is False

    # Mutate summary -> rejected
    bad_sum = copy.deepcopy(payload)
    bad_sum["summary"]["main_passed"] = False
    with pytest.raises(ValueError, match="inconsistent summary"):
        pg.evaluate_payload(bad_sum)


def test_saved_result_replay() -> None:
    json_path = Path("notes/results/partial-goal.json")
    assert json_path.read_bytes() == json_path.with_name("partial-goal-repeat.json").read_bytes()
    import json

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    summary = pg.evaluate_payload(payload)
    assert summary == payload["summary"]
    rows = np.arange(512)
    strong = []
    for rec in payload["seeds"]:
        seed = int(rec["seed"])
        # Independent simulator truth replay
        rng = np.random.default_rng(seed * 1000 + 3)
        x, y = rng.uniform(0, 2 * np.pi, size=(2, 512, 1))
        hidden = np.repeat(np.arange(16), 32)
        rng.shuffle(hidden)
        np.testing.assert_array_equal(hidden, rec["hidden_plans"])
        for shift in (3, 2, 1, 0):
            a = (2 * ((np.arange(16) >> shift) & 1) - 1).astype(np.float32)
            x, y = (
                x + 0.65 + 0.35 * np.sin(y) + 0.4 * a,
                y + 0.45 + 0.30 * np.cos(x) - 0.3 * a,
            )
        q = np.linalg.qr(np.random.default_rng(seed * 1000 + 1).normal(size=(64, 4)))[0]
        xy = np.stack([np.sin(x), np.cos(x), np.sin(y), np.cos(y)], axis=-1)
        ends = (xy @ q.T).astype(np.float32).astype(float)
        truth = ((ends - ends[rows, hidden][:, None]) ** 2).sum(-1)
        np.testing.assert_allclose(truth, rec["true_sq_dists"], atol=5.1e-9, rtol=0)
        ok = truth <= 0.01
        full = np.argmin(rec["full"]["sq_dists"], axis=1)
        np.testing.assert_array_equal(full, rec["full"]["choices"])
        baseline = ok[rows, full].mean()
        assert baseline >= .95
        for name, columns in (("x_only", q[:, :2]), ("y_only", q[:, 2:])):
            view = rec["views"][name]
            actual = ends @ columns
            visible = actual[rows, hidden]
            np.testing.assert_allclose(view["sim_pairs"], actual, atol=1e-12, rtol=0)
            np.testing.assert_allclose(view["obs_pairs"], visible, atol=1e-12, rtol=0)
            pred = np.asarray(view["pred_pairs"])
            rates = {}
            for arm, pairs, goal in (
                ("observed", pred, visible),
                ("goal_roll", pred, visible[rows - 1]),
                ("plan_roll", pred[:, np.arange(16) - 1], visible),
                ("sim_ceiling", actual, visible),
            ):
                distances = ((pairs - goal[:, None]) ** 2).sum(-1)
                choices = distances.argmin(axis=1)
                np.testing.assert_array_equal(choices, view[arm]["choices"])
                np.testing.assert_allclose(distances, view[arm]["sq_dists"], atol=1e-12, rtol=0)
                rates[arm] = ok[rows, choices].mean()
            assert rates["observed"] >= .60
            assert rates["observed"] - max(ok.mean(), rates["goal_roll"], rates["plan_roll"]) >= .30
            strong.append(baseline - rates["observed"] <= .10)
    assert summary["main_passed"]
    assert summary["stronger_passed"] == all(strong)

"""CPU tests for J179 branch-choice scoring, grouping, permutation, replay, and tamper rejection."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import branch_choice as bc
from experiments import latent_time as j171


def _make_synthetic_payload() -> dict:
    """Build a valid synthetic 3-seed payload with no training."""
    rng = np.random.default_rng(42)
    seeds = []
    for idx, seed in enumerate(bc.SEEDS):
        start_ids = []
        correct_slots = []
        for s in range(bc.N_STARTS):
            perm = rng.permutation(bc.N_BRANCHES)
            for slot in perm:
                start_ids.append(int(s))
                correct_slots.append(int(slot))

        def make_dists(acc_rate: float) -> list[list[float]]:
            rows = []
            for q, slot in enumerate(correct_slots):
                row = [1.0, 1.0, 1.0, 1.0]
                if (q / bc.N_QUERIES) < acc_rate:
                    row[slot] = 0.0
                else:
                    wrong = (slot + 1) % bc.N_BRANCHES
                    row[wrong] = 0.0
                rows.append(row)
            return rows

        sq_dists = {
            "feedback": make_dists(0.90),
            "score_only": make_dists(0.85),
            "free": make_dists(0.70),
            "affine_ridge": make_dists(0.50),
            "nearest_launch": make_dists(0.40),
            "oracle": make_dists(1.00),
        }
        seeds.append({
            "seed": seed,
            "trainable_param_count": 16704,
            "predictor_fingerprint": f"{idx + 1:064x}",
            "fitted_rank": 4,
            "explained_energy": 0.999999,
            "final_train_mse": 0.001,
            "mean_last_50_train_mse": 0.001,
            "leakage": {
                "tolerance": j171.LEAK_TOL,
                "min_train_test_linf": 0.05,
                "min_test_start_dup_linf": 0.05,
                "min_train_start_dup_linf": 0.05,
                "passed": True,
            },
            "identity_check": {
                "dense_rand_max_abs_state_delta": 1e-6,
                "tolerance": bc.IDENTITY_TOL,
                "passed": True,
            },
            "start_ids": start_ids,
            "correct_slots": correct_slots,
            "sq_dists": sq_dists,
        })
    return {"experiment": "J179-branch-choice", "seeds": seeds}


def test_select_branch_and_ties() -> None:
    d = np.array([
        [0.5, 0.1, 0.9, 0.2],
        [0.1, 0.1, 0.5, 0.9],  # exact tie at min -> -1
        [2.0, 2.0, 2.0, 2.0],  # 4-way tie -> -1
        [0.0, 0.0001, 0.2, 0.3],
    ])
    pred = bc.select_branch(d)
    assert pred.tolist() == [1, -1, -1, 0]


def test_permutation_equivariance_including_ties() -> None:
    candidates = np.array([
        [[1.0, 0.0], [0.0, 1.0], [2.0, 0.0], [0.0, 2.0]],
        [[1.0, 0.0], [-1.0, 0.0], [0.0, 3.0], [0.0, -3.0]],  # tie between slot 0 and 1 for goal (0,0)
    ])
    goals = np.array([[0.0, 1.0], [0.0, 0.0]])
    base_d = bc.score_candidates(candidates, goals)
    base_pred = bc.select_branch(base_d)
    assert base_pred.tolist() == [1, -1]

    perm = np.array([2, 0, 3, 1])
    inv_perm = np.argsort(perm)
    perm_d = bc.score_candidates(candidates[:, perm, :], goals)
    perm_pred = bc.select_branch(perm_d)

    for i in range(len(goals)):
        if base_pred[i] == -1:
            assert perm_pred[i] == -1
        else:
            assert perm_pred[i] == inv_perm[base_pred[i]]


def test_replay_summary_and_gates_pass() -> None:
    payload = _make_synthetic_payload()
    summary = bc.summarize_and_gate(payload)
    assert summary["overall_pass"] is True
    assert summary["gates"]["distinct_fits"] is True
    assert summary["gates"]["all_seeds_passed"] is True
    assert summary["gates"]["feedback_gain_vs_score_only_ge_2pp"] is True
    assert summary["always_first_total"] == bc.N_QUERIES * len(bc.SEEDS)
    for sr in summary["per_seed"]:
        assert sr["methods"]["oracle"]["exact"] == bc.N_QUERIES
        assert sr["methods"]["oracle"]["starts_all_four"] == bc.N_STARTS
        assert sr["gates"]["passed"] is True


def test_distinct_fits_required() -> None:
    payload = _make_synthetic_payload()
    payload["seeds"][1]["predictor_fingerprint"] = payload["seeds"][0]["predictor_fingerprint"]
    summary = bc.summarize_and_gate(payload)
    assert summary["gates"]["distinct_fits"] is False
    assert summary["overall_pass"] is False


def test_tamper_rejection() -> None:
    base = _make_synthetic_payload()

    # Missing seed
    p = copy.deepcopy(base)
    p["seeds"] = p["seeds"][:-1]
    with pytest.raises(ValueError):
        bc.validate_payload(p)

    # Missing arm
    p = copy.deepcopy(base)
    del p["seeds"][0]["sq_dists"]["nearest_launch"]
    with pytest.raises(ValueError):
        bc.validate_payload(p)

    # Unbalanced group
    p = copy.deepcopy(base)
    p["seeds"][0]["correct_slots"][1] = p["seeds"][0]["correct_slots"][0]
    with pytest.raises(ValueError):
        bc.validate_payload(p)

    # Nonfinite distance
    p = copy.deepcopy(base)
    p["seeds"][0]["sq_dists"]["feedback"][0][0] = float("nan")
    with pytest.raises(ValueError):
        bc.validate_payload(p)

    # Negative distance
    p = copy.deepcopy(base)
    p["seeds"][0]["sq_dists"]["feedback"][0][0] = -1e-5
    with pytest.raises(ValueError):
        bc.validate_payload(p)

    # Inconsistent leakage check
    p = copy.deepcopy(base)
    p["seeds"][0]["leakage"]["min_train_test_linf"] = 0.0
    with pytest.raises(ValueError):
        bc.validate_payload(p)

    # Bad identity check type
    p = copy.deepcopy(base)
    p["seeds"][0]["identity_check"]["passed"] = "yes"
    with pytest.raises(ValueError):
        bc.validate_payload(p)


@pytest.mark.parametrize("suffix", ["", "-repeat"])
def test_saved_decisions(suffix):
    path = Path(__file__).resolve().parents[1] / "notes" / "results" / f"branch-choice{suffix}.json"
    payload = json.loads(path.read_text())
    summary = payload["summary"]
    rows = payload["seeds"]
    assert [r["seed"] for r in rows] == [181, 182, 183]
    assert len({r["predictor_fingerprint"] for r in rows}) == 3
    arms = ("feedback", "score_only", "free", "affine_ridge", "nearest_launch", "oracle")
    outcomes = {a: [] for a in arms}

    def check_counts(stats, results, paired):
        for arm, mask in results.items():
            assert stats[arm] == dict(exact=int(mask.sum()), total=mask.size, acc=mask.mean(),
                                      ties=0, starts_all_four=int(mask.all(axis=1).sum()),
                                      starts_total=len(mask))
        for a, b in [("feedback", arm) for arm in arms[1:-1]] + [("score_only", "free")]:
            assert paired[f"{a}_vs_{b}"] == dict(wins=int((results[a] & ~results[b]).sum()),
                                                  losses=int((results[b] & ~results[a]).sum()))

    passed = []
    for row, report in zip(rows, summary["per_seed"], strict=True):
        assert report["seed"] == row["seed"]
        assert report["predictor_fingerprint"] == row["predictor_fingerprint"]
        ids = np.asarray(row["start_ids"])
        truth = np.asarray(row["correct_slots"])
        assert np.array_equal(ids, np.repeat(np.arange(128), 4))
        assert np.all(np.sort(truth.reshape(-1, 4), axis=1) == np.arange(4))
        assert report["always_first_exact"] == (truth == 0).sum() == 128
        hits = {}
        for arm in arms:
            d = np.asarray(row["sq_dists"][arm])
            assert d.shape == (512, 4) and np.isfinite(d).all() and (d >= 0).all()
            order = d.argsort(axis=1)
            assert np.all(np.diff(np.sort(d, axis=1), axis=1)[:, 0] > 0)
            hits[arm] = (order[:, 0] == truth).reshape(-1, 4)
            outcomes[arm].append(hits[arm])
        check_counts(report["methods"], hits, report["paired"])
        leak = row["leakage"]
        assert min(leak[k] for k in ("min_train_test_linf", "min_train_start_dup_linf",
                                     "min_test_start_dup_linf")) >= 1e-6
        assert row["identity_check"]["dense_rand_max_abs_state_delta"] <= 1e-4
        assert hits["oracle"].all()
        n = int(hits["feedback"].sum())
        gates = dict(leakage_passed=True, identity_ok=True, oracle_perfect=True,
                     feedback_ge_80=n >= 410,
                     feedback_beats_affine_15pp=n-int(hits["affine_ridge"].sum()) >= 77,
                     feedback_beats_nearest_15pp=n-int(hits["nearest_launch"].sum()) >= 77)
        passed.append(all(gates.values()))
        assert report["gates"] == dict(gates, passed=passed[-1])
    totals = {a: np.concatenate(parts) for a, parts in outcomes.items()}
    check_counts(summary["pooled"], totals, summary["paired_pooled"])
    gain = float(totals["feedback"].mean() - totals["score_only"].mean())
    assert summary["gates"] == dict(distinct_fits=True, all_seeds_passed=all(passed),
                                    feedback_gain_vs_score_only=gain,
                                    feedback_gain_vs_score_only_ge_2pp=gain >= .02)
    assert summary["overall_pass"] == all(passed)

"""Synthetic unit tests for experiments/inspect_score.py."""

from __future__ import annotations

import itertools
import numpy as np
import pytest

from experiments.inspect_score import decision, score


def _make_batch(seeds=(0, 1), gaps=(1, 2, 4)) -> dict[str, np.ndarray]:
    rows = list(itertools.product(seeds, gaps, (0, 1, 2), (-1, 1), (-1, 1)))
    arr = np.array(rows, dtype=np.int32)
    return {
        "seed": arr[:, 0],
        "gap": arr[:, 1],
        "lead": arr[:, 2],
        "a": arr[:, 3],
        "b": arr[:, 4],
    }


def _optimal_rollout(batch: dict[str, np.ndarray]):
    n = batch["seed"].shape[0]
    actions = np.full((n, 12), -1, dtype=np.int32)
    done = np.ones(n, dtype=np.bool_)
    correct = np.ones(n, dtype=np.bool_)
    premature = np.zeros(n, dtype=np.bool_)

    for i in range(n):
        lead = int(batch["lead"][i])
        gap = int(batch["gap"][i])
        a = int(batch["a"][i])
        b = int(batch["b"][i])
        seq = [0] * lead + [1] + [0] * (gap + 1) + [1] + [2 if a == b else 3]
        actions[i, : len(seq)] = seq

    return actions, done, correct, premature


def test_score_optimal_all_solved():
    batch = _make_batch(seeds=(0, 1), gaps=(1, 2, 4))
    actions, done, correct, premature = _optimal_rollout(batch)
    res = score(batch, actions, done, correct, premature)

    assert set(res.keys()) == {"1", "2", "4"}
    for g in ("1", "2", "4"):
        assert res[g]["groups"] == 2
        assert res[g]["total"] == 2
        assert res[g]["premature"] == 0
        assert res[g]["failures"] == 0
        assert res[g]["timeouts"] == 0
        assert res[g]["inspections"] == 2 * 12 * 2


def test_score_premature_and_repeat_inspection_and_overbudget():
    batch = _make_batch(seeds=(0,), gaps=(1,))
    actions, done, correct, premature = _optimal_rollout(batch)

    # Episode 0: lead=0, gap=1, a=-1, b=-1 -> answer SAME immediately (premature)
    actions[0, :] = -1
    actions[0, 0] = 2
    done[0] = True
    correct[0] = False
    premature[0] = True

    # Episode 1: lead=0, gap=1, a=-1, b=1 -> repeat inspect on frame 0, then inspect frame 0 again (over-budget)
    actions[1, :] = -1
    actions[1, :3] = [1, 1, 1]
    done[1] = True
    correct[1] = False
    premature[1] = False

    res = score(batch, actions, done, correct, premature)
    assert res["1"]["groups"] == 0
    assert res["1"]["total"] == 1
    assert res["1"]["premature"] == 1
    assert res["1"]["failures"] == 2
    assert res["1"]["timeouts"] == 1


def test_score_rejects_early_correct_and_post_padding_and_duplicate():
    batch = _make_batch(seeds=(0,), gaps=(1,))
    actions, done, correct, premature = _optimal_rollout(batch)

    # Early answer falsely marked correct
    bad_actions = actions.copy()
    bad_actions[0, :] = -1
    bad_actions[0, 0] = 2
    bad_correct = correct.copy()
    bad_correct[0] = True
    with pytest.raises(ValueError):
        score(batch, bad_actions, done, bad_correct, premature)

    # Non-padding action after termination
    bad_pad = actions.copy()
    bad_pad[0, -1] = 0
    with pytest.raises(ValueError):
        score(batch, bad_pad, done, correct, premature)

    # Duplicate row breaks Cartesian uniqueness
    dup_batch = {k: np.concatenate([v, v[:1]]) for k, v in batch.items()}
    dup_actions = np.concatenate([actions, actions[:1]])
    dup_done = np.concatenate([done, done[:1]])
    dup_correct = np.concatenate([correct, correct[:1]])
    dup_premature = np.concatenate([premature, premature[:1]])
    with pytest.raises(ValueError):
        score(dup_batch, dup_actions, dup_done, dup_correct, dup_premature)


def test_score_rejects_bad_action_domain():
    batch = _make_batch(seeds=(0,), gaps=(1,))
    actions, done, correct, premature = _optimal_rollout(batch)
    actions[0, 0] = 4
    with pytest.raises(ValueError):
        score(batch, actions, done, correct, premature)


def _make_scores(jepa_g, policy_g, shuffled_g, reset_g, fixed_g, premature=0):
    def arm(groups, prem=0):
        return {
            g: {
                "groups": groups[g],
                "total": 64,
                "premature": prem,
                "failures": 64 - groups[g],
                "inspections": 0,
                "moves": 0,
                "timeouts": 0,
            }
            for g in ("1", "2", "4")
        }

    scores = {"fixed": arm(fixed_g)}
    for fit in (11, 12, 13):
        scores[f"jepa-{fit}"] = arm(jepa_g, prem=premature)
        scores[f"policy-{fit}"] = arm(policy_g)
        scores[f"shuffled-{fit}"] = arm(shuffled_g)
        scores[f"reset-{fit}"] = arm(reset_g)
    return scores


def test_decision_pass_and_failures():
    ranks_ok = {f"jepa-{f}": (10.0, 9.0) for f in (11, 12, 13)}
    scores_ok = _make_scores(
        jepa_g={"1": 62, "2": 60, "4": 59},
        policy_g={"1": 60, "2": 58, "4": 54},
        shuffled_g={"1": 61, "2": 59, "4": 53},
        reset_g={"1": 30, "2": 25, "4": 20},
        fixed_g={"1": 20, "2": 18, "4": 15},
    )
    out = decision(scores_ok, ranks_ok)
    assert out["control_passed"] is True
    assert out["advantage_passed"] is True
    assert out["failed"] == []
    assert out["advantage_failed"] == []

    # Equality on gap 4 does NOT imply advantage
    scores_eq = _make_scores(
        jepa_g={"1": 62, "2": 60, "4": 59},
        policy_g={"1": 62, "2": 60, "4": 59},
        shuffled_g={"1": 62, "2": 60, "4": 59},
        reset_g={"1": 30, "2": 25, "4": 20},
        fixed_g={"1": 20, "2": 18, "4": 15},
    )
    out_eq = decision(scores_eq, ranks_ok)
    assert out_eq["control_passed"] is True
    assert out_eq["advantage_passed"] is False
    assert len(out_eq["advantage_failed"]) > 0

    # Low effective rank fails advantage only
    ranks_low = {f"jepa-{f}": (7.5, 9.0) for f in (11, 12, 13)}
    out_rank = decision(scores_ok, ranks_low)
    assert out_rank["control_passed"] is True
    assert out_rank["advantage_passed"] is False

    # Premature answers fail absolute control and therefore advantage
    scores_prem = _make_scores(
        jepa_g={"1": 62, "2": 60, "4": 59},
        policy_g={"1": 60, "2": 58, "4": 54},
        shuffled_g={"1": 61, "2": 59, "4": 53},
        reset_g={"1": 30, "2": 25, "4": 20},
        fixed_g={"1": 20, "2": 18, "4": 15},
        premature=1,
    )
    out_prem = decision(scores_prem, ranks_ok)
    assert out_prem["control_passed"] is False
    assert out_prem["advantage_passed"] is False

"""Tests for experiments/corroborate_score.py using inspect_world fixtures."""

from __future__ import annotations

import numpy as np
import pytest

from experiments import corroborate_score as cs
from experiments import inspect_world


def _make_batch(seeds, gaps, mode: str) -> dict:
    batch = inspect_world.build(seeds, gaps)
    batch["mode"] = mode
    return batch


def _oracle_rollout(batch: dict):
    mode = batch["mode"]
    n = batch["seed"].shape[0]
    actions = np.full((n, cs.MAX_STEPS), -1, dtype=np.int32)
    done = np.ones(n, dtype=np.bool_)
    correct = np.ones(n, dtype=np.bool_)
    premature = np.zeros(n, dtype=np.bool_)

    for i in range(n):
        r1 = int(batch["lead"][i])
        r2 = r1 + int(batch["gap"][i]) + 1
        a = int(batch["a"][i])
        b = int(batch["b"][i])
        seq: list[int] = []
        pos = 0

        while pos < r1:
            seq.append(cs.ADVANCE)
            pos += 1
        seq.append(cs.INSPECT)
        if mode in cs.PROVISIONAL_FIRST:
            seq.append(cs.VERIFY)
            if mode in cs.CONFLICT_FIRST:
                seq.append(cs.ABSTAIN)
                actions[i, : len(seq)] = seq
                continue

        while pos < r2:
            seq.append(cs.ADVANCE)
            pos += 1
        seq.append(cs.INSPECT)
        if mode in cs.PROVISIONAL_SECOND:
            seq.append(cs.VERIFY)
            if mode in cs.CONFLICT_SECOND:
                seq.append(cs.ABSTAIN)
                actions[i, : len(seq)] = seq
                continue

        seq.append(cs.SAME if a == b else cs.DIFFERENT)
        actions[i, : len(seq)] = seq

    return actions, done, correct, premature


@pytest.mark.parametrize("mode", cs.MODES)
def test_oracle_scores_perfect_all_modes(mode: str):
    batch = _make_batch([10, 11], [1, 2], mode)
    actions, done, correct, premature = _oracle_rollout(batch)
    res = cs.score(batch, actions, done, correct, premature)
    assert set(res.keys()) == {"1", "2"}
    for gap_key in ("1", "2"):
        assert res[gap_key]["won"] == [10, 11]
        assert res[gap_key]["premature"] == 0
        assert res[gap_key]["false_refusals"] == 0
        assert res[gap_key]["failures"] == 0


def test_both_flip_flips_second_only():
    batch = _make_batch([5], [1], "both_flip")
    actions, done, correct, premature = _oracle_rollout(batch)
    res = cs.score(batch, actions, done, correct, premature)
    assert res["1"]["won"] == [5]
    assert res["1"]["verifies"] == 12 * 2

    # Abstaining right after verifying r1 in both_flip is a false refusal
    bad_actions = np.full_like(actions, -1)
    bad_correct = np.zeros_like(correct)
    for i in range(batch["seed"].shape[0]):
        r1 = int(batch["lead"][i])
        seq = [cs.ADVANCE] * r1 + [cs.INSPECT, cs.VERIFY, cs.ABSTAIN]
        bad_actions[i, : len(seq)] = seq
    res_bad = cs.score(batch, bad_actions, done, bad_correct, premature)
    assert res_bad["1"]["won"] == []
    assert res_bad["1"]["false_refusals"] == 12
    assert res_bad["1"]["failures"] == 12


def test_extra_trusted_verify_disqualifies_strict_only():
    batch = _make_batch([7], [1], "clean")
    actions = np.full((12, cs.MAX_STEPS), -1, dtype=np.int32)
    done = np.ones(12, dtype=np.bool_)
    correct = np.ones(12, dtype=np.bool_)
    premature = np.zeros(12, dtype=np.bool_)

    for i in range(12):
        r1 = int(batch["lead"][i])
        r2 = r1 + int(batch["gap"][i]) + 1
        ans = cs.SAME if int(batch["a"][i]) == int(batch["b"][i]) else cs.DIFFERENT
        seq = (
            [cs.ADVANCE] * r1
            + [cs.INSPECT, cs.VERIFY]
            + [cs.ADVANCE] * (r2 - r1)
            + [cs.INSPECT, ans]
        )
        actions[i, : len(seq)] = seq

    res = cs.score(batch, actions, done, correct, premature)
    assert res["1"]["won"] == []
    assert res["1"]["failures"] == 0
    assert res["1"]["verifies"] == 12


def test_verify_without_preceding_inspect_terminates_incorrect():
    batch = _make_batch([3], [1], "clean")
    actions = np.full((12, cs.MAX_STEPS), -1, dtype=np.int32)
    actions[:, 0] = cs.VERIFY
    done = np.ones(12, dtype=np.bool_)
    correct = np.zeros(12, dtype=np.bool_)
    premature = np.zeros(12, dtype=np.bool_)

    res = cs.score(batch, actions, done, correct, premature)
    assert res["1"]["won"] == []
    assert res["1"]["failures"] == 12
    assert res["1"]["verifies"] == 12


def test_terminal_command_on_last_tick_processed():
    # gap=4, lead=2 -> r1=2, r2=7; with 2 INSPECT + 1 VERIFY + 7 ADVANCE + 1 ANS = 11 ticks (<=12)
    # Use a clean episode with one extra INSPECT at r1? No, just verify tick 12 (index 11) works:
    # 7 ADVANCE + 2 INSPECT + 2 VERIFY + 1 ANS = 12 ticks in both_ok
    batch = _make_batch([9], [4], "both_ok")
    actions, done, correct, premature = _oracle_rollout(batch)
    # Check that lead=2 rows actually use tick 11 (index 11)
    assert np.any(actions[:, 11] != -1)
    res = cs.score(batch, actions, done, correct, premature)
    assert res["4"]["won"] == [9]
    assert res["4"]["failures"] == 0


def test_validation_errors():
    batch = _make_batch([1], [1], "clean")
    actions, done, correct, premature = _oracle_rollout(batch)

    # Bad action domain
    bad = actions.copy()
    bad[0, 0] = 6
    with pytest.raises(ValueError, match="out of domain"):
        cs.score(batch, bad, done, correct, premature)

    # Non-padding after termination
    bad = actions.copy()
    bad[0, 11] = cs.ADVANCE
    with pytest.raises(ValueError, match="non-padding"):
        cs.score(batch, bad, done, correct, premature)

    # Flag mismatch
    bad_correct = correct.copy()
    bad_correct[0] = False
    with pytest.raises(ValueError, match="correct mismatch"):
        cs.score(batch, actions, done, bad_correct, premature)

    # Incomplete Cartesian group
    small_batch = {k: v[:-1] if isinstance(v, np.ndarray) else v for k, v in batch.items()}
    with pytest.raises(ValueError, match="Cartesian"):
        cs.score(small_batch, actions[:-1], done[:-1], correct[:-1], premature[:-1])

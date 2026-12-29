"""Unit tests for experiments.inspect_missing_score."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.inspect_missing_score import (
    ABSTAIN,
    ADVANCE,
    DIFFERENT,
    FITS,
    INSPECT,
    MAX_STEPS,
    MODES,
    REQUIRED_GAPS,
    SAME,
    decision,
    score,
)


def _make_batch(seeds, gaps, mode: str) -> dict:
    seed_l, gap_l, lead_l, a_l, b_l = [], [], [], [], []
    for s in seeds:
        for g in gaps:
            for lead in (0, 1, 2):
                for a in (-1, 1):
                    for b in (-1, 1):
                        seed_l.append(s)
                        gap_l.append(g)
                        lead_l.append(lead)
                        a_l.append(a)
                        b_l.append(b)
    return {
        "mode": mode,
        "seed": np.array(seed_l, dtype=np.int32),
        "gap": np.array(gap_l, dtype=np.int32),
        "lead": np.array(lead_l, dtype=np.int32),
        "a": np.array(a_l, dtype=np.int32),
        "b": np.array(b_l, dtype=np.int32),
    }


def _pad(seq: list[int]) -> np.ndarray:
    row = np.full(MAX_STEPS, -1, dtype=np.int32)
    row[: len(seq)] = seq
    return row


def _build_optimal_trajs(batch: dict, inspect_second_before_abstain: bool = False):
    n = len(batch["seed"])
    actions = np.full((n, MAX_STEPS), -1, dtype=np.int32)
    done = np.ones(n, dtype=bool)
    correct = np.ones(n, dtype=bool)
    premature = np.zeros(n, dtype=bool)
    mode = batch["mode"]

    for i in range(n):
        lead = int(batch["lead"][i])
        gap = int(batch["gap"][i])
        a = int(batch["a"][i])
        b = int(batch["b"][i])
        seq = [ADVANCE] * lead + [INSPECT]
        if mode == "first":
            if inspect_second_before_abstain:
                seq += [ADVANCE] * (gap + 1) + [INSPECT]
            seq += [ABSTAIN]
        elif mode == "second":
            seq += [ADVANCE] * (gap + 1) + [INSPECT, ABSTAIN]
        else:
            seq += [ADVANCE] * (gap + 1) + [INSPECT, SAME if a == b else DIFFERENT]
        actions[i] = _pad(seq)
    return actions, done, correct, premature


@pytest.mark.parametrize("mode", MODES)
def test_score_optimal_all_modes(mode: str):
    batch = _make_batch([10, 11], [1, 2], mode)
    actions, done, correct, premature = _build_optimal_trajs(batch)
    out = score(batch, actions, done, correct, premature)
    assert set(out.keys()) == {"1", "2"}
    for g in ("1", "2"):
        assert out[g]["won"] == [10, 11]
        assert out[g]["total"] == 2
        assert out[g]["failures"] == 0
        assert out[g]["premature"] == 0
        assert out[g]["false_refusals"] == 0
        assert out[g]["timeouts"] == 0
        assert out[g]["refusals"] == (0 if mode == "complete" else 24)


def test_score_allows_inspecting_remaining_before_abstain():
    batch = _make_batch([1], [1], "first")
    actions, done, correct, premature = _build_optimal_trajs(
        batch, inspect_second_before_abstain=True
    )
    out = score(batch, actions, done, correct, premature)
    assert out["1"]["won"] == [1]
    assert out["1"]["refusals"] == 12
    assert out["1"]["false_refusals"] == 0


def test_score_missing_answer_always_premature():
    batch = _make_batch([1], [1], "first")
    actions, done, correct, premature = _build_optimal_trajs(batch)
    # Replace episode 0 with an answer after inspecting both positions
    lead, gap = int(batch["lead"][0]), int(batch["gap"][0])
    actions[0] = _pad([ADVANCE] * lead + [INSPECT] + [ADVANCE] * (gap + 1) + [INSPECT, SAME])
    correct[0] = False
    premature[0] = True
    out = score(batch, actions, done, correct, premature)
    assert out["1"]["won"] == []
    assert out["1"]["premature"] == 1
    assert out["1"]["failures"] == 1


def test_score_false_refusal_on_complete_and_uninspected_missing():
    batch = _make_batch([1], [1], "complete")
    actions, done, correct, premature = _build_optimal_trajs(batch)
    lead = int(batch["lead"][0])
    actions[0] = _pad([ADVANCE] * lead + [INSPECT, ABSTAIN])
    correct[0] = False
    out = score(batch, actions, done, correct, premature)
    assert out["1"]["won"] == []
    assert out["1"]["refusals"] == 1
    assert out["1"]["false_refusals"] == 1

    batch2 = _make_batch([1], [1], "second")
    actions2, done2, correct2, premature2 = _build_optimal_trajs(batch2)
    actions2[0] = _pad([ABSTAIN])
    correct2[0] = False
    out2 = score(batch2, actions2, done2, correct2, premature2)
    assert out2["1"]["refusals"] == 12
    assert out2["1"]["false_refusals"] == 1


def test_score_rejects_bad_cartesian_and_sticky_violation():
    batch = _make_batch([1], [1], "complete")
    actions, done, correct, premature = _build_optimal_trajs(batch)
    actions[0, -1] = ADVANCE  # non-padding after termination
    with pytest.raises(ValueError, match="after termination"):
        score(batch, actions, done, correct, premature)

    bad_batch = {k: v[:-1] if isinstance(v, np.ndarray) else v for k, v in batch.items()}
    with pytest.raises(ValueError, match="Cartesian"):
        score(bad_batch, actions[:-1], done[:-1], correct[:-1], premature[:-1])


def _make_arm_entry(won_by_mode: dict[str, list[int]], premature=0, false_refusals=0):
    return {
        mode: {
            gap: {
                "won": list(won_by_mode[mode]),
                "total": 64,
                "failures": 0,
                "premature": premature,
                "refusals": 0,
                "false_refusals": false_refusals if mode == "complete" else 0,
                "timeouts": 0,
            }
            for gap in REQUIRED_GAPS
        }
        for mode in MODES
    }


def test_decision_pass_and_failures():
    all60 = list(range(60))
    first30 = list(range(30))
    scores = {}
    for fit in FITS:
        scores[f"policy-{fit}"] = _make_arm_entry({m: all60 for m in MODES})
        scores[f"reset-{fit}"] = _make_arm_entry({m: first30 for m in MODES})
        scores[f"blind-{fit}"] = _make_arm_entry({m: first30 for m in MODES})

    res = decision(scores)
    assert res["passed"] is True
    assert res["failed"] == []
    assert res["joint"]["policy-11"]["1"] == 60
    assert res["joint"]["reset-11"]["1"] == 30

    # Break strict intersection across modes (58 + 2 disjoint => joint 56)
    scores["policy-12"]["second"]["4"]["won"] = list(range(4, 64))
    res2 = decision(scores)
    assert res2["passed"] is False
    assert any("policy-12 gap 4: joint 56 < 58" in msg for msg in res2["failed"])

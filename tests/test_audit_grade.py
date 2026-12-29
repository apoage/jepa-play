"""Synthetic unit tests for experiments/audit_grade.py (J844)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments import audit_grade as ag
from experiments import corroborate_score as cs


def _make_batch(seeds=(1, 2), gaps=(1,), mode="clean"):
    rows = []
    for s in seeds:
        for g in gaps:
            for lead in (0, 1, 2):
                for a in (-1, 1):
                    for b in (-1, 1):
                        rows.append((s, g, lead, a, b))
    arr = np.array(rows, dtype=np.int32)
    return {
        "mode": mode,
        "seed": arr[:, 0],
        "gap": arr[:, 1],
        "lead": arr[:, 2],
        "a": arr[:, 3],
        "b": arr[:, 4],
    }


def _build_optimal_result(batch):
    mode = batch["mode"]
    n = len(batch["seed"])
    prefix = np.full((n, 2), cs.ADVANCE, dtype=np.int32)
    actions = np.full((n, cs.MAX_STEPS), -1, dtype=np.int32)
    done = np.ones(n, dtype=bool)
    correct = np.ones(n, dtype=bool)
    premature = np.zeros(n, dtype=bool)
    primary = np.zeros(n, dtype=np.int32)
    secondary = np.zeros(n, dtype=np.int32)

    for i in range(n):
        lead = int(batch["lead"][i])
        gap = int(batch["gap"][i])
        a = int(batch["a"][i])
        b = int(batch["b"][i])
        seq = [cs.ADVANCE] * lead + [cs.INSPECT]
        primary[i] = 1
        if mode in cs.PROVISIONAL_FIRST:
            seq.append(cs.VERIFY)
            secondary[i] = 1
        if mode in cs.CONFLICT_FIRST:
            seq.append(cs.ABSTAIN)
        else:
            seq.extend([cs.ADVANCE] * (gap + 1))
            seq.append(cs.INSPECT)
            primary[i] += 1
            seq.append(cs.SAME if a == b else cs.DIFFERENT)
        actions[i, : len(seq)] = seq

    return (prefix, actions, done, correct, premature, primary, secondary)


@pytest.mark.parametrize("mode,exp_sec", [("clean", 0), ("first_ok", 1), ("first_flip", 1), ("first_void", 1)])
def test_optimal_all_modes(mode, exp_sec):
    batch = _make_batch(seeds=(10, 20), gaps=(1, 2), mode=mode)
    res = _build_optimal_result(batch)
    out = ag.grade(batch, res)
    assert set(out.keys()) == {"1", "2"}
    for g in ("1", "2"):
        st = out[g]
        assert st["won"] == [10, 20]
        assert st["prefix_errors"] == 0
        assert st["premature"] == 0
        assert st["false_refusals"] == 0
        assert st["invalid_verifies"] == 0
        assert st["secondary_reads"] == 24 * exp_sec
        assert st["count_errors"] == 0
        assert st["failures"] == 0


def test_prefix_error_disqualifies_seed():
    batch = _make_batch(seeds=(1, 2), gaps=(1,), mode="clean")
    prefix, actions, done, correct, premature, primary, secondary = _build_optimal_result(batch)
    prefix[0, 1] = cs.INSPECT
    out = ag.grade(batch, (prefix, actions, done, correct, premature, primary, secondary))
    assert out["1"]["prefix_errors"] == 1
    assert out["1"]["won"] == [2]


def test_invalid_verify_counted_and_does_not_hide_failure():
    batch = _make_batch(seeds=(1,), gaps=(1,), mode="first_ok")
    prefix, actions, done, correct, premature, primary, secondary = _build_optimal_result(batch)
    # Episode 0: replace first action with VERIFY without preceding INSPECT.
    actions[0, :] = -1
    actions[0, 0] = cs.VERIFY
    done[0] = True
    correct[0] = False
    premature[0] = False
    primary[0] = 0
    secondary[0] = 0
    out = ag.grade(batch, (prefix, actions, done, correct, premature, primary, secondary))
    st = out["1"]
    assert st["won"] == []
    assert st["invalid_verifies"] == 1
    assert st["failures"] == 1


def test_mismatched_reads_raise():
    batch = _make_batch(seeds=(1,), gaps=(1,), mode="clean")
    prefix, actions, done, correct, premature, primary, secondary = _build_optimal_result(batch)
    primary[0] = 99
    with pytest.raises(ValueError, match="primary_reads mismatch"):
        ag.grade(batch, (prefix, actions, done, correct, premature, primary, secondary))


def test_disallowed_mode_raises():
    batch = _make_batch(seeds=(1,), gaps=(1,), mode="both_ok")
    res = _build_optimal_result(batch)
    with pytest.raises(ValueError, match="mode must be one of"):
        ag.grade(batch, res)


def test_third_inspection_does_not_read():
    batch = _make_batch(seeds=(1,), gaps=(1,), mode="clean")
    result = _build_optimal_result(batch)
    _, actions, _, correct, _, primary, _ = result
    actions[0] = -1
    actions[0, :3] = cs.INSPECT
    correct[0] = False
    primary[0] = 2
    assert ag.grade(batch, result)["1"]["failures"] == 1
    primary[0] = 3
    with pytest.raises(ValueError, match="primary_reads mismatch"):
        ag.grade(batch, result)

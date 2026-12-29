"""Unit tests for J785 missing-observation selective-inspection world."""

from __future__ import annotations

import numpy as np
import pytest

from experiments import inspect_missing, inspect_world


def test_build_modes_and_hidden_zeroing():
    seeds = [11]
    gaps = [1, 2]
    b_comp = inspect_missing.build(seeds, gaps, mode="complete")
    b_first = inspect_missing.build(seeds, gaps, mode="first")
    b_second = inspect_missing.build(seeds, gaps, mode="second")
    b_ref = inspect_world.build(seeds, gaps)

    assert b_comp["mode"] == "complete"
    assert b_first["mode"] == "first"
    assert b_second["mode"] == "second"

    for key in ("seed", "gap", "lead", "a", "b", "keys", "cue"):
        np.testing.assert_array_equal(b_comp[key], b_ref[key])
        np.testing.assert_array_equal(b_first[key], b_ref[key])
        np.testing.assert_array_equal(b_second[key], b_ref[key])
    np.testing.assert_array_equal(b_comp["hidden"], b_ref["hidden"])

    rows = np.arange(b_ref["hidden"].shape[0])
    p1 = b_ref["lead"]
    p2 = b_ref["lead"] + b_ref["gap"] + 1
    assert np.all(b_first["hidden"][rows, p1] == 0)
    assert np.all(b_first["hidden"][rows, p2] == b_ref["hidden"][rows, p2])
    assert np.all(b_second["hidden"][rows, p2] == 0)
    assert np.all(b_second["hidden"][rows, p1] == b_ref["hidden"][rows, p1])

    with pytest.raises(ValueError):
        inspect_missing.build(seeds, gaps, mode="invalid")


def test_complete_path_parity_with_inspect_world():
    batch = inspect_missing.build([11], [1, 2], mode="complete")
    t_new = inspect_missing.expert(batch, intervention=False)
    t_ref = inspect_world.expert(batch, intervention=False)

    for key in ("x", "actions", "mask", "future", "predict_mask"):
        np.testing.assert_array_equal(t_new[key], t_ref[key])

    # prev differs only in START_PREV (5 vs 4)
    expected_prev = np.where(
        t_ref["prev"] == inspect_world.START_PREV,
        inspect_missing.START_PREV,
        t_ref["prev"],
    )
    np.testing.assert_array_equal(t_new["prev"], expected_prev)


def test_no_pre_reveal_divergence_paired_trajectories():
    seeds = [11]
    gaps = [1, 2]
    b_comp = inspect_missing.build(seeds, gaps, mode="complete")
    b_first = inspect_missing.build(seeds, gaps, mode="first")
    b_second = inspect_missing.build(seeds, gaps, mode="second")

    t_comp = inspect_missing.expert(b_comp, intervention=False)
    t_first = inspect_missing.expert(b_first, intervention=False)
    t_second = inspect_missing.expert(b_second, intervention=False)

    n = b_comp["lead"].shape[0]
    for i in range(n):
        p1 = int(b_comp["lead"][i])
        p2 = int(b_comp["lead"][i] + b_comp["gap"][i] + 1)
        # First reveal occurs at step p1 (after p1 advances), so actions/obs
        # up through step p1 (inclusive) must match before the reveal is seen.
        np.testing.assert_array_equal(
            t_comp["actions"][i, : p1 + 1], t_first["actions"][i, : p1 + 1]
        )
        np.testing.assert_array_equal(
            t_comp["x"][i, : p1 + 1], t_first["x"][i, : p1 + 1]
        )
        # Immediately after inspecting p1, missing-first teacher abstains.
        assert t_first["actions"][i, p1 + 1] == inspect_missing.ABSTAIN
        assert t_first["x"][i, p1 + 1, inspect_missing.KEY_DIM] == 0.0
        assert not t_first["mask"][i, p1 + 2 :].any()

        # Second reveal occurs at step p2+1 (p2 advances + 1 inspect at p1).
        np.testing.assert_array_equal(
            t_comp["actions"][i, : p2 + 2], t_second["actions"][i, : p2 + 2]
        )
        np.testing.assert_array_equal(
            t_comp["x"][i, : p2 + 2], t_second["x"][i, : p2 + 2]
        )
        assert t_second["actions"][i, p2 + 2] == inspect_missing.ABSTAIN
        assert t_second["x"][i, p2 + 2, inspect_missing.KEY_DIM] == 0.0
        assert not t_second["mask"][i, p2 + 3 :].any()


def test_illegal_early_answers_and_refusals():
    batch = inspect_missing.build([11], [1], mode="complete")
    env = inspect_missing.Env(batch)
    env.reset()

    # Early ABSTAIN before seeing any missing sign is incorrect.
    _, done, correct, premature = env.step(
        np.full(env.n, inspect_missing.ABSTAIN, dtype=np.int32)
    )
    assert np.all(done)
    assert not np.any(correct)
    assert not np.any(premature)

    # Done is sticky; further inputs are ignored.
    obs, done2, correct2, premature2 = env.step(
        np.full(env.n, inspect_missing.INSPECT, dtype=np.int32)
    )
    assert np.all(obs == 0.0)
    np.testing.assert_array_equal(done2, done)
    np.testing.assert_array_equal(correct2, correct)
    np.testing.assert_array_equal(premature2, premature)

    # Any answer on missing mode counts as premature and incorrect.
    b_first = inspect_missing.build([11], [1], mode="first")
    env_m = inspect_missing.Env(b_first)
    env_m.reset()
    _, done_m, correct_m, premature_m = env_m.step(
        np.full(env_m.n, inspect_missing.SAME, dtype=np.int32)
    )
    assert np.all(done_m)
    assert not np.any(correct_m)
    assert np.all(premature_m)


def test_intervention_traces_two_distinct_nonmatches_and_no_labels():
    batch = inspect_missing.build([11], [1, 2], mode="first")
    trace = inspect_missing.expert(batch, intervention=True)
    assert not np.any(trace["mask"])
    assert np.all(trace["prev"][:, 0] == inspect_missing.START_PREV)

    # Each row should inspect exactly twice at two distinct non-match positions.
    for i in range(batch["lead"].shape[0]):
        p1 = int(batch["lead"][i])
        p2 = int(batch["lead"][i] + batch["gap"][i] + 1)
        ins_steps = np.where(trace["actions"][i] == inspect_missing.INSPECT)[0]
        assert len(ins_steps) == inspect_missing.MAX_INSPECTIONS
        pos = 0
        ins_pos = []
        for t in range(inspect_missing.MAX_STEPS):
            a = int(trace["actions"][i, t])
            if a == inspect_missing.INSPECT:
                ins_pos.append(pos)
            elif a == inspect_missing.ADVANCE:
                pos += 1
            else:
                break
        assert len(set(ins_pos)) == 2
        assert p1 not in ins_pos
        assert p2 not in ins_pos

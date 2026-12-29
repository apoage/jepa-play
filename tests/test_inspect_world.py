"""Unit tests for experiments/inspect_world.py (J779)."""

import numpy as np
import pytest

from experiments.inspect_world import (
    ADVANCE,
    DIFFERENT,
    INSPECT,
    MAX_STEPS,
    SAME,
    START_PREV,
    STREAM_LEN,
    Env,
    build,
    expert,
)


def test_build_shapes_and_cartesian_order():
    seeds = [11, 12]
    gaps = [1, 2, 4]
    batch = build(seeds, gaps)
    n = len(seeds) * len(gaps) * 3 * 2 * 2
    assert batch["seed"].shape == (n,)
    assert batch["gap"].shape == (n,)
    assert batch["lead"].shape == (n,)
    assert batch["a"].shape == (n,)
    assert batch["b"].shape == (n,)
    assert batch["keys"].shape == (n, STREAM_LEN, 31)
    assert batch["cue"].shape == (n, 31)
    assert batch["hidden"].shape == (n, STREAM_LEN)
    assert batch["keys"].dtype == np.float32
    assert batch["cue"].dtype == np.float32

    idx = 0
    for s in seeds:
        for g in gaps:
            for lead in (0, 1, 2):
                for a in (-1, 1):
                    for b in (-1, 1):
                        assert batch["seed"][idx] == s
                        assert batch["gap"][idx] == g
                        assert batch["lead"][idx] == lead
                        assert batch["a"][idx] == a
                        assert batch["b"][idx] == b
                        idx += 1


def test_build_geometry_and_shared_positions():
    batch = build([11], [1])
    # First 4 rows share seed=11, gap=1, lead=0, differing only in (a, b)
    p1, p2 = 0, 2
    cue = batch["cue"][0]
    assert np.isclose(np.linalg.norm(cue), 1.0, atol=1e-5)

    for i in range(4):
        dots = batch["keys"][i] @ cue
        assert 0.78 - 1e-5 <= dots[p1] <= 0.92 + 1e-5
        assert 0.78 - 1e-5 <= dots[p2] <= 0.92 + 1e-5
        for t in range(STREAM_LEN):
            if t not in (p1, p2):
                assert -0.35 - 1e-5 <= dots[t] <= 0.35 + 1e-5
        assert batch["hidden"][i, p1] == batch["a"][i]
        assert batch["hidden"][i, p2] == batch["b"][i]

    # Shared keys and distractor hidden signs across (a, b)
    for i in range(1, 4):
        np.testing.assert_array_equal(batch["keys"][0], batch["keys"][i])
        for t in range(STREAM_LEN):
            if t not in (p1, p2):
                assert batch["hidden"][0, t] == batch["hidden"][i, t]


def test_expert_optimal_solves_all():
    batch = build([11, 12], [1, 2, 4])
    trace = expert(batch, intervention=False)
    n = batch["seed"].shape[0]
    assert trace["x"].shape == (n, MAX_STEPS, 32)
    assert trace["prev"].shape == (n, MAX_STEPS)
    assert trace["actions"].shape == (n, MAX_STEPS)
    assert trace["mask"].shape == (n, MAX_STEPS)
    assert trace["future"].shape == (n, MAX_STEPS, 32)
    assert trace["predict_mask"].shape == (n, MAX_STEPS)
    assert np.all(trace["prev"][:, 0] == START_PREV)

    # Replay through Env and verify causal pairing and 100% accuracy
    env = Env(batch)
    obs = env.reset()
    done = np.zeros(n, dtype=bool)
    correct = np.zeros(n, dtype=bool)
    premature = np.zeros(n, dtype=bool)
    for t in range(MAX_STEPS):
        active = ~done
        np.testing.assert_array_equal(trace["x"][active, t], obs[active])
        np.testing.assert_array_equal(trace["x"][~active, t], 0.0)
        np.testing.assert_array_equal(trace["mask"][:, t], active)
        if t > 0:
            np.testing.assert_array_equal(trace["prev"][active, t], trace["actions"][active, t - 1])
        obs, done, correct, premature = env.step(trace["actions"][:, t])
        np.testing.assert_array_equal(trace["future"][active, t], obs[active])
        np.testing.assert_array_equal(trace["future"][~active, t], 0.0)
        np.testing.assert_array_equal(trace["predict_mask"][:, t], active & (~done))

    assert np.all(done)
    assert np.all(correct)
    assert not np.any(premature)


def test_expert_intervention_no_labels():
    batch = build([11], [1])
    trace = expert(batch, intervention=True)
    assert not np.any(trace["mask"])
    assert np.any(trace["predict_mask"])
    # Each episode inspects exactly 2 nonmatches and then advances until end
    assert np.all((trace["actions"] == INSPECT).sum(axis=1) == 2)


def test_env_premature_repeat_budget_and_sticky_done():
    batch = build([11], [1])
    n = batch["seed"].shape[0]
    env = Env(batch)
    env.reset()

    # Immediate answer before seeing either sign -> premature failure even if lucky
    ans = np.where(batch["a"] == batch["b"], SAME, DIFFERENT)
    obs, done, correct, premature = env.step(ans)
    assert np.all(done)
    assert not np.any(correct)
    assert np.all(premature)
    assert np.all(obs == 0.0)

    # Subsequent actions ignored on done rows
    obs2, done2, correct2, premature2 = env.step(np.full(n, INSPECT))
    assert np.all(obs2 == 0.0)
    assert np.all(done2)
    assert not np.any(correct2)
    assert np.all(premature2)

    # Budget exceeded (3 inspections) -> failure
    env.reset()
    env.step(np.full(n, INSPECT))
    env.step(np.full(n, INSPECT))  # repeat on same frame consumes budget
    obs3, done3, correct3, premature3 = env.step(np.full(n, INSPECT))
    assert np.all(done3)
    assert not np.any(correct3)
    assert not np.any(premature3)
    assert np.all(obs3 == 0.0)


def test_interventions_inspect_two_distinct_nonmatching_frames():
    batch = build([11, 12], (1, 2, 4))
    trace = expert(batch, intervention=True)
    for i, commands in enumerate(trace["actions"]):
        start = batch["lead"][i]
        second = start + batch["gap"][i] + 1
        expected = [p for p in range(10) if p not in (start, second)][:2]
        positions = [int(np.sum(commands[:t] == 0)) for t in np.flatnonzero(commands == 1)]
        assert positions == expected
        assert np.all(trace["predict_mask"][i, commands == 1])

"""Tests for J348 probe_pair two-stage environment (DEV seed pair 1402/1403 only)."""

from __future__ import annotations

import itertools
from unittest.mock import patch

import numpy as np
import pytest

from experiments import sensor_world as sw
from experiments.probe_pair import DELAY, INSPECT_0, INSPECT_1, NUM_ACTIONS, Pair

DEV_SEED = 1402


def test_exhaustive_dev_coverage_hit_and_second_stage():
    for order1, goal1, order2, goal2 in itertools.product((0, 1), repeat=4):
        env = Pair(DEV_SEED, order1, goal1, order2, goal2)
        f1 = env.start()
        assert f1.shape == (4, 78)
        assert f1.dtype == np.float32
        assert np.array_equal(f1, sw.frames(DEV_SEED, DELAY, order1, goal1))

        a1 = INSPECT_0 if (order1 ^ goal1) == 0 else INSPECT_1
        p1, f2 = env.act(a1)
        assert p1 == 1
        assert f2 is not None
        assert f2.shape == (4, 78)
        assert f2.dtype == np.float32
        assert np.array_equal(f2, sw.frames(DEV_SEED + 1, DELAY, order2, goal2))
        assert not env.done

        win2 = INSPECT_0 if (order2 ^ goal2) == 0 else INSPECT_1
        lose2 = INSPECT_1 if win2 == INSPECT_0 else INSPECT_0
        p2, f3 = env.act(win2)
        assert p2 == 1
        assert f3 is None
        assert env.done

        # Verify stage 2 miss also terminates with packet 0.
        env_miss2 = Pair(DEV_SEED, order1, goal1, order2, goal2)
        env_miss2.start()
        p1_b, f2_b = env_miss2.act(a1)
        assert p1_b == 1 and f2_b is not None
        p2_b, f3_b = env_miss2.act(lose2)
        assert p2_b == 0
        assert f3_b is None
        assert env_miss2.done


def test_first_stage_independence_and_no_stage2_leakage():
    calls = []
    real_frames = sw.frames
    real_response = sw.response

    def spy_frames(seed, d, order, goal):
        calls.append(("frames", seed, d, order, goal))
        return real_frames(seed, d, order, goal)

    def spy_response(seed, order, goal, action):
        calls.append(("response", seed, order, goal, action))
        return real_response(seed, order, goal, action)

    with patch.object(sw, "frames", side_effect=spy_frames), patch.object(
        sw, "response", side_effect=spy_response
    ):
        env_miss = Pair(DEV_SEED, 0, 0, 1, 1)
        assert calls == []

        f1_a = env_miss.start()
        assert calls == [("frames", DEV_SEED, 2, 0, 0)]

        # Miss action terminates without ever constructing stage 2 frames.
        p1, f2 = env_miss.act(INSPECT_1)
        assert p1 == 0
        assert f2 is None
        assert env_miss.done
        assert calls == [
            ("frames", DEV_SEED, 2, 0, 0),
            ("response", DEV_SEED, 0, 0, INSPECT_1),
        ]

        # Compare stage 1 frames across all second-stage factors.
        calls.clear()
        env_other = Pair(DEV_SEED, 0, 0, 0, 1)
        f1_b = env_other.start()
        assert np.array_equal(f1_a, f1_b)
        assert calls == [("frames", DEV_SEED, 2, 0, 0)]

        # Hit action constructs stage 2 frames only now.
        p1, f2 = env_other.act(INSPECT_0)
        assert p1 == 1 and f2 is not None
        assert calls == [
            ("frames", DEV_SEED, 2, 0, 0),
            ("response", DEV_SEED, 0, 0, INSPECT_0),
            ("frames", DEV_SEED + 1, 2, 0, 1),
        ]

        p2, f3 = env_other.act(INSPECT_1)
        assert p2 == 1 and f3 is None
        assert calls[-1] == ("response", DEV_SEED + 1, 0, 1, INSPECT_1)


def test_all_non_winning_stage1_actions_terminate():
    for a in range(NUM_ACTIONS):
        env = Pair(DEV_SEED, 0, 0, 1, 0)  # winning stage 1 action is INSPECT_0
        env.start()
        p1, f2 = env.act(a)
        if a == INSPECT_0:
            assert p1 == 1 and f2 is not None and not env.done
        else:
            assert p1 == 0 and f2 is None and env.done


def test_lifecycle_enforcement():
    env = Pair(DEV_SEED, 0, 0, 0, 0)
    with pytest.raises(RuntimeError):
        env.act(INSPECT_0)

    env.start()
    with pytest.raises(RuntimeError):
        env.start()

    p1, _ = env.act(INSPECT_1)  # miss
    assert p1 == 0
    with pytest.raises(RuntimeError):
        env.act(INSPECT_0)
    with pytest.raises(RuntimeError):
        env.start()

    env2 = Pair(DEV_SEED, 0, 0, 0, 0)
    env2.start()
    p1, f2 = env2.act(INSPECT_0)  # hit
    assert p1 == 1 and f2 is not None
    p2, f3 = env2.act(INSPECT_0)  # hit
    assert p2 == 1 and f3 is None
    with pytest.raises(RuntimeError):
        env2.act(INSPECT_0)


def test_validation():
    with pytest.raises(ValueError):
        Pair(-1, 0, 0, 0, 0)
    with pytest.raises(ValueError):
        Pair(True, 0, 0, 0, 0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Pair(DEV_SEED, 2, 0, 0, 0)
    with pytest.raises(ValueError):
        Pair(DEV_SEED, 0, -1, 0, 0)
    with pytest.raises(ValueError):
        Pair(DEV_SEED, 0, 0, 2, 0)
    with pytest.raises(ValueError):
        Pair(DEV_SEED, 0, 0, 0, False)  # type: ignore[arg-type]

    env = Pair(DEV_SEED, 0, 0, 0, 0)
    env.start()
    with pytest.raises(ValueError):
        env.act(-1)
    with pytest.raises(ValueError):
        env.act(NUM_ACTIONS)
    with pytest.raises(ValueError):
        env.act(True)  # type: ignore[arg-type]

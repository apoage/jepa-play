"""Tests for experiments.echo_world (J354 DEV seed 1402)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments import echo_world, sensor_world

DEV_SEED = 1402


def test_frames_echo_replaces_only_last_frame():
    for d in (1, 2, 3):
        for order in (0, 1):
            for goal in (0, 1):
                sf = sensor_world.frames(DEV_SEED, d, order, goal)
                ef = echo_world.frames(DEV_SEED, d, order, goal)
                assert ef.shape == (d + 2, echo_world.OBS_DIM)
                assert ef.dtype == np.float32
                np.testing.assert_array_equal(ef[:-1], sf[:-1])
                np.testing.assert_array_equal(ef[-1], ef[-2])
                assert not np.array_equal(ef[-1], sf[-1])


def test_prefixes_indistinguishable_until_echo():
    for order in (0, 1):
        for goal in (0, 1):
            f1 = echo_world.frames(DEV_SEED, 1, order, goal)
            f2 = echo_world.frames(DEV_SEED, 2, order, goal)
            f3 = echo_world.frames(DEV_SEED, 3, order, goal)
            # First 2 frames agree across all delays (echo at index 2 for d=1)
            np.testing.assert_array_equal(f1[:2], f2[:2])
            np.testing.assert_array_equal(f1[:2], f3[:2])
            # First 3 frames agree between d=2 and d=3 (echo at index 3 for d=2)
            np.testing.assert_array_equal(f2[:3], f3[:3])


def test_goal_always_visible_and_no_marker():
    for d in (1, 2, 3):
        for order in (0, 1):
            for goal in (0, 1):
                f = echo_world.frames(DEV_SEED, d, order, goal)
                req = f[0, 32:64]
                for t in range(f.shape[0]):
                    np.testing.assert_array_equal(f[t, 32:64], req)
                    # Trailing 14 dims must remain zero (no external marker)
                    assert np.all(f[t, 64:] == 0.0)


def test_action_outcomes_and_termination_all_depths():
    for d in (1, 2, 3):
        for order in (0, 1):
            for goal in (0, 1):
                target = 1 if (order ^ goal) == 0 else 2
                # Optimal advance to echo, then test every action at echo
                for echo_action in range(echo_world.NUM_ACTIONS):
                    ep = echo_world.Episode(DEV_SEED, d, order, goal)
                    obs = ep.start()
                    assert obs.shape == (echo_world.OBS_DIM,)
                    assert obs.dtype == np.float32
                    for _ in range(d + 1):
                        pkt, obs = ep.act(echo_world.ADVANCE)
                        assert pkt == 1
                        assert obs is not None
                    pkt, obs = ep.act(echo_action)
                    assert obs is None
                    assert pkt == (1 if echo_action == target else 0)
                    with pytest.raises(RuntimeError):
                        ep.act(0)

                # Non-advance before echo terminates immediately with packet 0
                for depth in range(d + 1):
                    for bad_action in range(1, echo_world.NUM_ACTIONS):
                        ep = echo_world.Episode(DEV_SEED, d, order, goal)
                        ep.start()
                        for _ in range(depth):
                            pkt, obs = ep.act(echo_world.ADVANCE)
                            assert pkt == 1
                            assert obs is not None
                        pkt, obs = ep.act(bad_action)
                        assert pkt == 0
                        assert obs is None
                        with pytest.raises(RuntimeError):
                            ep.act(0)


def test_training_data_dev_exact_sampling_and_padding():
    obs, actions, packets, valid = echo_world.training_data(seeds=(DEV_SEED,))
    n = 1 * len(echo_world.TRAIN_DELAYS) * 2 * 2
    assert obs.shape == (n, 5, 78)
    assert obs.dtype == np.float32
    assert actions.shape == (n, 5)
    assert actions.dtype == np.int32
    assert packets.shape == (n, 5)
    assert packets.dtype == np.int32
    assert valid.shape == (n, 5)
    assert valid.dtype == bool

    expected_actions = (
        np.random.default_rng(echo_world.ACTION_RNG_SEED)
        .choice(echo_world.NUM_ACTIONS, size=(n, 5), p=echo_world.ACTION_PROBS)
        .astype(np.int32)
    )

    idx = 0
    for d in echo_world.TRAIN_DELAYS:
        for order in (0, 1):
            for goal in (0, 1):
                # Valid mask is contiguous prefix starting at t=0
                v = valid[idx]
                assert v[0]
                t_len = int(np.sum(v))
                assert np.all(v[:t_len])
                assert not np.any(v[t_len:])
                # Executed actions match exact RNG sample
                np.testing.assert_array_equal(actions[idx, :t_len], expected_actions[idx, :t_len])
                # Padding is strictly zero
                assert np.all(obs[idx, t_len:] == 0.0)
                assert np.all(actions[idx, t_len:] == 0)
                assert np.all(packets[idx, t_len:] == 0)
                idx += 1

"""Tests for J345 sensor_world simulator (uses DEV seed 1402 and small mock seeds)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments import sensor_world as sw

DEV_SEED = 1402


def test_frames_shape_dtype_and_structure():
    for d in (1, 2, 3):
        f = sw.frames(DEV_SEED, d, order=0, goal=1)
        assert f.shape == (d + 2, 78)
        assert f.dtype == np.float32
        # Request vector is constant across all frames.
        for t in range(1, d + 2):
            assert np.array_equal(f[t, 32:64], f[0, 32:64])
        # Trailing dims 64..77 are always zero.
        assert np.all(f[:, 64:] == 0.0)
        # Final frame is zeros except [0]=1 and request [32:64].
        assert f[-1, 0] == 1.0
        assert np.all(f[-1, 1:32] == 0.0)


def test_order_invisible_after_initial_frame():
    for d in (1, 2, 3):
        for goal in (0, 1):
            f0 = sw.frames(DEV_SEED, d, order=0, goal=goal)
            f1 = sw.frames(DEV_SEED, d, order=1, goal=goal)
            # Initial frame differs because left/right swapped.
            assert not np.array_equal(f0[0, :32], f1[0, :32])
            # All subsequent frames are strictly identical across order.
            assert np.array_equal(f0[1:], f1[1:])


def test_no_future_context_across_delays():
    f1 = sw.frames(DEV_SEED, 1, order=0, goal=0)
    f2 = sw.frames(DEV_SEED, 2, order=0, goal=0)
    f3 = sw.frames(DEV_SEED, 3, order=0, goal=0)
    assert np.array_equal(f1[0], f2[0])
    assert np.array_equal(f1[0], f3[0])
    assert np.array_equal(f1[1], f2[1])
    assert np.array_equal(f2[1:3], f3[1:3])


def test_response_and_script_match():
    for order in (0, 1):
        for goal in (0, 1):
            f = sw.frames(DEV_SEED, 2, order, goal)
            chosen = sw.script(f)
            assert chosen in (sw.INSPECT_0, sw.INSPECT_1)
            assert sw.response(DEV_SEED, order, goal, chosen) == 1
            other = sw.INSPECT_1 if chosen == sw.INSPECT_0 else sw.INSPECT_0
            assert sw.response(DEV_SEED, order, goal, other) == 0
            for a in (0, 3, 4, 5, 6):
                assert sw.response(DEV_SEED, order, goal, a) == 0


def test_input_validation():
    with pytest.raises(ValueError):
        sw.frames(-1, 1, 0, 0)
    with pytest.raises(ValueError):
        sw.frames(DEV_SEED, 0, 0, 0)
    with pytest.raises(ValueError):
        sw.frames(DEV_SEED, 4, 0, 0)
    with pytest.raises(ValueError):
        sw.frames(DEV_SEED, True, 0, 0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        sw.frames(DEV_SEED, 1, 2, 0)
    with pytest.raises(ValueError):
        sw.frames(DEV_SEED, 1, 0, -1)
    with pytest.raises(ValueError):
        sw.response(DEV_SEED, 0, 0, 7)
    with pytest.raises(ValueError):
        sw.response(DEV_SEED, 0, 0, -1)
    with pytest.raises(ValueError):
        sw.script(np.zeros((1, 78), dtype=np.float32))
    with pytest.raises(ValueError):
        sw.script(np.zeros((3, 77), dtype=np.float32))


def test_training_data_padding_actions_and_shuffle():
    mock_seeds = [1402, 1403, 1404, 1405]
    obs_o, len_o, act_o, pkt_o = sw.training_data(mock_seeds, shuffled=False)
    obs_s, len_s, act_s, pkt_s = sw.training_data(mock_seeds, shuffled=True)

    n = len(mock_seeds) * 8
    assert obs_o.shape == (n, 4, 78)
    assert obs_o.dtype == np.float32
    assert len_o.shape == (n,) and len_o.dtype == np.int32
    assert act_o.shape == (n,) and act_o.dtype == np.int32
    assert pkt_o.shape == (n,) and pkt_o.dtype == np.int32

    # Same observations, lengths, and actions across observed and shuffled.
    assert np.array_equal(obs_o, obs_s)
    assert np.array_equal(len_o, len_s)
    assert np.array_equal(act_o, act_s)

    # Actions come from independent RNG seeded at 345.
    expected_actions = np.random.default_rng(345).integers(0, 7, size=n).astype(np.int32)
    assert np.array_equal(act_o, expected_actions)

    # Right padding is strictly zero for rows shorter than 4.
    for i in range(n):
        t = int(len_o[i])
        assert t in (3, 4)
        if t < 4:
            assert np.all(obs_o[i, t:, :] == 0.0)

    # Exact shuffle co-occurrence preservation within every action bucket.
    for a in range(sw.NUM_ACTIONS):
        mask = act_o == a
        assert int(pkt_o[mask].sum()) == int(pkt_s[mask].sum())
        assert np.array_equal(np.sort(pkt_o[mask]), np.sort(pkt_s[mask]))

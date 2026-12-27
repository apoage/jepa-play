"""Tests for J351-boundary-data using DEV seed (1402,) only."""

from __future__ import annotations

import numpy as np
import pytest

from experiments import boundary_data as bd
from experiments import probe_pair as pp
from experiments import sensor_world as sw

DEV_SEEDS = (1402,)


def test_shapes_dtypes_and_fixed_sampling_order() -> None:
    obs, actions, packets, valid = bd.training_data(seeds=DEV_SEEDS)
    n = 16
    assert obs.shape == (n, 8, 78)
    assert obs.dtype == np.float32
    assert actions.shape == (n, 2)
    assert actions.dtype == np.int32
    assert packets.shape == (n, 2)
    assert packets.dtype == np.int32
    assert valid.shape == (n, 2)
    assert valid.dtype == bool

    expected_sampled = np.random.default_rng(351).choice(
        7, size=(n, 2), p=[0.04, 0.40, 0.40, 0.04, 0.04, 0.04, 0.04]
    )
    assert np.all(valid[:, 0])
    assert np.array_equal(actions[:, 0], expected_sampled[:, 0])
    assert np.array_equal(actions[valid[:, 1], 1], expected_sampled[valid[:, 1], 1])


def test_all_16_cases_and_padding_on_miss() -> None:
    cases = bd.build_cases(DEV_SEEDS)
    assert len(cases) == 16
    expected_cases = [
        (1402, o1, g1, o2, g2)
        for o1 in (0, 1)
        for g1 in (0, 1)
        for o2 in (0, 1)
        for g2 in (0, 1)
    ]
    assert cases == expected_cases

    obs, actions, packets, valid = bd.training_data(seeds=DEV_SEEDS)
    assert np.isfinite(obs).all()

    for i, (seed, o1, g1, o2, g2) in enumerate(cases):
        expected_fr1 = sw.frames(seed, pp.DELAY, o1, g1)
        assert np.array_equal(obs[i, :4, :], expected_fr1)
        expected_pkt1 = sw.response(seed, o1, g1, int(actions[i, 0]))
        assert packets[i, 0] == expected_pkt1

        if expected_pkt1 == 1:
            assert valid[i, 1]
            expected_fr2 = sw.frames(seed + 1, pp.DELAY, o2, g2)
            assert np.array_equal(obs[i, 4:, :], expected_fr2)
            expected_pkt2 = sw.response(seed + 1, o2, g2, int(actions[i, 1]))
            assert packets[i, 1] == expected_pkt2
        else:
            assert not valid[i, 1]
            assert np.all(obs[i, 4:, :] == 0.0)
            assert actions[i, 1] == 0
            assert packets[i, 1] == 0


def test_no_second_obs_or_action_after_first_miss(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple] = []
    real_frames = sw.frames
    real_response = sw.response

    def tracked_frames(seed, delay, order, goal):
        calls.append(("frames", seed, order, goal))
        return real_frames(seed, delay, order, goal)

    def tracked_response(seed, order, goal, action):
        calls.append(("response", seed, order, goal, action))
        return real_response(seed, order, goal, action)

    monkeypatch.setattr(sw, "frames", tracked_frames)
    monkeypatch.setattr(sw, "response", tracked_response)

    obs, actions, packets, valid = bd.training_data(seeds=DEV_SEEDS)

    stage2_frame_calls = [c for c in calls if c[0] == "frames" and c[1] == 1403]
    stage2_resp_calls = [c for c in calls if c[0] == "response" and c[1] == 1403]
    num_hits = int(valid[:, 1].sum())

    assert len(stage2_frame_calls) == num_hits
    assert len(stage2_resp_calls) == num_hits


def test_invalid_seeds_rejected() -> None:
    with pytest.raises(ValueError):
        bd.training_data(seeds=())
    with pytest.raises(ValueError):
        bd.training_data(seeds=(1402, 1402))

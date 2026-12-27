"""Unit tests for J535-late-goal-data using DEV-only mock seeds 11, 12, 13."""

from __future__ import annotations

import numpy as np
import pytest

from experiments import late_goal_data

MOCK_SEEDS = (11, 12, 13)


@pytest.mark.parametrize("delay", (1, 3))
def test_build_shapes_dtypes_and_invariants(delay: int) -> None:
    obs, y = late_goal_data.build(MOCK_SEEDS, delay)

    expected_len = delay + 4
    assert obs.shape == (len(MOCK_SEEDS), 2, expected_len, 78)
    assert obs.dtype == np.float32
    assert y.shape == (len(MOCK_SEEDS), 2, 32)
    assert y.dtype == np.float32
    assert np.all(np.isfinite(obs))
    assert np.all(np.isfinite(y))

    # Zero goal vector throughout every frame.
    assert np.all(obs[..., 32:64] == 0.0)

    # Feedback slots: reset is (0, 0), all subsequent INSPECT_0 steps are (1, 0).
    assert np.all(obs[:, :, 0, 66] == 0.0)
    assert np.all(obs[:, :, 0, 67] == 0.0)
    assert np.all(obs[:, :, 1:, 66] == 1.0)
    assert np.all(obs[:, :, 1:, 67] == 0.0)

    # Paired checks across swapped preview orders.
    assert np.array_equal(obs[:, 0, 0], obs[:, 1, 0])
    assert np.array_equal(obs[:, 0, -1], obs[:, 1, -1])
    assert np.array_equal(y[:, 0], -y[:, 1])

    # Targets match observed preview difference and are non-trivial.
    assert np.array_equal(y, obs[:, :, 1, :32] - obs[:, :, 2, :32])
    assert np.all(np.linalg.norm(y, axis=-1) > 0.0)


def test_build_invalid_delay() -> None:
    with pytest.raises(ValueError):
        late_goal_data.build(MOCK_SEEDS, 0)
    with pytest.raises(ValueError):
        late_goal_data.build(MOCK_SEEDS, 4)

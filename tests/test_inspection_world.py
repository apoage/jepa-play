"""DEV tests for experiments/inspection_world.py (mock prices 1/2 and 1/4 only)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from experiments.inspection_world import (
    ABSTAIN,
    FRAME_DIM,
    INSPECT_0,
    INSPECT_COST,
    READ,
    SLOT_LAST,
    SLOT_PRICE,
    frame,
    play,
)


def test_frame_shape_dtype_and_slots() -> None:
    obs_reset = frame(None, 0.5)
    assert obs_reset.shape == (FRAME_DIM,)
    assert obs_reset.dtype == np.float32
    assert obs_reset[SLOT_PRICE] == np.float32(0.5)
    assert obs_reset[SLOT_LAST] == np.float32(0.0)
    nz = np.nonzero(obs_reset)[0]
    assert list(nz) == [SLOT_PRICE]

    obs_one = frame(1, 0.25)
    assert obs_one[SLOT_PRICE] == np.float32(0.25)
    assert obs_one[SLOT_LAST] == np.float32(1.0)
    assert set(np.nonzero(obs_one)[0].tolist()) == {SLOT_LAST, SLOT_PRICE}

    obs_zero = frame(0, 0.25)
    assert obs_zero[SLOT_PRICE] == np.float32(0.25)
    assert obs_zero[SLOT_LAST] == np.float32(-1.0)
    assert set(np.nonzero(obs_zero)[0].tolist()) == {SLOT_LAST, SLOT_PRICE}


def test_play_immediate_abstain_and_read_json_safe() -> None:
    res_abs = play((1, 1, 0, 0), 0.5, lambda _obs: ABSTAIN)
    assert res_abs == {"actions": [ABSTAIN], "depth": 0, "utility": 0.0, "illegal": False}
    json.dumps(res_abs)

    res_read = play((1, 1, 1, 0), 0.25, lambda _obs: READ)
    assert res_read["actions"] == [READ]
    assert res_read["depth"] == 0
    assert res_read["utility"] == pytest.approx(0.75 - 0.25)
    assert res_read["illegal"] is False
    json.dumps(res_read)


def test_play_inspect_and_illegal_boundaries() -> None:
    def inspect_then_read(_obs: np.ndarray) -> int:
        # Stateful counter closed over in policy
        inspect_then_read.calls += 1
        return INSPECT_0 if inspect_then_read.calls <= 4 else READ

    inspect_then_read.calls = 0
    res_ok = play((1, 0, 1, 0), 0.5, inspect_then_read)
    assert res_ok["actions"] == [INSPECT_0, INSPECT_0, INSPECT_0, INSPECT_0, READ]
    assert res_ok["depth"] == 4
    assert res_ok["utility"] == pytest.approx(0.0 - 4 * float(INSPECT_COST))
    assert res_ok["illegal"] is False

    # 5th inspect is illegal and ends with -1 - 4 * cost
    res_over = play((1, 0, 1, 0), 0.5, lambda _obs: INSPECT_0)
    assert res_over["actions"] == [INSPECT_0] * 5
    assert res_over["depth"] == 4
    assert res_over["utility"] == pytest.approx(-1.0 - 4 * float(INSPECT_COST))
    assert res_over["illegal"] is True

    # Unknown action at t=0 is illegal and ends with -1.0
    res_bad = play((0, 0, 0, 0), 0.25, lambda _obs: 3)
    assert res_bad["actions"] == [3]
    assert res_bad["depth"] == 0
    assert res_bad["utility"] == pytest.approx(-1.0)
    assert res_bad["illegal"] is True


def test_nonanticipation_same_prefix_same_observations() -> None:
    obs_a: list[np.ndarray] = []
    obs_b: list[np.ndarray] = []

    def make_policy(log: list[np.ndarray]):
        def choose(obs: np.ndarray) -> int:
            log.append(obs.copy())
            return INSPECT_0 if len(log) <= 2 else ABSTAIN

        return choose

    play((1, 0, 0, 0), 0.5, make_policy(obs_a))
    play((1, 0, 1, 1), 0.5, make_policy(obs_b))

    assert len(obs_a) == len(obs_b) == 3
    for a, b in zip(obs_a, obs_b):
        np.testing.assert_array_equal(a, b)

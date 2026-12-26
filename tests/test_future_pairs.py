"""Focused tests for experiments/future_pairs.py (J307)."""

from __future__ import annotations

import dataclasses

import numpy as np

from experiments.future_pairs import (
    DEFAULT_SEEDS,
    DELAYS,
    GOALS,
    MAX_LEN,
    MODES,
    OBS_DIM,
    ORDERS,
    FuturePairs,
    build_pairs,
)


def test_future_pairs_default_contract() -> None:
    pairs = build_pairs(seeds=(1402,))
    assert dataclasses.is_dataclass(pairs)
    assert isinstance(pairs, FuturePairs)
    assert tuple(DEFAULT_SEEDS) == tuple(range(307000, 307064))
    assert pairs.inputs.shape == (24, MAX_LEN, OBS_DIM)
    assert pairs.inputs.dtype == np.float32
    assert pairs.index.shape == (24,)
    assert pairs.index.dtype == np.int32
    assert pairs.match.shape == (24, 2)
    assert pairs.match.dtype == np.float32
    assert np.isfinite(pairs.inputs).all()
    assert np.isfinite(pairs.match).all()


def test_zero_after_fork_and_no_timing_or_action_channels() -> None:
    pairs = build_pairs(seeds=(1402,))
    n = pairs.inputs.shape[0]
    fork_vec = np.eye(32, dtype=np.float32)[0]

    for i in range(n):
        idx = int(pairs.index[i])
        assert 0 <= idx < MAX_LEN
        assert np.array_equal(pairs.inputs[i, idx, :32], fork_vec)
        assert np.all(pairs.inputs[i, idx + 1 :, :] == 0.0)

    # Reserved action slots 66:70 and remaining_frac slot 77 must be zero.
    assert np.all(pairs.inputs[:, :, 66:70] == 0.0)
    assert np.all(pairs.inputs[:, :, 77] == 0.0)


def test_one_hot_match_and_equal_frequencies_per_action() -> None:
    pairs = build_pairs(seeds=(1402,))
    assert np.all((pairs.match == 0.0) | (pairs.match == 1.0))
    assert np.all(pairs.match.sum(axis=1) == 1.0)
    assert pairs.match[:, 0].sum() == 12.0
    assert pairs.match[:, 1].sum() == 12.0


def test_paired_order_flip_and_identical_fork_obs() -> None:
    pairs = build_pairs(seeds=(1402,))
    # Nesting order: seeds x delays x orders x goals x modes
    n_modes = len(MODES)
    n_goals = len(GOALS)
    n_orders = len(ORDERS)
    n_delays = len(DELAYS)
    order_stride = n_goals * n_modes
    delay_stride = n_orders * order_stride
    seed_stride = n_delays * delay_stride

    for s_idx in range(1):
        for d_idx in range(n_delays):
            for g_idx in range(n_goals):
                for m_idx in range(n_modes):
                    i0 = (
                        s_idx * seed_stride
                        + d_idx * delay_stride
                        + 0 * order_stride
                        + g_idx * n_modes
                        + m_idx
                    )
                    i1 = i0 + order_stride
                    assert pairs.index[i0] == pairs.index[i1]
                    fork_t = int(pairs.index[i0])

                    # Final fork obs must be identical across order flip.
                    assert np.array_equal(
                        pairs.inputs[i0, fork_t], pairs.inputs[i1, fork_t]
                    )
                    # Only preview steps (t=1, t=2) may differ through fork.
                    for t in range(fork_t + 1):
                        if t in (1, 2):
                            assert not np.array_equal(
                                pairs.inputs[i0, t], pairs.inputs[i1, t]
                            )
                        else:
                            assert np.array_equal(
                                pairs.inputs[i0, t], pairs.inputs[i1, t]
                            )
                    # Order flip must give opposite match outcomes.
                    assert np.array_equal(pairs.match[i0], 1.0 - pairs.match[i1])

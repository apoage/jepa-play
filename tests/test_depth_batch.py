"""Unit tests for J342-depth-batch (DEV seed 1402 only)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments import control_traces as j264
from experiments import depth_batch, live_policy, live_updates
from experiments.branch_env import INSPECT_0, VEC_DIM
from jepa_play import read_action

DEV_SEED = 1402


def test_metadata_constants() -> None:
    assert depth_batch.ARMS == ("mixed", "timing")
    assert depth_batch.J313_TRAIN_SEEDS == tuple(range(342000, 342016))
    assert depth_batch.LIVE_TRAIN_SEEDS == tuple(range(342016, 342028))
    assert depth_batch.TRAIN_SEEDS == tuple(range(342000, 342028))
    assert depth_batch.TRAIN_DELAYS == (1, 2)
    assert depth_batch.MODE_NAMES == {
        "mixed": ("j313", "mixed"),
        "timing": ("j313", "timing"),
    }
    assert depth_batch.TOTAL_TRAIN_EPISODES == 3072


def test_invalid_arm_raises() -> None:
    with pytest.raises(ValueError, match="Unknown arm"):
        depth_batch.training_batch("unknown", j313_seeds=(DEV_SEED,), live_seeds=(DEV_SEED,))


def test_dev_batch_shapes_parity_and_masks() -> None:
    mixed = depth_batch.training_batch("mixed", j313_seeds=(DEV_SEED,), live_seeds=(DEV_SEED,))
    timing = depth_batch.training_batch("timing", j313_seeds=(DEV_SEED,), live_seeds=(DEV_SEED,))

    assert isinstance(mixed, j264.TrainingBatch)
    assert isinstance(timing, j264.TrainingBatch)

    n_j313 = 96
    n_live = 128
    assert mixed.observations.shape == (n_j313 + n_live, depth_batch.MAX_STEPS, read_action.OBS_DIM)
    assert timing.observations.shape == mixed.observations.shape
    assert np.array_equal(mixed.valid, timing.valid)

    # First 96 J313 demonstrations are identical across arms.
    assert np.array_equal(mixed.observations[:n_j313], timing.observations[:n_j313])
    assert np.array_equal(mixed.actions[:n_j313], timing.actions[:n_j313])
    assert np.array_equal(mixed.groups[:n_j313], timing.groups[:n_j313])

    # Determinism check.
    mixed_again = depth_batch.training_batch("mixed", j313_seeds=(DEV_SEED,), live_seeds=(DEV_SEED,))
    assert depth_batch.batch_hash(mixed) == depth_batch.batch_hash(mixed_again)

    cases = live_policy.build_cases(seeds=(DEV_SEED,))
    for idx, case in enumerate(cases):
        ep = n_j313 + idx
        seed, d1, goal, order, key_order, first, second = case
        q1_idx = d1 + 3
        q2_idx = q1_idx + 2

        valid_len = int(np.sum(timing.valid[ep]))
        m_acts = tuple(int(a) for a in mixed.actions[ep, :valid_len])
        t_acts = tuple(int(a) for a in timing.actions[ep, :valid_len])

        # Timing label parity with matched first="keep" J339 demo.
        expected_keep = list(live_updates.demo_actions(d1, goal, order, "keep", second))
        assert expected_keep[q1_idx] == read_action.READ
        expected_keep[q1_idx] = INSPECT_0
        assert t_acts == tuple(expected_keep)

        # Timing does INSPECT_0 twice instead of READ then INSPECT_0.
        assert m_acts[q1_idx] == read_action.READ
        assert m_acts[q1_idx + 1] == INSPECT_0
        assert t_acts[q1_idx] == INSPECT_0
        assert t_acts[q1_idx + 1] == INSPECT_0

        # Timing clean Q2 has zero READs.
        if second == "clean":
            assert read_action.READ not in t_acts
        else:
            assert t_acts.count(read_action.READ) == 1

        # Q2 observation current_vec and goal_vec match matched mixed first="keep".
        if first == "keep":
            assert np.array_equal(
                timing.observations[ep, q2_idx, : 2 * VEC_DIM],
                mixed.observations[ep, q2_idx, : 2 * VEC_DIM],
            )


def test_timing_neutral_vectors_and_indistinguishability_before_q2() -> None:
    # Two disjoint neutral draws per (seed, first), independent of targets.
    n0_k, n1_k, repl_k = depth_batch._timing_neutral_draws(DEV_SEED, "keep")
    n0_f, n1_f, repl_f = depth_batch._timing_neutral_draws(DEV_SEED, "flip")
    assert not np.allclose(n0_k, n1_k)
    assert not np.allclose(n0_f, n1_f)
    assert not np.allclose(n0_k, n0_f)
    assert not np.allclose(n1_k, n1_f)
    assert not np.allclose(repl_k, n0_k)
    assert not np.allclose(repl_f, n0_f)

    # Indistinguishability before Q2 across second modes and target flips.
    cases = live_policy.build_cases(seeds=(DEV_SEED,))
    timing = depth_batch.training_batch("timing", j313_seeds=(DEV_SEED,), live_seeds=(DEV_SEED,))
    n_j313 = 96

    by_prefix = {}
    q1_vecs_by_first = {"keep": [], "flip": []}
    r1_vecs_by_first = {"keep": [], "flip": []}
    for idx, case in enumerate(cases):
        ep = n_j313 + idx
        seed, d1, goal, order, key_order, first, second = case
        q1_idx = d1 + 3
        q2_idx = q1_idx + 2
        q1_vecs_by_first[first].append(timing.observations[ep, q1_idx, :VEC_DIM])
        r1_vecs_by_first[first].append(timing.observations[ep, q1_idx + 1, :VEC_DIM])

        key = (seed, d1, goal, order, key_order, first)
        prefix = timing.observations[ep, :q2_idx]
        if key in by_prefix:
            assert np.array_equal(prefix, by_prefix[key])
        else:
            by_prefix[key] = prefix

    for first in ("keep", "flip"):
        ref_q1 = q1_vecs_by_first[first][0]
        ref_r1 = r1_vecs_by_first[first][0]
        for v in q1_vecs_by_first[first]:
            assert np.array_equal(v, ref_q1)
        for v in r1_vecs_by_first[first]:
            assert np.array_equal(v, ref_r1)
        # No mem_reply at reply1 in timing arm.
    for idx, case in enumerate(cases):
        ep = n_j313 + idx
        d1 = case[1]
        assert timing.observations[ep, d1 + 4, read_action.MEM_REPLY_SLOT] == 0.0

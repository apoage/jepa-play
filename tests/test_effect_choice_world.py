"""Focused CPU tests for experiments/effect_choice_world.py (J826)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.effect_choice_world import (
    DEFAULT_SEED,
    conflict_index,
    fixed_position_baseline,
    hand_xor_ceiling,
    make,
    paired_flip,
    raw_sign_baseline,
    sample_key_vectors,
)


def test_shapes_dtypes_and_unit_magnitudes():
    inputs, outcomes = make(seed=DEFAULT_SEED, n=128)
    assert inputs.shape == (128, 2, 3)
    assert outcomes.shape == (128, 2, 2)
    assert inputs.dtype == np.float32
    assert outcomes.dtype == np.float32

    assert np.all(np.abs(inputs) == 1.0)
    assert np.all(np.abs(outcomes) == 1.0)


def test_exactly_one_conflicting_secondary():
    inputs, outcomes = make(seed=DEFAULT_SEED, n=512)
    # Primary signs match between inputs and outcomes
    assert np.array_equal(inputs[:, :, 2], outcomes[:, :, 0])
    # Public change bit is identical across both candidates
    assert np.array_equal(inputs[:, 0, 1], inputs[:, 1, 1])
    # Prior disagreement differs across the two candidates
    assert np.array_equal(inputs[:, 0, 0], -inputs[:, 1, 0])

    # Exactly one conflicting secondary per episode
    conflicts = (outcomes[:, :, 0] * outcomes[:, :, 1]) < 0
    assert np.all(conflicts.sum(axis=1) == 1)


def test_balance_and_no_marginal_leakage():
    n = 4096
    inputs, outcomes = make(seed=DEFAULT_SEED, n=n)
    targets = conflict_index(outcomes)

    # Target position is balanced around 0.5
    pos_rate = float(targets.mean())
    assert 0.46 < pos_rate < 0.54

    # Independent primary signs: each candidate ~50% +1, and uncorrelated
    p0 = inputs[:, 0, 2]
    p1 = inputs[:, 1, 2]
    assert 0.46 < float((p0 > 0).mean()) < 0.54
    assert 0.46 < float((p1 > 0).mean()) < 0.54
    assert abs(float(np.corrcoef(p0, p1)[0, 1])) < 0.05

    # Marginal features alone do not leak the target
    for feat_idx in (0, 1, 2):
        corr = float(np.corrcoef(inputs[:, 0, feat_idx], targets)[0, 1])
        assert abs(corr) < 0.05


def test_paired_flips_preserve_primary_and_change_choice():
    inputs, outcomes = make(seed=DEFAULT_SEED, n=256)
    flipped_inputs, flipped_outcomes = paired_flip(inputs, outcomes)

    # Prior disagreement and primary signs preserved
    assert np.array_equal(inputs[:, :, 0], flipped_inputs[:, :, 0])
    assert np.array_equal(inputs[:, :, 2], flipped_inputs[:, :, 2])
    assert np.array_equal(outcomes[:, :, 0], flipped_outcomes[:, :, 0])

    # Change bit flipped
    assert np.array_equal(inputs[:, :, 1], -flipped_inputs[:, :, 1])

    # Correct choice flipped for every episode
    t_orig = conflict_index(outcomes)
    t_flip = conflict_index(flipped_outcomes)
    assert np.all(t_flip == (1 - t_orig))

    # Hand XOR ceiling still achieves 100% on flipped batch
    assert np.array_equal(hand_xor_ceiling(flipped_inputs), t_flip)


def test_baselines_and_xor_ceiling():
    inputs, outcomes = make(seed=DEFAULT_SEED, n=2048)
    targets = conflict_index(outcomes)

    fixed_acc = float((fixed_position_baseline(inputs, 0) == targets).mean())
    raw_acc = float((raw_sign_baseline(inputs) == targets).mean())
    xor_acc = float((hand_xor_ceiling(inputs) == targets).mean())

    assert 0.46 < fixed_acc < 0.54
    assert 0.46 < raw_acc < 0.54
    assert xor_acc == 1.0


def test_sample_key_vectors_unit_norm():
    keys = sample_key_vectors(seed=DEFAULT_SEED, n=32, dim=32)
    assert keys.shape == (32, 2, 32)
    norms = np.linalg.norm(keys, axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_make_empty_and_invalid():
    inputs, outcomes = make(seed=DEFAULT_SEED, n=0)
    assert inputs.shape == (0, 2, 3)
    assert outcomes.shape == (0, 2, 2)
    with pytest.raises(ValueError):
        make(seed=DEFAULT_SEED, n=-1)

"""Tiny CPU tests for experiments.report_train."""

from __future__ import annotations

import numpy as np

from experiments.report_train import make


def test_shapes_dtypes_and_determinism():
    obs1, signs1, correct1 = make(seed=900000, batch=512)
    obs2, signs2, correct2 = make(seed=900000, batch=512)
    obs3, signs3, correct3 = make(seed=900001, batch=512)

    assert obs1.shape == (512, 4, 32)
    assert obs1.dtype == np.float32
    assert signs1.shape == (512, 2)
    assert signs1.dtype == np.float32
    assert correct1.shape == (512, 4)
    assert correct1.dtype == np.bool_

    np.testing.assert_array_equal(obs1, obs2)
    np.testing.assert_array_equal(signs1, signs2)
    np.testing.assert_array_equal(correct1, correct2)

    assert not np.array_equal(obs1, obs3)
    assert not np.array_equal(signs1, signs3)


def test_key_geometry_and_signs():
    obs, signs, correct = make(seed=900000, batch=1024)
    keys = obs[:, :, :31]
    tick_signs = obs[:, :, 31]

    # A ticks are query * query >= 0; B ticks are distractor * query (can be negative).
    a_keys = keys[correct].reshape(1024, 2, 31)
    b_keys = keys[~correct].reshape(1024, 2, 31)
    assert np.all(a_keys >= 0.0)
    np.testing.assert_allclose(a_keys.sum(axis=-1), 1.0, atol=1e-6)
    assert np.abs(b_keys.sum(axis=-1)).max() <= 1.0
    np.testing.assert_array_equal(a_keys[:, 0, :], a_keys[:, 1, :])
    np.testing.assert_array_equal(b_keys[:, 0, :], b_keys[:, 1, :])
    assert np.any(b_keys < 0.0)

    # All tick signs and target signs are strictly in {-1, +1}.
    assert set(np.unique(tick_signs)).issubset({-1.0, 1.0})
    assert set(np.unique(signs)).issubset({-1.0, 1.0})


def test_both_layouts_and_balancing():
    obs, signs, correct = make(seed=900000, batch=2048)
    abab = np.array([True, False, True, False])
    baba = np.array([False, True, False, True])

    is_abab = np.all(correct == abab, axis=1)
    is_baba = np.all(correct == baba, axis=1)
    assert np.all(is_abab | is_baba)
    assert is_abab.any() and is_baba.any()

    # Fair-coin layout balance (within generous finite-sample tolerance).
    frac_abab = float(np.mean(is_abab))
    assert 0.44 <= frac_abab <= 0.56

    # Fair-coin sign balance and no fixed distractor-sign correlation.
    tick_signs = obs[:, :, 31]
    frac_pos = float(np.mean(tick_signs > 0.0))
    assert 0.46 <= frac_pos <= 0.54
    b_signs = tick_signs[~correct].reshape(2048, 2)
    corr = float(np.corrcoef(b_signs.ravel(), signs.ravel())[0, 1])
    assert abs(corr) < 0.1


def test_exact_reconstruction():
    obs, signs, correct = make(seed=12345, batch=256)
    reconstructed = obs[:, :, 31][correct].reshape(256, 2)
    np.testing.assert_array_equal(reconstructed, signs)

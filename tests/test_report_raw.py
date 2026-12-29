"""Tests for J909 raw history query and key observations."""

from __future__ import annotations

import numpy as np
import pytest

from experiments import keyed_history, report_raw, report_train


def test_make_matches_report_train_exact():
    for seed, batch in ((900000, 64), (12345, 17), (7, 0)):
        obs_ref, signs_ref, correct_ref = report_train.make(seed=seed, batch=batch)
        query, keys, observed, clean, mask = report_raw.make(seed=seed, batch=batch)

        assert query.shape == (batch, 31) and query.dtype == np.float32
        assert keys.shape == (batch, 4, 31) and keys.dtype == np.float32
        assert observed.shape == (batch, 4) and observed.dtype == np.float32
        assert clean.shape == (batch, 2) and clean.dtype == np.float32
        assert mask.shape == (batch, 4) and mask.dtype == bool

        np.testing.assert_array_equal(keys * query[:, None, :], obs_ref[:, :, :31])
        np.testing.assert_array_equal(observed, obs_ref[:, :, 31])
        np.testing.assert_array_equal(clean, signs_ref)
        np.testing.assert_array_equal(mask, correct_ref)

        if batch > 0:
            np.testing.assert_allclose(np.linalg.norm(query, axis=-1), 1.0, atol=1e-5)
            np.testing.assert_allclose(np.linalg.norm(keys, axis=-1), 1.0, atol=1e-5)
            assert set(np.unique(observed)).issubset({-1.0, 1.0})


def test_make_negative_batch_raises():
    with pytest.raises(ValueError):
        report_raw.make(batch=-1)


@pytest.mark.parametrize("mode", ("clean", "first_ok", "first_void", "first_flip"))
@pytest.mark.parametrize("control", ("normal", "swap", "erase"))
@pytest.mark.parametrize("layout", ("ABAB", "BABA", "AABB"))
def test_held_matches_keyed_history_prefix(mode, control, layout):
    rng = np.random.default_rng(42)
    n = 6
    cue = rng.standard_normal((n, 31)).astype(np.float32)
    cue /= np.linalg.norm(cue, axis=1, keepdims=True)
    seeds = np.array([101, 102, 101, 103, 104, 105], dtype=np.int64)
    batch = {"mode": mode, "cue": cue, "seed": seeds}

    for sign in (-1, 1):
        for distractor in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            obs_ref = keyed_history.prefix(batch, sign, distractor, layout, control=control)
            query, keys, observed = report_raw.held(batch, sign, distractor, layout, control=control)

            assert query.shape == (n, 31) and query.dtype == np.float32
            assert keys.shape == (n, 4, 31) and keys.dtype == np.float32
            assert observed.shape == (n, 4) and observed.dtype == np.float32

            np.testing.assert_array_equal(keys * query[:, None, :], obs_ref[:, :, :31])
            np.testing.assert_array_equal(observed, obs_ref[:, :, 31])

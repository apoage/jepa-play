"""Deterministic geometric tests for experiments.dense_view."""

from __future__ import annotations

import numpy as np
import pytest

from experiments import dense_view


def test_matrix_deterministic_and_orthogonal() -> None:
    for seed in (1402, 1403):
        m1 = dense_view.matrix(seed)
        m2 = dense_view.matrix(seed)
        assert m1.shape == (30, 30)
        assert m1.dtype == np.float32
        assert np.array_equal(m1, m2)

        gram = m1.astype(np.float64) @ m1.astype(np.float64).T
        assert np.allclose(gram, np.eye(30), atol=1e-5)

        gram_t = m1.astype(np.float64).T @ m1.astype(np.float64)
        assert np.allclose(gram_t, np.eye(30), atol=1e-5)

        det = np.linalg.det(m1.astype(np.float64))
        assert np.isclose(abs(det), 1.0, atol=1e-5)

    assert not np.allclose(dense_view.matrix(1402), dense_view.matrix(1403))


def test_matrix_matches_seedsequence_qr_spec() -> None:
    seed = 1402
    rng = np.random.default_rng(np.random.SeedSequence([427000, seed]))
    raw = rng.standard_normal((30, 30))
    q, r = np.linalg.qr(raw)
    signs = np.where(np.diag(r) >= 0.0, 1.0, -1.0)
    expected = (q * signs).astype(np.float32)
    assert np.array_equal(dense_view.matrix(seed), expected)


def test_apply_preserves_indices_and_norms_and_returns_fresh() -> None:
    rng = np.random.default_rng(1402)
    obs = rng.standard_normal(78).astype(np.float32)
    obs_copy = obs.copy()
    mat = dense_view.matrix(1402)

    out = dense_view.apply(obs, mat)

    assert out.shape == (78,)
    assert out.dtype == np.float32
    assert out is not obs
    # Original input is never mutated.
    assert np.array_equal(obs, obs_copy)

    # Indices 0 and 2 preserved in both current (0:32) and goal (32:64).
    for idx in (0, 2, 32, 34):
        assert out[idx] == obs[idx]

    # Tail >= 64 (including action feedback) preserved exactly.
    assert np.array_equal(out[64:], obs[64:])

    # Norms preserved in the 30-D transformed subspace of current and goal.
    t_idx = dense_view.TRANSFORM_INDICES
    assert np.isclose(
        np.linalg.norm(out[t_idx]), np.linalg.norm(obs[t_idx]), rtol=1e-5, atol=1e-5
    )
    assert np.isclose(
        np.linalg.norm(out[t_idx + 32]),
        np.linalg.norm(obs[t_idx + 32]),
        rtol=1e-5,
        atol=1e-5,
    )

    # Equality: same matrix gives identical output; changing tail does not affect 0:64.
    assert np.array_equal(out, dense_view.apply(obs, mat))
    obs_tail = obs.copy()
    obs_tail[64:] = -obs_tail[64:] + 1.0
    out_tail = dense_view.apply(obs_tail, mat)
    assert np.array_equal(out_tail[:64], out[:64])
    assert np.array_equal(out_tail[64:], obs_tail[64:])

    # Changing clock/preserved indices (0, 2, 32, 34) does not leak into transformed subspace.
    obs_clock = obs.copy()
    obs_clock[[0, 2, 32, 34]] += 10.0
    out_clock = dense_view.apply(obs_clock, mat)
    assert np.array_equal(out_clock[t_idx], out[t_idx])
    assert np.array_equal(out_clock[t_idx + 32], out[t_idx + 32])
    assert np.array_equal(out_clock[64:], out[64:])


def test_apply_rejects_bad_shapes() -> None:
    mat = dense_view.matrix(1402)
    with pytest.raises(ValueError):
        dense_view.apply(np.zeros(77, dtype=np.float32), mat)
    with pytest.raises(ValueError):
        dense_view.apply(np.zeros(78, dtype=np.float32), np.eye(29, dtype=np.float32))

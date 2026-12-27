"""Mock CPU unit tests for experiments/spelling_map.py (J550)."""

from __future__ import annotations

import inspect

import jax
import jax.numpy as jnp
import numpy as np

from experiments.spelling_map import DEPLOY_ROWS, FEATURE_DIM, MAP_NAMES, RANK, encode, maps


def test_encode_shape_finite_unit_norm_and_casefold():
    names = ["Alpha", "alpha", "βeta", "gamma", "delta"]
    x = encode(names)
    assert x.shape == (5, FEATURE_DIM)
    assert x.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(x)))
    norms = jnp.linalg.norm(x, axis=1)
    np.testing.assert_allclose(np.asarray(norms), np.ones(5), atol=1e-5)
    np.testing.assert_allclose(np.asarray(x[0]), np.asarray(x[1]), atol=1e-6)


def test_maps_names_shapes_finite_opposite_rows_and_norms():
    rng = jax.random.PRNGKey(123)
    k1, k2 = jax.random.split(rng)
    names = [f"word_{i}" for i in range(80)]
    xtrain = encode(names)
    y = jax.random.normal(k1, (80, 48), dtype=jnp.float32)

    out = maps(xtrain, y, seed=55000)
    assert set(out.keys()) == set(MAP_NAMES)

    expected_half_norm = float(RANK) ** 0.5
    for name, mat in out.items():
        assert mat.shape == (DEPLOY_ROWS, FEATURE_DIM), name
        assert mat.dtype == jnp.float32, name
        assert bool(jnp.all(jnp.isfinite(mat))), name
        top, bot = mat[:RANK], mat[RANK:]
        np.testing.assert_allclose(np.asarray(bot), np.asarray(-top), atol=1e-6, err_msg=name)
        half_norm = float(jnp.linalg.norm(top))
        np.testing.assert_allclose(half_norm, expected_half_norm, atol=1e-4, err_msg=name)

    # Confirm deterministic with same seed and independent of extra keys
    out2 = maps(xtrain, y, seed=55000)
    for name in MAP_NAMES:
        np.testing.assert_allclose(np.asarray(out[name]), np.asarray(out2[name]), atol=1e-6)

    # Different seed changes stochastic maps, leaves deterministic maps unchanged
    out_other = maps(xtrain, y, seed=55001)
    for det_name in ("teacher", "authored", "spelling"):
        np.testing.assert_allclose(np.asarray(out[det_name]), np.asarray(out_other[det_name]), atol=1e-6)
    for stoch_name in ("shuffled", "matched", "gaussian", "orthogonal"):
        assert not np.allclose(np.asarray(out[stoch_name]), np.asarray(out_other[stoch_name]))

    # Maps signature accepts only (xtrain, y, seed) — no labels parameter
    assert list(inspect.signature(maps).parameters.keys()) == ["xtrain", "y", "seed"]
    assert k2 is not None

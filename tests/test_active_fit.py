"""DEV CPU unit tests for experiments/active_fit.py (mock arrays only)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import active_fit
from jepa_play import policy_step, recurrent


def _make_mock_params(seed: int = 0) -> dict[str, jax.Array]:
    rng = np.random.default_rng(seed)
    canon_w1, canon_b1 = policy_step._canonical_alignment_rows()

    w1 = rng.normal(0.0, 0.1, size=recurrent.PARAM_SHAPES["w1"]).astype(np.float32)
    b1 = rng.normal(0.0, 0.05, size=recurrent.PARAM_SHAPES["b1"]).astype(np.float32)
    w1[: policy_step.ALIGNED_ROWS, :] = canon_w1
    b1[: policy_step.ALIGNED_ROWS] = canon_b1

    params: dict[str, jax.Array] = {
        "w1": jnp.asarray(w1, dtype=jnp.float32),
        "b1": jnp.asarray(b1, dtype=jnp.float32),
        "wz": jnp.asarray(
            rng.normal(0.0, 0.1, size=recurrent.PARAM_SHAPES["wz"]).astype(np.float32)
        ),
        "bz": jnp.asarray(
            rng.normal(0.0, 0.05, size=recurrent.PARAM_SHAPES["bz"]).astype(np.float32)
        ),
        "wh": jnp.asarray(
            rng.normal(0.0, 0.1, size=recurrent.PARAM_SHAPES["wh"]).astype(np.float32)
        ),
        "bh": jnp.asarray(
            rng.normal(0.0, 0.05, size=recurrent.PARAM_SHAPES["bh"]).astype(np.float32)
        ),
        "wa": jnp.asarray(
            rng.normal(0.0, 0.1, size=recurrent.PARAM_SHAPES["wa"]).astype(np.float32)
        ),
        "ba": jnp.asarray(
            rng.normal(0.0, 0.05, size=recurrent.PARAM_SHAPES["ba"]).astype(np.float32)
        ),
        "h0": jnp.asarray(
            rng.normal(0.0, 0.1, size=(recurrent.STATE_DIM,)).astype(np.float32)
        ),
        "read_w": jnp.asarray(
            rng.normal(0.0, 0.1, size=(recurrent.STATE_DIM,)).astype(np.float32)
        ),
        "read_b": jnp.asarray([0.0], dtype=jnp.float32),
    }
    policy_step.validate_alignment(params)
    return params


def _make_mock_variable_batch(
    lengths: list[int], seed: int = 1
) -> tuple[jax.Array, jax.Array, jax.Array]:
    rng = np.random.default_rng(seed)
    n = len(lengths)
    x = np.zeros((n, 5, recurrent.OBS_DIM), dtype=np.float32)
    prices = rng.choice([0.25, 0.5], size=(n,)).astype(np.float32)
    for i, length in enumerate(lengths):
        x[i, :length, 69] = prices[i]
        if length > 1:
            x[i, 1:length, 68] = rng.choice([-1.0, 1.0], size=(length - 1,)).astype(
                np.float32
            )
    y = rng.choice([1, 5, 6], size=(n,)).astype(np.int32)
    return (
        jnp.asarray(x),
        jnp.asarray(lengths, dtype=jnp.int32),
        jnp.asarray(y),
    )


def test_logits_matches_manual_rollout_for_unequal_lengths():
    params = _make_mock_params(seed=0)
    lengths = [1, 2, 3, 5]
    x, len_arr, _ = _make_mock_variable_batch(lengths, seed=2)

    lg = active_fit.logits(params, x, len_arr)
    assert lg.shape == (4, 7)
    assert lg.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(lg)))

    for i, length in enumerate(lengths):
        s = params["h0"]
        for t in range(length):
            out = policy_step.step(params, x[i, t, :], s, aligned=True)
            s = out.state
        np.testing.assert_allclose(
            np.asarray(lg[i]), np.asarray(out.logits), rtol=1e-6, atol=1e-6
        )


def test_fit_one_step_updates_only_48_active_input_weights():
    params = _make_mock_params(seed=3)
    x, len_arr, y = _make_mock_variable_batch([1, 2, 4, 5], seed=4)

    new_params = active_fit.fit(params, x, len_arr, y, steps=1)

    assert set(new_params.keys()) == set(params.keys())
    for k in params:
        if k != "w1":
            np.testing.assert_array_equal(np.asarray(new_params[k]), np.asarray(params[k]))

    old_w1 = np.asarray(params["w1"])
    new_w1 = np.asarray(new_params["w1"])

    mask = np.zeros_like(old_w1, dtype=bool)
    mask[64:, 68:70] = True
    assert int(mask.sum()) == 48
    np.testing.assert_array_equal(new_w1[~mask], old_w1[~mask])
    assert np.any(new_w1[mask] != old_w1[mask])

    policy_step.validate_alignment(new_params)


def test_validation_rejects_bad_inputs():
    params = _make_mock_params(seed=5)
    x, len_arr, y = _make_mock_variable_batch([1, 3], seed=6)

    with pytest.raises(ValueError):
        active_fit.logits(params, x[:, :4, :], len_arr)
    with pytest.raises(ValueError):
        active_fit.logits(params, x, jnp.asarray([0, 3], dtype=jnp.int32))
    with pytest.raises(ValueError):
        active_fit.logits(params, x, jnp.asarray([1, 6], dtype=jnp.int32))
    with pytest.raises(ValueError):
        active_fit.logits(params, x, jnp.asarray([1.0, 3.0], dtype=jnp.float32))
    with pytest.raises(ValueError):
        active_fit.fit(params, x, len_arr, y, steps=-1)
    with pytest.raises(ValueError):
        bad_params = dict(params)
        bad_params["w1"] = params["w1"].at[0, 0].set(99.0)
        active_fit.logits(bad_params, x, len_arr)


def test_reject_invalid_frozen_weights_before_prediction_or_fit():
    params = _make_mock_params(seed=5)
    x, lengths, y = _make_mock_variable_batch([1, 3], seed=6)
    for bad in (dict(params, bh=params["bh"].at[0].set(jnp.inf)),
                dict(params, read_b=jnp.zeros(2, dtype=jnp.float32))):
        with pytest.raises(ValueError):
            active_fit.logits(bad, x, lengths)
        with pytest.raises(ValueError):
            active_fit.fit(bad, x, lengths, y, steps=1)

"""DEV CPU unit tests for experiments/input_fit.py (mock arrays only)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import input_fit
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


def _make_mock_batch(batch_size: int = 4, seed: int = 1) -> tuple[jax.Array, jax.Array]:
    rng = np.random.default_rng(seed)
    x = np.zeros((batch_size, 5, recurrent.OBS_DIM), dtype=np.float32)
    x[:, :4, 66] = rng.choice([-1.0, 1.0], size=(batch_size, 4)).astype(np.float32)
    x[:, 4, 67] = rng.uniform(0.1, 0.9, size=(batch_size,)).astype(np.float32)
    y = rng.choice([5, 6], size=(batch_size,)).astype(np.int32)
    return jnp.asarray(x), jnp.asarray(y)


def test_logits_matches_independent_step_rollout_and_reset():
    params = _make_mock_params(seed=0)
    x, _ = _make_mock_batch(batch_size=3, seed=2)

    lg = input_fit.logits(params, x, reset=False)
    assert lg.shape == (3, 7)
    assert lg.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(lg)))

    # Independent manual rollout without reset
    h0 = jnp.broadcast_to(params["h0"][None, :], (3, recurrent.STATE_DIM))
    s = h0
    for t in range(5):
        out = policy_step.step(params, x[:, t, :], s, aligned=True)
        s = out.state
    np.testing.assert_allclose(np.asarray(lg), np.asarray(out.logits), rtol=1e-6, atol=1e-6)

    # With reset=True, state becomes h0 immediately before the 5th frame (t=4)
    lg_reset = input_fit.logits(params, x, reset=True)
    out_reset = policy_step.step(params, x[:, 4, :], h0, aligned=True)
    np.testing.assert_allclose(
        np.asarray(lg_reset), np.asarray(out_reset.logits), rtol=1e-6, atol=1e-6
    )


def test_fit_one_step_updates_only_48_input_weights():
    params = _make_mock_params(seed=3)
    x, y = _make_mock_batch(batch_size=4, seed=4)

    new_params = input_fit.fit(params, x, y, steps=1)

    assert set(new_params.keys()) == set(params.keys())
    # All non-w1 parameters are byte-identical
    for k in params:
        if k != "w1":
            np.testing.assert_array_equal(np.asarray(new_params[k]), np.asarray(params[k]))

    old_w1 = np.asarray(params["w1"])
    new_w1 = np.asarray(new_params["w1"])

    # Outside w1[64:, 66:68], w1 must be unchanged
    mask = np.zeros_like(old_w1, dtype=bool)
    mask[64:, 66:68] = True
    assert int(mask.sum()) == 48
    np.testing.assert_array_equal(new_w1[~mask], old_w1[~mask])

    # Inside w1[64:, 66:68], at least some weights should update
    assert np.any(new_w1[mask] != old_w1[mask])

    # Canonical alignment must still validate
    policy_step.validate_alignment(new_params)


def test_validation_rejects_bad_inputs():
    params = _make_mock_params(seed=5)
    x, y = _make_mock_batch(batch_size=2, seed=6)

    with pytest.raises(ValueError):
        input_fit.logits(params, x[:, :4, :])
    with pytest.raises(ValueError):
        input_fit.fit(params, x, y, steps=-1)
    with pytest.raises(ValueError):
        bad_params = dict(params)
        bad_params["w1"] = params["w1"].at[0, 0].set(99.0)
        input_fit.logits(bad_params, x)

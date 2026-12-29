"""Unit tests for experiments/return_core.py (J752) on small synthetic fixtures."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import return_core
from jepa_play import predictive


def _make_fixture(n: int = 8, t: int = 7, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    mask = np.ones((n, t), dtype=bool)
    mask[:, -1] = False
    return {
        "x": rng.normal(size=(n, t, 32)).astype(np.float32),
        "actions": rng.integers(0, 3, size=(n, t), dtype=np.int32),
        "mask": mask,
        "current": rng.normal(size=(n, 32)).astype(np.float32),
        "future": rng.normal(size=(n, 2, 32)).astype(np.float32),
        # Extra metadata that must never enter context
        "seed": np.arange(n, dtype=np.int32),
        "delay": np.ones(n, dtype=np.int32),
        "order": np.zeros(n, dtype=np.int32),
        "slot": np.arange(n, dtype=np.int32) % 2,
    }


@pytest.mark.parametrize("arm", return_core.ARMS)
def test_fit_and_predict_shapes_and_finite(arm: str) -> None:
    data = _make_fixture(n=8, t=7, seed=1)
    params, target, losses = return_core.fit(data, arm=arm, seed=42, steps=2, width=16)

    assert all(k not in params for k in predictive.SUP_KEYS)
    assert params["action_emb"].shape == (4, 32)
    assert losses.shape == (2,)
    assert bool(jnp.all(jnp.isfinite(losses)))

    preds, targets = return_core.predict(params, target, data, arm=arm)
    assert preds.shape == (8, 2, 32)
    assert targets.shape == (8, 2, 32)
    assert bool(jnp.all(jnp.isfinite(preds)))
    assert bool(jnp.all(jnp.isfinite(targets)))


def test_no_future_or_metadata_leakage() -> None:
    data = _make_fixture(n=6, t=6, seed=2)
    params, target, _ = return_core.fit(data, arm="jepa", seed=7, steps=2, width=16)

    preds_a, _ = return_core.predict(params, target, data, arm="jepa")

    tampered = dict(data)
    tampered["future"] = data["future"] + 100.0
    tampered["seed"] = data["seed"] + 999
    tampered["delay"] = data["delay"] + 50
    tampered["order"] = 1 - data["order"]
    tampered["slot"] = 1 - data["slot"]
    preds_b, _ = return_core.predict(params, target, tampered, arm="jepa")

    np.testing.assert_allclose(np.asarray(preds_a), np.asarray(preds_b), rtol=0.0, atol=0.0)


def test_erased_arm_action_insensitivity() -> None:
    data = _make_fixture(n=6, t=6, seed=3)
    params, target, _ = return_core.fit(data, arm="erased", seed=11, steps=2, width=16)

    preds_a, _ = return_core.predict(params, target, data, arm="erased")

    alt = dict(data)
    alt["actions"] = (data["actions"] + 1) % 3
    preds_b, _ = return_core.predict(params, target, alt, arm="erased")

    np.testing.assert_allclose(np.asarray(preds_a), np.asarray(preds_b), rtol=0.0, atol=0.0)


def test_supervised_returns_raw_future_target() -> None:
    data = _make_fixture(n=5, t=6, seed=4)
    params, target, _ = return_core.fit(data, arm="supervised", seed=13, steps=2, width=16)

    _, targets = return_core.predict(params, target, data, arm="supervised")
    np.testing.assert_allclose(np.asarray(targets), data["future"], rtol=0.0, atol=1e-6)


def test_forecast_does_not_require_target_encoder_or_outcomes():
    data = _make_fixture()
    params = return_core._init_params(jax.random.PRNGKey(11), width=38)
    prediction = return_core.forecast(params, data["x"], data["actions"], data["mask"], data["current"])
    assert prediction.shape == (8, 2, 32)
    assert np.isfinite(prediction).all()

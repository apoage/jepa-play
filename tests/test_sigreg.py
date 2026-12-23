"""SIGReg: low for a unit Gaussian, high for anything collapsed, and a gradient that can repair it."""
import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jepa_play.sigreg import epps_pulley, sigreg

KEY = jax.random.key(0)
GAUSSIAN = jax.random.normal(jax.random.key(1), (256, 32))


def test_low_for_a_unit_gaussian_and_high_for_collapsed_batches():
    good = float(sigreg(GAUSSIAN, KEY))
    point = float(sigreg(jnp.zeros((256, 32)), KEY))
    line = float(sigreg(GAUSSIAN[:, :1] * jnp.ones(32), KEY))
    assert 0 < good < 0.02
    assert point > 20 * good and line > 5 * good


@pytest.mark.parametrize("change", [lambda x: 0.3 * x, lambda x: 3 * x, lambda x: x + 1])
def test_wrong_size_or_centre_costs(change):
    assert float(sigreg(change(GAUSSIAN), KEY)) > 5 * float(sigreg(GAUSSIAN, KEY))


def test_gradient_is_finite_not_zero_and_spreads_a_nearly_collapsed_batch():
    vectors = 0.01 * GAUSSIAN + 0.5
    slope = jax.grad(sigreg)(vectors, KEY)
    assert jnp.isfinite(slope).all() and jnp.abs(slope).max() > 0
    slope = jax.jit(jax.grad(sigreg))
    for i in range(300):
        vectors = vectors - 100 * slope(vectors, jax.random.key(i))
    assert float(vectors.std(0).min()) > 0.5


def test_no_batch_size_factor():
    # The same points twice: without the factor the value does not move.
    assert float(sigreg(jnp.tile(GAUSSIAN, (2, 1)), KEY)) == pytest.approx(float(sigreg(GAUSSIAN, KEY)), rel=1e-4)


def test_same_statistic_as_jepax():
    path = Path(__file__).resolve().parents[1] / "third_party/jepax/jepax/losses.py"
    if not path.exists():
        pytest.skip("jepax is not on this machine")
    spec = importlib.util.spec_from_file_location("jepax_losses", path)
    jepax = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(jepax)
    for x in (GAUSSIAN, 0.2 * GAUSSIAN + 1):
        np.testing.assert_allclose(epps_pulley(x), jepax.epps_pulley(x), rtol=1e-3, atol=1e-6)

import jax
import jax.numpy as jnp
import numpy as np

from experiments import undo_fit


def test_margin_antisymmetric_and_target_stopped():
    a, target, sensor = map(jnp.asarray, undo_fit.examples())
    w = jnp.eye(8)
    prior = a @ undo_fit.projection()
    p = undo_fit.margin(w, prior, prior[:, ::-1], prior)
    q = undo_fit.margin(w, prior[:, ::-1], prior, prior)
    assert (p > 0).all()
    np.testing.assert_array_equal(p, -q)
    dw, dy = jax.grad(undo_fit.loss, argnums=(0, 2))(w, a, target, sensor)
    assert (dw != 0).any() and np.isfinite(dw).all()
    assert not dy.any()

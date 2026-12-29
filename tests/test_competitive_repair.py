import jax
import jax.numpy as jnp
import numpy as np

from experiments import competitive_repair as cr
from experiments import role_operator, route_sensor


def scene():
    z = jax.random.normal(jax.random.PRNGKey(6), (2, 5, 32))
    pair = jnp.array([[1, 3], [0, 4]])
    obs = route_sensor.project(z)[jnp.arange(2)[:, None], jnp.array([[1, 2], [0, 4]])]
    return z, pair, obs


def test_competing_readings_follow_sources():
    z, pair, obs = scene()
    p = cr.params(11)
    assert sum(v.size for v in p.values()) == 65
    expected = [[False, False, True, True, False], [False] * 5]
    np.testing.assert_array_equal(cr.score(p, z, pair, obs) > 0, expected)
    np.testing.assert_array_equal(cr.masked(p, z, pair, obs.at[:, :, :2].add(50)) > 0, expected)
    np.testing.assert_allclose(cr.confidence(p, z, pair[:, ::-1], obs[:, ::-1]),
                               cr.confidence(p, z, pair, obs))


def test_prediction_gradient_and_noise():
    op = role_operator.init(jax.random.PRNGKey(4))
    z, target, pair, noisy = cr.examples(op)
    nominal = route_sensor.examples(op)[-1]
    obs = route_sensor.project(target[jnp.arange(512)[:, None], pair])
    np.testing.assert_allclose(noisy - obs, (nominal - obs) * cr.SCALE, atol=1e-6)
    p = cr.params(11, random=True)
    grad = jax.grad(cr.loss)(p, op, z[:8], target[:8], pair[:8], noisy[:8])
    assert all(np.isfinite(v).all() for v in grad.values())
    assert np.linalg.norm(grad['matrix']) > 0
    assert np.all(jax.grad(cr.loss, argnums=3)(p, op, z[:8], target[:8], pair[:8], noisy[:8]) == 0)


def test_source_path_detects_one_transient_error():
    tape = np.array([[2, 0, -1]])
    other = np.array([0])
    src = np.array([[[0, 2, 1], [0, 0, 0], [0, 0, 0]]])
    assert cr.paired.pointers(tape, src, other, 2, 1) == 1
    assert cr.paired.pointers(tape, src, other, 2, 0) == 0
    src[0, 0, 0] = 1
    assert cr.paired.pointers(tape, src, other, 2, 1) == 0

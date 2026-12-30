import jax
import jax.numpy as jnp
import numpy as np
from experiments import foreign_reply as mod


def test_foreign_prediction_uses_correspondence_and_cannot_change_target():
    p = mod.reader.init(jax.random.PRNGKey(21))
    y = jnp.eye(32)
    rotation = mod.basis()
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(32), rtol=0, atol=5e-7)
    loss = mod.loss(rotation.T, p, rotation, y, 0)
    assert float(loss) < 1e-10
    assert float(mod.loss(rotation.T, p, rotation, y, 2)) > 0.1
    assert not jnp.any(jax.grad(mod.loss, argnums=3)(rotation.T, p, rotation, y, 0))


def test_external_value_code_cannot_affect_first_action():
    p = mod.reader.init(jax.random.PRNGKey(7))
    k, v, t, q = mod.reader.data(seed=4, b=16)[:4]
    r = mod.basis()
    hard = mod.reader.rollout(p, k, v, t, q, relative=True)
    soft = mod.rollout(p, jnp.eye(32), k, v @ r, t, q, False)
    cut = mod.rollout(p, r.T, k, v @ r, t, q, True)
    for u, x, y in zip(hard, soft, cut, strict=True):
        np.testing.assert_array_equal(u[:, 0], x[:, 0])
        np.testing.assert_array_equal(u[:, 0], y[:, 0])

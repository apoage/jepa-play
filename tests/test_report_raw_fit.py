import numpy as np
import jax.numpy as jnp
from experiments import report_gate, report_raw_fit as fit


def test_bridge_keeps_scores_and_signs_separate():
    scores = jnp.arange(12, dtype=jnp.float32).reshape(3, 4)
    signs = jnp.where(scores % 2, 1., -1.)
    obs = fit.packed(scores, signs)
    np.testing.assert_array_equal(report_gate.logits(fit.BRIDGE, obs), scores)
    np.testing.assert_array_equal(obs[..., -1], signs)
    assert not np.any(obs[..., 1:-1])


def test_random_bilinear_is_nonzero_and_seed_specific():
    a, b = [fit.random_control(s, 'bilinear') for s in (11, 12)]
    assert np.any(a['W']) and np.any(a['W'] != b['W'])

import jax
import numpy as np

from experiments import role_fit, role_operator


def test_authored_exchange_repeats_on_unseen_slot_count():
    rng = np.random.default_rng(42)
    x, flags, correct = role_fit.worlds(rng, 12, 6, 5)
    params = role_fit.authored(role_operator.init(jax.random.PRNGKey(11)))
    state = x
    for cmd, expected in zip(flags, correct, strict=True):
        state = role_operator.step(params, state, cmd)
        np.testing.assert_allclose(state, x[np.arange(len(x))[:, None], expected], atol=2e-6)


def test_update_smoke():
    data = role_fit.worlds(np.random.default_rng(25), 72, 3, 1)
    for arm in ("jepa", "supervised", "authored-jepa", "shuffled"):
        params, target, losses = role_fit.fit(11, arm, data, steps=2)
        assert losses.shape == (2,) and np.all(np.isfinite(losses))
        assert set(params) - set(target) == set(role_operator.SCORER_KEYS)

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import exchange_control, exchange_loop, exchange_eval, role_operator


def test_grade_counts_optimal_wrong_and_timeout_without_beliefs():
    actions = np.array([[2, 0, -1], [0, -1, -1], [2, 2, 2], [2, 2, 0]])
    goal = np.array([[1, 0, 2], [1, 0, 2], [1, 0, 2], [0, 1, 2]])
    result = exchange_eval.grade(actions, goal)
    assert result == dict(shortest=1, wrong_stop=1, timeout=1, moves=6, multi=0, multi_shortest=0)
    with pytest.raises(ValueError):
        exchange_eval.grade(np.array([[0, 0, -1]]), goal[:1])


def test_stop_halts_and_prevents_memory_update_even_on_unmet_goal():
    key = jax.random.PRNGKey(0)
    p = role_operator.init(key)
    head = exchange_control.init(key)
    head["stop"] = jnp.array(1000.)
    x = jax.random.normal(key, (2, 3, 32))
    actions, z = exchange_loop.plan(p, head, x, x[:, ::-1])
    np.testing.assert_array_equal(actions, [[0, -1, -1]] * 2)
    np.testing.assert_array_equal(z[:, 0], z[:, -1])
    assert exchange_eval.grade(np.array(actions), np.array([[2, 1, 0]] * 2))["wrong_stop"] == 2

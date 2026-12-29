"""Tiny CPU unit tests for experiments/report_gate.py (J899)."""
from __future__ import annotations

import jax
import jax.numpy as jnp

from experiments import inspect_core, report_gate


def _make_policy(seed: int = 0, width: int = 8) -> dict[str, jax.Array]:
    return inspect_core.init_params(jax.random.PRNGKey(seed), width=width, num_actions=6)


def _make_advance_policy(seed: int = 1, width: int = 8) -> dict[str, jax.Array]:
    """Deterministic fixture where argmax action is always ADVANCE (0)."""
    policy = _make_policy(seed=seed, width=width)
    policy["policy_w"] = jnp.zeros_like(policy["policy_w"])
    policy["policy_b"] = jnp.array([10.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
    return policy


def test_init_and_logits_no_sign_channel() -> None:
    g = report_gate.init()
    assert set(g.keys()) == {"w", "b"}
    assert g["w"].shape == () and g["w"].dtype == jnp.float32
    assert g["b"].shape == () and g["b"].dtype == jnp.float32
    assert float(g["w"]) == 0.0 and float(g["b"]) == 0.0

    g2 = {"w": jnp.array(2.0, dtype=jnp.float32), "b": jnp.array(-1.0, dtype=jnp.float32)}
    obs_a = jnp.zeros((3, 4, 32), dtype=jnp.float32).at[:, :, 0].set(1.0).at[:, :, 31].set(5.0)
    obs_b = obs_a.at[:, :, 31].set(-99.0)
    la = report_gate.logits(g2, obs_a)
    lb = report_gate.logits(g2, obs_b)
    assert la.shape == (3, 4)
    assert jnp.allclose(la, lb)
    assert jnp.allclose(la, 1.0)


def test_prefix_shapes_and_modes_jit() -> None:
    policy = _make_policy(width=8)
    g = {"w": jnp.array(2.0, dtype=jnp.float32), "b": jnp.array(-1.0, dtype=jnp.float32)}
    obs = jnp.zeros((2, 4, 32), dtype=jnp.float32)
    obs = obs.at[0, 1, 0].set(1.0).at[0, 3, 0].set(1.0)
    obs = obs.at[1, 0, 0].set(1.0).at[1, 2, 0].set(1.0)
    obs = obs.at[:, :, 31].set(jnp.array([[9.0, 1.0, -7.0, -1.0], [1.0, 5.0, -1.0, -5.0]]))

    for mode in ("hard", "authored", "all"):
        fn = jax.jit(lambda p, gg, o: report_gate.prefix(p, gg, o, mode=mode))
        h, prev, actions, writes = fn(policy, g, obs)
        assert h.shape == (2, 8) and h.dtype == jnp.float32
        assert prev.shape == (2,) and prev.dtype == jnp.int32
        assert actions.shape == (2, 4) and actions.dtype == jnp.int32
        assert writes.shape == (2, 4) and writes.dtype == jnp.bool_
        if mode == "all":
            assert bool(jnp.all(writes))
        else:
            expected = jnp.array([[False, True, False, True], [True, False, True, False]])
            assert bool(jnp.array_equal(writes, expected))


def test_ignored_signs_cannot_alter_final_state_and_clean_equality() -> None:
    policy = _make_advance_policy(width=8)
    g = {"w": jnp.array(10.0, dtype=jnp.float32), "b": jnp.array(-5.0, dtype=jnp.float32)}
    obs1 = jnp.zeros((2, 4, 32), dtype=jnp.float32)
    # Write at ticks 1 and 3 for batch 0, ticks 0 and 2 for batch 1
    obs1 = obs1.at[0, 1, 0].set(1.0).at[0, 3, 0].set(1.0)
    obs1 = obs1.at[1, 0, 0].set(1.0).at[1, 2, 0].set(1.0)
    obs1 = obs1.at[:, :, 31].set(jnp.array([[99.0, 1.0, -99.0, -1.0], [2.0, 77.0, -2.0, -77.0]]))

    # Perturb only ignored sign ticks
    obs2 = obs1.at[0, 0, 31].set(-123.0).at[0, 2, 31].set(456.0)
    obs2 = obs2.at[1, 1, 31].set(-321.0).at[1, 3, 31].set(654.0)

    h1, prev1, actions1, writes1 = report_gate.prefix(policy, g, obs1, mode="hard")
    h2, prev2, actions2, writes2 = report_gate.prefix(policy, g, obs2, mode="hard")

    assert bool(jnp.array_equal(writes1, writes2))
    assert jnp.allclose(h1, h2)
    assert bool(jnp.array_equal(prev1, prev2))
    assert bool(jnp.all(actions1 == 0)) and bool(jnp.all(actions2 == 0))

    signs = jnp.array([[1.0, -1.0], [2.0, -2.0]], dtype=jnp.float32)
    h_clean = report_gate.clean_state(policy, signs)
    assert h_clean.shape == (2, 8)
    assert jnp.allclose(h1, h_clean, atol=1e-6)


def test_skip_records_actual_proposed_action() -> None:
    policy = _make_policy(width=8)
    # Force argmax to action 3 (non-ADVANCE)
    policy["policy_w"] = jnp.zeros_like(policy["policy_w"])
    policy["policy_b"] = jnp.array([0.0, 0.0, 0.0, 10.0, 0.0, 0.0], dtype=jnp.float32)
    g = {"w": jnp.array(1.0, dtype=jnp.float32), "b": jnp.array(-10.0, dtype=jnp.float32)}  # always skip
    obs = jnp.zeros((2, 4, 32), dtype=jnp.float32)

    h, prev, actions, writes = report_gate.prefix(policy, g, obs, mode="hard")
    assert bool(jnp.all(~writes))
    assert bool(jnp.all(h == 0.0))
    assert bool(jnp.all(prev == 6))
    assert bool(jnp.all(actions == 3))


def test_soft_state_finite_useful_grads() -> None:
    policy = _make_policy(width=8)
    g = report_gate.init()
    obs = jnp.zeros((2, 4, 32), dtype=jnp.float32)
    obs = obs.at[0, 1, 0].set(1.0).at[0, 3, 0].set(1.0)
    obs = obs.at[1, 0, 0].set(1.0).at[1, 2, 0].set(1.0)
    obs = obs.at[:, :, 31].set(jnp.array([[1.0, 2.0, 3.0, 4.0], [-1.0, -2.0, -3.0, -4.0]]))
    target = report_gate.clean_state(
        policy, jnp.array([[2.0, 4.0], [-1.0, -3.0]], dtype=jnp.float32)
    )

    def loss_fn(gg: dict[str, jax.Array]) -> jax.Array:
        h = report_gate.soft_state(policy, gg, obs)
        return jnp.mean((h - target) ** 2)

    grads = jax.grad(loss_fn)(g)
    assert jnp.isfinite(grads["w"]) and jnp.isfinite(grads["b"])
    assert float(jnp.abs(grads["w"])) > 0.0
    assert float(jnp.abs(grads["b"])) > 0.0

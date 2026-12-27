"""Tests for J365 latch parameter mapping."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import echo_circuit, echo_latch, echo_plastic


def test_initial_shape_dtype_and_prefix_matches_echo_plastic():
    v1 = echo_latch.initial(1402)
    v2 = echo_latch.initial(1402)
    expected = np.random.default_rng(1402).normal(0.0, 0.05, 293).astype(np.float32)
    base_init = echo_plastic.initial(1402)

    assert isinstance(v1, np.ndarray)
    assert v1.shape == (293,)
    assert v1.dtype == np.float32
    np.testing.assert_array_equal(v1, v2)
    np.testing.assert_array_equal(v1, expected)
    np.testing.assert_array_equal(v1[:260], base_init)


def test_validate_theta_rejects_bad_shape_and_dtype():
    with pytest.raises(ValueError, match="shape"):
        echo_latch.assemble(np.zeros(292, dtype=np.float32))
    with pytest.raises(ValueError, match="shape"):
        echo_latch.assemble(np.zeros((293, 1), dtype=np.float32))
    with pytest.raises(ValueError, match="dtype"):
        echo_latch.assemble(np.zeros(293, dtype=np.float16))
    with pytest.raises(ValueError, match="dtype"):
        echo_latch.assemble(np.zeros(293, dtype=np.float64))


@pytest.mark.parametrize("disconnected", [False, True])
def test_sentinel_mapping_and_verify_frozen(disconnected: bool):
    sentinel = np.arange(1, 294, dtype=np.float32)
    sentinel_copy = sentinel.copy()
    base = echo_circuit.build(disconnected=False)
    params = echo_latch.assemble(sentinel, disconnected=disconnected)

    # No mutation of input vector.
    np.testing.assert_array_equal(sentinel, sentinel_copy)

    # Exact slot order for first 260 (echo_plastic) and last 33 (echo_latch).
    np.testing.assert_array_equal(np.asarray(params["wh"][16, 60:88]), sentinel[0:28])
    assert float(params["bh"][16]) == float(sentinel[28])
    np.testing.assert_array_equal(
        np.asarray(params["wa"]), sentinel[29:221].reshape(base["wa"].shape)
    )
    np.testing.assert_array_equal(
        np.asarray(params["ba"]), sentinel[221:227].reshape(base["ba"].shape)
    )
    np.testing.assert_array_equal(
        np.asarray(params["read_w"]), sentinel[227:259].reshape(base["read_w"].shape)
    )
    np.testing.assert_array_equal(
        np.asarray(params["read_b"]), sentinel[259:260].reshape(base["read_b"].shape)
    )
    np.testing.assert_array_equal(np.asarray(params["wh"][15, :30]), sentinel[260:290])
    assert float(params["bh"][15]) == float(sentinel[290])
    assert float(params["wz"][15, 30]) == float(sentinel[291])
    assert float(params["bz"][15]) == float(sentinel[292])

    # verify_frozen passes for matching arm, fails for wrong arm.
    assert echo_latch.verify_frozen(params, disconnected=disconnected) is True
    assert echo_latch.verify_frozen(params, disconnected=not disconnected) is False


def test_verify_frozen_detects_single_frozen_change():
    theta = echo_latch.initial(1402)
    params = echo_latch.assemble(theta, disconnected=False)
    mutated = dict(params)
    mutated["b1"] = mutated["b1"].at[0].add(jnp.float32(1e-6))
    assert echo_latch.verify_frozen(mutated, disconnected=False) is False

    mutated_h0 = dict(params)
    mutated_h0["h0"] = mutated_h0["h0"].at[0].add(jnp.float32(1e-6))
    assert echo_latch.verify_frozen(mutated_h0, disconnected=False) is False

    mutated_wh = dict(params)
    mutated_wh["wh"] = mutated_wh["wh"].at[15, 30].add(jnp.float32(1e-6))
    assert echo_latch.verify_frozen(mutated_wh, disconnected=False) is False


def test_ablation_only_changes_single_w1_entry():
    theta = echo_latch.initial(1402)
    conn = echo_latch.assemble(theta, disconnected=False)
    disc = echo_latch.assemble(theta, disconnected=True)

    for key in conn:
        if key == "w1":
            w_c = np.array(conn["w1"], copy=True)
            w_d = np.array(disc["w1"], copy=True)
            assert float(w_d[30, 78 + 14]) == 0.0
            assert float(w_c[30, 78 + 14]) != 0.0
            w_c[30, 78 + 14] = 0.0
            w_d[30, 78 + 14] = 0.0
            assert w_c.tobytes() == w_d.tobytes()
        else:
            assert np.asarray(conn[key]).tobytes() == np.asarray(disc[key]).tobytes()


def test_cold_jit_and_grad_cover_every_slot():
    echo_plastic._BASE_CACHE.clear()  # First call must also work inside jit.
    theta = jnp.asarray(echo_latch.initial(1402), dtype=jnp.float32)

    @jax.jit
    def loss_fn(t: jnp.ndarray) -> jnp.ndarray:
        p = echo_latch.assemble(t, disconnected=False)
        return (
            jnp.sum(p["wh"][16, 60:88])
            + p["bh"][16]
            + jnp.sum(p["wa"])
            + jnp.sum(p["ba"])
            + jnp.sum(p["read_w"])
            + jnp.sum(p["read_b"])
            + jnp.sum(p["wh"][15, :30])
            + p["bh"][15]
            + p["wz"][15, 30]
            + p["bz"][15]
        )

    val, grad = jax.value_and_grad(loss_fn)(theta)
    assert val.dtype == jnp.float32
    assert grad.shape == (293,)
    assert grad.dtype == jnp.float32
    np.testing.assert_array_equal(np.asarray(grad), np.ones(293, dtype=np.float32))


def test_packet_gradient_reaches_flag_only_when_connected():
    from experiments import echo_world, echo_fit

    data = tuple(map(jnp.asarray, echo_world.training_data(seeds=(1402,))))
    for disconnected in (False, True):
        def loss(theta):
            params = echo_latch.assemble(theta, disconnected=disconnected)
            return echo_fit.compute_bce_loss(params, *data)[0]

        grad = jax.jit(jax.grad(loss))(echo_latch.initial(1402))
        assert np.isfinite(grad).all()
        assert bool(grad[291] == 0) == disconnected
        assert np.any(grad[:28]) and np.any(grad[260:290])

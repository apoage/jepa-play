"""Tests for J362 plastic parameter mapping."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import echo_circuit, echo_plastic


def test_initial_shape_dtype_and_determinism():
    v1 = echo_plastic.initial(2501)
    v2 = echo_plastic.initial(2501)
    expected = np.random.default_rng(2501).normal(0.0, 0.05, 260).astype(np.float32)

    assert isinstance(v1, np.ndarray)
    assert v1.shape == (260,)
    assert v1.dtype == np.float32
    np.testing.assert_array_equal(v1, v2)
    np.testing.assert_array_equal(v1, expected)


def test_validate_theta_rejects_bad_shape_and_dtype():
    with pytest.raises(ValueError, match="shape"):
        echo_plastic.assemble(np.zeros(259, dtype=np.float32))
    with pytest.raises(ValueError, match="shape"):
        echo_plastic.assemble(np.zeros((260, 1), dtype=np.float32))
    with pytest.raises(ValueError, match="dtype"):
        echo_plastic.assemble(np.zeros(260, dtype=np.float16))
    with pytest.raises(ValueError, match="dtype"):
        echo_plastic.assemble(np.zeros(260, dtype=np.float64))


@pytest.mark.parametrize("disconnected", [False, True])
def test_sentinel_mapping_and_frozen_bytewise(disconnected: bool):
    sentinel = np.arange(1, 261, dtype=np.float32)
    sentinel_copy = sentinel.copy()
    base = echo_circuit.build(disconnected=disconnected)
    params = echo_plastic.assemble(sentinel, disconnected=disconnected)

    # No mutation of input vector.
    np.testing.assert_array_equal(sentinel, sentinel_copy)

    # Exact slot order (C-order).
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

    # Frozen arrays match bytewise, including h0.
    for key in ("w1", "b1", "wz", "bz", "h0"):
        assert np.asarray(params[key]).tobytes() == np.asarray(base[key]).tobytes()

    # Non-trainable entries of wh and bh match bytewise.
    base_wh = np.array(base["wh"], copy=True)
    got_wh = np.array(params["wh"], copy=True)
    base_wh[16, 60:88] = 0.0
    got_wh[16, 60:88] = 0.0
    assert got_wh.tobytes() == base_wh.tobytes()

    base_bh = np.array(base["bh"], copy=True)
    got_bh = np.array(params["bh"], copy=True)
    base_bh[16] = 0.0
    got_bh[16] = 0.0
    assert got_bh.tobytes() == base_bh.tobytes()


def test_ablation_only_changes_w1_state_slice():
    theta = echo_plastic.initial(1402)
    conn = echo_plastic.assemble(theta, disconnected=False)
    disc = echo_plastic.assemble(theta, disconnected=True)

    for key in conn:
        if key == "w1":
            w_c = np.array(conn["w1"], copy=True)
            w_d = np.array(disc["w1"], copy=True)
            assert not np.array_equal(w_c[60:88, 78:92], w_d[60:88, 78:92])
            np.testing.assert_array_equal(w_d[60:88, 78:92], 0.0)
            w_c[60:88, 78:92] = 0.0
            w_d[60:88, 78:92] = 0.0
            assert w_c.tobytes() == w_d.tobytes()
        else:
            assert np.asarray(conn[key]).tobytes() == np.asarray(disc[key]).tobytes()


def test_jit_and_grad_cover_every_slot():
    echo_plastic._BASE_CACHE.clear()  # First call must also work inside jit.
    theta = jnp.asarray(echo_plastic.initial(1402), dtype=jnp.float32)

    @jax.jit
    def loss_fn(t: jnp.ndarray) -> jnp.ndarray:
        p = echo_plastic.assemble(t, disconnected=False)
        return (
            jnp.sum(p["wh"][16, 60:88])
            + p["bh"][16]
            + jnp.sum(p["wa"])
            + jnp.sum(p["ba"])
            + jnp.sum(p["read_w"])
            + jnp.sum(p["read_b"])
        )

    val, grad = jax.value_and_grad(loss_fn)(theta)
    assert val.dtype == jnp.float32
    assert grad.shape == (260,)
    assert grad.dtype == jnp.float32
    np.testing.assert_array_equal(np.asarray(grad), np.ones(260, dtype=np.float32))


def test_real_packet_loss_reaches_timing_and_readout():
    from experiments import echo_fit, echo_world

    data = tuple(map(jnp.asarray, echo_world.training_data(seeds=(1402,))))
    def loss(theta):
        return echo_fit.compute_bce_loss(echo_plastic.assemble(theta), *data)[0]

    value, grad = jax.jit(jax.value_and_grad(loss))(echo_plastic.initial(1402))
    assert np.isfinite(value) and np.isfinite(grad).all()
    assert np.any(grad[:28]) and np.any(grad[29:])

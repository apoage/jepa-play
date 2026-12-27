"""Unit tests for the J360 authored echo-comparison circuit (DEV seed 1402)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from experiments import echo_circuit
from jepa_play import read_action


def test_schema_count_and_finite() -> None:
    for disconnected in (False, True):
        params = echo_circuit.build(disconnected=disconnected)
        read_action.validate_params(params)
        total = sum(int(np.prod(v.shape)) for v in params.values())
        assert total == read_action.TOTAL_PARAMS == 15727
        assert bool(np.all(np.asarray(params["h0"]) == 0.0))
        for arr in params.values():
            assert arr.dtype == jnp.float32
            assert bool(np.all(np.isfinite(np.asarray(arr))))


def test_disconnected_zeros_only_temporal_state_inputs() -> None:
    connected = echo_circuit.build(disconnected=False)
    disconnected = echo_circuit.build(disconnected=True)

    for key in connected:
        c = np.asarray(connected[key])
        d = np.asarray(disconnected[key])
        if key != "w1":
            assert np.array_equal(c, d), f"Unexpected diff in {key}"
        else:
            diff = c - d
            # Only rows 60:88, cols 78:92 may differ.
            mask = np.zeros_like(diff, dtype=bool)
            mask[60:88, 78:92] = True
            assert np.all(diff[~mask] == 0.0)
            assert np.all(d[60:88, 78:92] == 0.0)
            assert np.any(c[60:88, 78:92] != 0.0)


def test_exact_equations_on_dev_mock_stream() -> None:
    rng = np.random.default_rng(1402)
    params = echo_circuit.build(disconnected=False)

    # Mock cue frame: match (current[:15] == request[:15])
    a = rng.normal(size=32).astype(np.float32)
    a /= np.linalg.norm(a)
    b = rng.normal(size=32).astype(np.float32)
    b /= np.linalg.norm(b)

    f0 = np.zeros(78, dtype=np.float32)
    f0[:32] = a
    f0[32:64] = a
    f1 = np.zeros(78, dtype=np.float32)
    f1[:32] = b
    f1[32:64] = a
    f2 = f1.copy()  # exact echo

    with jax.default_matmul_precision("highest"):
        s0 = params["h0"]
        o0 = read_action.step(params, jnp.asarray(f0), s0)
        o1 = read_action.step(params, jnp.asarray(f1), o0.state)
        o2 = read_action.step(params, jnp.asarray(f2), o1.state)

    # After step 0: started flag ~1, side ~+1 (match), stored frame ~0.1*a[:14]
    assert float(o0.state[14]) > 0.999
    assert float(o0.state[15]) > 0.99
    assert np.allclose(np.asarray(o0.state[:14]), np.tanh(0.1 * a[:14]), atol=1e-6)

    # After step 1 (new distractor): advance wins, side held ~+1
    assert int(o1.action) == 0
    assert float(o1.state[15]) > 0.99

    # After step 2 (echo): inspect_0 (action 1) wins, constants at -5
    assert int(o2.action) == 1
    assert np.allclose(np.asarray(o2.logits[3:]), -5.0, atol=1e-6)


def test_mismatch_selects_inspect_1() -> None:
    rng = np.random.default_rng(1402)
    params = echo_circuit.build(disconnected=False)
    a = rng.normal(size=32).astype(np.float32)
    a /= np.linalg.norm(a)
    b = rng.normal(size=32).astype(np.float32)
    b /= np.linalg.norm(b)

    f0 = np.zeros(78, dtype=np.float32)
    f0[:32] = a
    f0[32:64] = b
    f1 = np.zeros(78, dtype=np.float32)
    f1[:32] = b
    f1[32:64] = b
    f2 = f1.copy()

    with jax.default_matmul_precision("highest"):
        o0 = read_action.step(params, jnp.asarray(f0), params["h0"])
        o1 = read_action.step(params, jnp.asarray(f1), o0.state)
        o2 = read_action.step(params, jnp.asarray(f2), o1.state)

    assert float(o0.state[15]) < -0.99
    assert int(o1.action) == 0
    assert int(o2.action) == 2

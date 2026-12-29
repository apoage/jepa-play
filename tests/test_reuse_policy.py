"""CPU unit tests for experiments/reuse_policy.py (J773, Goal #153)."""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from experiments.reuse_policy import ABSTAIN, ARMS, DIM, RETURN, act


def _make_params(gate_w: np.ndarray, gate_b: float = 0.0) -> dict[str, jnp.ndarray]:
    return {
        "gate_w": jnp.asarray(gate_w, dtype=jnp.float32),
        "gate_b": jnp.asarray(gate_b, dtype=jnp.float32),
        # Extra unused key to confirm only gate_w/gate_b are read.
        "unused_encoder": jnp.full((DIM, DIM), 999.0, dtype=jnp.float32),
    }


def _one_hot(idx: int, value: float = 1.0) -> np.ndarray:
    x = np.zeros((DIM,), dtype=np.float32)
    x[idx] = value
    return x


def test_shapes_dtypes_and_arms() -> None:
    params = _make_params(np.ones((DIM,), dtype=np.float32), gate_b=-0.5)
    n = 3
    keys = np.zeros((n, 2, DIM), dtype=np.float32)
    cue = np.zeros((n, DIM), dtype=np.float32)
    values = np.zeros((n, 2, DIM), dtype=np.float32)
    queries = np.zeros((n, 3, DIM), dtype=np.float32)

    for arm in ARMS:
        writes, commands, products = act(params, keys, cue, values, queries, arm)
        assert writes.shape == (n, 2)
        assert writes.dtype == jnp.bool_
        assert commands.shape == (n, 3)
        assert commands.dtype == jnp.int32
        assert products.shape == (n, 5, DIM)
        assert products.dtype == jnp.float32
        assert np.all((np.asarray(commands) == RETURN) | (np.asarray(commands) == ABSTAIN))

    with pytest.raises(ValueError, match="Unknown arm"):
        act(params, keys, cue, values, queries, "invalid")


def test_causal_no_future_data() -> None:
    """Write 0 must not depend on key 1, value 1, or any query."""
    gate_w = np.zeros((DIM,), dtype=np.float32)
    gate_w[0] = 2.0
    params = _make_params(gate_w, gate_b=-0.5)

    keys_a = np.stack([[_one_hot(0, 1.0), _one_hot(1, 1.0)]]).astype(np.float32)
    keys_b = np.stack([[_one_hot(0, 1.0), _one_hot(0, 1.0)]]).astype(np.float32)
    cue = np.stack([_one_hot(0, 1.0)]).astype(np.float32)
    values_a = np.stack([[_one_hot(2, 1.0), _one_hot(3, 1.0)]]).astype(np.float32)
    values_b = np.stack([[_one_hot(2, 1.0), _one_hot(4, 9.0)]]).astype(np.float32)
    queries_a = np.stack([[_one_hot(2, 1.0), _one_hot(3, 1.0), _one_hot(4, 1.0)]]).astype(np.float32)
    queries_b = np.stack([[_one_hot(5, 7.0), _one_hot(6, 8.0), _one_hot(7, 9.0)]]).astype(np.float32)

    wa, _, pa = act(params, keys_a, cue, values_a, queries_a, "raw")
    wb, _, pb = act(params, keys_b, cue, values_b, queries_b, "raw")

    assert bool(wa[0, 0]) is True
    assert bool(wa[0, 0]) == bool(wb[0, 0])
    np.testing.assert_allclose(np.asarray(pa[0, 0]), np.asarray(pb[0, 0]))
    assert bool(wa[0, 1]) is False
    assert bool(wb[0, 1]) is True


def test_reuse_without_overrides_and_overwrite() -> None:
    """First SAVE writes v0; second SAVE overwrites with v1; reads reuse gate on z * q."""
    gate_w = np.ones((DIM,), dtype=np.float32)
    params = _make_params(gate_w, gate_b=-0.5)

    # Item 0: write slot 0 only (v0 = e2), skip slot 1.
    # Item 1: write slot 0 (v0 = e2) AND overwrite slot 1 (v1 = e3).
    keys = np.stack([
        [_one_hot(0, 1.0), _one_hot(1, 1.0)],
        [_one_hot(0, 1.0), _one_hot(0, 1.0)],
    ]).astype(np.float32)
    cue = np.stack([_one_hot(0, 1.0), _one_hot(0, 1.0)]).astype(np.float32)
    values = np.stack([
        [_one_hot(2, 1.0), _one_hot(3, 1.0)],
        [_one_hot(2, 1.0), _one_hot(3, 1.0)],
    ]).astype(np.float32)
    queries = np.stack([
        [_one_hot(2, 1.0), _one_hot(3, 1.0), _one_hot(2, 0.2)],
        [_one_hot(2, 1.0), _one_hot(3, 1.0), _one_hot(3, 1.0)],
    ]).astype(np.float32)

    writes, commands, products = act(params, keys, cue, values, queries, "supervised")

    np.testing.assert_array_equal(np.asarray(writes), [[True, False], [True, True]])
    # Item 0 has z = e2: q0 matches (1.0 - 0.5 > 0), q1 misses, q2 too small (0.2 - 0.5 < 0).
    # Item 1 has z = e3 (overwritten): q0 misses, q1 matches, q2 matches.
    np.testing.assert_array_equal(
        np.asarray(commands),
        [[RETURN, ABSTAIN, ABSTAIN], [ABSTAIN, RETURN, RETURN]],
    )
    # Check exact products stored for visuals.
    np.testing.assert_allclose(np.asarray(products[0, 0]), keys[0, 0] * cue[0])
    np.testing.assert_allclose(np.asarray(products[0, 1]), keys[0, 1] * cue[0])
    np.testing.assert_allclose(np.asarray(products[0, 2]), values[0, 0] * queries[0, 0])
    np.testing.assert_allclose(np.asarray(products[1, 3]), values[1, 1] * queries[1, 1])


def test_erased_zeros_cue_and_queries() -> None:
    """Erased arm must zero cue on writes and queries on reads."""
    # Positive bias so even zeroed products still fire > 0, proving no empty-register veto.
    params = _make_params(np.ones((DIM,), dtype=np.float32), gate_b=0.5)
    keys = np.ones((1, 2, DIM), dtype=np.float32)
    cue = np.ones((1, DIM), dtype=np.float32)
    values = np.ones((1, 2, DIM), dtype=np.float32)
    queries = np.ones((1, 3, DIM), dtype=np.float32)

    writes, commands, products = act(params, keys, cue, values, queries, "erased")

    np.testing.assert_array_equal(np.asarray(writes), [[True, True]])
    np.testing.assert_array_equal(np.asarray(commands), [[RETURN, RETURN, RETURN]])
    np.testing.assert_allclose(np.asarray(products), np.zeros((1, 5, DIM), dtype=np.float32))


def test_ties_do_not_write_or_return() -> None:
    """Exact logit == 0.0 must be False (skip write) and ABSTAIN (5)."""
    params = _make_params(np.ones((DIM,), dtype=np.float32), gate_b=-1.0)
    keys = np.stack([[_one_hot(0, 1.0), _one_hot(0, 1.0)]]).astype(np.float32)
    cue = np.stack([_one_hot(0, 1.0)]).astype(np.float32)
    values = np.stack([[_one_hot(0, 1.0), _one_hot(0, 1.0)]]).astype(np.float32)
    queries = np.stack([[_one_hot(0, 1.0), _one_hot(0, 1.0), _one_hot(0, 1.0)]]).astype(np.float32)

    writes, commands, _ = act(params, keys, cue, values, queries, "jepa")
    np.testing.assert_array_equal(np.asarray(writes), [[False, False]])
    np.testing.assert_array_equal(np.asarray(commands), [[ABSTAIN, ABSTAIN, ABSTAIN]])

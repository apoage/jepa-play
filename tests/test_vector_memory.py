"""Pure unit tests for jepa_play.vector_memory (DEV seed 1402)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from jepa_play.vector_memory import VECTOR_DIM, LookupResult, VectorMemory

DEV_SEED = 1402


def _ref_lookup(keys: np.ndarray, values: np.ndarray, query: np.ndarray) -> tuple[np.ndarray | None, int]:
    """Simple reference list scan."""
    scans = len(keys)
    for row_key, row_val in zip(keys, values):
        if np.all(row_key == query):
            return row_val.copy(), scans
    return None, scans


def test_shuffled_rows_match_reference() -> None:
    rng = np.random.default_rng(DEV_SEED)
    num_rows = 25
    keys = rng.standard_normal((num_rows, VECTOR_DIM), dtype=np.float32)
    values = rng.standard_normal((num_rows, VECTOR_DIM), dtype=np.float32)

    perm = rng.permutation(num_rows)
    shuffled_keys = keys[perm]
    shuffled_values = values[perm]

    mem = VectorMemory(shuffled_keys, shuffled_values)
    assert len(mem) == num_rows

    for i in range(num_rows):
        res = mem.lookup(keys[i])
        ref_val, ref_scans = _ref_lookup(shuffled_keys, shuffled_values, keys[i])
        assert isinstance(res, LookupResult)
        assert res.scans == ref_scans == num_rows
        assert res.value is not None
        assert res.value.dtype == np.float32
        assert res.value.shape == (VECTOR_DIM,)
        assert np.array_equal(res.value, ref_val)
        assert np.array_equal(res.value, values[i])


def test_absent_key_and_empty_store() -> None:
    rng = np.random.default_rng(DEV_SEED)
    keys = rng.standard_normal((5, VECTOR_DIM), dtype=np.float32)
    values = rng.standard_normal((5, VECTOR_DIM), dtype=np.float32)
    absent = rng.standard_normal((VECTOR_DIM,), dtype=np.float32)

    mem = VectorMemory(keys, values)
    res = mem.lookup(absent)
    assert res.value is None
    assert res.scans == 5

    empty_keys = np.empty((0, VECTOR_DIM), dtype=np.float32)
    empty_values = np.empty((0, VECTOR_DIM), dtype=np.float32)
    empty_mem = VectorMemory(empty_keys, empty_values)
    assert len(empty_mem) == 0
    empty_res = empty_mem.lookup(absent)
    assert empty_res.value is None
    assert empty_res.scans == 0


def test_immutability_and_no_aliasing() -> None:
    rng = np.random.default_rng(DEV_SEED)
    keys = rng.standard_normal((4, VECTOR_DIM), dtype=np.float32)
    values = rng.standard_normal((4, VECTOR_DIM), dtype=np.float32)
    orig_k0 = keys[0].copy()
    orig_v0 = values[0].copy()

    mem = VectorMemory(keys, values)

    # Mutating source arrays must not affect the store.
    keys[0, 0] += np.float32(100.0)
    values[0, 0] += np.float32(100.0)

    res1 = mem.lookup(orig_k0)
    res2 = mem.lookup(orig_k0)
    assert res1.value is not None and res2.value is not None
    assert np.array_equal(res1.value, orig_v0)
    assert res1.value is not res2.value
    assert not res1.value.flags.writeable
    assert not res2.value.flags.writeable

    with pytest.raises(ValueError):
        res1.value[0] = np.float32(0.0)

    with pytest.raises(dataclasses.FrozenInstanceError):
        res1.scans = 0  # type: ignore[misc]


def test_reject_duplicate_and_signed_zero_keys() -> None:
    rng = np.random.default_rng(DEV_SEED)
    keys = rng.standard_normal((3, VECTOR_DIM), dtype=np.float32)
    values = rng.standard_normal((3, VECTOR_DIM), dtype=np.float32)

    dup_keys = keys.copy()
    dup_keys[2] = dup_keys[0]
    with pytest.raises(ValueError, match="unique"):
        VectorMemory(dup_keys, values)

    pos_zero = np.zeros((1, VECTOR_DIM), dtype=np.float32)
    neg_zero = -pos_zero
    zero_pair = np.vstack([pos_zero, neg_zero]).astype(np.float32)
    pair_vals = rng.standard_normal((2, VECTOR_DIM), dtype=np.float32)
    with pytest.raises(ValueError, match="unique"):
        VectorMemory(zero_pair, pair_vals)

    # Single +0.0 key matches -0.0 query via exact IEEE-754 equality.
    single_mem = VectorMemory(pos_zero, pair_vals[:1])
    res = single_mem.lookup(neg_zero[0])
    assert res.scans == 1
    assert res.value is not None
    assert np.array_equal(res.value, pair_vals[0])


def test_reject_nonfinite_wrong_shapes_and_dtypes() -> None:
    rng = np.random.default_rng(DEV_SEED)
    good_k = rng.standard_normal((2, VECTOR_DIM), dtype=np.float32)
    good_v = rng.standard_normal((2, VECTOR_DIM), dtype=np.float32)

    for bad_val in (np.nan, np.inf, -np.inf):
        bad_k = good_k.copy()
        bad_k[0, 3] = np.float32(bad_val)
        with pytest.raises(ValueError, match="finite"):
            VectorMemory(bad_k, good_v)

        bad_v = good_v.copy()
        bad_v[1, 7] = np.float32(bad_val)
        with pytest.raises(ValueError, match="finite"):
            VectorMemory(good_k, bad_v)

    with pytest.raises(ValueError, match="same number of rows"):
        VectorMemory(good_k, good_v[:1])

    with pytest.raises(ValueError, match="shape"):
        VectorMemory(np.zeros((2, VECTOR_DIM - 1), dtype=np.float32), good_v)

    with pytest.raises(ValueError, match="shape"):
        VectorMemory(good_k, np.zeros((2, VECTOR_DIM + 1), dtype=np.float32))

    with pytest.raises(ValueError, match="float32"):
        VectorMemory(good_k.astype(np.float64), good_v)

    with pytest.raises(ValueError, match="float32"):
        VectorMemory(good_k, good_v.astype(np.float64))

    mem = VectorMemory(good_k, good_v)
    with pytest.raises(ValueError, match="float32"):
        mem.lookup(good_k[0].astype(np.float64))
    with pytest.raises(ValueError, match="shape"):
        mem.lookup(good_k[0, :-1])
    bad_q = good_k[0].copy()
    bad_q[0] = np.float32(np.nan)
    with pytest.raises(ValueError, match="finite"):
        mem.lookup(bad_q)


def test_one_ulp_difference_misses() -> None:
    rng = np.random.default_rng(DEV_SEED)
    keys = rng.standard_normal((4, VECTOR_DIM), dtype=np.float32)
    values = rng.standard_normal((4, VECTOR_DIM), dtype=np.float32)
    mem = VectorMemory(keys, values)

    perturbed = keys[1].copy()
    perturbed[5] = np.nextafter(perturbed[5], np.float32(np.inf))
    assert perturbed[5] != keys[1, 5]

    res = mem.lookup(perturbed)
    assert res.value is None
    assert res.scans == 4


def test_swapped_values_returned_unchanged() -> None:
    rng = np.random.default_rng(DEV_SEED)
    keys = rng.standard_normal((3, VECTOR_DIM), dtype=np.float32)
    values = rng.standard_normal((3, VECTOR_DIM), dtype=np.float32)
    swapped = values[[2, 0, 1]]

    mem = VectorMemory(keys, swapped)
    for i in range(3):
        res = mem.lookup(keys[i])
        assert res.scans == 3
        assert res.value is not None
        assert np.array_equal(res.value, swapped[i])

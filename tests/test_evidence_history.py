"""Unit tests for experiments.evidence_history (J517)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments import evidence_history as eh


def test_cases_counts_and_splits() -> None:
    train = eh.cases("train")
    unseen_order = eh.cases("unseen_order")
    unseen_price = eh.cases("unseen_price")

    assert len(train) == 6 * 2
    assert len(unseen_order) == 8 * 2
    assert len(unseen_price) == 14 * 2

    # All-equal sequences excluded everywhere.
    for split_cases in (train, unseen_order, unseen_price):
        for bits, _ in split_cases:
            assert bits not in ((0, 0, 0, 0), (1, 1, 1, 1))
            assert isinstance(bits, tuple) and len(bits) == 4
            assert all(type(b) is int and b in (0, 1) for b in bits)

    # Endpoint rules.
    assert all(bits[0] == bits[3] for bits, _ in train)
    assert all(bits[0] != bits[3] for bits, _ in unseen_order)

    # Price splits.
    assert {p for _, p in train} == {3.0 / 8.0, 5.0 / 8.0}
    assert {p for _, p in unseen_order} == {3.0 / 8.0, 5.0 / 8.0}
    assert {p for _, p in unseen_price} == {5.0 / 16.0, 11.0 / 16.0}

    # Lexicographic ordering.
    assert train == sorted(train)
    assert unseen_order == sorted(unseen_order)
    assert unseen_price == sorted(unseen_price)

    # Disjointness.
    assert set(train).isdisjoint(unseen_order)
    assert set(train).isdisjoint(unseen_price)
    assert set(unseen_order).isdisjoint(unseen_price)


def test_cases_invalid_split() -> None:
    with pytest.raises(ValueError, match="Unknown split"):
        eh.cases("invalid")


def test_frames_encoding() -> None:
    bits = (1, 0, 1, 0)
    price = 5.0 / 16.0
    arr = eh.frames(bits, price)

    assert isinstance(arr, np.ndarray)
    assert arr.shape == (5, 78)
    assert arr.dtype == np.float32

    # First four frames: only slot 66 is +/-1.
    for t, bit in enumerate(bits):
        expected = 1.0 if bit == 1 else -1.0
        assert arr[t, 66] == np.float32(expected)
        mask = np.ones(78, dtype=bool)
        mask[66] = False
        assert np.all(arr[t, mask] == 0.0)

    # Last frame: only slot 67 is price.
    assert arr[4, 67] == np.float32(price)
    mask = np.ones(78, dtype=bool)
    mask[67] = False
    assert np.all(arr[4, mask] == 0.0)


def test_frames_validation() -> None:
    with pytest.raises(ValueError):
        eh.frames((1, 0, 1), 0.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        eh.frames((1, 0, 2, 0), 0.5)
    with pytest.raises(ValueError):
        eh.frames((True, 0, 1, 0), 0.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        eh.frames((1, 0, 1, 0), float("nan"))
    with pytest.raises(ValueError):
        eh.frames((1, 0, 1, 0), float("inf"))

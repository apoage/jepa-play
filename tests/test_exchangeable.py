"""Tests for experiments/exchangeable.py against an independent 256-string enumeration."""

from __future__ import annotations

from fractions import Fraction
import itertools
import math

import pytest

from experiments.exchangeable import (
    ABSTAIN,
    DEV_PRICES,
    INSPECT,
    INSPECT_COST,
    N_BITS,
    PRIORITY,
    READ,
    fixed,
    optimal,
)


def _all_weighted_strings() -> list[tuple[tuple[int, ...], Fraction]]:
    items: list[tuple[tuple[int, ...], Fraction]] = []
    for bits in itertools.product((0, 1), repeat=N_BITS):
        weight = Fraction(1, (N_BITS + 1) * math.comb(N_BITS, sum(bits)))
        items.append((bits, weight))
    return items


ALL_STRINGS = _all_weighted_strings()


def _enum_optimal(prefix: tuple[int, ...], price: Fraction) -> tuple[Fraction, tuple[int, ...]]:
    matching = [(bits, w) for bits, w in ALL_STRINGS if bits[: len(prefix)] == prefix]
    total_w = sum(w for _, w in matching)
    assert total_w > 0
    exp_mean = sum(w * Fraction(sum(bits), N_BITS) for bits, w in matching) / total_w

    candidates: list[tuple[int, Fraction]] = [
        (ABSTAIN, Fraction(0)),
        (READ, exp_mean - price),
    ]
    if len(prefix) < N_BITS:
        sub_value = Fraction(0)
        for next_bit in (0, 1):
            next_prefix = prefix + (next_bit,)
            next_w = sum(w for bits, w in matching if bits[len(prefix)] == next_bit)
            if next_w > 0:
                child_val, _ = _enum_optimal(next_prefix, price)
                sub_value += (next_w / total_w) * child_val
        candidates.append((INSPECT, -INSPECT_COST + sub_value))

    best_value = max(v for _, v in candidates)
    best_actions = tuple(a for a, v in candidates if v == best_value)
    return best_value, best_actions


def _enum_fixed(depth: int, price: Fraction) -> Fraction:
    total = Fraction(0)
    for prefix in itertools.product((0, 1), repeat=depth):
        matching = [(bits, w) for bits, w in ALL_STRINGS if bits[:depth] == prefix]
        p_prefix = sum(w for _, w in matching)
        exp_mean = sum(w * Fraction(sum(bits), N_BITS) for bits, w in matching) / p_prefix
        total += p_prefix * max(Fraction(0), exp_mean - price)
    return total - depth * INSPECT_COST


def test_prior_sums_to_one() -> None:
    assert len(ALL_STRINGS) == 256
    assert sum(w for _, w in ALL_STRINGS) == Fraction(1)


def test_dev_prices_match_full_enumeration() -> None:
    prefixes = [(), (0,), (1,), (0, 1), (1, 0), (1, 1, 0), (0, 0, 1, 1), (1,) * 8, (0,) * 8]
    for price in DEV_PRICES:
        for prefix in prefixes:
            assert optimal(prefix, price) == _enum_optimal(prefix, price)
        for depth in range(N_BITS + 1):
            assert fixed(depth, price) == _enum_fixed(depth, price)


def test_float_price_accepted() -> None:
    assert optimal((), 0.5) == optimal((), Fraction(1, 2))
    assert fixed(2, 0.25) == fixed(2, Fraction(1, 4))


def test_tie_priority_order() -> None:
    # At depth 8 with S=4 and price=1/2, ABSTAIN and READ both yield 0.
    value, actions = optimal((1, 1, 1, 1, 0, 0, 0, 0), Fraction(1, 2))
    assert value == Fraction(0)
    assert actions == (ABSTAIN, READ)
    assert PRIORITY == (ABSTAIN, READ, INSPECT)


def test_validation_rejects_bad_inputs() -> None:
    for bad_prefix in ([0, 1], (True,), (2,), (-1,), (0.0,), (0,) * 9):
        with pytest.raises(ValueError):
            optimal(bad_prefix, Fraction(1, 2))  # type: ignore[arg-type]

    for bad_depth in (-1, 9, True, 1.0, "2"):
        with pytest.raises(ValueError):
            fixed(bad_depth, Fraction(1, 2))  # type: ignore[arg-type]

    for bad_price in (Fraction(-1, 8), Fraction(9, 8), -0.1, 1.1, float("nan"), float("inf"), True, 0, "0.5"):
        with pytest.raises(ValueError):
            optimal((), bad_price)  # type: ignore[arg-type]

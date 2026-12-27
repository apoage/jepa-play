"""Analytical exchangeable-bit optimal stopping and fixed-depth baselines.

Model: 8 hidden bits with total positives S ~ Uniform{0, ..., 8} and uniform
order given S. Under this prior, P(x_{d+1} = 1 | prefix) = (1 + k) / (2 + d)
where d = len(prefix) and k = sum(prefix), and the marginal distribution of k
at any depth d is Uniform{0, ..., d}.
"""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
import math

N_BITS = 8
INSPECT = 1
ABSTAIN = 5
READ = 6
PRIORITY = (ABSTAIN, READ, INSPECT)
INSPECT_COST = Fraction(1, 50)

TRAIN_PRICES = (
    Fraction(5, 16),
    Fraction(7, 16),
    Fraction(9, 16),
    Fraction(11, 16),
)
HELD_PRICES = (
    Fraction(3, 8),
    Fraction(15, 32),
    Fraction(17, 32),
    Fraction(5, 8),
)
DEV_PRICES = (Fraction(1, 2), Fraction(1, 4))


def _validate_prefix(prefix: tuple[int, ...]) -> tuple[int, ...]:
    if not isinstance(prefix, tuple):
        raise ValueError("prefix must be a tuple of 0/1 ints")
    if len(prefix) > N_BITS:
        raise ValueError(f"prefix length must be in 0..{N_BITS}, got {len(prefix)}")
    for bit in prefix:
        if type(bit) is not int or bit not in (0, 1):
            raise ValueError(f"prefix elements must be 0 or 1 ints, got {bit!r}")
    return prefix


def _validate_depth(depth: int) -> int:
    if type(depth) is not int or not (0 <= depth <= N_BITS):
        raise ValueError(f"depth must be an int in 0..{N_BITS}, got {depth!r}")
    return depth


def _validate_price(price: Fraction | float) -> Fraction:
    if isinstance(price, Fraction):
        p = price
    elif isinstance(price, float):
        if not math.isfinite(price):
            raise ValueError(f"price must be finite, got {price!r}")
        p = Fraction(price)
    else:
        raise ValueError(f"price must be Fraction or float, got {type(price).__name__}")
    if p < 0 or p > 1:
        raise ValueError(f"price must be in [0, 1], got {price!r}")
    return p


def _expected_mean(depth: int, positives: int) -> Fraction:
    remaining = N_BITS - depth
    expected_total = Fraction(positives) + remaining * Fraction(positives + 1, depth + 2)
    return expected_total / N_BITS


@lru_cache(maxsize=None)
def _optimal_count(depth: int, positives: int, price: Fraction) -> tuple[Fraction, tuple[int, ...]]:
    candidates: list[tuple[int, Fraction]] = [
        (ABSTAIN, Fraction(0)),
        (READ, _expected_mean(depth, positives) - price),
    ]
    if depth < N_BITS:
        p_one = Fraction(positives + 1, depth + 2)
        p_zero = 1 - p_one
        v_one, _ = _optimal_count(depth + 1, positives + 1, price)
        v_zero, _ = _optimal_count(depth + 1, positives, price)
        candidates.append((INSPECT, -INSPECT_COST + p_one * v_one + p_zero * v_zero))

    best_value = max(value for _, value in candidates)
    best_actions = tuple(action for action, value in candidates if value == best_value)
    return best_value, best_actions


def optimal(prefix: tuple[int, ...], price: Fraction | float) -> tuple[Fraction, tuple[int, ...]]:
    """Return (future utility excluding sunk costs, optimal actions in priority order)."""
    checked_prefix = _validate_prefix(prefix)
    checked_price = _validate_price(price)
    return _optimal_count(len(checked_prefix), sum(checked_prefix), checked_price)


def fixed(depth: int, price: Fraction | float) -> Fraction:
    """Return exact expected utility of the best conditional terminal rule at fixed depth."""
    checked_depth = _validate_depth(depth)
    checked_price = _validate_price(price)
    terminal_sum = sum(
        max(Fraction(0), _expected_mean(checked_depth, k) - checked_price)
        for k in range(checked_depth + 1)
    )
    return terminal_sum / (checked_depth + 1) - checked_depth * INSPECT_COST

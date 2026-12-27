"""Exact analytical oracle for costly adaptive inspection (J526).

No sampling, no JAX/GPU, no imports from other lanes.
All internal arithmetic uses exact ``fractions.Fraction``.
"""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from itertools import product
import math

INSPECT_0: int = 1
ABSTAIN: int = 5
READ: int = 6

# Exact tie-break priority order.
ACTION_PRIORITY: tuple[int, int, int] = (ABSTAIN, READ, INSPECT_0)

HORIZON: int = 4
INSPECT_COST: Fraction = Fraction(1, 100)


def _validate_prefix(prefix: object) -> tuple[int, ...]:
    if not isinstance(prefix, tuple):
        raise ValueError(f"prefix must be a tuple of 0/1 ints, got {type(prefix).__name__}")
    if len(prefix) > HORIZON:
        raise ValueError(f"prefix length must be <= {HORIZON}, got {len(prefix)}")
    for idx, bit in enumerate(prefix):
        if type(bit) is not int or bit not in (0, 1):
            raise ValueError(f"prefix[{idx}] must be int 0 or 1, got {bit!r}")
    return prefix


def _validate_price(price: object) -> Fraction:
    if isinstance(price, bool):
        raise ValueError("price must not be a bool")
    if isinstance(price, Fraction):
        frac = price
    elif isinstance(price, int):
        frac = Fraction(price)
    elif isinstance(price, float):
        if not math.isfinite(price):
            raise ValueError(f"price must be finite, got {price!r}")
        frac = Fraction(price)
    else:
        raise ValueError(f"price must be float, int, or Fraction, got {type(price).__name__}")
    if frac < 0 or frac > 1:
        raise ValueError(f"price must be in [0, 1], got {frac}")
    return frac


def _validate_depth(depth: object) -> int:
    if type(depth) is not int:
        raise ValueError(f"depth must be an int, got {type(depth).__name__}")
    if depth < 0 or depth > HORIZON:
        raise ValueError(f"depth must be in 0..{HORIZON}, got {depth}")
    return depth


def _read_expectation(depth: int, positives: int, price: Fraction) -> Fraction:
    """Expected READ payoff excluding sunk inspection costs."""
    return (Fraction(positives) + Fraction(HORIZON - depth, 2)) / HORIZON - price


@lru_cache(maxsize=None)
def _optimal_tk(depth: int, positives: int, price: Fraction) -> tuple[Fraction, tuple[int, ...]]:
    abstain_val = Fraction(0)
    read_val = _read_expectation(depth, positives, price)
    candidates: dict[int, Fraction] = {
        ABSTAIN: abstain_val,
        READ: read_val,
    }
    if depth < HORIZON:
        v0, _ = _optimal_tk(depth + 1, positives, price)
        v1, _ = _optimal_tk(depth + 1, positives + 1, price)
        candidates[INSPECT_0] = (v0 + v1) / 2 - INSPECT_COST

    best_val = max(candidates.values())
    best_actions = tuple(
        action for action in ACTION_PRIORITY if action in candidates and candidates[action] == best_val
    )
    return best_val, best_actions


def optimal(prefix: tuple[int, ...], price: float | Fraction | int) -> tuple[Fraction, tuple[int, ...]]:
    """Return ``(value_excluding_sunk_costs, optimal_actions_in_priority_order)``."""
    valid_prefix = _validate_prefix(prefix)
    price_frac = _validate_price(price)
    return _optimal_tk(len(valid_prefix), sum(valid_prefix), price_frac)


def fixed(depth: int, price: float | Fraction | int) -> Fraction:
    """Return exact best expected utility of fixed inspection depth net of costs."""
    valid_depth = _validate_depth(depth)
    price_frac = _validate_price(price)

    total = Fraction(0)
    count = 1 << valid_depth
    for bits in product((0, 1), repeat=valid_depth):
        read_val = _read_expectation(valid_depth, sum(bits), price_frac)
        total += max(Fraction(0), read_val)
    return total / count - valid_depth * INSPECT_COST


def evaluate_gate(price: float | Fraction | int) -> dict[str, object]:
    """Evaluate the J526 pre-fitting decision criteria at a single price."""
    price_frac = _validate_price(price)
    opt_val, _ = optimal((), price_frac)
    fixed_values = {d: fixed(d, price_frac) for d in range(HORIZON + 1)}
    best_fixed = max(fixed_values.values())

    stopping_depths: set[int] = set()
    reachable_histories: dict[tuple[int, ...], tuple[int, ...]] = {}

    for full_bits in product((0, 1), repeat=HORIZON):
        for t in range(HORIZON + 1):
            prefix = full_bits[:t]
            _, actions = optimal(prefix, price_frac)
            if t >= 1:
                reachable_histories[prefix] = actions
            if actions[0] != INSPECT_0:
                stopping_depths.add(t)
                break

    disjoint_pair: tuple[tuple[int, ...], tuple[int, ...]] | None = None
    items = sorted(reachable_histories.items())
    for i, (h1, a1) in enumerate(items):
        for h2, a2 in items[i + 1 :]:
            if h1[-1] == h2[-1] and set(a1).isdisjoint(a2):
                disjoint_pair = (h1, h2)
                break
        if disjoint_pair is not None:
            break

    beats_fixed = opt_val > best_fixed
    two_depths = len(stopping_depths) >= 2
    has_disjoint_pair = disjoint_pair is not None
    return {
        "price": price_frac,
        "optimal_value": opt_val,
        "fixed_values": fixed_values,
        "best_fixed": best_fixed,
        "beats_fixed": beats_fixed,
        "stopping_depths": tuple(sorted(stopping_depths)),
        "two_stopping_depths": two_depths,
        "disjoint_pair": disjoint_pair,
        "has_disjoint_pair": has_disjoint_pair,
        "passes": beats_fixed and two_depths and has_disjoint_pair,
    }

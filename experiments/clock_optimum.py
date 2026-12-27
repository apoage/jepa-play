"""Exact exhaustive enumeration of the optimal clock + last-bit policy.

Compares against the uniform distribution over all 16 binary bags of length 4.
At depth 0 no bit is revealed; at depth d (1..4) only the latest bit b[d-1] is
observable. Legal actions are INSPECT (1), ABSTAIN (5), and READ (6) at depths
0..3, and ABSTAIN (5) and READ (6) at depth 4. Total legal deterministic tables:
3**7 * 2**2 = 8748.
"""

from __future__ import annotations

from fractions import Fraction
from itertools import product
from math import lcm

INSPECT = 1
ABSTAIN = 5
READ = 6

INSPECT_COST = Fraction(1, 100)
N_BITS = 4
BAGS = tuple(product((0, 1), repeat=N_BITS))
BAG_SUMS = tuple(sum(b) for b in BAGS)

# States in deterministic order: 7 non-terminal (depths 0..3) and 2 terminal (depth 4).
NON_TERMINAL_STATES = (
    (0, None),
    (1, 0),
    (1, 1),
    (2, 0),
    (2, 1),
    (3, 0),
    (3, 1),
)
TERMINAL_STATES = (
    (4, 0),
    (4, 1),
)
ALL_STATES = NON_TERMINAL_STATES + TERMINAL_STATES

NON_TERMINAL_ACTIONS = (INSPECT, ABSTAIN, READ)
TERMINAL_ACTIONS = (ABSTAIN, READ)

NUM_LEGAL_TABLES = (len(NON_TERMINAL_ACTIONS) ** len(NON_TERMINAL_STATES)) * (
    len(TERMINAL_ACTIONS) ** len(TERMINAL_STATES)
)


def evaluate_policy(table: tuple[int, ...], price: Fraction) -> Fraction:
    """Return exact mean utility of a legal clock+last-bit table across all 16 bags."""
    if len(table) != len(ALL_STATES):
        raise ValueError(f"Expected {len(ALL_STATES)} actions, got {len(table)}")
    p = Fraction(price)
    total = Fraction(0)
    for bag, bag_sum in zip(BAGS, BAG_SUMS):
        depth = 0
        # index 0 is (0, None); for depth >= 1 index is 2*depth - 1 + last_bit
        idx = 0
        while True:
            action = table[idx]
            if action == INSPECT:
                if depth >= N_BITS:
                    total -= 1 + depth * INSPECT_COST
                    break
                bit = bag[depth]
                depth += 1
                idx = 2 * depth - 1 + bit
            elif action == READ:
                total += Fraction(bag_sum, N_BITS) - p - depth * INSPECT_COST
                break
            elif action == ABSTAIN:
                total -= depth * INSPECT_COST
                break
            else:
                total -= 1 + depth * INSPECT_COST
                break
    return total / len(BAGS)


def best(price: Fraction) -> Fraction:
    """Return exact mean utility of the best legal clock+last-bit policy at `price`."""
    p = Fraction(price)
    # Work with exact integers by clearing denominators:
    # bag_sum / 4 - p - depth / 100
    denom = lcm(100, p.denominator)
    scale_sum = denom // N_BITS
    scale_cost = denom // 100
    p_scaled = p.numerator * (denom // p.denominator)

    read_vals = tuple(s * scale_sum - p_scaled for s in BAG_SUMS)
    costs = tuple(d * scale_cost for d in range(N_BITS + 1))

    # Precompute bit transitions for each bag at each depth.
    # For depth >= 1, state index is 2*depth - 1 + bag[depth - 1].
    best_total: int | None = None

    for nt in product(NON_TERMINAL_ACTIONS, repeat=len(NON_TERMINAL_STATES)):
        # Still enumerate all 8748 legal tables for exact exhaustive coverage.
        for term in product(TERMINAL_ACTIONS, repeat=len(TERMINAL_STATES)):
            table = nt + term
            total = 0
            for bag_i, bag in enumerate(BAGS):
                depth = 0
                idx = 0
                while True:
                    action = table[idx]
                    if action == INSPECT:
                        bit = bag[depth]
                        depth += 1
                        idx = 2 * depth - 1 + bit
                    elif action == READ:
                        total += read_vals[bag_i] - costs[depth]
                        break
                    else:  # ABSTAIN
                        total -= costs[depth]
                        break
            if best_total is None or total > best_total:
                best_total = total

    assert best_total is not None
    return Fraction(best_total, len(BAGS) * denom)

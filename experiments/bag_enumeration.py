"""Exact bag enumeration solver for the exchangeable 8-bit inspection task.

Enumerates all 256 complete binary strings of length 8, weighting each string
with S positives by 1 / (9 * C(8, S)). Aggregates mass and weighted sum of S by
prefix and solves the optimal stopping / inspection policy bottom up.

No count recursion and no closed-form posterior are used.
"""

from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
import itertools
import math

NUM_BITS = 8
INSPECT = 1
ABSTAIN = 5
READ = 6
INSPECT_COST = Fraction(1, 50)
TIE_PRIORITY = (ABSTAIN, READ, INSPECT)


def solve(
    price: Fraction | int,
) -> tuple[dict[tuple[int, ...], tuple[Fraction, tuple[int, ...]]], tuple[Fraction, ...]]:
    """Solve the exchangeable 8-bit inspection problem exactly by bag enumeration.

    Args:
        price: Exact inspection target price (e.g. ``Fraction(1, 2)``).

    Returns:
        A tuple ``(policy, fixed_depth_values)`` where:
        - ``policy`` maps each prefix tuple ``(b_0, ..., b_{d-1})`` for
          ``d in 0..8`` to ``(optimal_future_utility, optimal_actions)``.
          ``optimal_future_utility`` excludes sunk inspection costs.
          ``optimal_actions`` lists tied optimal actions in priority order
          ``(ABSTAIN, READ, INSPECT)``.
        - ``fixed_depth_values`` is a 9-tuple of exact ``Fraction`` net
          expected utilities for fixed stopping depths ``0..8`` (after
          subtracting ``d * INSPECT_COST``).
    """
    price_frac = Fraction(price)

    prefix_mass: dict[tuple[int, ...], Fraction] = defaultdict(Fraction)
    prefix_s_weight: dict[tuple[int, ...], Fraction] = defaultdict(Fraction)
    prefixes_by_depth: list[list[tuple[int, ...]]] = [[] for _ in range(NUM_BITS + 1)]
    seen_prefixes: set[tuple[int, ...]] = set()

    # Enumerate all 2^8 = 256 complete binary bags directly.
    for bits in itertools.product((0, 1), repeat=NUM_BITS):
        total_pos = sum(bits)
        weight = Fraction(1, (NUM_BITS + 1) * math.comb(NUM_BITS, total_pos))
        for depth in range(NUM_BITS + 1):
            prefix = bits[:depth]
            if prefix not in seen_prefixes:
                seen_prefixes.add(prefix)
                prefixes_by_depth[depth].append(prefix)
            prefix_mass[prefix] += weight
            prefix_s_weight[prefix] += weight * total_pos

    if prefix_mass[()] != Fraction(1):
        raise ValueError(f"Total prior mass must be 1, got {prefix_mass[()]}")

    policy: dict[tuple[int, ...], tuple[Fraction, tuple[int, ...]]] = {}
    values: dict[tuple[int, ...], Fraction] = {}
    fixed_depth_values: list[Fraction] = [Fraction(0)] * (NUM_BITS + 1)

    for depth in range(NUM_BITS, -1, -1):
        fixed_stop_value = Fraction(0)
        for prefix in prefixes_by_depth[depth]:
            mass = prefix_mass[prefix]
            expected_s_over_8 = (prefix_s_weight[prefix] / mass) / NUM_BITS

            q_values: dict[int, Fraction] = {
                ABSTAIN: Fraction(0),
                READ: expected_s_over_8 - price_frac,
            }

            fixed_stop_value += mass * max(q_values[ABSTAIN], q_values[READ])

            if depth < NUM_BITS:
                child_0 = prefix + (0,)
                child_1 = prefix + (1,)
                continuation = (
                    prefix_mass[child_0] * values[child_0]
                    + prefix_mass[child_1] * values[child_1]
                ) / mass
                q_values[INSPECT] = -INSPECT_COST + continuation

            best_val = max(q_values.values())
            optimal_actions = tuple(
                action
                for action in TIE_PRIORITY
                if action in q_values and q_values[action] == best_val
            )
            values[prefix] = best_val
            policy[prefix] = (best_val, optimal_actions)

        fixed_depth_values[depth] = fixed_stop_value - depth * INSPECT_COST

    return policy, tuple(fixed_depth_values)

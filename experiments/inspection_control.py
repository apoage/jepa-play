"""Exact causal policy-enumeration control for adaptive costly inspection (J528).

Analytical upper bound only. Pure Python with exact ``fractions.Fraction``.
No sampling, no reward gradients, no imports from other lanes.
"""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from typing import FrozenSet, Tuple

INSPECT_0 = 1
ABSTAIN = 5
READ = 6

N_BITS = 4
N_WORLDS = 1 << N_BITS
COST = Fraction(1, 100)



def _read_pos_sum(depth: int, known_pos: int) -> int:
    """Total positive bits summed over all 2^(N_BITS - depth) worlds extending a prefix."""
    rem = N_BITS - depth
    count = 1 << rem
    if rem == 0:
        return known_pos
    return known_pos * count + rem * (count >> 1)


@lru_cache(maxsize=None)
def _attainable_by_state(depth: int, known_pos: int) -> FrozenSet[Tuple[int, int, int]]:
    """Return all attainable (pos_bought, purchases, inspections) triples for a causal subtree."""
    count = 1 << (N_BITS - depth)
    triples = {
        (0, 0, 0),  # ABSTAIN
        (_read_pos_sum(depth, known_pos), count, 0),  # READ
    }
    if depth < N_BITS:
        left = _attainable_by_state(depth + 1, known_pos)
        right = _attainable_by_state(depth + 1, known_pos + 1)
        for lp, lb, li in left:
            for rp, rb, ri in right:
                triples.add((lp + rp, lb + rb, li + ri + count))
    return frozenset(triples)


def attainable_triples(prefix: Tuple[int, ...] = ()) -> FrozenSet[Tuple[int, int, int]]:
    """Exact set of attainable (pos_bought, purchases, inspections) triples from ``prefix``.

    Each triple sums over all 2^(4 - len(prefix)) complete worlds extending ``prefix``.
    """
    return _attainable_by_state(len(prefix), sum(prefix))


def triple_mean_utility(triple: Tuple[int, int, int], price: Fraction) -> Fraction:
    """Exact mean net utility of an aggregate triple across all 16 worlds."""
    pos_bought, purchases, inspections = triple
    total = Fraction(pos_bought, N_BITS) - purchases * Fraction(price) - inspections * COST
    return total / N_WORLDS


def best(price: Fraction | float | int) -> Fraction:
    """Exact maximum mean net utility over all causal policy triples."""
    p = Fraction(price)
    return max(triple_mean_utility(t, p) for t in attainable_triples())


def _expected_read_value(prefix: Tuple[int, ...], price: Fraction) -> Fraction:
    """Expected READ payoff (before accumulated inspection cost) at ``prefix``."""
    t = len(prefix)
    known = sum(prefix)
    exp_pos = known + Fraction(N_BITS - t, 2)
    return exp_pos / N_BITS - price


def best_fixed_depth(depth: int, price: Fraction | float | int) -> Fraction:
    """Exact mean net utility of inspecting exactly ``depth`` times then choosing best terminal action."""
    if not (0 <= depth <= N_BITS):
        raise ValueError(f"depth must be in 0..{N_BITS}, got {depth}")
    p = Fraction(price)
    n_prefixes = 1 << depth
    total = Fraction(0)
    for mask in range(n_prefixes):
        prefix = tuple((mask >> (depth - 1 - i)) & 1 for i in range(depth))
        read_val = _expected_read_value(prefix, p)
        best_terminal = max(Fraction(0), read_val)
        total += best_terminal - depth * COST
    return total / n_prefixes

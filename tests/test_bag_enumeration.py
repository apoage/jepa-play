"""Tests for exact bag enumeration solver (DEV prices only: 1/2, 1/4)."""

from fractions import Fraction

from experiments.bag_enumeration import (
    ABSTAIN,
    INSPECT,
    INSPECT_COST,
    READ,
    TIE_PRIORITY,
    solve,
)


def test_prefix_count_and_types():
    policy, fixed = solve(Fraction(1, 2))
    # Total prefixes in a binary tree of depth 0..8 is 2^9 - 1 = 511
    assert len(policy) == 511
    assert len(fixed) == 9
    for prefix, (val, actions) in policy.items():
        assert isinstance(prefix, tuple)
        assert isinstance(val, Fraction)
        assert isinstance(actions, tuple)
        assert len(actions) >= 1
        assert list(actions) == [a for a in TIE_PRIORITY if a in actions]
        if len(prefix) == 8:
            assert INSPECT not in actions
    for fval in fixed:
        assert isinstance(fval, Fraction)


def test_terminal_exact_values_dev_half():
    policy, _ = solve(Fraction(1, 2))
    # All 1s: S/8 - 1/2 = 1/2 -> READ
    val_ones, acts_ones = policy[(1,) * 8]
    assert val_ones == Fraction(1, 2)
    assert acts_ones == (READ,)
    # All 0s: S/8 - 1/2 = -1/2 -> ABSTAIN (0)
    val_zeros, acts_zeros = policy[(0,) * 8]
    assert val_zeros == Fraction(0)
    assert acts_zeros == (ABSTAIN,)
    # Four 1s, four 0s: tie between ABSTAIN and READ at 0 -> priority (ABSTAIN, READ)
    val_tie, acts_tie = policy[(1, 1, 1, 1, 0, 0, 0, 0)]
    assert val_tie == Fraction(0)
    assert acts_tie == (ABSTAIN, READ)


def test_fixed_depth_bounds_and_optimality_dev_prices():
    for price in (Fraction(1, 2), Fraction(1, 4)):
        policy, fixed = solve(price)
        root_val, _ = policy[()]
        # Optimal adaptive policy must be at least as good as every fixed depth
        for fval in fixed:
            assert root_val >= fval
        # Fixed depth 0 value is max(0, 1/2 - price)
        assert fixed[0] == max(Fraction(0), Fraction(1, 2) - price)
        # Fixed depth 8 value is E[max(0, S/8 - price)] - 8 * 1/50
        expected_d8_gross = sum(
            max(Fraction(0), Fraction(s, 8) - price) for s in range(9)
        ) / 9
        assert fixed[8] == expected_d8_gross - 8 * INSPECT_COST


def test_dev_quarter_prefers_reading_more_than_half():
    policy_half, fixed_half = solve(Fraction(1, 2))
    policy_quarter, fixed_quarter = solve(Fraction(1, 4))
    assert policy_quarter[()][0] >= policy_half[()][0]
    assert fixed_quarter[0] == Fraction(1, 4)
    assert fixed_half[0] == Fraction(0)

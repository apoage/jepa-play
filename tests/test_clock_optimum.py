"""Unit tests for experiments/clock_optimum.py using mocked prices only."""

from fractions import Fraction

from experiments.clock_optimum import (
    ABSTAIN,
    INSPECT,
    NUM_LEGAL_TABLES,
    READ,
    best,
    evaluate_policy,
)


def test_legal_table_count():
    assert NUM_LEGAL_TABLES == 3**7 * 2**2 == 8748


def test_extreme_low_price_reads_immediately():
    # At price 0, expected bag mean is 1/2, always strictly better than inspecting.
    assert best(Fraction(0)) == Fraction(1, 2)


def test_extreme_high_price_abstains_immediately():
    # At price 1, READ can never be positive, so abstaining at depth 0 gives 0.
    assert best(Fraction(1)) == Fraction(0)


def test_dev_prices_exact_return_type_and_bounds():
    for price in (Fraction(1, 4), Fraction(1, 2)):
        val = best(price)
        assert isinstance(val, Fraction)
        # Immediate abstain gives 0, immediate read gives 1/2 - price.
        assert val >= Fraction(0)
        assert val >= Fraction(1, 2) - price


def test_evaluate_policy_matches_known_actions():
    # All-ABSTAIN table gives 0.
    all_abstain = (ABSTAIN,) * 9
    assert evaluate_policy(all_abstain, Fraction(1, 2)) == Fraction(0)

    # All-READ table gives 1/2 - price.
    all_read = (READ,) * 9
    assert evaluate_policy(all_read, Fraction(1, 4)) == Fraction(1, 4)

    # Inspect once, then READ if bit==1 else ABSTAIN.
    # For half the bags bit[0]==1, E[sum|bit0=1] = 1 + 1.5 = 2.5 => mean = 5/8.
    # Cost of 1 inspect is 1/100 for all bags.
    # At price 1/2: 1/2 * (5/8 - 1/2) - 1/100 = 1/16 - 1/100 = 21/400.
    table = (INSPECT, ABSTAIN, READ) + (ABSTAIN,) * 6
    assert evaluate_policy(table, Fraction(1, 2)) == Fraction(21, 400)


def test_illegal_inspect_at_depth_four_includes_sunk_costs():
    illegal = (INSPECT,) * 9
    assert evaluate_policy(illegal, Fraction(1, 2)) == Fraction(-104, 100)


def test_fractional_price_matches_reference_enumeration():
    from experiments.clock_witness import best_clock_rule
    for p in (0.25, 0.5, Fraction(49, 200)):
        mean, _ = best_clock_rule(p)
        assert isinstance(mean, Fraction)
        assert best(p) == mean

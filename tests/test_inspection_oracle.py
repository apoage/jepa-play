"""Unit tests for experiments.inspection_oracle using DEV mock prices (1/2, 1/4) only."""

from __future__ import annotations

from fractions import Fraction
import math
import pytest

from experiments.inspection_oracle import (
    ABSTAIN,
    INSPECT_0,
    INSPECT_COST,
    READ,
    evaluate_gate,
    fixed,
    optimal,
)


def test_exact_fractions_and_dev_prices() -> None:
    val_half, actions_half = optimal((), 0.5)
    assert isinstance(val_half, Fraction)
    assert isinstance(actions_half, tuple)
    assert all(type(a) is int for a in actions_half)
    assert actions_half == (INSPECT_0,)
    # At p=1/2, optimal beats fixed depth 0 (which is 0).
    assert val_half > fixed(0, 0.5)

    val_quarter, actions_quarter = optimal((), 0.25)
    assert isinstance(val_quarter, Fraction)
    assert val_quarter == Fraction(1, 4)
    assert actions_quarter == (READ,)
    assert fixed(0, 0.25) == Fraction(1, 4)


def test_terminal_depth_no_inspect_and_tie_priority() -> None:
    # At t=4 with 2 positives and price=0.5, READ == 0 == ABSTAIN.
    # Exact tie must prioritize ABSTAIN before READ; INSPECT_0 is illegal.
    val, actions = optimal((1, 0, 1, 0), 0.5)
    assert val == Fraction(0)
    assert actions == (ABSTAIN, READ)
    assert INSPECT_0 not in actions

    # With 3 positives at p=0.5, READ = 1/4 > 0.
    val_pos, actions_pos = optimal((1, 1, 1, 0), 0.5)
    assert val_pos == Fraction(1, 4)
    assert actions_pos == (READ,)

    # With 1 positive at p=0.5, READ = -1/4 < 0.
    val_neg, actions_neg = optimal((1, 0, 0, 0), 0.5)
    assert val_neg == Fraction(0)
    assert actions_neg == (ABSTAIN,)


def test_no_dependence_on_unseen_bits_and_exact_values() -> None:
    # Optimal value excluding sunk costs depends only on prefix (t, sum).
    assert optimal((1, 0), 0.5) == optimal((0, 1), 0.5)
    assert optimal((1, 1, 0), 0.5) == optimal((0, 1, 1), 0.5)

    # Fixed depth 0 at p=0.5: max(0, 0.5 - 0.5) = 0.
    assert fixed(0, 0.5) == Fraction(0)
    # Fixed depth 1 at p=0.5: 0.5*(max(0, 5/8-1/2) + max(0, 3/8-1/2)) - 1/100 = 1/16 - 1/100.
    assert fixed(1, 0.5) == Fraction(1, 16) - INSPECT_COST
    # Fixed depth 4 at p=0.25: E[max(0, k/4 - 1/4)] = 17/64, minus 4/100 = 361/1600.
    assert fixed(4, 0.25) == Fraction(17, 64) - 4 * INSPECT_COST


def test_evaluate_gate_dev_price() -> None:
    res_quarter = evaluate_gate(0.25)
    assert res_quarter["passes"] is False
    assert res_quarter["stopping_depths"] == (0,)

    res_half = evaluate_gate(0.5)
    assert isinstance(res_half["passes"], bool)
    assert res_half["optimal_value"] >= res_half["best_fixed"]


@pytest.mark.parametrize(
    "bad_prefix",
    [
        [0, 1],          # list, not tuple
        (0, 1, 0, 1, 0), # length > 4
        (2,),            # bit not 0/1
        (-1,),           # bit not 0/1
        (True,),         # bool, not int
        ("0",),          # str, not int
    ],
)
def test_reject_invalid_prefix(bad_prefix: object) -> None:
    with pytest.raises(ValueError):
        optimal(bad_prefix, 0.5)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_price",
    [
        -0.1,
        1.1,
        math.nan,
        math.inf,
        -math.inf,
        True,
        "0.5",
    ],
)
def test_reject_invalid_price(bad_price: object) -> None:
    with pytest.raises(ValueError):
        optimal((), bad_price)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        fixed(0, bad_price)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_depth", [-1, 5, 1.0, True, "1"])
def test_reject_invalid_depth(bad_depth: object) -> None:
    with pytest.raises(ValueError):
        fixed(bad_depth, 0.5)  # type: ignore[arg-type]

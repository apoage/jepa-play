"""Tests for experiments/clock_witness.py."""

from __future__ import annotations

from fractions import Fraction
import pytest

from experiments.clock_witness import (
    ABSTAIN,
    ALL_BAGS,
    INSPECT,
    INSPECT_COST,
    READ,
    best_clock_rule,
    summarize,
)


def _make_record(bits: tuple[int, ...], price: Fraction, actions: list[int]) -> dict:
    d = 0
    illegal = False
    for idx, action in enumerate(actions):
        if idx < len(actions) - 1:
            d += 1
        elif action == INSPECT:
            illegal = True
        elif action not in (ABSTAIN, READ):
            illegal = True
    cost = d * INSPECT_COST
    if illegal:
        utility = Fraction(-1) - cost
    elif actions[-1] == ABSTAIN:
        utility = -cost
    else:
        utility = Fraction(sum(bits), 4) - price - cost
    return {
        "bits": list(bits),
        "price": float(price),
        "actions": list(actions),
        "depth": d,
        "utility": float(utility),
        "illegal": illegal,
    }


def test_constant_abstain_has_no_witness():
    price = Fraction(9, 16)
    records = [_make_record(bits, price, [ABSTAIN]) for bits in ALL_BAGS]
    res = summarize(records)
    assert res["mean"] == Fraction(0)
    assert res["illegal"] == 0
    assert res["witness"] is None


def test_beyond_clock_policy_produces_witness():
    price = Fraction(1, 2)
    records = []
    for bits in ALL_BAGS:
        # Always inspect first two bits, then decide based on sum(bits[:2]).
        # (1, 0) and (0, 0) share last bit 0 at depth 2; (1, 0) reads, (0, 0) abstains.
        if sum(bits[:2]) >= 1:
            actions = [INSPECT, INSPECT, READ]
        else:
            actions = [INSPECT, INSPECT, ABSTAIN]
        records.append(_make_record(bits, price, actions))

    res = summarize(records)
    assert res["illegal"] == 0
    assert isinstance(res["mean"], Fraction)
    assert res["witness"] is not None
    p1, p2 = res["witness"]
    assert len(p1) == len(p2) >= 1
    assert p1[-1] == p2[-1]
    assert p1 != p2


def test_illegal_episode_included_in_mean_but_excluded_from_witness():
    price = Fraction(1, 2)
    records = []
    for bits in ALL_BAGS:
        if bits[:2] == (0, 0):
            # Illegal terminal at depth 2 (not allowed to contribute to witness).
            actions = [INSPECT, INSPECT, 99]
        elif bits[:2] == (1, 0):
            actions = [INSPECT, INSPECT, READ]
        else:
            actions = [INSPECT, INSPECT, READ]
        records.append(_make_record(bits, price, actions))

    res = summarize(records)
    assert res["illegal"] == 4
    # Legal episodes all READ at depth 2; no legal pair disagrees at same frame.
    assert res["witness"] is None
    assert isinstance(res["mean"], Fraction)


def test_rejects_missing_bag():
    price = Fraction(1, 2)
    records = [_make_record(bits, price, [ABSTAIN]) for bits in ALL_BAGS[:-1]]
    with pytest.raises(ValueError, match="16"):
        summarize(records)


def test_rejects_duplicate_bag():
    price = Fraction(1, 2)
    records = [_make_record(bits, price, [ABSTAIN]) for bits in ALL_BAGS[:-1]]
    records.append(_make_record(ALL_BAGS[0], price, [ABSTAIN]))
    with pytest.raises(ValueError, match="Duplicate"):
        summarize(records)


def test_rejects_nonanticipation_violation():
    price = Fraction(1, 2)
    records = []
    for idx, bits in enumerate(ALL_BAGS):
        actions = [ABSTAIN] if idx == 0 else [READ]
        records.append(_make_record(bits, price, actions))
    with pytest.raises(ValueError, match="Nonanticipation"):
        summarize(records)


def test_rejects_corrupt_utility():
    price = Fraction(1, 2)
    records = [_make_record(bits, price, [ABSTAIN]) for bits in ALL_BAGS]
    records[0]["utility"] += 0.5
    with pytest.raises(ValueError, match="utility"):
        summarize(records)


def test_rejects_corrupt_illegal_flag():
    price = Fraction(1, 2)
    records = [_make_record(bits, price, [ABSTAIN]) for bits in ALL_BAGS]
    records[0]["illegal"] = True
    with pytest.raises(ValueError, match="illegal"):
        summarize(records)


def test_best_clock_rule_runs_and_returns_exact_fraction():
    mean, table = best_clock_rule(Fraction(1, 2))
    assert isinstance(mean, Fraction)
    assert mean >= Fraction(0)
    assert len(table) == 9


@pytest.mark.parametrize("depth", range(5))
def test_terminal_inspection_requires_exhausted_bag(depth):
    rows = [_make_record(bits, Fraction(1, 2), [INSPECT] * (depth + 1)) for bits in ALL_BAGS]
    if depth < 4:
        with pytest.raises(ValueError, match="Truncated"):
            summarize(rows)
    else:
        assert summarize(rows) == {"mean": Fraction(-104, 100), "illegal": 16, "witness": None}

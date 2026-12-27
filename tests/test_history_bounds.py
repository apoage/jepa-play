"""Unit tests for experiments/history_bounds.py."""

import math
import pytest

from experiments.history_bounds import bounds


EXPECTED_KEYS = {"count", "last_frame", "price", "last_token_price", "history"}


def test_single_positive_case_zero_regret():
    result = bounds([((1, 1, 1, 0), 0.5)])
    assert set(result.keys()) == EXPECTED_KEYS
    for val in result.values():
        assert isinstance(val, float)
        assert val == pytest.approx(0.0)


def test_small_mock_set_strictly_positive_restricted_regret():
    # Two histories with identical final frame (price=0.5) and identical last token (1),
    # needing opposite decisions: (1, 1, 0, 1) -> EU=+0.25 (READ), (0, 0, 0, 1) -> EU=-0.25 (ABSTAIN).
    # Plus (1, 1, 0, 1) at price=0.875 -> EU=-0.125 (ABSTAIN) so history-only must compromise.
    cases = [
        ((1, 1, 0, 1), 0.5),
        ((0, 0, 0, 1), 0.5),
        ((1, 1, 0, 1), 0.875),
    ]
    result = bounds(cases)
    assert set(result.keys()) == EXPECTED_KEYS
    assert result["count"] == pytest.approx(0.0)
    assert result["last_frame"] > 0.0
    assert result["price"] > 0.0
    assert result["last_frame"] == pytest.approx(result["price"])
    assert result["last_token_price"] > 0.0
    assert result["history"] > 0.0

    # Manual check:
    # Optimal total = 0.25 + 0.0 + 0.0 = 0.25
    # last_frame / price: group 0.5 -> read_eu=0.0 -> 0.0; group 0.875 -> -0.125 -> 0.0. Regret = 0.25/3
    # last_token_price: group (1, 0.5) -> 0.0; group (1, 0.875) -> -0.125 -> 0.0. Regret = 0.25/3
    # history: group (1,1,0,1) -> 0.25-0.125=0.125; group (0,0,0,1) -> -0.25 -> 0.0. Regret = (0.25-0.125)/3
    assert result["last_frame"] == pytest.approx(0.25 / 3.0)
    assert result["last_token_price"] == pytest.approx(0.25 / 3.0)
    assert result["history"] == pytest.approx(0.125 / 3.0)


@pytest.mark.parametrize(
    "bad_cases",
    [
        [],
        "not a list",
        [((1, 0, 1, 0), 0.5), ((1, 0, 1, 0), 0.5)],  # duplicate
        [((1, 0, 1), 0.5)],  # wrong length
        [([1, 0, 1, 0], 0.5)],  # list instead of tuple
        [((1, 0, 1, 2), 0.5)],  # invalid bit value
        [((True, 0, 1, 0), 0.5)],  # bool instead of int
        [((1, 0, 1, 0), 1)],  # int instead of float price
        [((1, 0, 1, 0), math.nan)],  # non-finite price
        [((1, 0, 1, 0), math.inf)],  # infinite price
        [((1, 0, 1, 0),)],  # wrong tuple length
    ],
)
def test_rejects_invalid_inputs(bad_cases):
    with pytest.raises(ValueError):
        bounds(bad_cases)

"""Unit tests for experiments.binding_score (CPU mock data only)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from experiments.binding_score import (
    CALIBRATION_GROUPS,
    EXPECTED_LABELS,
    NUM_GROUPS,
    NUM_HEADS,
    NUM_LAYERS,
    ROWS_PER_GROUP,
    score,
)


def _make_logits(fill_wrong: bool = True) -> np.ndarray:
    """Create [24, 8, 6, 12, 2] float32 logits that all fail (or win) strictly."""
    logits = np.zeros((NUM_GROUPS, ROWS_PER_GROUP, NUM_LAYERS, NUM_HEADS, 2), dtype=np.float32)
    if fill_wrong:
        # Always predict the opposite of the expected label.
        for g in range(NUM_GROUPS):
            for r in range(ROWS_PER_GROUP):
                y = int(EXPECTED_LABELS[g, r])
                logits[g, r, :, :, 1 - y] = 1.0
                logits[g, r, :, :, y] = -1.0
    return logits


def _set_head_groups(
    logits: np.ndarray,
    layer: int,
    head: int,
    groups: list[int] | range,
    margin: float = 1.0,
) -> None:
    for g in groups:
        for r in range(ROWS_PER_GROUP):
            y = int(EXPECTED_LABELS[g, r])
            logits[g, r, layer, head, y] = margin
            logits[g, r, layer, head, 1 - y] = -margin


def _make_data(
    native: np.ndarray | None = None,
    embedding: np.ndarray | None = None,
    permuted: np.ndarray | None = None,
    parity: float | np.ndarray = 1e-6,
) -> dict:
    return {
        "native": _make_logits() if native is None else native,
        "embedding": _make_logits() if embedding is None else embedding,
        "permuted": _make_logits() if permuted is None else permuted,
        "parity": parity,
    }


def test_pass_and_json_safe():
    native = _make_logits()
    embedding = _make_logits()
    permuted = _make_logits()
    _set_head_groups(native, 3, 5, range(0, 8))  # cal 8/8
    _set_head_groups(native, 3, 5, range(8, 20))  # test 12/16
    _set_head_groups(embedding, 3, 5, range(8, 16))  # test 8/16 (margin 4)
    _set_head_groups(permuted, 3, 5, range(8, 16))  # test 8/16 (margin 4)

    result = score(_make_data(native, embedding, permuted, parity=np.zeros(6)), EXPECTED_LABELS)
    encoded = json.dumps(result)
    assert isinstance(encoded, str)
    assert result["passed"] is True
    assert result["chosen_layer"] == 3
    assert result["chosen_head"] == 5
    assert result["calibration_counts"] == {"native": 8, "embedding": 0, "permuted": 0}
    assert result["test_counts"] == {"native": 12, "embedding": 8, "permuted": 8}
    assert result["margin_vs_embedding"] == 4
    assert result["margin_vs_permuted"] == 4
    assert len(result["per_group"]["native"]) == 24
    assert sum(result["per_group"]["native"][CALIBRATION_GROUPS:]) == 12


def test_tie_breaking_lowest_layer_then_head():
    native = _make_logits()
    _set_head_groups(native, 4, 0, range(0, 6))
    _set_head_groups(native, 2, 7, range(0, 6))
    _set_head_groups(native, 2, 3, range(0, 6))

    result = score(_make_data(native), EXPECTED_LABELS)
    assert result["chosen_layer"] == 2
    assert result["chosen_head"] == 3
    assert result["calibration_counts"]["native"] == 6


def test_no_calibration_leakage():
    native = _make_logits()
    # Head (1, 1) wins 5/8 calibration and 0/16 test.
    _set_head_groups(native, 1, 1, range(0, 5))
    # Head (5, 11) wins 4/8 calibration and ALL 16/16 test.
    _set_head_groups(native, 5, 11, range(0, 4))
    _set_head_groups(native, 5, 11, range(8, 24))

    result = score(_make_data(native), EXPECTED_LABELS)
    assert result["chosen_layer"] == 1
    assert result["chosen_head"] == 1
    assert result["test_counts"]["native"] == 0
    assert result["passed"] is False


def test_row_tie_fails_group():
    native = _make_logits()
    _set_head_groups(native, 0, 0, range(0, 24))
    # Introduce a tie in one row of calibration group 0 and test group 8.
    native[0, 3, 0, 0, :] = 0.5
    native[8, 7, 0, 0, :] = 0.5

    result = score(_make_data(native), EXPECTED_LABELS)
    assert result["chosen_layer"] == 0
    assert result["chosen_head"] == 0
    assert result["per_group"]["native"][0] is False
    assert result["per_group"]["native"][8] is False
    assert result["calibration_counts"]["native"] == 7
    assert result["test_counts"]["native"] == 15


def test_fails_when_control_margin_too_small():
    native = _make_logits()
    embedding = _make_logits()
    _set_head_groups(native, 2, 2, range(0, 20))  # cal 8, test 12
    _set_head_groups(embedding, 2, 2, range(8, 17))  # test 9 -> margin 3 < 4

    result = score(_make_data(native, embedding), EXPECTED_LABELS)
    assert result["passed"] is False
    assert result["margin_vs_embedding"] == 3


def test_rejects_wrong_shapes():
    bad = np.zeros((24, 8, 6, 11, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="shape"):
        score(_make_data(native=bad), EXPECTED_LABELS)

    with pytest.raises(ValueError, match="shape"):
        score(_make_data(), EXPECTED_LABELS[:23])


def test_rejects_nonfinite_and_bad_parity():
    bad = _make_logits()
    bad[0, 0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        score(_make_data(native=bad), EXPECTED_LABELS)

    bad_inf = _make_logits()
    bad_inf[1, 0, 0, 0, 1] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        score(_make_data(embedding=bad_inf), EXPECTED_LABELS)

    with pytest.raises(ValueError, match="parity"):
        score(_make_data(parity=2e-5), EXPECTED_LABELS)

    with pytest.raises(ValueError, match="parity"):
        score(_make_data(parity=-1e-6), EXPECTED_LABELS)


def test_rejects_inconsistent_labels():
    bad_labels = EXPECTED_LABELS.copy()
    bad_labels[0, 0] = 1 - bad_labels[0, 0]
    with pytest.raises(ValueError, match="inconsistent"):
        score(_make_data(), bad_labels)

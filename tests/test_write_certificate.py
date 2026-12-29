"""Unit tests for experiments.write_certificate (J765-write-audit)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.branch_env import INSPECT_0, INSPECT_1, SAVE
from experiments.write_certificate import (
    DECISION_THRESHOLD,
    MIN_SEPARATION,
    bound,
    scan_state,
)


def _unit_vec(index: int, dim: int = 8) -> np.ndarray:
    v = np.zeros((dim,), dtype=np.float64)
    v[index] = 1.0
    return v


def test_adversarial_opposite_hits_bound() -> None:
    logits = np.array([6.0, -3.0, -4.0, -5.0, -6.0, -7.0], dtype=np.float64)
    actions = np.array([[INSPECT_0, SAVE, INSPECT_1, INSPECT_0]], dtype=np.int64)
    mask = np.array([[True, True, True, True]], dtype=bool)

    x_star = _unit_vec(0)
    x = np.zeros((1, 4, 8), dtype=np.float64)
    x[0, 0] = -x_star
    x[0, 1] = x_star
    x[0, 2] = -x_star
    x[0, 3] = -x_star

    z = scan_state(logits, x, actions, mask)
    dist = np.linalg.norm(z[0] - x_star)
    cert = bound(logits, actions, mask)

    assert cert.dtype == np.float64
    assert cert.shape == (1,)
    assert np.isclose(dist, cert[0], rtol=1e-12, atol=1e-14)


def test_aligned_inputs_strictly_below_bound() -> None:
    logits = np.array([5.0, -2.0, -3.0, -4.0, -5.0, -6.0], dtype=np.float64)
    actions = np.array([[INSPECT_0, SAVE, INSPECT_0]], dtype=np.int64)
    mask = np.array([[True, True, True]], dtype=bool)

    x_star = _unit_vec(1)
    x = np.zeros((1, 3, 8), dtype=np.float64)
    x[0, :] = x_star

    z = scan_state(logits, x, actions, mask)
    dist = np.linalg.norm(z[0] - x_star)
    cert = bound(logits, actions, mask)

    assert dist <= cert[0] + 1e-14
    assert dist < cert[0]


def test_overwrite_uses_latest_save() -> None:
    logits = np.array([7.0, -6.0, -6.0, -6.0, -6.0, -6.0], dtype=np.float64)
    actions = np.array([[SAVE, INSPECT_0, SAVE, INSPECT_0]], dtype=np.int64)
    mask = np.array([[True, True, True, True]], dtype=bool)

    x0 = _unit_vec(0)
    x2 = _unit_vec(2)
    x = np.zeros((1, 4, 8), dtype=np.float64)
    x[0, 0] = x0
    x[0, 1] = _unit_vec(1)
    x[0, 2] = x2
    x[0, 3] = _unit_vec(3)

    z = scan_state(logits, x, actions, mask)
    dist_latest = np.linalg.norm(z[0] - x2)
    cert = bound(logits, actions, mask)

    assert dist_latest <= cert[0] + 1e-14
    assert cert[0] < DECISION_THRESHOLD
    # Check certification for distinct canonical vectors separated by > 0.02.
    assert np.linalg.norm(x0 - x2) > MIN_SEPARATION
    assert dist_latest < DECISION_THRESHOLD
    assert np.linalg.norm(z[0] - x0) > DECISION_THRESHOLD


def test_padding_is_ignored() -> None:
    logits = np.array([6.0, -4.0, -4.0, -4.0, -4.0, -4.0], dtype=np.float64)
    actions_unpadded = np.array([[INSPECT_0, SAVE, INSPECT_1]], dtype=np.int64)
    mask_unpadded = np.array([[True, True, True]], dtype=bool)

    actions_padded = np.array([[INSPECT_0, SAVE, INSPECT_1, SAVE, INSPECT_0]], dtype=np.int64)
    mask_padded = np.array([[True, True, True, False, False]], dtype=bool)

    b1 = bound(logits, actions_unpadded, mask_unpadded)
    b2 = bound(logits, actions_padded, mask_padded)
    assert np.allclose(b1, b2, rtol=0.0, atol=0.0)


def test_no_save_raises_value_error() -> None:
    logits = np.zeros((6,), dtype=np.float64)
    actions = np.array([[INSPECT_0, INSPECT_1], [INSPECT_0, SAVE]], dtype=np.int64)
    mask = np.array([[True, True], [True, False]], dtype=bool)

    with pytest.raises(ValueError, match="no valid SAVE"):
        bound(logits, actions, mask)


def test_stable_sigmoid_extreme_logits() -> None:
    logits = np.array([1000.0, -1000.0, -1000.0, -1000.0, -1000.0, -1000.0], dtype=np.float64)
    actions = np.array([[INSPECT_0, SAVE, INSPECT_1]], dtype=np.int64)
    mask = np.array([[True, True, True]], dtype=bool)

    cert = bound(logits, actions, mask)
    assert np.all(np.isfinite(cert))
    assert cert[0] == 0.0

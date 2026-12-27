"""Strict scoring and head selection for the MiniLM binding proxy (J582)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

NUM_GROUPS = 24
CALIBRATION_GROUPS = 8
TEST_GROUPS = 16
ROWS_PER_GROUP = 8
NUM_LAYERS = 6
NUM_HEADS = 12
NUM_OWNERS = 2
ARMS = ("native", "embedding", "permuted")
PARITY_TOL = 1e-5
MIN_TEST_STRICT = 12
MIN_CONTROL_MARGIN = 4

EXPECTED_GROUP_LABELS = np.array(
    [
        assignment ^ query
        for _name_flip in (0, 1)
        for assignment in (0, 1)
        for query in (0, 1)
    ],
    dtype=np.int32,
)
EXPECTED_LABELS = np.tile(EXPECTED_GROUP_LABELS, (NUM_GROUPS, 1))
EXPECTED_LOGIT_SHAPE = (NUM_GROUPS, ROWS_PER_GROUP, NUM_LAYERS, NUM_HEADS, NUM_OWNERS)
EXPECTED_LABEL_SHAPE = (NUM_GROUPS, ROWS_PER_GROUP)


def _validate_arm(name: str, value: Any) -> np.ndarray:
    arr = np.asarray(value)
    if arr.shape != EXPECTED_LOGIT_SHAPE:
        raise ValueError(
            f"{name} must have shape {EXPECTED_LOGIT_SHAPE}, got {arr.shape}"
        )
    if arr.dtype.kind not in ("f", "i", "u"):
        raise ValueError(f"{name} must be numeric, got dtype {arr.dtype}")
    arr_f = arr.astype(np.float64, copy=False)
    if not np.all(np.isfinite(arr_f)):
        raise ValueError(f"{name} contains non-finite values")
    return arr_f


def _validate_parity(value: Any) -> float:
    arr = np.asarray(value)
    if arr.ndim == 0:
        pass
    elif arr.shape == (NUM_LAYERS,):
        pass
    else:
        raise ValueError(
            f"parity must be a scalar or shape ({NUM_LAYERS},), got {arr.shape}"
        )
    if arr.dtype.kind not in ("f", "i", "u"):
        raise ValueError(f"parity must be numeric, got dtype {arr.dtype}")
    arr_f = arr.astype(np.float64, copy=False)
    if not np.all(np.isfinite(arr_f)):
        raise ValueError("parity contains non-finite values")
    if np.any(arr_f < 0.0):
        raise ValueError("parity must be non-negative")
    parity_max = float(np.max(arr_f))
    if parity_max > PARITY_TOL:
        raise ValueError(f"parity max {parity_max} exceeds tolerance {PARITY_TOL}")
    return parity_max


def _validate_labels(labels: Any) -> np.ndarray:
    arr = np.asarray(labels)
    if arr.shape != EXPECTED_LABEL_SHAPE:
        raise ValueError(
            f"labels must have shape {EXPECTED_LABEL_SHAPE}, got {arr.shape}"
        )
    if arr.dtype.kind not in ("i", "u"):
        raise ValueError(f"labels must be integer dtype, got {arr.dtype}")
    if not np.array_equal(arr, EXPECTED_LABELS):
        raise ValueError(
            "labels are inconsistent with protocol "
            f"(expected {EXPECTED_GROUP_LABELS.tolist()} per group)"
        )
    return arr.astype(np.int32, copy=False)


def _strict_groups(logits: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Return bool array [NUM_GROUPS, NUM_LAYERS, NUM_HEADS] of strict group wins.

    Ties (logit_0 == logit_1) always fail.
    """
    diff = logits[..., 0] - logits[..., 1]  # [G, R, L, H]
    target_sign = np.where(labels == 0, 1.0, -1.0)[:, :, None, None]
    row_correct = (diff * target_sign) > 0.0
    return np.all(row_correct, axis=1)


def score(data: Mapping[str, Any], labels: Any) -> dict[str, Any]:
    """Select one (layer, head) on calibration groups and score all arms on test."""
    if not isinstance(data, Mapping):
        raise ValueError("data must be a mapping")
    required_keys = (*ARMS, "parity")
    missing = [k for k in required_keys if k not in data]
    if missing:
        raise ValueError(f"data missing required keys: {missing}")

    validated_labels = _validate_labels(labels)
    parity_max = _validate_parity(data["parity"])
    arms = {name: _validate_arm(name, data[name]) for name in ARMS}

    strict_by_arm = {
        name: _strict_groups(arms[name], validated_labels) for name in ARMS
    }

    # Select ONE (layer, head) on calibration groups only (native arm).
    # Ties break by lowest layer, then lowest head (row-major flat argmax).
    cal_counts_grid = np.sum(
        strict_by_arm["native"][:CALIBRATION_GROUPS], axis=0
    )  # [L, H]
    flat_idx = int(np.argmax(cal_counts_grid.reshape(-1)))
    chosen_layer, chosen_head = divmod(flat_idx, NUM_HEADS)
    chosen_layer = int(chosen_layer)
    chosen_head = int(chosen_head)

    per_group: dict[str, list[bool]] = {}
    calibration_counts: dict[str, int] = {}
    test_counts: dict[str, int] = {}
    for name in ARMS:
        group_wins = strict_by_arm[name][:, chosen_layer, chosen_head]
        per_group[name] = [bool(x) for x in group_wins]
        calibration_counts[name] = int(np.sum(group_wins[:CALIBRATION_GROUPS]))
        test_counts[name] = int(np.sum(group_wins[CALIBRATION_GROUPS:]))

    margin_vs_embedding = test_counts["native"] - test_counts["embedding"]
    margin_vs_permuted = test_counts["native"] - test_counts["permuted"]
    passed = bool(
        test_counts["native"] >= MIN_TEST_STRICT
        and margin_vs_embedding >= MIN_CONTROL_MARGIN
        and margin_vs_permuted >= MIN_CONTROL_MARGIN
    )

    return {
        "passed": passed,
        "chosen_layer": chosen_layer,
        "chosen_head": chosen_head,
        "calibration_counts": calibration_counts,
        "test_counts": test_counts,
        "per_group": per_group,
        "parity_max": parity_max,
        "margin_vs_embedding": margin_vs_embedding,
        "margin_vs_permuted": margin_vs_permuted,
    }

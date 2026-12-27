"""Controls evaluator for the J607 mixed-destination benchmark.

Usage:
    python -m experiments.mixed_controls --root PATH

Reads ONLY ``PATH/eval/audit.npz``, validates held-out cardinality and both
preview orders, extracts the unique start marker ``e2`` and its two following
previews from pre-fork history without labels or clock/time, and scores three
raw-vector controls using ``experiments.predictive_eval``:
  1. raw_copy: (a, b)
  2. same_side_oracle: (roll(a, 11), roll(b, 11))
  3. full_oracle: (unit(roll(0.8*a + 0.6*roll(b, 7), 11)), swapped)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from experiments.predictive_eval import (
    count_strict_groups,
    score_choice,
    score_matching,
)

TEST_SEEDS: tuple[int, ...] = tuple(range(607000, 607032))
TEST_DELAYS: tuple[int, ...] = (1, 3)
TEST_LAYOUTS: tuple[int, ...] = (0, 1)
TEST_ORDERS: tuple[int, ...] = (0, 1)

VEC_DIM: int = 32
START_INDEX: int = 2
START_VEC: np.ndarray = np.eye(VEC_DIM, dtype=np.float32)[START_INDEX]

SELF_WEIGHT: np.float32 = np.float32(0.8)
PARTNER_WEIGHT: np.float32 = np.float32(0.6)
ROLL_PARTNER: int = 7
ROLL_OUT: int = 11
ORACLE_ATOL: float = 1e-5

REQUIRED_KEYS: tuple[str, ...] = (
    "x",
    "mask",
    "future",
    "goals",
    "labels",
    "seed",
    "delay",
    "layout",
    "order",
)


def mix_destination(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Compute unit(roll(0.8 * first + 0.6 * roll(second, 7), 11)) in FP32."""
    a = np.asarray(first, dtype=np.float32)
    b = np.asarray(second, dtype=np.float32)
    combined = SELF_WEIGHT * a + PARTNER_WEIGHT * np.roll(b, ROLL_PARTNER, axis=-1)
    rolled = np.roll(combined, ROLL_OUT, axis=-1).astype(np.float32)
    norms = np.linalg.norm(rolled, axis=-1, keepdims=True)
    if not np.all(np.isfinite(norms)) or np.any(norms <= 0.0):
        raise ValueError("Cannot normalize zero or non-finite mixed destination")
    return (rolled / norms).astype(np.float32)


def extract_previews(x: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Locate unique start marker e2 in each valid history and return next two previews."""
    x_arr = np.asarray(x, dtype=np.float32)
    m_arr = np.asarray(mask, dtype=bool)
    if x_arr.ndim != 3 or m_arr.shape != x_arr.shape[:2]:
        raise ValueError(
            f"Expected x [N, T, D] and mask [N, T], got {x_arr.shape} and {m_arr.shape}"
        )
    n, _t, d = x_arr.shape
    if d != VEC_DIM:
        raise ValueError(f"Expected vector dim {VEC_DIM}, got {d}")

    p0 = np.zeros((n, d), dtype=np.float32)
    p1 = np.zeros((n, d), dtype=np.float32)
    for i in range(n):
        valid = x_arr[i][m_arr[i]]
        if valid.shape[0] < 3:
            raise ValueError(f"Row {i}: fewer than 3 valid history steps")
        diffs = np.max(np.abs(valid - START_VEC), axis=-1)
        hits = np.flatnonzero(diffs <= 1e-6)
        if hits.shape[0] != 1:
            raise ValueError(
                f"Row {i}: expected exactly 1 start marker e2, found {hits.shape[0]}"
            )
        start_pos = int(hits[0])
        if start_pos + 2 >= valid.shape[0]:
            raise ValueError(
                f"Row {i}: start marker at {start_pos} lacks two following previews "
                f"in valid length {valid.shape[0]}"
            )
        p0[i] = valid[start_pos + 1]
        p1[i] = valid[start_pos + 2]
    return p0, p1


def predict_raw_copy(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.stack([a, b], axis=1).astype(np.float32)


def predict_same_side_oracle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.stack(
        [np.roll(a, ROLL_OUT, axis=-1), np.roll(b, ROLL_OUT, axis=-1)], axis=1
    ).astype(np.float32)


def predict_full_oracle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.stack([mix_destination(a, b), mix_destination(b, a)], axis=1).astype(
        np.float32
    )


def validate_audit(
    audit: Mapping[str, np.ndarray],
    *,
    test_seeds: Sequence[int] = TEST_SEEDS,
    delays: Sequence[int] = TEST_DELAYS,
    layouts: Sequence[int] = TEST_LAYOUTS,
    orders: Sequence[int] = TEST_ORDERS,
) -> None:
    """Validate required keys, full held-out cardinality, and both orders."""
    for key in REQUIRED_KEYS:
        if key not in audit:
            raise ValueError(f"Missing required audit key: {key}")

    seed_arr = np.asarray(audit["seed"], dtype=np.int32)
    delay_arr = np.asarray(audit["delay"], dtype=np.int32)
    layout_arr = np.asarray(audit["layout"], dtype=np.int32)
    order_arr = np.asarray(audit["order"], dtype=np.int32)

    expected = {
        (int(s), int(d), int(l), int(o))
        for s in test_seeds
        for d in delays
        for l in layouts
        for o in orders
    }
    n = seed_arr.shape[0]
    if n != len(expected):
        raise ValueError(f"Expected {len(expected)} held-out rows, got {n}")

    seen = {
        (int(seed_arr[i]), int(delay_arr[i]), int(layout_arr[i]), int(order_arr[i]))
        for i in range(n)
    }
    if seen != expected:
        missing = len(expected - seen)
        extra = len(seen - expected)
        raise ValueError(
            f"Audit grid mismatch: missing={missing}, extra={extra}"
        )


def evaluate_audit(
    audit: Mapping[str, np.ndarray],
    *,
    check_cardinality: bool = True,
    delays: Sequence[int] = TEST_DELAYS,
    layouts: Sequence[int] = TEST_LAYOUTS,
    oracle_atol: float = ORACLE_ATOL,
) -> dict[str, Any]:
    """Score raw_copy, same_side_oracle, and full_oracle in raw vector space."""
    if check_cardinality:
        validate_audit(audit, delays=delays, layouts=layouts)

    x = np.asarray(audit["x"], dtype=np.float32)
    mask = np.asarray(audit["mask"], dtype=bool)
    future = np.asarray(audit["future"], dtype=np.float32)
    goals = np.asarray(audit["goals"], dtype=np.float32)
    labels = np.asarray(audit["labels"], dtype=np.int32)
    seed_arr = np.asarray(audit["seed"], dtype=np.int32)
    delay_arr = np.asarray(audit["delay"], dtype=np.int32)
    layout_arr = np.asarray(audit["layout"], dtype=np.int32)

    a, b = extract_previews(x, mask)
    control_preds = {
        "raw_copy": predict_raw_copy(a, b),
        "same_side_oracle": predict_same_side_oracle(a, b),
        "full_oracle": predict_full_oracle(a, b),
    }

    full_preds = control_preds["full_oracle"]
    max_err = float(np.max(np.abs(full_preds - future)))
    full_exact = bool(
        np.all(np.isfinite(full_preds))
        and np.all(np.isfinite(future))
        and max_err <= oracle_atol
    )

    controls_out: dict[str, dict[str, dict[str, int]]] = {}
    for name, preds in control_preds.items():
        cells: dict[str, dict[str, int]] = {}
        for delay in delays:
            for layout in layouts:
                idx = (delay_arr == int(delay)) & (layout_arr == int(layout))
                match_rows = score_matching(preds[idx], future[idx])
                choice_rows = score_choice(preds[idx], goals[idx], labels[idx])
                match_g, total_g = count_strict_groups(match_rows, seed_arr[idx])
                choice_g, _ = count_strict_groups(choice_rows, seed_arr[idx])
                cells[f"d{int(delay)}_l{int(layout)}"] = {
                    "total_groups": total_g,
                    "match_groups": match_g,
                    "choice_groups": choice_g,
                }
        controls_out[name] = cells

    return {
        "n_rows": int(x.shape[0]),
        "oracle_atol": float(oracle_atol),
        "full_oracle_max_abs_err": max_err,
        "full_oracle_exact": full_exact,
        "controls": controls_out,
    }


def load_audit(root: Path) -> dict[str, np.ndarray]:
    audit_path = root / "eval" / "audit.npz"
    with np.load(audit_path, allow_pickle=False) as data:
        return {k: np.asarray(data[k]) for k in data.files}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate J607 mixed-destination controls from eval/audit.npz."
    )
    parser.add_argument(
        "--root", type=Path, required=True, help="Run root containing eval/audit.npz"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    audit = load_audit(args.root)
    report = evaluate_audit(audit, check_cardinality=True)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

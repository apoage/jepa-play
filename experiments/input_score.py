"""Pure scorer for J520 input-connector history-sensitive decision."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

ABSTAIN = 5
READ = 6
LEGAL_ACTIONS = (ABSTAIN, READ)
NUM_ACTIONS = 7


def _validate_row(row: Any, index: int) -> tuple[tuple[int, ...], float]:
    if not isinstance(row, (tuple, list)) or len(row) != 2:
        raise ValueError(f"row {index} must be a (bits, price) pair")
    bits, price = row
    if not isinstance(bits, tuple) or len(bits) != 4:
        raise ValueError(f"row {index} bits must be a 4-tuple of 0/1 ints")
    norm_bits: list[int] = []
    for b in bits:
        if isinstance(b, bool) or not isinstance(b, int) or b not in (0, 1):
            raise ValueError(f"row {index} bits must contain only 0 or 1 ints")
        norm_bits.append(b)
    if isinstance(price, bool) or not isinstance(price, (int, float, np.integer, np.floating)):
        raise ValueError(f"row {index} price must be a finite real number")
    price_f = float(price)
    if not math.isfinite(price_f):
        raise ValueError(f"row {index} price must be finite")
    return tuple(norm_bits), price_f


def score(rows: list[tuple[tuple[int, ...], float]], logits: np.ndarray) -> dict[str, Any]:
    """Score [N, 7] logits against (bits_tuple, price_float) rows.

    Target is READ (6) if sum(bits) / 4 > price else ABSTAIN (5).
    All 7 logits compete. Ties count as incorrect even if argmax is target.
    """
    if not isinstance(rows, (list, tuple)) or len(rows) == 0:
        raise ValueError("rows must be a non-empty list of (bits, price) pairs")

    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim != 2 or arr.shape != (len(rows), NUM_ACTIONS):
        raise ValueError(f"logits must have shape ({len(rows)}, {NUM_ACTIONS}), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("logits must be finite")

    seen: set[tuple[tuple[int, ...], float]] = set()
    parsed: list[tuple[tuple[int, ...], float]] = []
    for i, row in enumerate(rows):
        key = _validate_row(row, i)
        if key in seen:
            raise ValueError(f"duplicate row at index {i}: {key}")
        seen.add(key)
        parsed.append(key)

    correct = 0
    illegal = 0
    min_margin = float("inf")
    actions: list[int] = []

    for i, (bits, price) in enumerate(parsed):
        target = READ if (sum(bits) / 4.0) > price else ABSTAIN
        row_logits = arr[i]
        action = int(np.argmax(row_logits))
        actions.append(action)

        if action not in LEGAL_ACTIONS:
            illegal += 1

        target_logit = float(row_logits[target])
        best_other = float(max(row_logits[j] for j in range(NUM_ACTIONS) if j != target))
        margin = target_logit - best_other
        if margin < min_margin:
            min_margin = margin
        if margin > 0.0:
            correct += 1

    return {
        "n": int(len(parsed)),
        "correct": int(correct),
        "illegal": int(illegal),
        "min_margin": float(min_margin),
        "actions": actions,
    }

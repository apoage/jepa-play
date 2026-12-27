"""J510-side-score: Strict archive scorer for cross-task side/action reuse edits.

Validates JSONL trial rows for the seven causal edit arms across old revision
and offline complete memory families, checks finite FP32 state vectors and edit
equations, verifies common-prefix / donor / branch-input hash consistency, and
computes JSON-safe aggregates and predeclared gate decisions.

This module intentionally imports no model or run code.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

EXPERIMENT_ID: str = "J510-side-score"
POLICIES: Tuple[str, ...] = ("rotated_2901", "rotated_2902", "rotated_2903")
FAMILIES: Tuple[str, ...] = ("old", "memory")
DELAYS: Tuple[int, ...] = (1, 2)
SIDES: Tuple[int, ...] = (0, 1)
ARMS: Tuple[str, ...] = (
    "intact",
    "zero",
    "within_plus",
    "within_minus",
    "cross_plus",
    "cross_minus",
    "reset",
)
DONOR_ARMS: frozenset[str] = frozenset(
    ("zero", "within_plus", "within_minus", "cross_plus", "cross_minus")
)
WITHIN_DONOR_ARMS: Tuple[str, ...] = ("zero", "within_plus", "within_minus")
CROSS_DONOR_ARMS: Tuple[str, ...] = ("cross_plus", "cross_minus")

SAVE: int = 0
INSPECT_0: int = 1
INSPECT_1: int = 2
STATE_DIM: int = 32
MAX_ACTION: int = 7

EXPECTED_ROW_FIELDS: Tuple[str, ...] = (
    "policy",
    "family",
    "i",
    "delay",
    "side",
    "arm",
    "prefix",
    "donor_ok",
    "tail",
    "hashes",
    "r",
    "used",
    "h_side",
    "h_other",
    "h0",
)
EXPECTED_ROW_FIELD_SET: frozenset[str] = frozenset(EXPECTED_ROW_FIELDS)

# Predeclared gate thresholds.
GATE_INTACT_MIN: float = 0.95
GATE_ZERO_MIN: float = 0.95
GATE_WITHIN_PLUS_MIN: float = 0.95
GATE_TRANSFER_MIN: float = 0.90
GATE_TRANSFER_MARGIN_MIN: float = 0.20

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

RowKey = Tuple[str, str, int, int, int, str]
BaseKey = Tuple[str, str, int, int, int]


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_hex64(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEX64_RE.match(value))


def _is_finite_float_list(value: Any, length: int = STATE_DIM) -> bool:
    if not isinstance(value, list) or len(value) != length:
        return False
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return False
        if not math.isfinite(float(item)):
            return False
    return True


def _to_f32_or_none(value: Any, field: str, line_no: int) -> Optional[np.ndarray]:
    if value is None:
        return None
    if not _is_finite_float_list(value, STATE_DIM):
        raise ValueError(
            f"Line {line_no}: {field} must be a list of {STATE_DIM} finite floats or null"
        )
    arr = np.ascontiguousarray(np.asarray(value, dtype=np.float32))
    if arr.shape != (STATE_DIM,) or not np.isfinite(arr).all():
        raise ValueError(f"Line {line_no}: {field} contains non-finite float32 values")
    return arr


def prefix_len(family: str) -> int:
    if family == "old":
        return 2
    if family == "memory":
        return 3
    raise ValueError(f"Invalid family: {family!r}")


def expected_mid_actions(family: str, delay: int) -> List[int]:
    if family == "old":
        return [INSPECT_0] * int(delay) + [SAVE]
    if family == "memory":
        return [INSPECT_0] * int(delay)
    raise ValueError(f"Invalid family: {family!r}")


def original_branch_side(family: str, side: int) -> int:
    """Return unedited expected branch side (0 or 1) for a receiver."""
    if family == "old":
        return 1 - int(side)
    if family == "memory":
        return int(side)
    raise ValueError(f"Invalid family: {family!r}")


def _compute_expected_used(
    arm: str,
    r: np.ndarray,
    h0: np.ndarray,
    h_side: Optional[np.ndarray],
    h_other: Optional[np.ndarray],
) -> np.ndarray:
    if arm == "intact":
        return np.asarray(r, dtype=np.float32)
    if arm == "reset":
        return np.asarray(h0, dtype=np.float32)
    if h_side is None or h_other is None:
        raise ValueError(f"Donor states required for arm {arm!r}")
    if arm == "zero":
        return np.asarray(r, dtype=np.float32) + (
            np.asarray(h_side, dtype=np.float32) - np.asarray(h_side, dtype=np.float32)
        )
    delta = np.asarray(h_other, dtype=np.float32) - np.asarray(h_side, dtype=np.float32)
    if arm in ("within_plus", "cross_plus"):
        return np.asarray(r, dtype=np.float32) + delta
    if arm in ("within_minus", "cross_minus"):
        return np.asarray(r, dtype=np.float32) - delta
    raise ValueError(f"Invalid arm: {arm!r}")


def _validate_prefix(prefix: Sequence[int], family: str, line_no: int) -> bool:
    req = prefix_len(family)
    if len(prefix) < 1 or len(prefix) > req:
        raise ValueError(
            f"Line {line_no}: prefix length {len(prefix)} out of range [1, {req}] for family {family!r}"
        )
    for idx, action in enumerate(prefix):
        if action != INSPECT_0:
            if idx != len(prefix) - 1:
                raise ValueError(
                    f"Line {line_no}: prefix did not stop at first wrong action (index {idx})"
                )
            return False
    return len(prefix) == req


def _validate_tail(
    tail: Sequence[int],
    hashes: Sequence[str],
    family: str,
    delay: int,
    can_have_tail: bool,
    line_no: int,
) -> bool:
    if len(tail) != len(hashes):
        raise ValueError(
            f"Line {line_no}: tail/hashes length mismatch ({len(tail)} != {len(hashes)})"
        )
    if not can_have_tail:
        if len(tail) != 0:
            raise ValueError(
                f"Line {line_no}: tail must be empty when prefix or donor fails"
            )
        return False

    mid = expected_mid_actions(family, delay)
    max_len = len(mid) + 1
    if len(tail) < 1 or len(tail) > max_len:
        raise ValueError(
            f"Line {line_no}: tail length {len(tail)} out of range [1, {max_len}]"
        )
    for idx, exp in enumerate(mid):
        if idx >= len(tail):
            raise ValueError(
                f"Line {line_no}: tail ended early before intermediate action {idx}"
            )
        if tail[idx] != exp:
            if idx != len(tail) - 1:
                raise ValueError(
                    f"Line {line_no}: tail did not stop at first wrong intermediate action (index {idx})"
                )
            return False
    return len(tail) == max_len


def _parse_and_validate_row(
    row: Any,
    line_no: int,
    policy_set: frozenset[str],
    n: int,
) -> Dict[str, Any]:
    if not isinstance(row, dict):
        raise ValueError(f"Line {line_no}: row must be a JSON object")
    keys = set(row.keys())
    if keys != EXPECTED_ROW_FIELD_SET:
        missing = sorted(EXPECTED_ROW_FIELD_SET - keys)
        extra = sorted(keys - EXPECTED_ROW_FIELD_SET)
        raise ValueError(
            f"Line {line_no}: field mismatch missing={missing} extra={extra}"
        )

    policy = row["policy"]
    if not isinstance(policy, str) or policy not in policy_set:
        raise ValueError(f"Line {line_no}: invalid policy {policy!r}")
    family = row["family"]
    if family not in FAMILIES:
        raise ValueError(f"Line {line_no}: invalid family {family!r}")
    i = row["i"]
    if not _is_strict_int(i) or not (0 <= i < n):
        raise ValueError(f"Line {line_no}: i must be int in [0, {n - 1}], got {i!r}")
    delay = row["delay"]
    if not _is_strict_int(delay) or delay not in DELAYS:
        raise ValueError(f"Line {line_no}: delay must be in {DELAYS}, got {delay!r}")
    side = row["side"]
    if not _is_strict_int(side) or side not in SIDES:
        raise ValueError(f"Line {line_no}: side must be in {SIDES}, got {side!r}")
    arm = row["arm"]
    if arm not in ARMS:
        raise ValueError(f"Line {line_no}: invalid arm {arm!r}")

    prefix = row["prefix"]
    if not isinstance(prefix, list) or not all(
        _is_strict_int(a) and 0 <= a < MAX_ACTION for a in prefix
    ):
        raise ValueError(f"Line {line_no}: prefix must be list[int]")

    donor_ok = row["donor_ok"]
    if not isinstance(donor_ok, bool):
        raise ValueError(f"Line {line_no}: donor_ok must be bool")

    tail = row["tail"]
    if not isinstance(tail, list) or not all(
        _is_strict_int(a) and 0 <= a < MAX_ACTION for a in tail
    ):
        raise ValueError(f"Line {line_no}: tail must be list[int]")

    hashes = row["hashes"]
    if not isinstance(hashes, list) or not all(_is_hex64(h) for h in hashes):
        raise ValueError(
            f"Line {line_no}: hashes must be list of 64-char lowercase hex SHA256"
        )

    h0 = _to_f32_or_none(row["h0"], "h0", line_no)
    if h0 is None:
        raise ValueError(f"Line {line_no}: h0 must always be present")
    r = _to_f32_or_none(row["r"], "r", line_no)
    used = _to_f32_or_none(row["used"], "used", line_no)
    h_side = _to_f32_or_none(row["h_side"], "h_side", line_no)
    h_other = _to_f32_or_none(row["h_other"], "h_other", line_no)

    prefix_ok = _validate_prefix(prefix, family, line_no)
    if prefix_ok and r is None:
        raise ValueError(f"Line {line_no}: r must be non-null when prefix succeeds")
    if not prefix_ok and r is not None:
        raise ValueError(f"Line {line_no}: r must be null when prefix fails")

    needs_donor = arm in DONOR_ARMS
    if not prefix_ok:
        if not donor_ok:
            raise ValueError(
                f"Line {line_no}: donor_ok must be true when receiver prefix fails"
            )
        if h_side is not None or h_other is not None:
            raise ValueError(
                f"Line {line_no}: donor states must be null when receiver prefix fails"
            )
    elif not needs_donor:
        if not donor_ok:
            raise ValueError(
                f"Line {line_no}: donor_ok must be true when donor is unused (arm={arm!r})"
            )
        if h_side is not None or h_other is not None:
            raise ValueError(
                f"Line {line_no}: donor states must be null when unused (arm={arm!r})"
            )
    else:
        if donor_ok:
            if h_side is None or h_other is None:
                raise ValueError(
                    f"Line {line_no}: donor states must both be non-null when donor_ok is true"
                )
        else:
            if h_side is not None or h_other is not None:
                raise ValueError(
                    f"Line {line_no}: donor states must both be null when donor_ok is false"
                )

    can_have_tail = prefix_ok and donor_ok
    if can_have_tail:
        if used is None:
            raise ValueError(f"Line {line_no}: used must be non-null when tail is present")
        assert r is not None
        expected_used = _compute_expected_used(arm, r, h0, h_side, h_other)
        if not np.allclose(used, expected_used, rtol=1e-5, atol=1e-6):
            raise ValueError(
                f"Line {line_no}: used does not match exact edit equation for arm {arm!r}"
            )
    else:
        if used is not None:
            raise ValueError(f"Line {line_no}: used must be null when there is no tail")

    reached_proposal = _validate_tail(tail, hashes, family, delay, can_have_tail, line_no)
    proposal = int(tail[-1]) if reached_proposal else None
    proposal_hash = hashes[-1] if reached_proposal else None

    return {
        "policy": policy,
        "family": family,
        "i": i,
        "delay": delay,
        "side": side,
        "arm": arm,
        "prefix": list(prefix),
        "prefix_ok": prefix_ok,
        "donor_ok": donor_ok,
        "tail": list(tail),
        "hashes": list(hashes),
        "reached_proposal": reached_proposal,
        "proposal": proposal,
        "proposal_hash": proposal_hash,
        "r": r,
        "used": used,
        "h_side": h_side,
        "h_other": h_other,
        "h0": h0,
        "key": (policy, family, i, delay, side, arm),
        "base_key": (policy, family, i, delay, side),
    }


def _arrays_equal(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return bool(np.allclose(a, b, rtol=1e-5, atol=1e-6))


def _check_consistency(
    by_key: Mapping[RowKey, Dict[str, Any]],
    policies: Sequence[str],
    n: int,
) -> None:
    for policy in policies:
        for family in FAMILIES:
            for i in range(n):
                for delay in DELAYS:
                    for side in SIDES:
                        ref = by_key[(policy, family, i, delay, side, "intact")]
                        for arm in ARMS[1:]:
                            rec = by_key[(policy, family, i, delay, side, arm)]
                            if rec["prefix"] != ref["prefix"]:
                                raise ValueError(
                                    f"Common-prefix mismatch at {(policy, family, i, delay, side)}: "
                                    f"arm {arm!r} differs from intact"
                                )
                            if not _arrays_equal(rec["h0"], ref["h0"]):
                                raise ValueError(
                                    f"h0 mismatch at {(policy, family, i, delay, side)}: arm {arm!r}"
                                )
                            if not _arrays_equal(rec["r"], ref["r"]):
                                raise ValueError(
                                    f"r mismatch at {(policy, family, i, delay, side)}: arm {arm!r}"
                                )

                        if ref["prefix_ok"]:
                            for group_name, group_arms in (
                                ("within", WITHIN_DONOR_ARMS),
                                ("cross", CROSS_DONOR_ARMS),
                            ):
                                dref = by_key[(policy, family, i, delay, side, group_arms[0])]
                                for arm in group_arms[1:]:
                                    drec = by_key[(policy, family, i, delay, side, arm)]
                                    if drec["donor_ok"] != dref["donor_ok"]:
                                        raise ValueError(
                                            f"{group_name} donor_ok mismatch at "
                                            f"{(policy, family, i, delay, side)}: arm {arm!r}"
                                        )
                                    if not _arrays_equal(drec["h_side"], dref["h_side"]):
                                        raise ValueError(
                                            f"{group_name} h_side mismatch at "
                                            f"{(policy, family, i, delay, side)}: arm {arm!r}"
                                        )
                                    if not _arrays_equal(drec["h_other"], dref["h_other"]):
                                        raise ValueError(
                                            f"{group_name} h_other mismatch at "
                                            f"{(policy, family, i, delay, side)}: arm {arm!r}"
                                        )

                    for arm in ARMS:
                        r0 = by_key[(policy, family, i, delay, 0, arm)]
                        r1 = by_key[(policy, family, i, delay, 1, arm)]
                        if r0["reached_proposal"] and r1["reached_proposal"]:
                            if r0["proposal_hash"] != r1["proposal_hash"]:
                                raise ValueError(
                                    f"Branch input hash mismatch across matched sides at "
                                    f"{(policy, family, i, delay, arm)}"
                                )


def _summarize_group(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(rows)
    prefix_fail = sum(1 for r in rows if not r["prefix_ok"])
    donor_fail = sum(1 for r in rows if r["prefix_ok"] and not r["donor_ok"])
    tail_fail = sum(
        1 for r in rows if r["prefix_ok"] and r["donor_ok"] and not r["reached_proposal"]
    )
    orig_match = 0
    flip_match = 0
    other_proposal = 0
    for r in rows:
        if not r["reached_proposal"]:
            continue
        orig = original_branch_side(r["family"], r["side"])
        prop = r["proposal"]
        if prop == INSPECT_0 + orig:
            orig_match += 1
        elif prop == INSPECT_0 + (1 - orig):
            flip_match += 1
        else:
            other_proposal += 1
    return {
        "total": total,
        "prefix_fail": prefix_fail,
        "donor_fail": donor_fail,
        "tail_fail": tail_fail,
        "orig_match": orig_match,
        "flip_match": flip_match,
        "other_proposal": other_proposal,
        "orig_rate": (orig_match / total) if total else 0.0,
        "flip_rate": (flip_match / total) if total else 0.0,
    }


def validate_shared(rows, policies):
    """Check all reused donors, initial states and common post-preview inputs."""
    inputs, donors, unchanged = {}, {}, {}
    for row in rows:
        name, family, i, d, side, arm = (row[k] for k in
            ("policy", "family", "i", "delay", "side", "arm"))
        if not np.array_equal(row["h0"], policies[name]["h0"]):
            raise ValueError("Wrong initial state")
        for t, digest in enumerate(row["hashes"]):
            key = family, i, d, t
            if inputs.setdefault(key, digest) != digest:
                raise ValueError("Different post-preview observations")
        if row["r"] is None:
            continue
        if arm in ("intact", "zero") and row["donor_ok"]:
            key = name, family, i, d, side
            if unchanged.setdefault(key, row["tail"]) != row["tail"]:
                raise ValueError("Zero edit changed actions")
        if arm in ("intact", "reset"):
            continue
        source = family
        if arm.startswith("cross"):
            source = "old" if family == "memory" else "memory"
        for s, h in ((side, row["h_side"]), (1 - side, row["h_other"])):
            key = name, source, i, d, s
            if not np.array_equal(donors.setdefault(key, h), h):
                raise ValueError("Inconsistent donor")


def score(
    path: str | Path,
    *,
    n: int = 32,
    policies: Sequence[str] = POLICIES,
) -> Dict[str, Any]:
    """Load, validate, and score a J510 JSONL archive."""
    if not _is_strict_int(n) or n < 1:
        raise ValueError(f"n must be a positive int, got {n!r}")
    policy_tuple = tuple(policies)
    if not policy_tuple or len(set(policy_tuple)) != len(policy_tuple):
        raise ValueError("policies must be a non-empty sequence of unique strings")
    policy_set = frozenset(policy_tuple)

    file_path = Path(path)
    by_key: Dict[RowKey, Dict[str, Any]] = {}
    with file_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            text = raw_line.strip()
            if not text:
                continue
            obj = json.loads(text)
            rec = _parse_and_validate_row(obj, line_no, policy_set, n)
            key = rec["key"]
            if key in by_key:
                raise ValueError(f"Line {line_no}: duplicate row key {key}")
            by_key[key] = rec

    expected_keys: set[RowKey] = {
        (p, f, i, d, s, a)
        for p in policy_tuple
        for f in FAMILIES
        for i in range(n)
        for d in DELAYS
        for s in SIDES
        for a in ARMS
    }
    found_keys = set(by_key.keys())
    if found_keys != expected_keys:
        missing = len(expected_keys - found_keys)
        extra = len(found_keys - expected_keys)
        raise ValueError(
            f"Key coverage mismatch: missing={missing}, extra={extra}, expected={len(expected_keys)}"
        )

    _check_consistency(by_key, policy_tuple, n)
    initial = {p: {"h0": by_key[(p, "old", 0, 1, 0, "intact")]["h0"]} for p in policy_tuple}
    validate_shared(by_key.values(), initial)

    cells: Dict[str, Dict[str, Any]] = {}
    prereq_pass = True
    semantic_pass = True
    physical_pass = True

    for p in policy_tuple:
        for f in FAMILIES:
            for d in DELAYS:
                cell_id = f"{p}|{f}|d{d}"
                arm_stats: Dict[str, Any] = {}
                for a in ARMS:
                    group = [
                        by_key[(p, f, i, d, s, a)]
                        for i in range(n)
                        for s in SIDES
                    ]
                    arm_stats[a] = _summarize_group(group)

                intact_rate = arm_stats["intact"]["orig_rate"]
                zero_rate = arm_stats["zero"]["orig_rate"]
                within_plus_flip = arm_stats["within_plus"]["flip_rate"]
                cross_plus_flip = arm_stats["cross_plus"]["flip_rate"]
                cross_minus_flip = arm_stats["cross_minus"]["flip_rate"]

                cell_prereq = (
                    intact_rate >= GATE_INTACT_MIN
                    and zero_rate >= GATE_ZERO_MIN
                    and within_plus_flip >= GATE_WITHIN_PLUS_MIN
                )
                cell_semantic = (
                    cross_plus_flip >= GATE_TRANSFER_MIN
                    and (cross_plus_flip - cross_minus_flip) >= GATE_TRANSFER_MARGIN_MIN
                )
                cell_physical = (
                    cross_minus_flip >= GATE_TRANSFER_MIN
                    and (cross_minus_flip - cross_plus_flip) >= GATE_TRANSFER_MARGIN_MIN
                )

                prereq_pass = prereq_pass and cell_prereq
                semantic_pass = semantic_pass and cell_semantic
                physical_pass = physical_pass and cell_physical

                cells[cell_id] = {
                    "policy": p,
                    "family": f,
                    "delay": d,
                    "arms": arm_stats,
                    "prerequisites_pass": cell_prereq,
                    "semantic_pass": cell_semantic,
                    "physical_pass": cell_physical,
                }

    if not prereq_pass:
        verdict = "unresolved"
    elif semantic_pass:
        verdict = "semantic_side"
    elif physical_pass:
        verdict = "physical_action"
    else:
        verdict = "unresolved"

    return {
        "experiment_id": EXPERIMENT_ID,
        "n": n,
        "policies": list(policy_tuple),
        "row_count": len(by_key),
        "cells": cells,
        "gate": {
            "prerequisites_pass": prereq_pass,
            "semantic_pass": prereq_pass and semantic_pass,
            "physical_pass": prereq_pass and physical_pass,
            "verdict": verdict,
        },
    }

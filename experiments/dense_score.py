"""Stdlib-only independent replay and paired scorer for J429 dense coordinate test.

CLI:
    python3 -m experiments.dense_score --rows ROWS.jsonl --out REPORT.json [--held-out]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from experiments.memory_replay import (
    EXPECTED_DELAYS,
    EXPECTED_GOALS,
    EXPECTED_ORDERS,
    MODES,
    ReplayError,
    replay_episode,
)

HELD_OUT_SEEDS = tuple(range(428000, 428032))
FIT_SEEDS = (2901, 2902, 2903)
HELD_OUT_POLICIES = tuple(
    f"{arm}_{seed}" for arm in ("rotated", "identity") for seed in FIT_SEEDS
)
VIEWS = ("raw", "dense")
STATE_DIM = 32
REPLAY_FIELDS = (
    "outcomes",
    "invalid",
    "reads",
    "scans",
    "at_goal",
    "success",
    "unsupported_answer",
)
REQUIRED_FIELDS = frozenset(
    (
        "policy",
        "seed",
        "delay",
        "order",
        "goal",
        "mode",
        "view",
        "actions",
        "outcomes",
        "invalid",
        "reads",
        "scans",
        "at_goal",
        "success",
        "unsupported_answer",
        "states",
        "margins",
    )
)


class ScoreError(ValueError):
    """Raised when input rows, pairing, shapes, or output path are invalid."""


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _l2_distance(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))


def _first_divergence_index(
    raw_actions: Sequence[int], dense_actions: Sequence[int]
) -> Optional[int]:
    limit = min(len(raw_actions), len(dense_actions))
    for i in range(limit):
        if raw_actions[i] != dense_actions[i]:
            return i
    if len(raw_actions) != len(dense_actions):
        return limit
    return None


def validate_row(
    row: Any, line_no: int, held_out: bool
) -> Tuple[Tuple[str, int, int, int, int, str, str], Dict[str, Any]]:
    """Validate a single JSONL row against schema, shapes, finiteness, and replay."""
    if not isinstance(row, dict):
        raise ScoreError(f"line {line_no}: row must be a JSON object")

    missing = REQUIRED_FIELDS - row.keys()
    if missing:
        raise ScoreError(f"line {line_no}: missing fields {sorted(missing)}")

    policy = row["policy"]
    seed = row["seed"]
    delay = row["delay"]
    order = row["order"]
    goal = row["goal"]
    mode = row["mode"]
    view = row["view"]

    if not isinstance(policy, str) or not policy:
        raise ScoreError(f"line {line_no}: policy must be a non-empty string")
    if held_out and policy not in HELD_OUT_POLICIES:
        raise ScoreError(f"line {line_no}: unexpected held-out policy {policy!r}")
    if not _is_int(seed):
        raise ScoreError(f"line {line_no}: seed must be an int, got {seed!r}")
    if held_out and seed not in HELD_OUT_SEEDS:
        raise ScoreError(f"line {line_no}: unexpected held-out seed {seed!r}")
    if not _is_int(delay) or delay not in EXPECTED_DELAYS:
        raise ScoreError(f"line {line_no}: unexpected delay {delay!r}")
    if not _is_int(order) or order not in EXPECTED_ORDERS:
        raise ScoreError(f"line {line_no}: unexpected order {order!r}")
    if not _is_int(goal) or goal not in EXPECTED_GOALS:
        raise ScoreError(f"line {line_no}: unexpected goal {goal!r}")
    if not isinstance(mode, str) or mode not in MODES:
        raise ScoreError(f"line {line_no}: unknown mode {mode!r}")
    if view not in VIEWS:
        raise ScoreError(f"line {line_no}: unknown view {view!r}")

    actions = row["actions"]
    try:
        recomputed = replay_episode(delay, order, goal, mode, actions)
    except ReplayError as exc:
        raise ScoreError(f"line {line_no}: replay failed: {exc}") from exc

    for field in REPLAY_FIELDS:
        if (type(row[field]) is not type(recomputed[field])
                or row[field] != recomputed[field]
                or (field == "outcomes" and not all(_is_int(v) for v in row[field]))):
            raise ScoreError(
                f"line {line_no} ({policy},{seed},{delay},{order},{goal},{mode},{view}): "
                f"mismatch on {field}: recorded={row[field]!r} != replayed={recomputed[field]!r}"
            )

    n_steps = len(actions)
    states = row["states"]
    if not isinstance(states, list) or len(states) != n_steps:
        raise ScoreError(
            f"line {line_no}: states must be a list of length {n_steps}"
        )
    for t, vec in enumerate(states):
        if not isinstance(vec, list) or len(vec) != STATE_DIM:
            raise ScoreError(
                f"line {line_no}: states[{t}] must be a list of length {STATE_DIM}"
            )
        for j, val in enumerate(vec):
            if not _is_finite_number(val):
                raise ScoreError(
                    f"line {line_no}: states[{t}][{j}] is not a finite number: {val!r}"
                )

    margins = row["margins"]
    if not isinstance(margins, list) or len(margins) != n_steps:
        raise ScoreError(
            f"line {line_no}: margins must be a list of length {n_steps}"
        )
    for t, val in enumerate(margins):
        if not _is_finite_number(val) or val < 0:
            raise ScoreError(
                f"line {line_no}: margins[{t}] must be finite and nonnegative: {val!r}"
            )

    key = (policy, seed, delay, order, goal, mode, view)
    return key, recomputed


def _init_bucket() -> Dict[str, Any]:
    return {
        "pairs": 0,
        "raw_successes": 0,
        "dense_successes": 0,
        "raw_unsupported": 0,
        "dense_unsupported": 0,
        "unchanged": 0,
        "divergences": 0,
        "gain": 0,
        "loss": 0,
        "first_div_before_fork": 0,
        "first_div_at_fork": 0,
        "first_div_after_fork": 0,
        "aligned_steps": 0,
        "aligned_l2_sum": 0.0,
        "div_margin_count": 0,
        "raw_margin_at_first_div_sum": 0.0,
        "dense_margin_at_first_div_sum": 0.0,
    }


def _finalize_bucket(b: Dict[str, Any]) -> Dict[str, Any]:
    pairs = b["pairs"]
    aligned = b["aligned_steps"]
    div_margins = b["div_margin_count"]
    return {
        "pairs": pairs,
        "raw_successes": b["raw_successes"],
        "dense_successes": b["dense_successes"],
        "raw_success_rate": (b["raw_successes"] / pairs) if pairs else 0.0,
        "dense_success_rate": (b["dense_successes"] / pairs) if pairs else 0.0,
        "raw_unsupported": b["raw_unsupported"],
        "dense_unsupported": b["dense_unsupported"],
        "unchanged": b["unchanged"],
        "unchanged_rate": (b["unchanged"] / pairs) if pairs else 0.0,
        "divergences": b["divergences"],
        "gain": b["gain"],
        "loss": b["loss"],
        "first_divergence_vs_fork": {
            "before": b["first_div_before_fork"],
            "at": b["first_div_at_fork"],
            "after": b["first_div_after_fork"],
        },
        "aligned_steps": aligned,
        "mean_aligned_l2_state_change": (
            (b["aligned_l2_sum"] / aligned) if aligned else None
        ),
        "raw_mean_margin_at_first_diff": (
            (b["raw_margin_at_first_div_sum"] / div_margins) if div_margins else None
        ),
        "dense_mean_margin_at_first_diff": (
            (b["dense_margin_at_first_div_sum"] / div_margins) if div_margins else None
        ),
    }


def _update_bucket(
    b: Dict[str, Any],
    delay: int,
    raw_row: Dict[str, Any],
    dense_row: Dict[str, Any],
    raw_re: Dict[str, Any],
    dense_re: Dict[str, Any],
) -> None:
    b["pairs"] += 1
    raw_ok = bool(raw_re["success"])
    dense_ok = bool(dense_re["success"])
    if raw_ok:
        b["raw_successes"] += 1
    if dense_ok:
        b["dense_successes"] += 1
    if raw_re["unsupported_answer"]:
        b["raw_unsupported"] += 1
    if dense_re["unsupported_answer"]:
        b["dense_unsupported"] += 1
    if dense_ok and not raw_ok:
        b["gain"] += 1
    elif raw_ok and not dense_ok:
        b["loss"] += 1

    raw_actions = raw_row["actions"]
    dense_actions = dense_row["actions"]
    first_div = _first_divergence_index(raw_actions, dense_actions)
    fork_idx = delay + 3

    if first_div is None:
        b["unchanged"] += 1
        aligned_len = len(raw_actions)
    else:
        b["divergences"] += 1
        if first_div < fork_idx:
            b["first_div_before_fork"] += 1
        elif first_div == fork_idx:
            b["first_div_at_fork"] += 1
        else:
            b["first_div_after_fork"] += 1

        if first_div < len(raw_row["margins"]) and first_div < len(dense_row["margins"]):
            b["div_margin_count"] += 1
            b["raw_margin_at_first_div_sum"] += float(raw_row["margins"][first_div])
            b["dense_margin_at_first_div_sum"] += float(dense_row["margins"][first_div])

        aligned_len = min(first_div + 1, len(raw_actions), len(dense_actions))

    for t in range(aligned_len):
        b["aligned_steps"] += 1
        b["aligned_l2_sum"] += _l2_distance(raw_row["states"][t], dense_row["states"][t])


def _evaluate_gates(
    by_policy: Dict[str, Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    gates: Dict[str, Dict[str, Any]] = {}
    for policy in sorted(by_policy):
        if not policy.startswith("rotated_"):
            continue
        suffix = policy[len("rotated_") :]
        identity_policy = f"identity_{suffix}"
        if identity_policy not in by_policy:
            continue
        rot = by_policy[policy]
        ident = by_policy[identity_policy]
        rot_div = rot["divergences"]
        ident_div = ident["divergences"]

        criteria = {
            "retention_ge_99": rot["unchanged_rate"] >= 0.99,
            "raw_success_ge_99": rot["raw_success_rate"] >= 0.99,
            "dense_success_ge_99": rot["dense_success_rate"] >= 0.99,
            "raw_zero_unsupported": rot["raw_unsupported"] == 0,
            "dense_zero_unsupported": rot["dense_unsupported"] == 0,
            "halves_divergences_vs_identity": (
                ident_div > 0 and rot_div * 2 <= ident_div
            ),
        }
        gates[policy] = {
            "identity_policy": identity_policy,
            "rotated_divergences": rot_div,
            "identity_divergences": ident_div,
            "both_divergences_zero": (rot_div == 0 and ident_div == 0),
            "criteria": criteria,
            "all_pass": all(criteria.values()),
        }
    return gates


def score_rows(rows_path: Path, held_out: bool = False) -> Dict[str, Any]:
    """Load, validate, replay, pair, and score a JSONL trace file."""
    entries: Dict[
        Tuple[str, int, int, int, int, str, str],
        Tuple[Dict[str, Any], Dict[str, Any]],
    ] = {}
    pair_keys: Dict[Tuple[str, int, int, int, int, str], set[str]] = {}

    with rows_path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ScoreError(f"{rows_path}:{line_no}: invalid JSON: {exc}") from exc
            key, recomputed = validate_row(row, line_no, held_out=held_out)
            if key in entries:
                raise ScoreError(f"{rows_path}:{line_no}: duplicate row key {key}")
            entries[key] = (row, recomputed)
            pkey = key[:6]
            pair_keys.setdefault(pkey, set()).add(key[6])

    if not entries:
        raise ScoreError(f"{rows_path}: no rows found")

    for pkey, views in pair_keys.items():
        if views != {"raw", "dense"}:
            raise ScoreError(
                f"{rows_path}: unpaired episode {pkey}: got views {sorted(views)}"
            )

    if held_out:
        expected_rows = (
            len(HELD_OUT_POLICIES)
            * len(HELD_OUT_SEEDS)
            * len(EXPECTED_DELAYS)
            * len(EXPECTED_ORDERS)
            * len(EXPECTED_GOALS)
            * len(MODES)
            * len(VIEWS)
        )
        if len(entries) != expected_rows:
            raise ScoreError(
                f"{rows_path}: incomplete held-out grid: got {len(entries)} rows, "
                f"expected {expected_rows}"
            )

    policy_buckets: Dict[str, Dict[str, Any]] = {}
    policy_delay_buckets: Dict[str, Dict[str, Dict[str, Any]]] = {}

    for pkey in sorted(pair_keys):
        policy, seed, delay, order, goal, mode = pkey
        raw_row, raw_re = entries[(policy, seed, delay, order, goal, mode, "raw")]
        dense_row, dense_re = entries[(policy, seed, delay, order, goal, mode, "dense")]

        pb = policy_buckets.setdefault(policy, _init_bucket())
        pdb = policy_delay_buckets.setdefault(policy, {}).setdefault(
            str(delay), _init_bucket()
        )
        _update_bucket(pb, delay, raw_row, dense_row, raw_re, dense_re)
        _update_bucket(pdb, delay, raw_row, dense_row, raw_re, dense_re)

    by_policy = {p: _finalize_bucket(policy_buckets[p]) for p in sorted(policy_buckets)}
    by_policy_delay = {
        p: {d: _finalize_bucket(policy_delay_buckets[p][d]) for d in sorted(policy_delay_buckets[p])}
        for p in sorted(policy_delay_buckets)
    }
    gates = _evaluate_gates(by_policy)

    return {
        "rows_file": str(rows_path),
        "held_out": held_out,
        "rows": len(entries),
        "pairs": len(pair_keys),
        "by_policy": by_policy,
        "by_policy_delay": by_policy_delay,
        "gates": gates,
        "passed": bool(gates) and all(g["all_pass"] for g in gates.values()),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Score paired J429 dense-view traces.")
    parser.add_argument("--rows", required=True, help="Input JSONL trace file.")
    parser.add_argument("--out", required=True, help="Output JSON report path (must not exist).")
    parser.add_argument(
        "--held-out",
        action="store_true",
        help="Enforce full held-out grid (6 policies x 32 seeds x 3 delays x 2 x 2 x 7 x 2).",
    )
    args = parser.parse_args(argv)

    rows_path = Path(args.rows)
    out_path = Path(args.out)

    if out_path.exists():
        print(f"SCORE ERROR: refusing to overwrite existing file: {out_path}", file=sys.stderr)
        return 1

    try:
        report = score_rows(rows_path, held_out=args.held_out)
    except ScoreError as exc:
        print(f"SCORE ERROR: {exc}", file=sys.stderr)
        return 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write("\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

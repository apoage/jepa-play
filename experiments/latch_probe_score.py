"""Score J369 latch-probe traces using calibration-only linear thresholds.

Pure Python implementation with no extractor or JAX imports.
Reads ``traces.jsonl`` from an output directory and exclusively writes ``summary.json``.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

ROW_FIELDS = frozenset(
    {
        "policy",
        "split",
        "seed",
        "d",
        "order",
        "goal",
        "first",
        "echo",
        "margin",
        "actions",
    }
)
QUANTITIES = ("first", "echo", "margin")
CAL_DELAYS = (1, 3)
TEST_DELAYS = (1, 2, 3, 6)
DEFAULT_CAL_SEEDS = tuple(range(368000, 368064))
DEFAULT_TEST_SEEDS = tuple(range(369000, 369128))
DEFAULT_GATE_MIN_GROUPS = 116


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_float(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _target_side(order: int, goal: int) -> int:
    """Return 1 when order XOR goal == 0, else 2."""
    return 1 + (order ^ goal)


def _validate_seed_list(seeds: Sequence[int], name: str) -> tuple[int, ...]:
    seed_tuple = tuple(seeds)
    if not seed_tuple:
        raise ValueError(f"{name} must be non-empty")
    for s in seed_tuple:
        if not _is_strict_int(s):
            raise ValueError(f"{name} contains non-integer seed: {s!r}")
    if len(set(seed_tuple)) != len(seed_tuple):
        raise ValueError(f"{name} contains duplicate seeds")
    return seed_tuple


def _validate_row(row: dict[str, Any], index: int) -> dict[str, Any]:
    if not isinstance(row, dict):
        raise ValueError(f"row {index} must be a dict")
    keys = frozenset(row.keys())
    if keys != ROW_FIELDS:
        missing = sorted(ROW_FIELDS - keys)
        extra = sorted(keys - ROW_FIELDS)
        raise ValueError(
            f"row {index} has invalid fields (missing={missing}, extra={extra})"
        )

    policy = row["policy"]
    if not isinstance(policy, str) or not policy:
        raise ValueError(f"row {index} has invalid policy: {policy!r}")

    split = row["split"]
    if split not in ("cal", "test"):
        raise ValueError(f"row {index} has invalid split: {split!r}")

    seed = row["seed"]
    d = row["d"]
    order = row["order"]
    goal = row["goal"]
    if not _is_strict_int(seed):
        raise ValueError(f"row {index} has invalid seed: {seed!r}")
    if not _is_strict_int(d):
        raise ValueError(f"row {index} has invalid d: {d!r}")
    if not _is_strict_int(order) or order not in (0, 1):
        raise ValueError(f"row {index} has invalid order: {order!r}")
    if not _is_strict_int(goal) or goal not in (0, 1):
        raise ValueError(f"row {index} has invalid goal: {goal!r}")

    expected_delays = CAL_DELAYS if split == "cal" else TEST_DELAYS
    if d not in expected_delays:
        raise ValueError(
            f"row {index} has delay {d} invalid for split {split!r} "
            f"(expected one of {expected_delays})"
        )

    for q in QUANTITIES:
        if not _is_finite_float(row[q]):
            raise ValueError(f"row {index} field {q!r} is not a finite float: {row[q]!r}")

    actions = row["actions"]
    if not isinstance(actions, list) or len(actions) != d + 2:
        raise ValueError(
            f"row {index} actions must be a list of length {d + 2}, got {actions!r}"
        )
    for step, act in enumerate(actions):
        if not _is_strict_int(act) or not (0 <= act <= 6):
            raise ValueError(
                f"row {index} actions[{step}] must be int in 0..6, got {act!r}"
            )

    return row


def _check_coverage_and_prefixes(
    rows: list[dict[str, Any]],
    cal_seeds: tuple[int, ...],
    test_seeds: tuple[int, ...],
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    cal_set = set(cal_seeds)
    test_set = set(test_seeds)
    overlap = cal_set & test_set
    if overlap:
        raise ValueError(f"cal_seeds and test_seeds overlap: {sorted(overlap)[:5]}")

    by_policy: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: {"cal": [], "test": []}
    )
    seen_keys: set[tuple[str, str, int, int, int, int]] = set()
    prefix_groups: dict[tuple[str, str, int, int, int], list[tuple[int, list[int]]]] = (
        defaultdict(list)
    )

    for idx, raw_row in enumerate(rows):
        row = _validate_row(raw_row, idx)
        policy = row["policy"]
        split = row["split"]
        seed = row["seed"]
        d = row["d"]
        order = row["order"]
        goal = row["goal"]

        allowed_seeds = cal_set if split == "cal" else test_set
        if seed not in allowed_seeds:
            raise ValueError(
                f"row {idx} seed {seed} is not in expected {split}_seeds"
            )

        key = (policy, split, seed, d, order, goal)
        if key in seen_keys:
            raise ValueError(f"duplicate row key: {key}")
        seen_keys.add(key)

        by_policy[policy][split].append(row)
        prefix_groups[(policy, split, seed, order, goal)].append((d, row["actions"][: d + 1]))

    if not by_policy:
        raise ValueError("no rows to score")

    expected_cal = {
        (s, d, o, g)
        for s in cal_seeds
        for d in CAL_DELAYS
        for o in (0, 1)
        for g in (0, 1)
    }
    expected_test = {
        (s, d, o, g)
        for s in test_seeds
        for d in TEST_DELAYS
        for o in (0, 1)
        for g in (0, 1)
    }

    for policy, splits in sorted(by_policy.items()):
        got_cal = {
            (r["seed"], r["d"], r["order"], r["goal"]) for r in splits["cal"]
        }
        got_test = {
            (r["seed"], r["d"], r["order"], r["goal"]) for r in splits["test"]
        }
        if got_cal != expected_cal:
            missing = sorted(expected_cal - got_cal)[:5]
            extra = sorted(got_cal - expected_cal)[:5]
            raise ValueError(
                f"policy {policy!r} cal coverage mismatch "
                f"(got={len(got_cal)}, expected={len(expected_cal)}, "
                f"missing={missing}, extra={extra})"
            )
        if got_test != expected_test:
            missing = sorted(expected_test - got_test)[:5]
            extra = sorted(got_test - expected_test)[:5]
            raise ValueError(
                f"policy {policy!r} test coverage mismatch "
                f"(got={len(got_test)}, expected={len(expected_test)}, "
                f"missing={missing}, extra={extra})"
            )

    # Verify identical actions on shared prefixes within each (policy, split, seed, order, goal).
    for group_key, items in sorted(prefix_groups.items()):
        longest_prefix: list[int] | None = None
        for d, prefix in sorted(items, key=lambda x: x[0], reverse=True):
            if longest_prefix is None:
                longest_prefix = prefix
            elif prefix != longest_prefix[: d + 1]:
                raise ValueError(
                    f"shared prefix action mismatch for {group_key} at d={d}"
                )

    return by_policy


def _calibrate_quantity(
    cal_rows: list[dict[str, Any]], quantity: str
) -> dict[str, Any]:
    side1: list[float] = []
    side2: list[float] = []
    for row in cal_rows:
        val = float(row[quantity])
        if _target_side(row["order"], row["goal"]) == 1:
            side1.append(val)
        else:
            side2.append(val)

    if len(side1) != len(side2) or not side1:
        raise ValueError(
            f"calibration class counts unequal or empty for {quantity}: "
            f"{len(side1)} vs {len(side2)}"
        )

    mean1 = math.fsum(side1) / len(side1)
    mean2 = math.fsum(side2) / len(side2)
    diff = mean1 - mean2

    if quantity in ("first", "echo"):
        sign = 1 if diff >= 0.0 else -1
    else:
        sign = 1

    oriented_mean1 = sign * mean1
    oriented_mean2 = sign * mean2
    threshold = (oriented_mean1 + oriented_mean2) / 2.0

    return {
        "n_side1": len(side1),
        "n_side2": len(side2),
        "mean_side1": mean1,
        "mean_side2": mean2,
        "mean_diff": diff,
        "sign": sign,
        "oriented_mean_side1": oriented_mean1,
        "oriented_mean_side2": oriented_mean2,
        "threshold": threshold,
    }


def _score_quantity(
    test_rows: list[dict[str, Any]],
    quantity: str,
    cal: dict[str, Any],
    test_seeds: tuple[int, ...],
    gate_min_groups: int,
) -> dict[str, Any]:
    sign = cal["sign"]
    threshold = cal["threshold"]

    case_correct_by_d: dict[int, int] = {d: 0 for d in TEST_DELAYS}
    case_total_by_d: dict[int, int] = {d: 0 for d in TEST_DELAYS}
    ties_by_d: dict[int, int] = {d: 0 for d in TEST_DELAYS}
    group_ok: dict[tuple[int, int], int] = defaultdict(int)
    pair_scores: dict[tuple[int, int, int], dict[int, float]] = defaultdict(dict)

    for row in test_rows:
        d = row["d"]
        seed = row["seed"]
        order = row["order"]
        goal = row["goal"]
        target = _target_side(order, goal)
        score = sign * float(row[quantity])

        case_total_by_d[d] += 1
        pair_scores[(seed, d, goal)][target] = score

        if score == threshold:
            ties_by_d[d] += 1
            pred = None
        elif score > threshold:
            pred = 1
        else:
            pred = 2

        if pred == target:
            case_correct_by_d[d] += 1
            group_ok[(seed, d)] += 1

    complete_groups_by_d = {
        str(d): sum(1 for s in test_seeds if group_ok[(s, d)] == 4)
        for d in TEST_DELAYS
    }
    joint_groups = sum(
        1
        for s in test_seeds
        if all(group_ok[(s, d)] == 4 for d in TEST_DELAYS)
    )

    paired_correct_by_d: dict[int, int] = {d: 0 for d in TEST_DELAYS}
    paired_total_by_d: dict[int, int] = {d: 0 for d in TEST_DELAYS}
    for (seed, d, goal), sides in pair_scores.items():
        paired_total_by_d[d] += 1
        if sides[1] > sides[2]:
            paired_correct_by_d[d] += 1

    total_cases = sum(case_total_by_d.values())
    total_correct = sum(case_correct_by_d.values())
    total_ties = sum(ties_by_d.values())
    total_paired = sum(paired_total_by_d.values())
    total_paired_correct = sum(paired_correct_by_d.values())

    gate_pass = (
        all(complete_groups_by_d[str(d)] >= gate_min_groups for d in TEST_DELAYS)
        and joint_groups >= gate_min_groups
    )

    return {
        "calibration": cal,
        "cases": {
            "correct": total_correct,
            "total": total_cases,
            "ties": total_ties,
            "by_delay": {
                str(d): {
                    "correct": case_correct_by_d[d],
                    "total": case_total_by_d[d],
                    "ties": ties_by_d[d],
                }
                for d in TEST_DELAYS
            },
        },
        "complete_groups": {
            "by_delay": complete_groups_by_d,
            "joint": joint_groups,
            "total_seeds": len(test_seeds),
        },
        "paired_ordering": {
            "correct": total_paired_correct,
            "total": total_paired,
            "rate": total_paired_correct / total_paired if total_paired else 0.0,
            "by_delay": {
                str(d): {
                    "correct": paired_correct_by_d[d],
                    "total": paired_total_by_d[d],
                    "rate": (
                        paired_correct_by_d[d] / paired_total_by_d[d]
                        if paired_total_by_d[d]
                        else 0.0
                    ),
                }
                for d in TEST_DELAYS
            },
        },
        "gate_pass": gate_pass,
    }


def _score_raw_success(
    test_rows: list[dict[str, Any]], test_seeds: tuple[int, ...]
) -> dict[str, Any]:
    correct_by_d: dict[int, int] = {d: 0 for d in TEST_DELAYS}
    total_by_d: dict[int, int] = {d: 0 for d in TEST_DELAYS}
    group_ok: dict[tuple[int, int], int] = defaultdict(int)

    for row in test_rows:
        d = row["d"]
        seed = row["seed"]
        target = _target_side(row["order"], row["goal"])
        actions = row["actions"]
        total_by_d[d] += 1
        ok = all(a == 0 for a in actions[:-1]) and actions[-1] == target
        if ok:
            correct_by_d[d] += 1
            group_ok[(seed, d)] += 1

    complete_by_d = {
        str(d): sum(1 for s in test_seeds if group_ok[(s, d)] == 4)
        for d in TEST_DELAYS
    }
    joint = sum(
        1
        for s in test_seeds
        if all(group_ok[(s, d)] == 4 for d in TEST_DELAYS)
    )
    total_cases = sum(total_by_d.values())
    total_correct = sum(correct_by_d.values())

    return {
        "correct": total_correct,
        "total": total_cases,
        "rate": total_correct / total_cases if total_cases else 0.0,
        "by_delay": {
            str(d): {"correct": correct_by_d[d], "total": total_by_d[d]}
            for d in TEST_DELAYS
        },
        "complete_groups": {
            "by_delay": complete_by_d,
            "joint": joint,
            "total_seeds": len(test_seeds),
        },
    }


def score(
    rows: Iterable[dict[str, Any]],
    cal_seeds: Sequence[int] = DEFAULT_CAL_SEEDS,
    test_seeds: Sequence[int] = DEFAULT_TEST_SEEDS,
    gate_min_groups: int = DEFAULT_GATE_MIN_GROUPS,
) -> dict[str, Any]:
    """Validate and score J369 latch-probe trace rows."""
    cal_seed_tuple = _validate_seed_list(cal_seeds, "cal_seeds")
    test_seed_tuple = _validate_seed_list(test_seeds, "test_seeds")
    row_list = list(rows)

    by_policy = _check_coverage_and_prefixes(row_list, cal_seed_tuple, test_seed_tuple)

    policy_results: dict[str, Any] = {}
    connected_policies: list[str] = []
    disconnected_policies: list[str] = []

    for policy, splits in sorted(by_policy.items()):
        if policy.startswith("connected-"):
            connected_policies.append(policy)
        elif policy.startswith("disconnected-"):
            disconnected_policies.append(policy)

        cal_rows = splits["cal"]
        test_rows = splits["test"]
        quantities: dict[str, Any] = {}
        for q in QUANTITIES:
            cal = _calibrate_quantity(cal_rows, q)
            quantities[q] = _score_quantity(
                test_rows, q, cal, test_seed_tuple, gate_min_groups
            )

        policy_results[policy] = {
            "quantities": quantities,
            "raw_success": _score_raw_success(test_rows, test_seed_tuple),
        }

    connected_gates = {
        q: (
            bool(connected_policies)
            and all(
                policy_results[p]["quantities"][q]["gate_pass"]
                for p in connected_policies
            )
        )
        for q in QUANTITIES
    }

    total_test_cases = len(test_seed_tuple) * len(TEST_DELAYS) * 4
    constant_side_baseline = {
        "always_side_1_or_2": {
            "correct": total_test_cases // 2,
            "total": total_test_cases,
            "rate": 0.5,
            "complete_groups_by_delay": {str(d): 0 for d in TEST_DELAYS},
            "joint_groups": 0,
            "total_seeds": len(test_seed_tuple),
        }
    }

    return {
        "cal_delays": list(CAL_DELAYS),
        "test_delays": list(TEST_DELAYS),
        "n_cal_seeds": len(cal_seed_tuple),
        "n_test_seeds": len(test_seed_tuple),
        "gate_min_groups": gate_min_groups,
        "connected_policies": connected_policies,
        "disconnected_policies": disconnected_policies,
        "connected_gates": connected_gates,
        "constant_side_baseline": constant_side_baseline,
        "policies": policy_results,
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rows.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {line_no} of {path}: {exc}") from exc
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Score J369 latch-probe traces.jsonl and write summary.json exclusively."
    )
    parser.add_argument("out_dir", type=Path, help="Directory containing traces.jsonl")
    args = parser.parse_args(argv)

    traces_path = args.out_dir / "traces.jsonl"
    summary_path = args.out_dir / "summary.json"
    if not traces_path.is_file():
        raise FileNotFoundError(f"missing traces file: {traces_path}")

    rows = _read_jsonl(traces_path)
    expected = {f"{arm}-{i}" for arm in ("connected", "disconnected") for i in range(2501, 2504)}
    if {r["policy"] for r in rows} != expected:
        raise ValueError("Incomplete or unexpected policy set")
    summary = score(rows)

    with summary_path.open("x", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, sort_keys=True)
        fh.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

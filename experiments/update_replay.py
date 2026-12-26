"""Independent pure-stdlib replay scorer for J324/J325 repeated revision traces.

Validates recorded policy action sequences and boolean flags against independently
rederived expectations, checks coverage/uniqueness/types, summarizes per-fit/split/
condition totals, evaluates J324 primary gates and conditional diagnostics, and
verifies deterministic bit-update and shortcut controls.

Usage:
    python3 experiments/update_replay.py traces.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

INSPECT_0 = 1
INSPECT_1 = 2
READ = 6

CONDITIONS = ("single", "length", "double")
DEFAULT_FITS = (2501, 2502, 2503)
DEFAULT_TRAIN_SEEDS = tuple(range(313000, 313032))
DEFAULT_FRESH_SEEDS = tuple(range(324000, 324032))
DEFAULT_D1_VALUES = (1, 2)
DEFAULT_GOALS = (0, 1)
THRESHOLD_RATIO = 0.9
DIAGNOSTIC_MIN_GROUPS = 32


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def expected_side(
    goal: int,
    order: int,
    first: int,
    second: int,
    condition: str,
    *,
    ignore_first: bool = False,
    ignore_second: bool = False,
) -> int:
    """Compute expected fork side by swapping preview identities then applying flips."""
    # Preview identities: when order == 0, side 0 matches goal 0; when order == 1, swapped.
    side = order ^ goal
    if not ignore_first:
        side ^= first
    if condition == "double" and not ignore_second:
        side ^= second
    return side


def expected_actions(
    d1: int,
    goal: int,
    order: int,
    first: int,
    second: int,
    condition: str,
    *,
    ignore_first: bool = False,
    ignore_second: bool = False,
) -> list[int]:
    """Rederive the required action sequence through the fork decision."""
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition: {condition!r}")
    if condition in ("single", "length") and second != 0:
        raise ValueError(f"Condition {condition!r} requires second == 0, got {second!r}")

    seq = [INSPECT_0] * (d1 + 3)
    seq.extend([READ, INSPECT_0])
    if condition == "single":
        seq.append(INSPECT_0)
    elif condition == "length":
        seq.extend([INSPECT_0, INSPECT_0, INSPECT_0])
    else:  # double
        seq.extend([READ, INSPECT_0, INSPECT_0])

    side = expected_side(
        goal,
        order,
        first,
        second,
        condition,
        ignore_first=ignore_first,
        ignore_second=ignore_second,
    )
    seq.append(INSPECT_0 if side == 0 else INSPECT_1)
    return seq


def read_positions(d1: int, condition: str) -> tuple[int, int | None]:
    """Return (first_q_idx, second_q_idx_or_none) for the supplied stream."""
    first_q = d1 + 3
    second_q = d1 + 5 if condition == "double" else None
    return first_q, second_q


def build_expected_keys(
    fits: Sequence[int],
    train_seeds: Sequence[int],
    fresh_seeds: Sequence[int],
    d1_values: Sequence[int] = DEFAULT_D1_VALUES,
    goals: Sequence[int] = DEFAULT_GOALS,
) -> dict[tuple[int, int, int, int, str, int, int, int], str]:
    """Build mapping from every expected unique key to its split name ('TRAIN'/'FRESH')."""
    keys: dict[tuple[int, int, int, int, str, int, int, int], str] = {}
    for split, seeds in (("TRAIN", train_seeds), ("FRESH", fresh_seeds)):
        for fit in fits:
            for seed in seeds:
                for d1 in d1_values:
                    for goal in goals:
                        for condition in CONDITIONS:
                            second_values = (0, 1) if condition == "double" else (0,)
                            for order in (0, 1):
                                for first in (0, 1):
                                    for second in second_values:
                                        key = (fit, seed, d1, goal, condition, order, first, second)
                                        keys[key] = split
    return keys


def run_controls(
    seed: int = 1402,
    d1_values: Sequence[int] = DEFAULT_D1_VALUES,
    goals: Sequence[int] = DEFAULT_GOALS,
) -> dict[str, dict[str, Any]]:
    """Run deterministic bit-update script, ignore-first, and ignore-second controls."""
    results: dict[str, dict[str, Any]] = {}
    control_specs = (
        ("script", False, False),
        ("ignore_first", True, False),
        ("ignore_second", False, True),
    )
    for name, ig_first, ig_second in control_specs:
        by_condition: dict[str, dict[str, int]] = {}
        for condition in CONDITIONS:
            groups_total = 0
            groups_passed = 0
            second_values = (0, 1) if condition == "double" else (0,)
            for d1 in d1_values:
                for goal in goals:
                    groups_total += 1
                    all_ok = True
                    for order in (0, 1):
                        for first in (0, 1):
                            for second in second_values:
                                target = expected_actions(d1, goal, order, first, second, condition)
                                pred = expected_actions(
                                    d1,
                                    goal,
                                    order,
                                    first,
                                    second,
                                    condition,
                                    ignore_first=ig_first,
                                    ignore_second=ig_second,
                                )
                                if pred != target:
                                    all_ok = False
                    if all_ok:
                        groups_passed += 1
            by_condition[condition] = {
                "groups_passed": groups_passed,
                "groups_total": groups_total,
            }
        results[name] = by_condition
    return results


def _validate_row(row: Any, line_no: int) -> tuple[tuple[int, int, int, int, str, int, int, int], dict[str, Any]]:
    if not isinstance(row, Mapping):
        raise ValueError(f"Line {line_no}: expected JSON object")

    required_keys = (
        "fit",
        "seed",
        "d1",
        "goal",
        "condition",
        "order",
        "first",
        "second",
        "split",
        "actions",
        "fork_correct",
        "exact",
    )
    for k in required_keys:
        if k not in row:
            raise ValueError(f"Line {line_no}: missing required field {k!r}")

    for k in ("fit", "seed", "d1", "goal", "order", "first", "second"):
        if not _is_strict_int(row[k]):
            raise ValueError(f"Line {line_no}: field {k!r} must be an integer, got {type(row[k]).__name__}")

    condition = row["condition"]
    if not isinstance(condition, str) or condition not in CONDITIONS:
        raise ValueError(f"Line {line_no}: invalid condition {condition!r}")

    split = row["split"]
    if not isinstance(split, str) or split not in ("TRAIN", "FRESH"):
        raise ValueError(f"Line {line_no}: invalid split {split!r}")

    if row["order"] not in (0, 1) or row["first"] not in (0, 1) or row["second"] not in (0, 1):
        raise ValueError(f"Line {line_no}: order/first/second must be 0 or 1")
    if condition in ("single", "length") and row["second"] != 0:
        raise ValueError(f"Line {line_no}: condition {condition!r} requires second == 0")

    actions = row["actions"]
    if not isinstance(actions, list) or not all(_is_strict_int(a) for a in actions):
        raise ValueError(f"Line {line_no}: actions must be a list of integers")
    if any(not 0 <= a < 7 for a in actions):
        raise ValueError(f"Line {line_no}: invalid action ID")

    if not isinstance(row["fork_correct"], bool):
        raise ValueError(f"Line {line_no}: fork_correct must be a boolean")
    if not isinstance(row["exact"], bool):
        raise ValueError(f"Line {line_no}: exact must be a boolean")

    key = (
        row["fit"],
        row["seed"],
        row["d1"],
        row["goal"],
        condition,
        row["order"],
        row["first"],
        row["second"],
    )
    return key, dict(row)


def replay_traces(
    rows: Sequence[Any],
    *,
    fits: Sequence[int] = DEFAULT_FITS,
    train_seeds: Sequence[int] = DEFAULT_TRAIN_SEEDS,
    fresh_seeds: Sequence[int] = DEFAULT_FRESH_SEEDS,
    d1_values: Sequence[int] = DEFAULT_D1_VALUES,
    goals: Sequence[int] = DEFAULT_GOALS,
) -> dict[str, Any]:
    """Validate and score a sequence of trace records, returning the JSON-serializable report."""
    expected_keys = build_expected_keys(fits, train_seeds, fresh_seeds, d1_values, goals)
    seen: dict[tuple[int, int, int, int, str, int, int, int], dict[str, Any]] = {}

    for idx, raw_row in enumerate(rows, start=1):
        key, row = _validate_row(raw_row, idx)
        if key in seen:
            raise ValueError(f"Line {idx}: duplicate key {key!r}")
        if key not in expected_keys:
            raise ValueError(f"Line {idx}: unexpected key {key!r}")
        exp_split = expected_keys[key]
        if row["split"] != exp_split:
            raise ValueError(f"Line {idx}: split mismatch for {key!r}: got {row['split']!r}, expected {exp_split!r}")

        fit, seed, d1, goal, condition, order, first, second = key
        exp_seq = expected_actions(d1, goal, order, first, second, condition)
        actions = row["actions"]
        if len(actions) != len(exp_seq):
            raise ValueError(
                f"Line {idx}: sequence length mismatch for {key!r}: got {len(actions)}, expected {len(exp_seq)}"
            )

        recomputed_fork = actions[-1] == exp_seq[-1]
        recomputed_exact = actions == exp_seq
        if row["fork_correct"] != recomputed_fork:
            raise ValueError(
                f"Line {idx}: fork_correct mismatch for {key!r}: recorded {row['fork_correct']}, expected {recomputed_fork}"
            )
        if row["exact"] != recomputed_exact:
            raise ValueError(
                f"Line {idx}: exact mismatch for {key!r}: recorded {row['exact']}, expected {recomputed_exact}"
            )

        seen[key] = row

    missing = set(expected_keys.keys()) - set(seen.keys())
    if missing:
        sample = sorted(missing)[:3]
        raise ValueError(f"Missing {len(missing)} expected rows; sample: {sample!r}")

    # Summarize per fit / split / condition
    summary: dict[str, dict[str, dict[str, Any]]] = {}
    group_fork: dict[tuple[int, str, str, int, int, int], bool] = {}
    group_exact: dict[tuple[int, str, str, int, int, int], bool] = {}

    for fit in fits:
        fit_key = str(fit)
        summary[fit_key] = {}
        for split, seeds in (("TRAIN", train_seeds), ("FRESH", fresh_seeds)):
            summary[fit_key][split] = {}
            for condition in CONDITIONS:
                second_values = (0, 1) if condition == "double" else (0,)
                ind_fork = 0
                ind_exact = 0
                first_reads = 0
                second_reads = 0 if condition == "double" else None
                total_cases = 0
                comp_fork = 0
                comp_exact = 0
                total_groups = 0

                for seed in seeds:
                    for d1 in d1_values:
                        for goal in goals:
                            total_groups += 1
                            g_fork_ok = True
                            g_exact_ok = True
                            q1, q2 = read_positions(d1, condition)
                            for order in (0, 1):
                                for first in (0, 1):
                                    for second in second_values:
                                        row = seen[(fit, seed, d1, goal, condition, order, first, second)]
                                        total_cases += 1
                                        if row["fork_correct"]:
                                            ind_fork += 1
                                        else:
                                            g_fork_ok = False
                                        if row["exact"]:
                                            ind_exact += 1
                                        else:
                                            g_exact_ok = False
                                        if row["actions"][q1] == READ:
                                            first_reads += 1
                                        if q2 is not None and second_reads is not None:
                                            if row["actions"][q2] == READ:
                                                second_reads += 1
                            if g_fork_ok:
                                comp_fork += 1
                            if g_exact_ok:
                                comp_exact += 1
                            group_fork[(fit, split, condition, seed, d1, goal)] = g_fork_ok
                            group_exact[(fit, split, condition, seed, d1, goal)] = g_exact_ok

                summary[fit_key][split][condition] = {
                    "complete_groups_fork": comp_fork,
                    "complete_groups_exact": comp_exact,
                    "total_groups": total_groups,
                    "individual_fork_correct": ind_fork,
                    "individual_exact": ind_exact,
                    "total_cases": total_cases,
                    "first_read_count": first_reads,
                    "second_read_count": second_reads,
                }

    # Conditional diagnostic per fit on FRESH split
    fresh_group_count = len(fresh_seeds) * len(d1_values) * len(goals)
    threshold = math.ceil(THRESHOLD_RATIO * fresh_group_count)

    diagnostic: dict[str, dict[str, Any]] = {}
    for fit in fits:
        eligible = 0
        double_passed = 0
        for seed in fresh_seeds:
            for d1 in d1_values:
                for goal in goals:
                    if (
                        group_fork[(fit, "FRESH", "single", seed, d1, goal)]
                        and group_fork[(fit, "FRESH", "length", seed, d1, goal)]
                    ):
                        eligible += 1
                        if group_fork[(fit, "FRESH", "double", seed, d1, goal)]:
                            double_passed += 1
        if eligible < DIAGNOSTIC_MIN_GROUPS:
            status = "inconclusive"
        elif double_passed / eligible < 0.5:
            status = "composition_gap"
        else:
            status = "no_composition_gap"
        diagnostic[str(fit)] = {
            "eligible_groups": eligible,
            "double_passed": double_passed,
            "rate": (double_passed / eligible) if eligible > 0 else None,
            "status": status,
        }

    # Primary gates on FRESH split
    supplied_pass = all(
        summary[str(fit)]["FRESH"][cond]["complete_groups_fork"] >= threshold
        for fit in fits
        for cond in CONDITIONS
    )
    exact_pass = all(
        summary[str(fit)]["FRESH"][cond]["complete_groups_exact"] >= threshold
        for fit in fits
        for cond in CONDITIONS
    )

    return {
        "valid": True,
        "total_rows": len(seen),
        "threshold_groups": threshold,
        "fresh_groups_per_condition": fresh_group_count,
        "summary": summary,
        "diagnostic": diagnostic,
        "gates": {
            "primary_supplied_pass": supplied_pass,
            "exact_sequence_pass": exact_pass,
        },
        "controls": run_controls(d1_values=d1_values, goals=goals),
    }


def load_jsonl(path: Path) -> list[Any]:
    rows: list[Any] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Line {line_no}: invalid JSON: {exc}") from exc
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Independent J324/J325 replay scorer")
    parser.add_argument("traces", type=Path, help="Path to traces.jsonl")
    args = parser.parse_args(argv)

    try:
        rows = load_jsonl(args.traces)
        report = replay_traces(rows)
    except (OSError, ValueError) as exc:
        print(json.dumps({"valid": False, "error": str(exc)}, indent=2))
        return 1

    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

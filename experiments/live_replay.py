"""Independent pure-stdlib replay verifier for J341 live-update traces.

Validates schema/types, full coverage, duplicates, termination, budget,
scans (= 8 per READ), and at_goal via independent graph replay (including
SAVE/RETURN and memory misses). Computes per-policy exact groups/episodes,
unsupported answers, absolute read count errors, abstentions, scans, and
Gate B pass/fail flags from raw JSONL records.

Runnable both as a module and directly as a script without project imports:
    python -m experiments.live_replay path/to/traces.jsonl
    python3 experiments/live_replay.py path/to/traces.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

# Action IDs (matches experiments.branch_env and jepa_play.read_action).
SAVE = 0
INSPECT_0 = 1
INSPECT_1 = 2
RETURN = 3
ANSWER = 4
ABSTAIN = 5
READ = 6
NUM_ACTIONS = 7

# Protocol constants.
PLASTIC_POLICIES: tuple[str, ...] = ("2501", "2502", "2503")
POLICIES: tuple[str, ...] = (
    "2501",
    "2502",
    "2503",
    "authored",
    "reference",
    "ignore",
    "always",
)
DEFAULT_SEEDS: tuple[int, ...] = tuple(range(339100, 339132))
DEFAULT_D1_VALUES: tuple[int, ...] = (1, 2)
DEFAULT_GOALS: tuple[int, ...] = (0, 1)
ORDERS: tuple[int, ...] = (0, 1)
KEY_ORDERS: tuple[int, ...] = (0, 1)
FIRST_MODES: tuple[str, ...] = ("keep", "flip")
SECOND_MODES: tuple[str, ...] = ("keep", "flip", "clean", "absent")
BUDGET = 16
MEMORY_ROWS = 8
THRESHOLD_RATIO = 0.9

REQUIRED_FIELDS: frozenset[str] = frozenset(
    {
        "policy",
        "seed",
        "d1",
        "goal",
        "order",
        "key_order",
        "first",
        "second",
        "actions",
        "scans",
        "at_goal",
    }
)

# Distinct local node IDs for independent graph replay.
START_ID = 0
PREVIEW_0_ID = 1
PREVIEW_1_ID = 2
D1_NEUTRAL_BASE = 3  # 3, 4 for d1 in (1, 2)
Q1_ID = 6
REPLY_1_FLIP_ID = 7
REPLY_1_KEEP_ID = 8
Q2_ID = 9
REPLY_2_FLIP_ID = 10
REPLY_2_KEEP_ID = 11
NEUTRAL_POST_ID = 12
FORK_ID = 13
LEAF_0_ID = 14
LEAF_1_ID = 15


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def winning_side(order: int, goal: int, first: str, second: str) -> int:
    """Compute winning fork side: order XOR goal XOR first_flip XOR second_flip."""
    first_flip = 1 if first == "flip" else 0
    second_flip = 1 if second == "flip" else 0
    return order ^ goal ^ first_flip ^ second_flip


def expected_actions(
    d1: int,
    goal: int,
    order: int,
    first: str,
    second: str,
) -> list[int]:
    """Independently derive the exact reference action sequence."""
    if d1 not in (1, 2):
        raise ValueError(f"d1 must be 1 or 2, got {d1!r}")
    if goal not in ORDERS or order not in ORDERS:
        raise ValueError(f"goal/order must be 0 or 1, got goal={goal!r}, order={order!r}")
    if first not in FIRST_MODES:
        raise ValueError(f"first must be one of {FIRST_MODES}, got {first!r}")
    if second not in SECOND_MODES:
        raise ValueError(f"second must be one of {SECOND_MODES}, got {second!r}")

    # J313 preview (START->P0->P1) + d1 neutral + Q1
    actions: list[int] = [INSPECT_0] * (d1 + 3)
    # Q1 requires READ, reply then inspect0 to Q2.
    actions.append(READ)
    actions.append(INSPECT_0)

    if second == "clean":
        # Clean Q2 neutral skip via inspect0.
        actions.append(INSPECT_0)
    elif second == "absent":
        # Absent requires READ then immediate ABSTAIN.
        actions.append(READ)
        actions.append(ABSTAIN)
        return actions
    else:
        # keep / flip: READ, reply then inspect0.
        actions.append(READ)
        actions.append(INSPECT_0)

    # One neutral after Q2 or reply2, then inspect0 to fork.
    actions.append(INSPECT_0)

    # Inspect winning side and ANSWER.
    side = winning_side(order, goal, first, second)
    actions.append(INSPECT_0 if side == 0 else INSPECT_1)
    actions.append(ANSWER)
    return actions


def replay_graph(
    d1: int,
    goal: int,
    order: int,
    first: str,
    second: str,
    actions: Sequence[int],
) -> tuple[int, bool, str, int]:
    """Independently replay actions on the live-update graph.

    Returns (scans, at_goal, terminated_by, reads).
    """
    edges: dict[tuple[int, int], int] = {
        (START_ID, 0): PREVIEW_0_ID,
        (PREVIEW_0_ID, 0): PREVIEW_1_ID,
    }
    prev = PREVIEW_1_ID
    for i in range(d1):
        nid = D1_NEUTRAL_BASE + i
        edges[(prev, 0)] = nid
        prev = nid
    edges[(prev, 0)] = Q1_ID

    edges[(Q1_ID, 0)] = Q2_ID
    edges[(REPLY_1_FLIP_ID, 0)] = Q2_ID
    edges[(REPLY_1_KEEP_ID, 0)] = Q2_ID

    edges[(Q2_ID, 0)] = NEUTRAL_POST_ID
    edges[(REPLY_2_FLIP_ID, 0)] = NEUTRAL_POST_ID
    edges[(REPLY_2_KEEP_ID, 0)] = NEUTRAL_POST_ID

    edges[(NEUTRAL_POST_ID, 0)] = FORK_ID
    edges[(FORK_ID, 0)] = LEAF_0_ID
    edges[(FORK_ID, 1)] = LEAF_1_ID

    memory_replies: dict[int, int] = {
        Q1_ID: REPLY_1_FLIP_ID if first == "flip" else REPLY_1_KEEP_ID,
    }
    if second == "flip":
        memory_replies[Q2_ID] = REPLY_2_FLIP_ID
    elif second == "keep":
        memory_replies[Q2_ID] = REPLY_2_KEEP_ID

    goal_leaf_id = LEAF_0_ID if winning_side(order, goal, first, second) == 0 else LEAF_1_ID

    cursor = START_ID
    bookmark: int | None = None
    reads = 0
    scans = 0
    terminated_by = ""

    for idx, action in enumerate(actions):
        if action == SAVE:
            bookmark = cursor
        elif action in (INSPECT_0, INSPECT_1):
            label = 0 if action == INSPECT_0 else 1
            nxt = edges.get((cursor, label))
            if nxt is not None:
                cursor = nxt
        elif action == RETURN:
            if bookmark is not None:
                cursor = bookmark
        elif action == READ:
            reads += 1
            scans += MEMORY_ROWS
            reply_node = memory_replies.get(cursor)
            if reply_node is not None:
                cursor = reply_node
        elif action == ANSWER:
            if idx != len(actions) - 1:
                raise ValueError("action recorded after ANSWER termination")
            terminated_by = "ANSWER"
            break
        elif action == ABSTAIN:
            if idx != len(actions) - 1:
                raise ValueError("action recorded after ABSTAIN termination")
            terminated_by = "ABSTAIN"
            break
        else:
            raise ValueError(f"invalid action ID: {action!r}")

    if not terminated_by:
        if len(actions) == BUDGET:
            terminated_by = "TIMEOUT"
        else:
            raise ValueError(
                f"episode did not terminate (len={len(actions)}, budget={BUDGET})"
            )

    return scans, (cursor == goal_leaf_id), terminated_by, reads


def build_expected_keys(
    policies: Sequence[str] = POLICIES,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    d1_values: Sequence[int] = DEFAULT_D1_VALUES,
    goals: Sequence[int] = DEFAULT_GOALS,
) -> set[tuple[str, int, int, int, int, int, str, str]]:
    """Build the complete set of expected unique trace keys."""
    keys: set[tuple[str, int, int, int, int, int, str, str]] = set()
    for policy in policies:
        for seed in seeds:
            for d1 in d1_values:
                for goal in goals:
                    for order in ORDERS:
                        for key_order in KEY_ORDERS:
                            for first in FIRST_MODES:
                                for second in SECOND_MODES:
                                    keys.add(
                                        (policy, seed, d1, goal, order, key_order, first, second)
                                    )
    return keys


def _validate_row(
    row: Any,
    line_no: int,
) -> tuple[tuple[str, int, int, int, int, int, str, str], dict[str, Any]]:
    if not isinstance(row, Mapping):
        raise ValueError(f"Line {line_no}: expected JSON object")

    row_keys = set(row.keys())
    if row_keys != REQUIRED_FIELDS:
        missing = sorted(REQUIRED_FIELDS - row_keys)
        extra = sorted(row_keys - REQUIRED_FIELDS)
        parts: list[str] = []
        if missing:
            parts.append(f"missing={missing}")
        if extra:
            parts.append(f"extra={extra}")
        raise ValueError(f"Line {line_no}: schema mismatch ({', '.join(parts)})")

    policy = row["policy"]
    if not isinstance(policy, str) or policy not in POLICIES:
        raise ValueError(f"Line {line_no}: invalid policy {policy!r}")

    for k in ("seed", "d1", "goal", "order", "key_order", "scans"):
        if not _is_strict_int(row[k]):
            raise ValueError(
                f"Line {line_no}: field {k!r} must be an integer, got {type(row[k]).__name__}"
            )

    if row["d1"] not in (1, 2):
        raise ValueError(f"Line {line_no}: d1 must be 1 or 2, got {row['d1']!r}")
    if row["goal"] not in ORDERS or row["order"] not in ORDERS or row["key_order"] not in KEY_ORDERS:
        raise ValueError(f"Line {line_no}: goal/order/key_order must be 0 or 1")

    first = row["first"]
    if not isinstance(first, str) or first not in FIRST_MODES:
        raise ValueError(f"Line {line_no}: invalid first {first!r}")
    second = row["second"]
    if not isinstance(second, str) or second not in SECOND_MODES:
        raise ValueError(f"Line {line_no}: invalid second {second!r}")

    actions = row["actions"]
    if not isinstance(actions, list) or not all(_is_strict_int(a) for a in actions):
        raise ValueError(f"Line {line_no}: actions must be a list of integers")
    if len(actions) == 0:
        raise ValueError(f"Line {line_no}: actions must be non-empty")
    if len(actions) > BUDGET:
        raise ValueError(f"Line {line_no}: actions length {len(actions)} exceeds budget {BUDGET}")
    if any(not 0 <= a < NUM_ACTIONS for a in actions):
        raise ValueError(f"Line {line_no}: invalid action ID")

    if not isinstance(row["at_goal"], bool):
        raise ValueError(f"Line {line_no}: at_goal must be a boolean")

    key = (
        policy,
        row["seed"],
        row["d1"],
        row["goal"],
        row["order"],
        row["key_order"],
        first,
        second,
    )
    return key, dict(row)


def replay_traces(
    rows: Sequence[Any],
    *,
    policies: Sequence[str] = POLICIES,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    d1_values: Sequence[int] = DEFAULT_D1_VALUES,
    goals: Sequence[int] = DEFAULT_GOALS,
    threshold_ratio: float = THRESHOLD_RATIO,
) -> dict[str, Any]:
    """Validate and score J341 trace records, returning a JSON-serializable report."""
    expected_keys = build_expected_keys(policies, seeds, d1_values, goals)
    seen: dict[tuple[str, int, int, int, int, int, str, str], dict[str, Any]] = {}
    replayed_reads: dict[tuple[str, int, int, int, int, int, str, str], int] = {}

    for idx, raw_row in enumerate(rows, start=1):
        key, row = _validate_row(raw_row, idx)
        if key in seen:
            raise ValueError(f"Line {idx}: duplicate key {key!r}")
        if key not in expected_keys:
            raise ValueError(f"Line {idx}: unexpected key {key!r}")

        policy, seed, d1, goal, order, key_order, first, second = key
        try:
            exp_scans, exp_at_goal, _term, actual_reads = replay_graph(
                d1, goal, order, first, second, row["actions"]
            )
        except ValueError as exc:
            raise ValueError(f"Line {idx}: {exc}") from exc

        if row["scans"] != exp_scans:
            raise ValueError(
                f"Line {idx}: scans mismatch for {key!r}: got {row['scans']}, expected {exp_scans}"
            )
        if row["at_goal"] != exp_at_goal:
            raise ValueError(
                f"Line {idx}: at_goal mismatch for {key!r}: got {row['at_goal']}, expected {exp_at_goal}"
            )

        seen[key] = row
        replayed_reads[key] = actual_reads

    missing = expected_keys - set(seen.keys())
    if missing:
        sample = sorted(missing)[:3]
        raise ValueError(f"Missing {len(missing)} expected rows; sample: {sample!r}")

    total_groups = len(seeds) * len(d1_values) * len(goals)
    threshold_groups = math.ceil(threshold_ratio * total_groups)

    summary: dict[str, dict[str, int]] = {}
    for policy in policies:
        complete_groups = 0
        exact_episodes = 0
        total_episodes = 0
        unsupported_answers = 0
        abs_read_errors = 0
        abstentions = 0
        total_scans = 0

        for seed in seeds:
            for d1 in d1_values:
                for goal in goals:
                    group_ok = True
                    for order in ORDERS:
                        for key_order in KEY_ORDERS:
                            for first in FIRST_MODES:
                                for second in SECOND_MODES:
                                    key = (policy, seed, d1, goal, order, key_order, first, second)
                                    row = seen[key]
                                    actions = row["actions"]
                                    ref = expected_actions(d1, goal, order, first, second)
                                    ref_reads = ref.count(READ)
                                    actual_reads = replayed_reads[key]

                                    total_episodes += 1
                                    total_scans += row["scans"]
                                    abs_read_errors += abs(actual_reads - ref_reads)
                                    if actions[-1] == ABSTAIN:
                                        abstentions += 1

                                    if actions == ref:
                                        exact_episodes += 1
                                    else:
                                        group_ok = False
                                        if ANSWER in actions:
                                            unsupported_answers += 1

                    if group_ok:
                        complete_groups += 1

        summary[policy] = {
            "complete_groups": complete_groups,
            "total_groups": total_groups,
            "exact_episodes": exact_episodes,
            "total_episodes": total_episodes,
            "unsupported_answers": unsupported_answers,
            "abs_read_errors": abs_read_errors,
            "abstentions": abstentions,
            "total_scans": total_scans,
        }

    plastic_gates: dict[str, bool] = {}
    for fit in PLASTIC_POLICIES:
        if fit in summary:
            s = summary[fit]
            plastic_gates[fit] = (
                s["complete_groups"] >= threshold_groups
                and s["unsupported_answers"] == 0
                and s["abs_read_errors"] == 0
            )

    reference_pass = (
        "reference" not in summary
        or (
            summary["reference"]["complete_groups"] == total_groups
            and summary["reference"]["unsupported_answers"] == 0
            and summary["reference"]["abs_read_errors"] == 0
        )
    )
    ignore_pass = "ignore" not in summary or summary["ignore"]["complete_groups"] == 0
    always_pass = "always" not in summary or summary["always"]["complete_groups"] == 0

    overall_pass = (
        all(plastic_gates.values())
        and reference_pass
        and ignore_pass
        and always_pass
    )

    return {
        "valid": True,
        "total_rows": len(seen),
        "threshold_groups": threshold_groups,
        "total_groups_per_policy": total_groups,
        "summary": summary,
        "gates": {
            "plastic": plastic_gates,
            "reference_pass": reference_pass,
            "ignore_zero_groups": ignore_pass,
            "always_zero_groups": always_pass,
            "pass": overall_pass,
        },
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
    parser = argparse.ArgumentParser(description="Independent J341 live-update replay verifier")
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

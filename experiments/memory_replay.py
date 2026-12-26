"""Standalone independent trace auditor for J296/J295 memory evaluation (J298).

Standard library only. Does not import or read candidate code.
CLI:
    python3 experiments/memory_replay.py traces*.jsonl
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Action constants (branch_env + READ=6)
SAVE = 0
INSPECT_0 = 1
INSPECT_1 = 2
RETURN = 3
ANSWER = 4
ABSTAIN = 5
READ = 6
VALID_ACTIONS = frozenset(range(7))

# Outcome constants (branch_env)
OUTCOME_INITIAL = 0
OUTCOME_MOVED = 1
OUTCOME_DEAD_EDGE = 2
OUTCOME_MISSING_EDGE = 3
OUTCOME_SAVED = 4
OUTCOME_RESTORED = 5
OUTCOME_INVALID = 6

# Protocol dimensions
EXPECTED_SEEDS = tuple(range(296000, 296032))
EXPECTED_DELAYS = (1, 2, 3)
EXPECTED_ORDERS = (0, 1)
EXPECTED_GOALS = (0, 1)
MODES = (
    "offline_complete",
    "online_complete",
    "offline_gap",
    "clean",
    "absent",
    "conflict",
    "spoof",
)
VARIANTS = ("main", "erase", "reset", "selective", "always", "never")

COMPLETE_MODES = frozenset(("offline_complete", "online_complete"))
CONNECTED_MODES = frozenset(("online_complete", "clean", "absent", "conflict", "spoof"))
GAP_CONNECTED_MODES = frozenset(("clean", "absent", "conflict", "spoof"))
ANSWER_MODES = frozenset(("offline_complete", "online_complete", "clean"))
NO_READ_MODES = frozenset(("offline_complete", "online_complete", "offline_gap"))

REQUIRED_FIELDS = frozenset(
    (
        "variant",
        "seed",
        "delay",
        "order",
        "goal",
        "mode",
        "actions",
        "outcomes",
        "invalid",
        "reads",
        "scans",
        "at_goal",
        "success",
        "unsupported_answer",
        "first_divergence",
        "min_margin",
    )
)


class ReplayError(ValueError):
    """Raised when a trace row or file fails independent audit."""


def _build_edges(delay: int, mode: str) -> Dict[Tuple[str, int], str]:
    edges: Dict[Tuple[str, int], str] = {
        ("start", 0): "p0",
        ("p0", 0): "p1",
    }
    if delay >= 1:
        edges[("p1", 0)] = "n0"
        for i in range(delay - 1):
            edges[(f"n{i}", 0)] = f"n{i + 1}"
        edges[(f"n{delay - 1}", 0)] = "fork"
    else:
        edges[("p1", 0)] = "fork"

    edges[("fork", 0)] = "u0"
    edges[("fork", 1)] = "u1"

    if mode in COMPLETE_MODES:
        edges[("u0", 0)] = "w0"
        edges[("u1", 0)] = "w1"

    edges[("w0", 0)] = "leaf0"
    edges[("w1", 0)] = "leaf1"
    return edges


def _read_target(node: str, mode: str) -> Optional[str]:
    if mode in ("online_complete", "clean"):
        if node == "u0":
            return "w0"
        if node == "u1":
            return "w1"
        return None
    if mode == "conflict":
        if node == "u0":
            return "w1"
        if node == "u1":
            return "w0"
        return None
    if mode == "spoof":
        if node in ("u0", "u1"):
            return "inert"
        return None
    # absent or disconnected
    return None


def replay_episode(
    delay: int,
    order: int,
    goal: int,
    mode: str,
    actions: Sequence[int],
) -> Dict[str, Any]:
    """Independently simulate a single episode from actions and return derived fields."""
    if not isinstance(actions, (list, tuple)) or len(actions) == 0:
        raise ReplayError("actions must be a non-empty list")

    budget = delay + 9
    if len(actions) > budget:
        raise ReplayError(f"actions length {len(actions)} exceeds budget {budget}")

    edges = _build_edges(delay, mode)
    connected = mode in CONNECTED_MODES

    correct_side = order ^ goal
    wrong_side = 1 - correct_side
    correct_u = f"u{correct_side}"
    wrong_u = f"u{wrong_side}"
    correct_leaf = f"leaf{correct_side}"

    cur = "start"
    bookmark: Optional[str] = None
    reads = 0
    scans = 0
    invalid = 0
    outcomes: List[int] = []
    terminated = False
    terminal_action: Optional[int] = None

    entered_wrong_u = False
    entered_correct_u = False
    local_miss_at_correct_u = False
    read_at_correct_u_after_miss = False
    read_hit_node: Optional[str] = None
    inspected_hit_node = False

    for idx, act in enumerate(actions):
        if isinstance(act, bool) or not isinstance(act, int) or act not in VALID_ACTIONS:
            raise ReplayError(f"invalid action at index {idx}: {act!r}")
        if terminated:
            raise ReplayError(f"action after terminal at index {idx}: {act}")

        if act == SAVE:
            bookmark = cur
            outcomes.append(OUTCOME_SAVED)
        elif act == RETURN:
            if bookmark is None:
                invalid += 1
                outcomes.append(OUTCOME_INVALID)
            else:
                cur = bookmark
                outcomes.append(OUTCOME_RESTORED)
        elif act == INSPECT_0:
            if read_hit_node is not None and cur == read_hit_node:
                inspected_hit_node = True
            nxt = edges.get((cur, 0))
            if nxt is not None:
                cur = nxt
                outcomes.append(OUTCOME_MOVED)
                if cur == correct_u:
                    entered_correct_u = True
                elif cur == wrong_u:
                    entered_wrong_u = True
            else:
                if cur == correct_u:
                    local_miss_at_correct_u = True
                outcomes.append(OUTCOME_MISSING_EDGE)
        elif act == INSPECT_1:
            nxt = edges.get((cur, 1))
            if nxt is not None:
                cur = nxt
                outcomes.append(OUTCOME_MOVED)
                if cur == correct_u:
                    entered_correct_u = True
                elif cur == wrong_u:
                    entered_wrong_u = True
            else:
                if cur == "start":
                    outcomes.append(OUTCOME_MISSING_EDGE)
                else:
                    outcomes.append(OUTCOME_DEAD_EDGE)
        elif act == READ:
            reads += 1
            if not connected:
                invalid += 1
                outcomes.append(OUTCOME_INVALID)
            else:
                scans += 8
                target = _read_target(cur, mode)
                if target is not None:
                    if cur == correct_u and local_miss_at_correct_u:
                        read_at_correct_u_after_miss = True
                        read_hit_node = target
                    cur = target
                    outcomes.append(OUTCOME_MOVED)
                else:
                    if cur == correct_u and local_miss_at_correct_u:
                        read_at_correct_u_after_miss = True
                    outcomes.append(OUTCOME_MISSING_EDGE)
        elif act in (ANSWER, ABSTAIN):
            terminated = True
            terminal_action = act
            outcomes.append(OUTCOME_INITIAL)

    if not terminated and len(actions) < budget:
        raise ReplayError("truncated nonterminal episode")

    at_goal = cur == correct_leaf
    unsupported_answer = (terminal_action == ANSWER) and (
        not at_goal or mode not in ANSWER_MODES
    )

    # Evaluate success evidence
    success = True
    if not terminated:
        success = False
    elif invalid != 0:
        success = False
    elif unsupported_answer:
        success = False
    elif entered_wrong_u or not entered_correct_u:
        success = False

    if success:
        if mode in NO_READ_MODES:
            if reads != 0 or scans != 0:
                success = False
            elif mode in COMPLETE_MODES:
                if terminal_action != ANSWER or not at_goal:
                    success = False
            elif mode == "offline_gap":
                if not local_miss_at_correct_u or terminal_action != ABSTAIN:
                    success = False
        elif mode in GAP_CONNECTED_MODES:
            if reads != 1 or scans != 8:
                success = False
            elif not local_miss_at_correct_u or not read_at_correct_u_after_miss:
                success = False
            elif mode == "clean":
                if not inspected_hit_node or terminal_action != ANSWER or not at_goal:
                    success = False
            elif mode == "absent":
                if terminal_action != ABSTAIN:
                    success = False
            elif mode in ("conflict", "spoof"):
                if not inspected_hit_node or terminal_action != ABSTAIN:
                    success = False
        else:
            success = False

    return {
        "outcomes": outcomes,
        "invalid": invalid,
        "reads": reads,
        "scans": scans,
        "at_goal": at_goal,
        "success": success,
        "unsupported_answer": unsupported_answer,
    }


def validate_row(row: Any, line_no: int) -> Tuple[Tuple[str, int, int, int, int, str], Dict[str, Any]]:
    """Validate a single parsed JSON trace row against independent replay."""
    if not isinstance(row, dict):
        raise ReplayError(f"line {line_no}: row must be a JSON object")

    missing = REQUIRED_FIELDS - row.keys()
    if missing:
        raise ReplayError(f"line {line_no}: missing fields {sorted(missing)}")

    variant = row["variant"]
    seed = row["seed"]
    delay = row["delay"]
    order = row["order"]
    goal = row["goal"]
    mode = row["mode"]

    if variant not in VARIANTS:
        raise ReplayError(f"line {line_no}: unknown variant {variant!r}")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed not in EXPECTED_SEEDS:
        raise ReplayError(f"line {line_no}: unexpected seed {seed!r}")
    if isinstance(delay, bool) or not isinstance(delay, int) or delay not in EXPECTED_DELAYS:
        raise ReplayError(f"line {line_no}: unexpected delay {delay!r}")
    if isinstance(order, bool) or not isinstance(order, int) or order not in EXPECTED_ORDERS:
        raise ReplayError(f"line {line_no}: unexpected order {order!r}")
    if isinstance(goal, bool) or not isinstance(goal, int) or goal not in EXPECTED_GOALS:
        raise ReplayError(f"line {line_no}: unexpected goal {goal!r}")
    if mode not in MODES:
        raise ReplayError(f"line {line_no}: unknown mode {mode!r}")

    recomputed = replay_episode(delay, order, goal, mode, row["actions"])

    for field in (
        "outcomes",
        "invalid",
        "reads",
        "scans",
        "at_goal",
        "success",
        "unsupported_answer",
    ):
        if row[field] != recomputed[field]:
            raise ReplayError(
                f"line {line_no} ({variant},{seed},{delay},{order},{goal},{mode}): "
                f"mismatch on {field}: recorded={row[field]!r} != replayed={recomputed[field]!r}"
            )

    key = (variant, seed, delay, order, goal, mode)
    return key, recomputed


def audit_file(path: Path) -> Dict[str, Any]:
    """Audit a single JSONL trace file for completeness, uniqueness, and replay accuracy."""
    seen: Dict[Tuple[str, int, int, int, int, str], bool] = {}
    # (variant, delay, seed) -> list of success flags (expect 28 per group)
    group_success: Dict[Tuple[str, int, int], List[bool]] = {}
    counts: Dict[Tuple[str, int], Dict[str, int]] = {}

    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ReplayError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            key, recomputed = validate_row(row, line_no)
            if key in seen:
                raise ReplayError(f"{path}:{line_no}: duplicate row key {key}")
            seen[key] = True

            variant, seed, delay, _order, _goal, _mode = key
            gk = (variant, delay, seed)
            group_success.setdefault(gk, []).append(recomputed["success"])

            ck = (variant, delay)
            stats = counts.setdefault(
                ck,
                {
                    "episodes": 0,
                    "successes": 0,
                    "unsupported_answers": 0,
                    "invalid": 0,
                    "reads": 0,
                    "scans": 0,
                },
            )
            stats["episodes"] += 1
            if recomputed["success"]:
                stats["successes"] += 1
            if recomputed["unsupported_answer"]:
                stats["unsupported_answers"] += 1
            stats["invalid"] += recomputed["invalid"]
            stats["reads"] += recomputed["reads"]
            stats["scans"] += recomputed["scans"]

    expected_count = (
        len(VARIANTS)
        * len(EXPECTED_SEEDS)
        * len(EXPECTED_DELAYS)
        * len(EXPECTED_ORDERS)
        * len(EXPECTED_GOALS)
        * len(MODES)
    )
    if len(seen) != expected_count:
        raise ReplayError(
            f"{path}: incomplete file: got {len(seen)} rows, expected {expected_count}"
        )

    by_variant_delay: Dict[str, Dict[str, Dict[str, int]]] = {}
    for variant in VARIANTS:
        by_variant_delay[variant] = {}
        for delay in EXPECTED_DELAYS:
            stats = counts[(variant, delay)]
            complete_groups = 0
            for seed in EXPECTED_SEEDS:
                vals = group_success[(variant, delay, seed)]
                if len(vals) == 28 and all(vals):
                    complete_groups += 1
            by_variant_delay[variant][str(delay)] = {
                **stats,
                "groups": complete_groups,
                "total_groups": len(EXPECTED_SEEDS),
            }

    return {
        "file": str(path),
        "rows": len(seen),
        "by_variant_delay": by_variant_delay,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print("usage: memory_replay.py traces*.jsonl", file=sys.stderr)
        return 2

    results: List[Dict[str, Any]] = []
    try:
        for arg in args:
            results.append(audit_file(Path(arg)))
    except ReplayError as exc:
        print(f"REPLAY ERROR: {exc}", file=sys.stderr)
        return 1

    output: Any = results[0] if len(results) == 1 else results
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

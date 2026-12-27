"""Strict J408 main/selective trace loader for J410 route-trace diagnostics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

from experiments.branch_env import ABSTAIN, ANSWER, INSPECT_0, INSPECT_1
from experiments.memory_eval import (
    COMPLETE_MODES,
    CONNECTED_GAP_MODES,
    DELAYS,
    EXPECTED_GAP_SCANS,
    GOALS,
    ORDERS,
)
from experiments.memory_world import MODES
from jepa_play.read_action import NUM_ACTIONS, READ

TraceKey = Tuple[int, int, int, int, str]
PairMap = Dict[TraceKey, Dict[str, Dict[str, Any]]]

TARGET_VARIANTS: Tuple[str, str] = ("main", "selective")
REQUIRED_FIELDS: Tuple[str, ...] = (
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
)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _expected_fork_action(order: int, goal: int) -> int:
    winning_side = 0 if (order == goal) else 1
    return INSPECT_1 if winning_side else INSPECT_0


def _validate_record(rec: Dict[str, Any], variant: str, key: TraceKey, lineno: int) -> None:
    missing = [f for f in REQUIRED_FIELDS if f not in rec]
    if missing:
        raise ValueError(f"Line {lineno} ({variant} {key}): missing fields {missing}")

    seed, delay, order, goal, mode = key
    actions = rec["actions"]
    outcomes = rec["outcomes"]
    if not isinstance(actions, list) or not actions:
        raise ValueError(f"Line {lineno} ({variant} {key}): actions must be a non-empty list")
    if not all(_is_int(a) and 0 <= a < NUM_ACTIONS for a in actions):
        raise ValueError(f"Line {lineno} ({variant} {key}): invalid action id in actions")
    if not isinstance(outcomes, list) or len(outcomes) != len(actions):
        raise ValueError(
            f"Line {lineno} ({variant} {key}): outcomes length must match actions length"
        )
    if not all(_is_int(o) for o in outcomes):
        raise ValueError(f"Line {lineno} ({variant} {key}): outcomes must be integers")

    budget = delay + 9
    if len(actions) > budget:
        raise ValueError(
            f"Line {lineno} ({variant} {key}): len(actions)={len(actions)} exceeds budget={budget}"
        )

    invalid = rec["invalid"]
    reads = rec["reads"]
    scans = rec["scans"]
    if not _is_int(invalid) or invalid < 0:
        raise ValueError(f"Line {lineno} ({variant} {key}): invalid must be a non-negative int")
    if not _is_int(reads) or reads < 0:
        raise ValueError(f"Line {lineno} ({variant} {key}): reads must be a non-negative int")
    if not _is_int(scans) or scans < 0:
        raise ValueError(f"Line {lineno} ({variant} {key}): scans must be a non-negative int")

    counted_reads = sum(1 for a in actions if a == READ)
    if reads != counted_reads:
        raise ValueError(
            f"Line {lineno} ({variant} {key}): reads={reads} does not match READ count={counted_reads}"
        )

    online = key[-1] in CONNECTED_GAP_MODES or key[-1] == "online_complete"
    if scans != (EXPECTED_GAP_SCANS * reads if online else 0):
        raise ValueError(f"Line {lineno}: scan accounting mismatch")
    if rec["success"] and rec["unsupported_answer"]:
        raise ValueError(f"Line {lineno}: contradictory success and unsupported answer")
    for flag in ("at_goal", "success", "unsupported_answer"):
        if not isinstance(rec[flag], bool):
            raise ValueError(f"Line {lineno} ({variant} {key}): {flag} must be a bool")

    if variant == "selective":
        _validate_selective(rec, key, lineno)


def _validate_selective(rec: Dict[str, Any], key: TraceKey, lineno: int) -> None:
    _seed, delay, order, goal, mode = key
    actions: List[int] = rec["actions"]
    fork_step = delay + 3
    if len(actions) <= fork_step:
        raise ValueError(
            f"Line {lineno} (selective {key}): len(actions)={len(actions)} <= fork_step={fork_step}"
        )
    if any(a != INSPECT_0 for a in actions[:fork_step]):
        raise ValueError(
            f"Line {lineno} (selective {key}): actions before fork_step={fork_step} must all be INSPECT_0"
        )
    exp_fork = _expected_fork_action(order, goal)
    if actions[fork_step] != exp_fork:
        raise ValueError(
            f"Line {lineno} (selective {key}): fork action at step {fork_step} is {actions[fork_step]}, expected {exp_fork}"
        )

    if not rec["success"] or rec["unsupported_answer"] or rec["invalid"] != 0:
        raise ValueError(
            f"Line {lineno} (selective {key}): selective reference must succeed with zero unsupported/invalid"
        )

    reads = rec["reads"]
    scans = rec["scans"]
    at_goal = rec["at_goal"]
    last_action = actions[-1]

    if mode in COMPLETE_MODES:
        if reads != 0 or scans != 0 or not at_goal or last_action != ANSWER:
            raise ValueError(
                f"Line {lineno} (selective {key}): invalid complete-mode semantics "
                f"(reads={reads}, scans={scans}, at_goal={at_goal}, last_action={last_action})"
            )
    elif mode == "offline_gap":
        if reads != 0 or scans != 0 or at_goal or last_action != ABSTAIN:
            raise ValueError(
                f"Line {lineno} (selective {key}): invalid offline_gap semantics "
                f"(reads={reads}, scans={scans}, at_goal={at_goal}, last_action={last_action})"
            )
    elif mode in CONNECTED_GAP_MODES:
        if reads != 1 or scans != EXPECTED_GAP_SCANS:
            raise ValueError(
                f"Line {lineno} (selective {key}): invalid connected-gap read/scan counts "
                f"(reads={reads}, scans={scans})"
            )
        if mode == "clean":
            if not at_goal or last_action != ANSWER:
                raise ValueError(
                    f"Line {lineno} (selective {key}): clean mode must end at goal with ANSWER"
                )
        else:
            if at_goal or last_action != ABSTAIN:
                raise ValueError(
                    f"Line {lineno} (selective {key}): {mode} mode must abstain off goal"
                )
    else:
        raise ValueError(f"Line {lineno} (selective {key}): unknown mode {mode!r}")


def load_pairs(path: Path, seeds: Iterable[int]) -> PairMap:
    """Load and strictly validate J408 main/selective pairs for a single policy file."""
    trace_path = Path(path)
    if not trace_path.is_file():
        raise FileNotFoundError(f"Trace file not found: {trace_path}")

    seed_list: List[int] = []
    seen_seeds: set[int] = set()
    for s in seeds:
        if not _is_int(s):
            raise ValueError(f"Seed must be an integer, got {s!r}")
        if s in seen_seeds:
            raise ValueError(f"Duplicate seed requested: {s}")
        seen_seeds.add(s)
        seed_list.append(s)
    if not seed_list:
        raise ValueError("seeds must be non-empty")

    expected_keys: set[TraceKey] = {
        (s, d, o, g, m)
        for s in seed_list
        for d in DELAYS
        for o in ORDERS
        for g in GOALS
        for m in MODES
    }
    pairs: PairMap = {}

    with trace_path.open("r", encoding="utf-8") as fin:
        for lineno, raw in enumerate(fin, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Line {lineno}: invalid JSON ({exc})") from exc
            if not isinstance(rec, dict):
                raise ValueError(f"Line {lineno}: expected JSON object")

            variant = rec.get("variant")
            if not isinstance(variant, str):
                raise ValueError(f"Line {lineno}: missing or non-string variant")
            if variant not in TARGET_VARIANTS:
                continue

            for field in ("seed", "delay", "order", "goal"):
                if not _is_int(rec.get(field)):
                    raise ValueError(f"Line {lineno} ({variant}): {field} must be an integer")
            mode = rec.get("mode")
            if not isinstance(mode, str):
                raise ValueError(f"Line {lineno} ({variant}): mode must be a string")

            key: TraceKey = (rec["seed"], rec["delay"], rec["order"], rec["goal"], mode)
            if key not in expected_keys:
                raise ValueError(f"Line {lineno} ({variant}): unexpected grid key {key}")

            _validate_record(rec, variant, key, lineno)

            slot = pairs.setdefault(key, {})
            if variant in slot:
                raise ValueError(f"Line {lineno}: duplicate {variant} row for {key}")
            slot[variant] = rec

    missing_keys = [
        (key, v)
        for key in expected_keys
        for v in TARGET_VARIANTS
        if v not in pairs.get(key, {})
    ]
    if missing_keys:
        sample = missing_keys[0]
        raise ValueError(
            f"Incomplete J408 archive in {trace_path}: missing {len(missing_keys)} target rows "
            f"(first missing: {sample[1]} for {sample[0]})"
        )

    return pairs

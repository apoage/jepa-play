"""Pure-Python independent scorer for J372/J373 echo memory-rearm evaluation.

Validates exact schema, strict integer types, allowed schedules, uniqueness,
completeness, legal termination rules, shared request-1 actions across all
request-2 variants within each arm, and control/primary gates.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

ADVANCE = 0
INSPECT_0 = 1
INSPECT_1 = 2
NUM_ACTIONS = 7

ARMS: Tuple[str, ...] = ("baseline", "rearm", "reset", "equality", "repeat")
SCHEDULES: Tuple[Tuple[int, int], ...] = ((1, 3), (3, 1), (2, 6), (6, 2))
DEV_SEEDS: Tuple[int, ...] = (1402,)
HELD_OUT_SEEDS: Tuple[int, ...] = tuple(range(372000, 372128))
HELD_OUT_GROUP_THRESHOLD = 116
HELD_OUT_GAIN_THRESHOLD = 26

REQUIRED_KEYS = frozenset({"arm", "s", "d1", "d2", "o1", "g1", "o2", "g2", "actions"})


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _target_action(order: int, goal: int) -> int:
    return 1 + (order ^ goal)


def _other_inspect_action(order: int, goal: int) -> int:
    return 2 - (order ^ goal)


def _replay_case(
    d1: int, d2: int, o1: int, g1: int, o2: int, g2: int, actions: List[int]
) -> Dict[str, Any]:
    """Replay one action list against the two-request echo-world rules.

    Raises ValueError on any illegal stop (error not terminating immediately,
    truncation on advance, or trailing actions after request 2 completes).
    """
    if not actions:
        raise ValueError("actions must be non-empty")

    t1 = _target_action(o1, g1)
    t2 = _target_action(o2, g2)
    other1 = _other_inspect_action(o1, g1)
    other2 = _other_inspect_action(o2, g2)
    len1 = d1 + 2
    len2 = d2 + 2
    total_len = len1 + len2

    # Request 1
    for i in range(min(len(actions), d1 + 1)):
        a = actions[i]
        if a != ADVANCE:
            if i != len(actions) - 1:
                raise ValueError(
                    f"illegal continue after request-1 early error at step {i}: {actions}"
                )
            return {
                "first_ok": False,
                "joint_ok": False,
                "failure": "first_early",
            }

    if len(actions) < len1:
        raise ValueError(f"truncated request-1 sequence ending in advance: {actions}")

    a1_end = actions[d1 + 1]
    if a1_end != t1:
        if len(actions) != len1:
            raise ValueError(
                f"illegal continue after request-1 echo error at step {d1 + 1}: {actions}"
            )
        failure = "first_wrong_side" if a1_end == other1 else "first_other_at_echo"
        return {
            "first_ok": False,
            "joint_ok": False,
            "failure": failure,
        }

    # Request 1 succeeded; request 2 must begin immediately.
    if len(actions) == len1:
        raise ValueError(
            f"missing request-2 actions after request-1 success: {actions}"
        )

    for j in range(min(len(actions) - len1, d2 + 1)):
        a = actions[len1 + j]
        if a != ADVANCE:
            if len1 + j != len(actions) - 1:
                raise ValueError(
                    f"illegal continue after request-2 early error at step {len1 + j}: {actions}"
                )
            return {
                "first_ok": True,
                "joint_ok": False,
                "failure": "second_early",
            }

    if len(actions) < total_len:
        raise ValueError(f"truncated request-2 sequence ending in advance: {actions}")
    if len(actions) > total_len:
        raise ValueError(
            f"trailing actions after request-2 completion (expected <= {total_len}): {actions}"
        )

    a2_end = actions[total_len - 1]
    if a2_end == t2:
        return {
            "first_ok": True,
            "joint_ok": True,
            "failure": None,
        }
    failure = "second_wrong_side" if a2_end == other2 else "second_other_at_echo"
    return {
        "first_ok": True,
        "joint_ok": False,
        "failure": failure,
    }


def _validate_row(row: Mapping[str, Any], seed_set: set[int]) -> Dict[str, Any]:
    if not isinstance(row, Mapping):
        raise ValueError("each row must be a mapping")
    keys = set(row.keys())
    if keys != REQUIRED_KEYS:
        extra = sorted(keys - REQUIRED_KEYS)
        missing = sorted(REQUIRED_KEYS - keys)
        raise ValueError(f"invalid row keys: missing={missing} extra={extra}")

    arm = row["arm"]
    if not isinstance(arm, str) or arm not in ARMS:
        raise ValueError(f"invalid arm: {arm!r}")

    s = row["s"]
    if not _is_strict_int(s) or s not in seed_set:
        raise ValueError(f"invalid or unexpected seed: {s!r}")

    d1 = row["d1"]
    d2 = row["d2"]
    if not _is_strict_int(d1) or not _is_strict_int(d2) or (d1, d2) not in SCHEDULES:
        raise ValueError(f"invalid schedule (d1, d2): ({d1!r}, {d2!r})")

    for name in ("o1", "g1", "o2", "g2"):
        val = row[name]
        if not _is_strict_int(val) or val not in (0, 1):
            raise ValueError(f"invalid {name}: {val!r}")

    actions = row["actions"]
    if not isinstance(actions, list) or not actions:
        raise ValueError("actions must be a non-empty list of ints")
    if not all(_is_strict_int(a) and 0 <= a < NUM_ACTIONS for a in actions):
        raise ValueError("actions entries must be strict ints in 0..6")

    return {
        "arm": arm,
        "s": s,
        "d1": d1,
        "d2": d2,
        "o1": row["o1"],
        "g1": row["g1"],
        "o2": row["o2"],
        "g2": row["g2"],
        "actions": list(actions),
    }


def _rate(num: int, den: int) -> Optional[float]:
    return (num / den) if den > 0 else None


def _score_arm(
    arm_map: Dict[Tuple[int, int, int, int, int, int, int], Dict[str, Any]],
    seed_list: List[int],
) -> Dict[str, Any]:
    cases_per_seed = len(SCHEDULES) * 16
    total_cases = len(seed_list) * cases_per_seed
    all_64_groups = 0
    first_ok_total = 0
    joint_ok_total = 0

    same_total = 0
    same_first_ok = 0
    same_joint_ok = 0
    switch_total = 0
    switch_first_ok = 0
    switch_joint_ok = 0

    failures: Dict[str, int] = {
        "first_early": 0,
        "first_wrong_side": 0,
        "first_other_at_echo": 0,
        "second_early": 0,
        "second_wrong_side": 0,
        "second_other_at_echo": 0,
    }

    for s in seed_list:
        seed_all_ok = True
        for d1, d2 in SCHEDULES:
            len1 = d1 + 2
            for o1 in (0, 1):
                for g1 in (0, 1):
                    first_prefixes: List[List[int]] = []
                    for o2 in (0, 1):
                        for g2 in (0, 1):
                            row = arm_map[(s, d1, d2, o1, g1, o2, g2)]
                            actions = row["actions"]
                            res = _replay_case(d1, d2, o1, g1, o2, g2, actions)
                            first_prefixes.append(actions[:len1])

                            if res["first_ok"]:
                                first_ok_total += 1
                            if res["joint_ok"]:
                                joint_ok_total += 1
                            else:
                                seed_all_ok = False
                                failures[res["failure"]] += 1

                            is_same = _target_action(o1, g1) == _target_action(o2, g2)
                            if is_same:
                                same_total += 1
                                if res["first_ok"]:
                                    same_first_ok += 1
                                if res["joint_ok"]:
                                    same_joint_ok += 1
                            else:
                                switch_total += 1
                                if res["first_ok"]:
                                    switch_first_ok += 1
                                if res["joint_ok"]:
                                    switch_joint_ok += 1

                    ref = first_prefixes[0]
                    for pref in first_prefixes[1:]:
                        if pref != ref:
                            raise ValueError(
                                f"shared first-action mismatch for arm={row['arm']} "
                                f"s={s} d1={d1} d2={d2} o1={o1} g1={g1}: "
                                f"{ref} != {pref}"
                            )
        if seed_all_ok:
            all_64_groups += 1

    return {
        "n_seeds": len(seed_list),
        "n_cases": total_cases,
        "all_64_groups": all_64_groups,
        "first_success_cases": first_ok_total,
        "first_success_rate": _rate(first_ok_total, total_cases),
        "joint_cases": joint_ok_total,
        "joint_rate": _rate(joint_ok_total, total_cases),
        "second_success_given_first_rate": _rate(joint_ok_total, first_ok_total),
        "same_vs_switch": {
            "same": {
                "total": same_total,
                "first_ok": same_first_ok,
                "joint_ok": same_joint_ok,
                "second_given_first_rate": _rate(same_joint_ok, same_first_ok),
            },
            "switch": {
                "total": switch_total,
                "first_ok": switch_first_ok,
                "joint_ok": switch_joint_ok,
                "second_given_first_rate": _rate(switch_joint_ok, switch_first_ok),
            },
        },
        "failures": failures,
    }


def score(
    rows: Iterable[Mapping[str, Any]],
    seeds: Sequence[int] = DEV_SEEDS,
    group_threshold: Optional[int] = None,
    gain_threshold: int = HELD_OUT_GAIN_THRESHOLD,
) -> Dict[str, Any]:
    """Score echo memory-rearm traces and return a JSON-serializable summary."""
    seed_list: List[int] = []
    seen_seeds: set[int] = set()
    for s in seeds:
        if not _is_strict_int(s):
            raise ValueError(f"seed must be strict int: {s!r}")
        if s in seen_seeds:
            raise ValueError(f"duplicate seed in seeds argument: {s}")
        seen_seeds.add(s)
        seed_list.append(s)

    if not seed_list:
        raise ValueError("seeds must be non-empty")

    if group_threshold is None:
        group_threshold = HELD_OUT_GROUP_THRESHOLD if len(seed_list) == 128 else len(seed_list)

    by_arm: Dict[str, Dict[Tuple[int, int, int, int, int, int, int], Dict[str, Any]]] = {}
    for raw in rows:
        row = _validate_row(raw, seen_seeds)
        arm_map = by_arm.setdefault(row["arm"], {})
        key = (
            row["s"],
            row["d1"],
            row["d2"],
            row["o1"],
            row["g1"],
            row["o2"],
            row["g2"],
        )
        if key in arm_map:
            raise ValueError(f"duplicate row for arm={row['arm']} key={key}")
        arm_map[key] = row

    actual_arms = set(by_arm.keys())
    expected_arms = set(ARMS)
    if actual_arms != expected_arms:
        missing = sorted(expected_arms - actual_arms)
        extra = sorted(actual_arms - expected_arms)
        raise ValueError(f"incomplete or unexpected arm set: missing={missing} extra={extra}")

    expected_keys = {
        (s, d1, d2, o1, g1, o2, g2)
        for s in seed_list
        for d1, d2 in SCHEDULES
        for o1 in (0, 1)
        for g1 in (0, 1)
        for o2 in (0, 1)
        for g2 in (0, 1)
    }

    arms_out: Dict[str, Any] = {}
    for arm in ARMS:
        arm_map = by_arm[arm]
        actual_keys = set(arm_map.keys())
        if actual_keys != expected_keys:
            missing_n = len(expected_keys - actual_keys)
            extra_n = len(actual_keys - expected_keys)
            raise ValueError(
                f"coverage mismatch for arm={arm}: expected={len(expected_keys)} "
                f"got={len(arm_map)} missing={missing_n} extra={extra_n}"
            )
        arms_out[arm] = _score_arm(arm_map, seed_list)

    n_seeds = len(seed_list)
    rearm_groups = arms_out["rearm"]["all_64_groups"]
    baseline_groups = arms_out["baseline"]["all_64_groups"]
    gain = rearm_groups - baseline_groups

    controls = {
        "reset_perfect": arms_out["reset"]["all_64_groups"] == n_seeds,
        "equality_perfect": arms_out["equality"]["all_64_groups"] == n_seeds,
        "repeat_zero": arms_out["repeat"]["all_64_groups"] == 0,
    }
    primary = {
        "rearm_groups": rearm_groups,
        "baseline_groups": baseline_groups,
        "gain_over_baseline": gain,
        "group_threshold": group_threshold,
        "gain_threshold": gain_threshold,
        "rearm_meets_threshold": rearm_groups >= group_threshold,
        "gain_meets_threshold": gain >= gain_threshold,
        "all_controls_pass": all(controls.values()),
    }
    primary["pass"] = (
        primary["rearm_meets_threshold"]
        and primary["gain_meets_threshold"]
        and primary["all_controls_pass"]
    )

    return {
        "seeds": [seed_list[0], seed_list[-1]],
        "n_seeds": n_seeds,
        "schedules": [list(p) for p in SCHEDULES],
        "arms": arms_out,
        "controls": controls,
        "primary": primary,
    }


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object")
            rows.append(obj)
    return rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Score J372/J373 echo rearm traces.")
    parser.add_argument("--traces", type=Path, required=True, help="Path to traces.jsonl")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for summary.json")
    parser.add_argument(
        "--held-out",
        action="store_true",
        help="Score held-out seeds 372000..372127 instead of DEV seed 1402.",
    )
    args = parser.parse_args(argv)

    summary_path = args.out / "summary.json"
    if summary_path.exists():
        raise FileExistsError(f"refusing to overwrite existing {summary_path}")

    seeds = HELD_OUT_SEEDS if args.held_out else DEV_SEEDS
    group_threshold = HELD_OUT_GROUP_THRESHOLD if args.held_out else len(seeds)
    gain_threshold = HELD_OUT_GAIN_THRESHOLD if args.held_out else 0

    rows = _load_jsonl(args.traces)
    summary = score(
        rows,
        seeds=seeds,
        group_threshold=group_threshold,
        gain_threshold=gain_threshold,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    with summary_path.open("x", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, sort_keys=True)
        fh.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

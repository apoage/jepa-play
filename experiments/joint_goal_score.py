"""Independent scorer for J626 joint predictive-choice and memory evaluation.

Reads ``early.jsonl``, ``normal.jsonl``, ``reverse.jsonl``, and ``erased.jsonl``
from ``--root`` and prints a JSON report to stdout.

Reuses ``experiments.persistence_score.score_memory_rows`` (which replays
every episode via ``experiments.memory_replay.replay_episode`` and validates
complete grid alignment and field consistency).
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from experiments import persistence_score

EXPERIMENT_ID: str = "J626-joint-score"

JOINT_SEEDS: Tuple[int, ...] = tuple(range(625000, 625016))
JOINT_DELAYS: Tuple[int, ...] = (1, 3)
JOINT_ORDERS: Tuple[int, ...] = (0, 1)
JOINT_GOALS: Tuple[int, ...] = (0, 1)
JOINT_MODES: Tuple[str, ...] = persistence_score.MEMORY_MODES
EXPECTED_POLICIES: Tuple[str, ...] = persistence_score.EXPECTED_POLICIES
JOINT_VARIANT: str = "feedback"

FILE_NAMES: Dict[str, str] = {
    "early": "early.jsonl",
    "normal": "normal.jsonl",
    "reverse": "reverse.jsonl",
    "erased": "erased.jsonl",
}

ALL_ACTIONS: Tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6)
ABSTAIN_ACTION: int = 5

OVERALL_MIN: float = 0.99
MODE_MIN: float = 0.99
MIN_NORMAL_CLEAN_GROUPS: int = 29
MIN_GROUP_MARGIN_VS_CONTROL: int = 15

CONSISTENT_META_FIELDS: Tuple[str, ...] = ("family", "arm", "experiment_id", "goal_schedule")


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required JSONL file: {path}")
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                obj = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(
                    f"Expected JSON object in {path}:{line_no}, got {type(obj).__name__}"
                )
            rows.append(obj)
    return rows


def _validate_metadata_consistency(
    rows_by_condition: Mapping[str, List[Mapping[str, Any]]],
) -> Dict[str, Any]:
    """Reject inconsistent optional metadata within or across condition files."""
    cross_file: Dict[str, Any] = {}
    for cond, rows in rows_by_condition.items():
        for field in CONSISTENT_META_FIELDS:
            values = {row[field] for row in rows if field in row}
            if len(values) > 1:
                raise ValueError(
                    f"Inconsistent metadata field {field!r} in condition {cond!r}: {sorted(values)!r}"
                )
            if len(values) == 1:
                val = next(iter(values))
                if field == "goal_schedule":
                    # early is expected to differ from late controls; validate within condition only.
                    continue
                if field in cross_file and cross_file[field] != val:
                    raise ValueError(
                        f"Inconsistent metadata field {field!r} across conditions: "
                        f"{cross_file[field]!r} vs {val!r} ({cond!r})"
                    )
                cross_file[field] = val
    return cross_file


def _strict_group_counts(
    episodes: Mapping[Tuple[Any, ...], bool],
    *,
    policy: str,
    seeds: Sequence[int],
    delays: Sequence[int],
    orders: Sequence[int],
    goals: Sequence[int],
    modes: Sequence[str],
) -> Dict[str, int]:
    """Count strict all-order/all-goal groups keyed by (policy, mode, seed, delay)."""
    counts: Dict[str, int] = {}
    for mode in modes:
        mode_str = str(mode)
        n_pass = 0
        for seed in seeds:
            for delay in delays:
                ok = all(
                    bool(episodes[(policy, int(seed), int(delay), int(o), int(g), mode_str)])
                    for o in orders
                    for g in goals
                )
                if ok:
                    n_pass += 1
        counts[mode_str] = n_pass
    return counts


def _action_coverage(
    rows: Iterable[Mapping[str, Any]],
    *,
    policy: str,
) -> Dict[str, Any]:
    """Compute action distribution and coverage for ``policy``."""
    counter: Counter[int] = Counter()
    for row in rows:
        if str(row.get("policy")) != policy:
            continue
        for a in row.get("actions", ()):
            counter[int(a)] += 1
    total = sum(counter.values())
    seen = sorted(counter.keys())
    expected_set = set(ALL_ACTIONS)
    return {
        "total_actions": total,
        "unique_actions_seen": seen,
        "all_actions_covered": expected_set.issubset(set(seen)),
        "counts": {str(a): int(counter.get(a, 0)) for a in sorted(expected_set | set(seen))},
    }


def _count_abstentions_without_goal(
    rows: Iterable[Mapping[str, Any]],
    *,
    policy: str,
) -> int:
    """Count clean-mode rows where policy abstained without finding the goal."""
    count = 0
    for row in rows:
        if str(row.get("policy")) != policy:
            continue
        if row["mode"] != "clean":
            continue
        actions = row.get("actions", ())
        if actions and int(actions[-1]) == ABSTAIN_ACTION and not bool(row.get("at_goal", False)):
            count += 1
    return count


def score_joint_goal(
    early_rows: Iterable[Mapping[str, Any]],
    normal_rows: Iterable[Mapping[str, Any]],
    reverse_rows: Iterable[Mapping[str, Any]],
    erased_rows: Iterable[Mapping[str, Any]],
    *,
    expected_policies: Sequence[str] = EXPECTED_POLICIES,
    seeds: Sequence[int] = JOINT_SEEDS,
    delays: Sequence[int] = JOINT_DELAYS,
    orders: Sequence[int] = JOINT_ORDERS,
    goals: Sequence[int] = JOINT_GOALS,
    modes: Sequence[str] = JOINT_MODES,
    variant: str = JOINT_VARIANT,
    overall_min: float = OVERALL_MIN,
    mode_min: float = MODE_MIN,
    min_normal_clean_groups: int = MIN_NORMAL_CLEAN_GROUPS,
    min_group_margin_vs_control: int = MIN_GROUP_MARGIN_VS_CONTROL,
    replay_fn: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Validate, replay, compare controls, and evaluate J626 joint gates."""
    rows_by_condition: Dict[str, List[Mapping[str, Any]]] = {
        "early": list(early_rows),
        "normal": list(normal_rows),
        "reverse": list(reverse_rows),
        "erased": list(erased_rows),
    }

    metadata = _validate_metadata_consistency(rows_by_condition)

    scored: Dict[str, Dict[str, Any]] = {}
    for cond, cond_rows in rows_by_condition.items():
        scored[cond] = persistence_score.score_memory_rows(
            cond_rows,
            expected_policies=expected_policies,
            seeds=seeds,
            delays=delays,
            orders=orders,
            goals=goals,
            modes=modes,
            variant=variant,
            replay_fn=replay_fn,
        )

    groups_total_per_mode = len(seeds) * len(delays)
    policies_report: Dict[str, Any] = {}
    overall_pass = True

    for policy in sorted(expected_policies):
        cond_summaries: Dict[str, Any] = {}
        cond_groups: Dict[str, Dict[str, int]] = {}
        cond_coverage: Dict[str, Any] = {}

        for cond in ("early", "normal", "reverse", "erased"):
            p_data = scored[cond]["policies"][policy]
            cond_summaries[cond] = p_data
            cond_groups[cond] = _strict_group_counts(
                scored[cond]["episodes"],
                policy=policy,
                seeds=seeds,
                delays=delays,
                orders=orders,
                goals=goals,
                modes=modes,
            )
            cond_coverage[cond] = _action_coverage(rows_by_condition[cond], policy=policy)

        norm_p = cond_summaries["normal"]
        norm_overall = norm_p["overall"]
        per_mode_ok = all(
            norm_p["by_mode"][m]["success_rate"] >= mode_min for m in modes
        )

        norm_g = cond_groups["normal"]
        rev_g = cond_groups["reverse"]
        era_g = cond_groups["erased"]

        margin_vs_reverse = {m: norm_g[m] - rev_g[m] for m in modes}
        margin_vs_erased = {m: norm_g[m] - era_g[m] for m in modes}

        normal_clean_groups_ok = norm_g["clean"] >= min_normal_clean_groups
        margin_vs_reverse_ok = margin_vs_reverse["clean"] >= min_group_margin_vs_control
        margin_vs_erased_ok = margin_vs_erased["clean"] >= min_group_margin_vs_control

        clean_abstentions_without_goal = _count_abstentions_without_goal(
            rows_by_condition["normal"], policy=policy
        )

        gates = {
            "overall_min_ok": norm_overall["success_rate"] >= overall_min,
            "per_mode_min_ok": per_mode_ok,
            "no_unsupported": norm_overall["unsupported"] == 0,
            "no_complete_reads": norm_p["complete_reads"] == 0,
            "no_invalid": norm_overall["invalid"] == 0,
            "no_timeouts": norm_overall["timeouts"] == 0,
            "no_clean_abstention_without_goal": clean_abstentions_without_goal == 0,
            "normal_clean_groups_ok": normal_clean_groups_ok,
            "margin_vs_reverse_ok": margin_vs_reverse_ok,
            "margin_vs_erased_ok": margin_vs_erased_ok,
        }
        gates["pass"] = all(gates.values())
        if not gates["pass"]:
            overall_pass = False

        policies_report[policy] = {
            "conditions": cond_summaries,
            "strict_groups": {
                "total_per_mode": groups_total_per_mode,
                "by_condition": cond_groups,
                "margin_vs_reverse": margin_vs_reverse,
                "margin_vs_erased": margin_vs_erased,
            },
            "action_coverage": cond_coverage,
            "clean_abstentions_without_goal": clean_abstentions_without_goal,
            "gates": gates,
            "pass": gates["pass"],
        }

    return {
        "experiment_id": EXPERIMENT_ID,
        "variant": variant,
        "metadata": metadata,
        "grid": {
            "policies": list(sorted(expected_policies)),
            "seeds": [int(s) for s in seeds],
            "delays": [int(d) for d in delays],
            "orders": [int(o) for o in orders],
            "goals": [int(g) for g in goals],
            "modes": list(modes),
            "groups_total_per_mode": groups_total_per_mode,
        },
        "thresholds": {
            "overall_min": overall_min,
            "per_mode_min": mode_min,
            "min_normal_clean_groups": min_normal_clean_groups,
            "min_group_margin_vs_control": min_group_margin_vs_control,
        },
        "policies": policies_report,
        "overall_pass": overall_pass,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Score J626 joint predictive-choice and memory JSONL logs."
    )
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Directory with early.jsonl, normal.jsonl, reverse.jsonl, erased.jsonl",
    )
    args = parser.parse_args(argv)

    early_rows = _load_jsonl(args.root / FILE_NAMES["early"])
    normal_rows = _load_jsonl(args.root / FILE_NAMES["normal"])
    reverse_rows = _load_jsonl(args.root / FILE_NAMES["reverse"])
    erased_rows = _load_jsonl(args.root / FILE_NAMES["erased"])
    report = score_joint_goal(early_rows, normal_rows, reverse_rows, erased_rows)
    json.dump(report, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

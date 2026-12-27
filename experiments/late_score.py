"""J548-late-score: Validate and score J548 late-goal episode JSONL records.

Interface:
    Flat JSONL records matching ``experiments.feedback_eval.run_memory_episode``
    output keys with ``variant`` overwritten to ``"early"``, ``"late"``, or
    ``"never"``.

CLI:
    python -m experiments.late_score --episodes PATH
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

EXPERIMENT_ID: str = "J548-late-score"
SEEDS: Tuple[int, ...] = tuple(range(547000, 547032))
DELAYS: Tuple[int, ...] = (1, 3)
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)
VARIANTS: Tuple[str, ...] = ("early", "late", "never")
EXPECTED_MODE: str = "offline_complete"
PASS_GROUPS_THRESHOLD: int = 29

EXACT_KEYS: frozenset[str] = frozenset(
    {
        "policy",
        "seed",
        "delay",
        "order",
        "goal",
        "mode",
        "variant",
        "actions",
        "outcomes",
        "invalid",
        "reads",
        "scans",
        "at_goal",
        "success",
        "unsupported_answer",
        "terminal_match",
        "terminated_by",
        "error_reason",
    }
)


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_record(rec: Any, line_no: int) -> Dict[str, Any]:
    if not isinstance(rec, dict):
        raise ValueError(f"Line {line_no}: expected JSON object, got {type(rec).__name__}")

    keys = set(rec.keys())
    if keys != EXACT_KEYS:
        missing = sorted(EXACT_KEYS - keys)
        extra = sorted(keys - EXACT_KEYS)
        raise ValueError(
            f"Line {line_no}: key mismatch (missing={missing}, extra={extra})"
        )

    for key in ("policy", "mode", "variant", "terminated_by"):
        if not isinstance(rec[key], str):
            raise ValueError(
                f"Line {line_no}: field {key!r} must be str, got {type(rec[key]).__name__}"
            )

    if rec["error_reason"] is not None and not isinstance(rec["error_reason"], str):
        raise ValueError(
            f"Line {line_no}: field 'error_reason' must be str or None, "
            f"got {type(rec['error_reason']).__name__}"
        )

    for key in ("seed", "delay", "order", "goal", "invalid", "reads", "scans"):
        if not _is_strict_int(rec[key]):
            raise ValueError(
                f"Line {line_no}: field {key!r} must be int (not bool), "
                f"got {type(rec[key]).__name__}"
            )

    for key in ("at_goal", "success", "unsupported_answer", "terminal_match"):
        if not isinstance(rec[key], bool):
            raise ValueError(
                f"Line {line_no}: field {key!r} must be bool, "
                f"got {type(rec[key]).__name__}"
            )

    for key in ("actions", "outcomes"):
        val = rec[key]
        if not isinstance(val, list) or not all(_is_strict_int(x) for x in val):
            raise ValueError(
                f"Line {line_no}: field {key!r} must be list[int]"
            )

    if rec["mode"] != EXPECTED_MODE:
        raise ValueError(
            f"Line {line_no}: mode must be {EXPECTED_MODE!r}, got {rec['mode']!r}"
        )
    if rec["variant"] not in VARIANTS:
        raise ValueError(
            f"Line {line_no}: variant must be one of {VARIANTS}, got {rec['variant']!r}"
        )
    if rec["delay"] not in DELAYS:
        raise ValueError(
            f"Line {line_no}: delay must be one of {DELAYS}, got {rec['delay']!r}"
        )
    if rec["order"] not in ORDERS:
        raise ValueError(
            f"Line {line_no}: order must be one of {ORDERS}, got {rec['order']!r}"
        )
    if rec["goal"] not in GOALS:
        raise ValueError(
            f"Line {line_no}: goal must be one of {GOALS}, got {rec['goal']!r}"
        )

    return rec


def load_episodes(path: Path | str) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            records.append(_validate_record(obj, line_no))
    return records


def score_records(
    records: Iterable[Mapping[str, Any]],
    *,
    seeds: Sequence[int] = SEEDS,
    delays: Sequence[int] = DELAYS,
    orders: Sequence[int] = ORDERS,
    goals: Sequence[int] = GOALS,
    variants: Sequence[str] = VARIANTS,
    pass_threshold: int = PASS_GROUPS_THRESHOLD,
) -> Dict[str, Any]:
    validated: List[Dict[str, Any]] = [
        _validate_record(dict(r), idx) for idx, r in enumerate(records, start=1)
    ]
    if not validated:
        raise ValueError("No episode records provided")

    by_key: Dict[Tuple[str, int, int, int, int, str], Dict[str, Any]] = {}
    policies: set[str] = set()
    for rec in validated:
        policies.add(rec["policy"])
        key = (
            rec["policy"],
            rec["seed"],
            rec["delay"],
            rec["order"],
            rec["goal"],
            rec["variant"],
        )
        if key in by_key:
            raise ValueError(f"Duplicate record for key {key}")
        by_key[key] = rec

    sorted_policies = sorted(policies)
    missing: List[Tuple[str, int, int, int, int, str]] = []
    for policy in sorted_policies:
        for seed in seeds:
            for delay in delays:
                for order in orders:
                    for goal in goals:
                        for variant in variants:
                            k = (policy, seed, delay, order, goal, variant)
                            if k not in by_key:
                                missing.append(k)
    if missing:
        raise ValueError(
            f"Missing {len(missing)} required records; first missing: {missing[0]}"
        )

    expected_count = (
        len(sorted_policies)
        * len(seeds)
        * len(delays)
        * len(orders)
        * len(goals)
        * len(variants)
    )
    if len(by_key) != expected_count:
        raise ValueError(
            f"Unexpected record count: got {len(by_key)}, expected {expected_count}"
        )

    # Paired trace invariants across goals matched on (policy, seed, delay, order, variant).
    for policy in sorted_policies:
        for seed in seeds:
            for delay in delays:
                reveal_idx = delay + 3
                for order in orders:
                    if "never" in variants:
                        a0 = by_key[(policy, seed, delay, order, 0, "never")]["actions"]
                        a1 = by_key[(policy, seed, delay, order, 1, "never")]["actions"]
                        if a0 != a1:
                            raise ValueError(
                                f"Never-goal trace mismatch for policy={policy}, seed={seed}, "
                                f"delay={delay}, order={order}: {a0} != {a1}"
                            )
                    if "late" in variants:
                        a0 = by_key[(policy, seed, delay, order, 0, "late")]["actions"]
                        a1 = by_key[(policy, seed, delay, order, 1, "late")]["actions"]
                        p0 = a0[:reveal_idx]
                        p1 = a1[:reveal_idx]
                        if p0 != p1:
                            raise ValueError(
                                f"Late pre-reveal trace mismatch for policy={policy}, seed={seed}, "
                                f"delay={delay}, order={order}, reveal_idx={reveal_idx}: "
                                f"{p0} != {p1}"
                            )

    results: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]] = {}
    delay_decisions: Dict[str, str] = {}

    for policy in sorted_policies:
        results[policy] = {}
        for delay in delays:
            d_key = str(delay)
            results[policy][d_key] = {}
            for variant in variants:
                group_successes = 0
                unsupported_total = 0
                reads_total = 0
                invalid_total = 0
                for seed in seeds:
                    group_ok = True
                    for order in orders:
                        for goal in goals:
                            rec = by_key[(policy, seed, delay, order, goal, variant)]
                            if rec["unsupported_answer"]:
                                unsupported_total += 1
                            reads_total += rec["reads"]
                            invalid_total += rec["invalid"]
                            if (
                                not rec["success"]
                                or rec["unsupported_answer"]
                                or rec["reads"] != 0
                                or rec["invalid"] != 0
                            ):
                                group_ok = False
                    if group_ok:
                        group_successes += 1

                if variant == "never":
                    passed = group_successes == 0
                else:
                    passed = (
                        group_successes >= pass_threshold and unsupported_total == 0
                    )

                results[policy][d_key][variant] = {
                    "groups": len(seeds),
                    "successes": group_successes,
                    "unsupported": unsupported_total,
                    "reads": reads_total,
                    "invalid": invalid_total,
                    "passed": passed,
                }

    # Overall decision across policies per delay, then summary decision.
    all_early_pass = True
    all_late_pass = True
    all_never_pass = True
    for delay in delays:
        d_key = str(delay)
        early_ok = all(results[p][d_key]["early"]["passed"] for p in sorted_policies)
        late_ok = all(results[p][d_key]["late"]["passed"] for p in sorted_policies)
        never_ok = all(results[p][d_key]["never"]["passed"] for p in sorted_policies)
        all_early_pass = all_early_pass and early_ok
        all_late_pass = all_late_pass and late_ok
        all_never_pass = all_never_pass and never_ok
        if not never_ok:
            delay_decisions[d_key] = "never_leakage_failure"
        elif not early_ok:
            delay_decisions[d_key] = "inconclusive"
        elif not late_ok:
            delay_decisions[d_key] = "prioritize_delayed_goal_learning"
        else:
            delay_decisions[d_key] = "test_new_memory_conditions"

    if not all_never_pass:
        decision = "never_leakage_failure"
    elif not all_early_pass:
        decision = "inconclusive"
    elif not all_late_pass:
        decision = "prioritize_delayed_goal_learning"
    else:
        decision = "test_new_memory_conditions"

    return {
        "results": results,
        "delay_decisions": delay_decisions,
        "decision": decision,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score J548 late-goal episode JSONL.")
    parser.add_argument(
        "--episodes",
        type=Path,
        required=True,
        help="Path to episodes JSONL file.",
    )
    args = parser.parse_args(argv)
    records = load_episodes(args.episodes)
    if {r["policy"] for r in records} != {f"rotated_{seed}" for seed in (2901, 2902, 2903)}:
        raise ValueError("expected all three frozen J500 policies")
    report = score_records(records)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

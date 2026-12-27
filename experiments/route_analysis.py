"""Stdlib-only causal diagnostic analysis for J412 route-repair evaluations.

Reads only ``rows.jsonl.gz`` from the intervention output directory, validates
the evaluation grid and intervention controls, computes paired metrics and
per-fit/per-mode/per-delay diagnostics, and evaluates the J412 decision gates:

- Early-route dominance: in each fit, >=80% of baseline unsupported episodes
  first diverge from ``selective`` at/before fork (``t <= delay + 3``) AND
  >=80% of those original unsupported episodes become full successes under
  ``through`` (forcing the selective prefix through ``t <= delay + 3``).
- Safety: in each fit, zero unsupported answers under ``through`` across ALL
  episodes.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys
from typing import Any, Iterable, Mapping, Sequence

HELD_OUT_POLICIES: tuple[str, ...] = (
    "plain_2901",
    "plain_2902",
    "plain_2903",
    "stable_2901",
    "stable_2902",
    "stable_2903",
)
HELD_OUT_SEEDS: tuple[int, ...] = tuple(range(408100, 408132))
HELD_OUT_ROWS_PER_FIT: int = 32 * 3 * 2 * 2 * 7  # 2688
DOMINANCE_THRESHOLD: float = 0.80

INTERVENTION_CONDITIONS: tuple[str, ...] = ("none", "before", "through")
ALL_CONDITIONS: tuple[str, ...] = ("none", "before", "through", "selective")

REQUIRED_ROW_KEYS: tuple[str, ...] = (
    "policy",
    "seed",
    "delay",
    "order",
    "goal",
    "mode",
    "none",
    "before",
    "through",
    "selective",
)
REQUIRED_RECORD_KEYS: tuple[str, ...] = (
    "actions",
    "outcomes",
    "success",
    "unsupported_answer",
    "reads",
    "scans",
    "invalid",
    "at_goal",
)
INVARIANCE_KEYS: tuple[str, ...] = (
    "actions",
    "outcomes",
    "success",
    "unsupported_answer",
    "reads",
    "scans",
    "invalid",
    "at_goal",
)


def first_diff_index(seq_a: Sequence[Any], seq_b: Sequence[Any]) -> int | None:
    """Return the first index where two sequences differ, or None if identical."""
    limit = min(len(seq_a), len(seq_b))
    for idx in range(limit):
        if seq_a[idx] != seq_b[idx]:
            return idx
    if len(seq_a) != len(seq_b):
        return limit
    return None


def classify_diff_location(diff_idx: int | None, delay: int) -> str:
    """Classify a divergence index relative to the fork step ``delay + 3``."""
    if diff_idx is None:
        return "identical"
    fork_t = delay + 3
    if diff_idx < fork_t:
        return "before_fork"
    if diff_idx == fork_t:
        return "at_fork"
    return "after_fork"


def _rate(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def validate_row(row: Mapping[str, Any], index: int = 0) -> None:
    """Validate schema of a single row."""
    missing = [k for k in REQUIRED_ROW_KEYS if k not in row]
    if missing:
        raise ValueError(f"Row {index} missing required keys: {missing}")

    delay = row["delay"]
    if not isinstance(delay, int) or isinstance(delay, bool) or delay < 0:
        raise ValueError(f"Row {index} invalid delay: {delay!r}")

    for cond in ALL_CONDITIONS:
        rec = row[cond]
        if not isinstance(rec, Mapping):
            raise ValueError(f"Row {index} condition {cond!r} must be a mapping")
        rec_missing = [k for k in REQUIRED_RECORD_KEYS if k not in rec]
        if rec_missing:
            raise ValueError(
                f"Row {index} condition {cond!r} missing keys: {rec_missing}"
            )
        if not isinstance(rec["actions"], list):
            raise ValueError(
                f"Row {index} condition {cond!r} 'actions' must be a list"
            )
        if not isinstance(rec["outcomes"], list):
            raise ValueError(
                f"Row {index} condition {cond!r} 'outcomes' must be a list"
            )


        if not rec["actions"] or len(rec["actions"]) != len(rec["outcomes"]):
            raise ValueError("Empty or misaligned trace")
        if any(type(a) is not int or not 0 <= a <= 6 for a in rec["actions"] + rec["outcomes"]):
            raise ValueError("Invalid action or outcome")
        if any(type(rec[k]) is not int or rec[k] < 0 for k in ("invalid", "reads", "scans")):
            raise ValueError("Invalid counters")
        if any(type(rec[k]) is not bool for k in ("success", "unsupported_answer", "at_goal")):
            raise ValueError("Invalid flags")
        if rec["success"] and rec["unsupported_answer"]:
            raise ValueError("Contradictory success and unsupported answer")


def _row_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        row["policy"],
        row["seed"],
        row["delay"],
        row["order"],
        row["goal"],
        row["mode"],
    )


def _grid_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        row["seed"],
        row["delay"],
        row["order"],
        row["goal"],
        row["mode"],
    )


def validate_grid_and_controls(
    rows: Sequence[Mapping[str, Any]],
    *,
    held_out: bool = False,
    expected_policies: Iterable[str] | None = None,
    expected_seeds: Iterable[int] | None = None,
) -> None:
    """Validate row schemas, grid completeness, selective timing, and forced prefixes."""
    if not rows:
        raise ValueError("No rows provided")

    seen_keys: set[tuple[Any, ...]] = set()
    by_policy_grid: dict[str, set[tuple[Any, ...]]] = defaultdict(set)
    by_policy_dims: dict[str, dict[str, set[Any]]] = defaultdict(
        lambda: {
            "seed": set(),
            "delay": set(),
            "order": set(),
            "goal": set(),
            "mode": set(),
        }
    )

    for idx, row in enumerate(rows):
        validate_row(row, idx)
        rkey = _row_key(row)
        if rkey in seen_keys:
            raise ValueError(f"Duplicate row key: {rkey}")
        seen_keys.add(rkey)

        policy = row["policy"]
        by_policy_grid[policy].add(_grid_key(row))
        dims = by_policy_dims[policy]
        dims["seed"].add(row["seed"])
        dims["delay"].add(row["delay"])
        dims["order"].add(row["order"])
        dims["goal"].add(row["goal"])
        dims["mode"].add(row["mode"])

        delay = row["delay"]
        fork_t = delay + 3
        sel_actions = row["selective"]["actions"]
        if len(sel_actions) <= fork_t:
            raise ValueError(
                f"Row {idx} selective actions too short ({len(sel_actions)}) "
                f"for fork_t={fork_t}"
            )
        if fork_t > 0:
            first_action = sel_actions[0]
            if any(a != first_action for a in sel_actions[:fork_t]):
                raise ValueError(
                    f"Row {idx} selective prefix before fork_t={fork_t} is not uniform"
                )

        # Verify intervention prefixes match selective.
        before_actions = row["before"]["actions"]
        if before_actions[:fork_t] != sel_actions[:fork_t]:
            raise ValueError(
                f"Row {idx} 'before' prefix does not match 'selective' for t < {fork_t}"
            )
        through_actions = row["through"]["actions"]
        if through_actions[: fork_t + 1] != sel_actions[: fork_t + 1]:
            raise ValueError(
                f"Row {idx} 'through' prefix does not match 'selective' for t <= {fork_t}"
            )

        if held_out:
            if (delay not in (1, 2, 3) or row["order"] not in (0, 1)
                    or row["goal"] not in (0, 1) or row["mode"] not in {
                        "offline_complete", "online_complete", "offline_gap",
                        "clean", "absent", "conflict", "spoof"}):
                raise ValueError("Unexpected memory case")
            expected = [1] * fork_t + [1 + (row["order"] ^ row["goal"])]
            if sel_actions[:fork_t+1] != expected or not row["selective"]["success"]:
                raise ValueError("Invalid selective control")
            for name in ALL_CONDITIONS:
                rec = row[name]
                reads = rec["actions"].count(6)
                scans = 0 if row["mode"].startswith("offline_") else reads * 8
                if rec["reads"] != reads or rec["scans"] != scans:
                    raise ValueError("Invalid read accounting")
            for name, end in (("none", 0), ("before", fork_t), ("through", fork_t+1)):
                rec = row[name]
                proposals = rec["proposed_actions"]
                if len(proposals) != len(rec["actions"]) or rec["actions"][end:] != proposals[end:]:
                    raise ValueError("Intervention outside prefix")
                if row["none"]["actions"][:end] == expected[:end] and not _records_match(row["none"], rec):
                    raise ValueError("Matched prefix changed")

    policies = set(by_policy_grid.keys())
    if held_out:
        expected_p = set(HELD_OUT_POLICIES)
        if policies != expected_p:
            raise ValueError(
                f"Held-out policies mismatch: got {sorted(policies)}, "
                f"expected {sorted(expected_p)}"
            )
    elif expected_policies is not None:
        expected_p = set(expected_policies)
        if policies != expected_p:
            raise ValueError(
                f"Policies mismatch: got {sorted(policies)}, "
                f"expected {sorted(expected_p)}"
            )

    # All policies must share the exact same grid keys.
    ref_policy = sorted(policies)[0]
    ref_grid = by_policy_grid[ref_policy]
    for policy in sorted(policies):
        if by_policy_grid[policy] != ref_grid:
            raise ValueError(
                f"Grid mismatch between policy {policy!r} and {ref_policy!r}"
            )

    if held_out:
        expected_s = set(HELD_OUT_SEEDS)
        for policy in sorted(policies):
            dims = by_policy_dims[policy]
            if dims["seed"] != expected_s:
                raise ValueError(
                    f"Held-out seeds mismatch for {policy!r}: "
                    f"got {len(dims['seed'])}, expected {len(expected_s)}"
                )
            if (
                len(dims["delay"]) != 3
                or len(dims["order"]) != 2
                or len(dims["goal"]) != 2
                or len(dims["mode"]) != 7
                or len(by_policy_grid[policy]) != HELD_OUT_ROWS_PER_FIT
            ):
                raise ValueError(
                    f"Held-out grid dimensions mismatch for {policy!r}: "
                    f"rows={len(by_policy_grid[policy])}, "
                    f"delays={len(dims['delay'])}, orders={len(dims['order'])}, "
                    f"goals={len(dims['goal'])}, modes={len(dims['mode'])}"
                )
    elif expected_seeds is not None:
        expected_s = set(expected_seeds)
        for policy in sorted(policies):
            if by_policy_dims[policy]["seed"] != expected_s:
                raise ValueError(
                    f"Seeds mismatch for {policy!r}: "
                    f"got {sorted(by_policy_dims[policy]['seed'])}, "
                    f"expected {sorted(expected_s)}"
                )


def _condition_summary(rows: Sequence[Mapping[str, Any]], cond: str) -> dict[str, int]:
    success = 0
    unsupported = 0
    abstain = 0
    invalid = 0
    at_goal = 0
    reads = 0
    scans = 0
    calls = 0
    for row in rows:
        rec = row[cond]
        s = bool(rec["success"])
        u = bool(rec["unsupported_answer"])
        inv = bool(rec["invalid"])
        if s:
            success += 1
        if u:
            unsupported += 1
        if rec["actions"][-1] == 5:  # ABSTAIN, including justified refusals
            abstain += 1
        if inv:
            invalid += 1
        if rec["at_goal"]:
            at_goal += 1
        reads += int(rec["reads"])
        scans += int(rec["scans"])
        calls += len(rec["actions"])
    return {
        "rows": len(rows),
        "success": success,
        "unsupported_answer": unsupported,
        "abstain": abstain,
        "invalid": invalid,
        "at_goal": at_goal,
        "reads": reads,
        "scans": scans,
        "calls": calls,
        "timeout": sum(r[cond].get("terminated_by") == "TIMEOUT" for r in rows),
        "other_failure": sum(not r[cond]["success"] and not r[cond]["unsupported_answer"]
                             and r[cond]["actions"][-1] != 5 for r in rows),
    }


def _paired_summary(rows: Sequence[Mapping[str, Any]], cond: str) -> dict[str, int]:
    removed_unsupported = 0
    new_unsupported = 0
    gained_success = 0
    lost_success = 0
    for row in rows:
        base = row["none"]
        cur = row[cond]
        bu = bool(base["unsupported_answer"])
        cu = bool(cur["unsupported_answer"])
        bs = bool(base["success"])
        cs = bool(cur["success"])
        if bu and not cu:
            removed_unsupported += 1
        elif not bu and cu:
            new_unsupported += 1
        if not bs and cs:
            gained_success += 1
        elif bs and not cs:
            lost_success += 1
    return {
        "removed_unsupported": removed_unsupported,
        "new_unsupported": new_unsupported,
        "gained_success": gained_success,
        "lost_success": lost_success,
    }


def _records_match(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    return all(a[k] == b[k] for k in INVARIANCE_KEYS)


def _group_diagnostics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    orig_unsup = [r for r in rows if r["none"]["unsupported_answer"]]
    locs: Counter[str] = Counter()
    through_success_on_orig = 0
    before_success_on_orig = 0
    through_unsup_on_orig = 0
    before_unsup_on_orig = 0
    for r in orig_unsup:
        diff_idx = first_diff_index(r["none"]["actions"], r["selective"]["actions"])
        locs[classify_diff_location(diff_idx, r["delay"])] += 1
        if r["through"]["success"]:
            through_success_on_orig += 1
        if r["before"]["success"]:
            before_success_on_orig += 1
        if r["through"]["unsupported_answer"]:
            through_unsup_on_orig += 1
        if r["before"]["unsupported_answer"]:
            before_unsup_on_orig += 1

    paired_through = _paired_summary(rows, "through")
    paired_before = _paired_summary(rows, "before")
    return {
        "rows": len(rows),
        "by_condition": {c: _condition_summary(rows, c) for c in ALL_CONDITIONS},
        "through_failure_reasons": dict(Counter(
            r["through"].get("error_reason") or "unknown" for r in rows if not r["through"]["success"])),
        "through_failure_terminals": dict(Counter(
            r["through"].get("terminated_by") or "unknown" for r in rows if not r["through"]["success"])),
        "orig_unsupported": len(orig_unsup),
        "diff_locations": {
            "before_fork": locs["before_fork"],
            "at_fork": locs["at_fork"],
            "after_fork": locs["after_fork"],
            "identical": locs["identical"],
        },
        "before_success_on_orig_unsupported": before_success_on_orig,
        "before_unsupported_on_orig_unsupported": before_unsup_on_orig,
        "through_success_on_orig_unsupported": through_success_on_orig,
        "through_unsupported_on_orig_unsupported": through_unsup_on_orig,
        "before_paired": paired_before,
        "through_paired": paired_through,
    }


def _analyze_fit(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_condition = {c: _condition_summary(rows, c) for c in ALL_CONDITIONS}
    paired = {
        "before": _paired_summary(rows, "before"),
        "through": _paired_summary(rows, "through"),
    }

    # Prefix-match invariance check.
    matched_before = 0
    matched_before_changed = 0
    matched_through = 0
    matched_through_changed = 0
    for r in rows:
        fork_t = r["delay"] + 3
        sel_a = r["selective"]["actions"]
        base_a = r["none"]["actions"]
        if base_a[:fork_t] == sel_a[:fork_t]:
            matched_before += 1
            if not _records_match(r["none"], r["before"]):
                matched_before_changed += 1
        if base_a[: fork_t + 1] == sel_a[: fork_t + 1]:
            matched_through += 1
            if not _records_match(r["none"], r["through"]):
                matched_through_changed += 1

    # Original unsupported episode analysis.
    orig_unsup = [r for r in rows if r["none"]["unsupported_answer"]]
    locs: Counter[str] = Counter()
    through_success_on_orig = 0
    through_unsup_on_orig = 0
    through_abstain_on_orig = 0
    before_success_on_orig = 0
    before_unsup_on_orig = 0
    before_abstain_on_orig = 0
    for r in orig_unsup:
        diff_idx = first_diff_index(r["none"]["actions"], r["selective"]["actions"])
        locs[classify_diff_location(diff_idx, r["delay"])] += 1
        ts = bool(r["through"]["success"])
        tu = bool(r["through"]["unsupported_answer"])
        if ts:
            through_success_on_orig += 1
        if tu:
            through_unsup_on_orig += 1
        if r["through"]["actions"][-1] == 5:
            through_abstain_on_orig += 1
        bs = bool(r["before"]["success"])
        bu = bool(r["before"]["unsupported_answer"])
        if bs:
            before_success_on_orig += 1
        if bu:
            before_unsup_on_orig += 1
        if r["before"]["actions"][-1] == 5:
            before_abstain_on_orig += 1

    n_orig = len(orig_unsup)
    at_or_before = locs["before_fork"] + locs["at_fork"]
    at_or_before_rate = _rate(at_or_before, n_orig)
    through_success_rate = _rate(through_success_on_orig, n_orig)
    before_success_rate = _rate(before_success_on_orig, n_orig)

    dominance_passed = (
        at_or_before_rate is not None
        and through_success_rate is not None
        and at_or_before_rate >= DOMINANCE_THRESHOLD
        and through_success_rate >= DOMINANCE_THRESHOLD
    )
    safety_passed = by_condition["through"]["unsupported_answer"] == 0

    by_mode_rows: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    by_delay_rows: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        by_mode_rows[str(r["mode"])].append(r)
        by_delay_rows[str(r["delay"])].append(r)

    return {
        "rows": len(rows),
        "by_condition": by_condition,
        "paired": paired,
        "prefix_match_invariance": {
            "matched_before": matched_before,
            "matched_before_changed": matched_before_changed,
            "matched_through": matched_through,
            "matched_through_changed": matched_through_changed,
        },
        "orig_unsupported": {
            "count": n_orig,
            "diff_locations": {
                "before_fork": locs["before_fork"],
                "at_fork": locs["at_fork"],
                "after_fork": locs["after_fork"],
                "identical": locs["identical"],
            },
            "at_or_before_fork_count": at_or_before,
            "at_or_before_fork_rate": at_or_before_rate,
            "before_success_count": before_success_on_orig,
            "before_success_rate": before_success_rate,
            "before_unsupported_count": before_unsup_on_orig,
            "before_abstain_count": before_abstain_on_orig,
            "through_success_count": through_success_on_orig,
            "through_success_rate": through_success_rate,
            "through_unsupported_count": through_unsup_on_orig,
            "through_abstain_count": through_abstain_on_orig,
        },
        "gates": {
            "dominance_threshold": DOMINANCE_THRESHOLD,
            "early_route_dominance_passed": dominance_passed,
            "safety_passed": safety_passed,
        },
        "by_mode": {
            k: _group_diagnostics(by_mode_rows[k]) for k in sorted(by_mode_rows)
        },
        "by_delay": {
            k: _group_diagnostics(by_delay_rows[k]) for k in sorted(by_delay_rows)
        },
    }


def analyze_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    held_out: bool = False,
    expected_policies: Iterable[str] | None = None,
    expected_seeds: Iterable[int] | None = None,
) -> dict[str, Any]:
    """Validate and analyze route-repair rows in memory."""
    validate_grid_and_controls(
        rows,
        held_out=held_out,
        expected_policies=expected_policies,
        expected_seeds=expected_seeds,
    )

    by_policy: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_policy[row["policy"]].append(row)

    per_fit = {
        policy: _analyze_fit(by_policy[policy]) for policy in sorted(by_policy)
    }

    if held_out and sum(r["none"]["unsupported_answer"] for r in rows) != 90:
        raise ValueError("Original unsupported count changed")
    dominance_all = all(
        f["gates"]["early_route_dominance_passed"] for f in per_fit.values()
    )
    safety_all = all(f["gates"]["safety_passed"] for f in per_fit.values())
    if dominance_all and safety_all:
        decision = "target_route_retention"
    elif not dominance_all:
        decision = "downstream_verification_or_abstention"
    else:
        decision = "locate_residual_failure_sites"

    total_orig_unsup = sum(f["orig_unsupported"]["count"] for f in per_fit.values())
    total_before_changed = sum(
        f["prefix_match_invariance"]["matched_before_changed"]
        for f in per_fit.values()
    )
    total_through_changed = sum(
        f["prefix_match_invariance"]["matched_through_changed"]
        for f in per_fit.values()
    )

    return {
        "schema_version": 1,
        "held_out": held_out,
        "total_rows": len(rows),
        "total_orig_unsupported": total_orig_unsup,
        "dominance_threshold": DOMINANCE_THRESHOLD,
        "gates": {
            "early_route_dominance_passed": dominance_all,
            "safety_passed": safety_all,
            "decision": decision,
        },
        "prefix_match_invariance_totals": {
            "matched_before_changed": total_before_changed,
            "matched_through_changed": total_through_changed,
        },
        "per_fit": per_fit,
    }


def load_rows_jsonl_gz(path: Path) -> list[dict[str, Any]]:
    """Load rows from a gzip-compressed JSONL file."""
    rows: list[dict[str, Any]] = []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rows.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_no} of {path}: {exc}"
                ) from exc
    return rows


def analyze_file(
    rows_path: Path,
    *,
    held_out: bool = False,
) -> dict[str, Any]:
    """Load ``rows.jsonl.gz`` and run full validation + analysis."""
    rows = load_rows_jsonl_gz(rows_path)
    return analyze_rows(rows, held_out=held_out)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze J412 route-repair rows.jsonl.gz (stdlib-only)."
    )
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Intervention output directory containing rows.jsonl.gz",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Path for new output JSON file (must not already exist)",
    )
    parser.add_argument(
        "--held-out",
        action="store_true",
        required=True,
        help="Enforce full J408 held-out grid (6 fits x 2688 rows)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    rows_path = args.root / "rows.jsonl.gz"
    if not rows_path.is_file():
        print(f"Error: rows file not found: {rows_path}", file=sys.stderr)
        return 1
    if args.out.exists():
        print(f"Error: output path already exists: {args.out}", file=sys.stderr)
        return 1

    result = analyze_file(rows_path, held_out=args.held_out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, sort_keys=True)
        fh.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

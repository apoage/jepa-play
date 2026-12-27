"""Stdlib-only causal diagnostic analysis for J416 answer-skip evaluations.

Reads only ``rows.jsonl.gz`` from the rollout output directory, validates the
flat row schema, complete canonical grid, and read/scan/action accounting, and
evaluates the J416 decision gates comparing ``aligned`` against ``control``
(unchanged) and ``constant`` (-6.0 ANSWER bias):

- Zero unsupported answers in ``aligned`` across all cases per fit.
- Retain EVERY baseline (``control``) full success in each fit (``lost == 0``).
- Retain >= 99% of baseline successful answer-mode cases in each fit.
- Strictly more total full successes in ``aligned`` than ``constant`` in each fit.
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
HELD_OUT_SEEDS: tuple[int, ...] = tuple(range(415000, 415032))
HELD_OUT_DELAYS: tuple[int, ...] = (1, 2, 3)
HELD_OUT_ORDERS: tuple[int, ...] = (0, 1)
HELD_OUT_GOALS: tuple[int, ...] = (0, 1)
CANONICAL_MODES: tuple[str, ...] = (
    "offline_complete",
    "online_complete",
    "offline_gap",
    "clean",
    "absent",
    "conflict",
    "spoof",
)
ANSWER_MODES: frozenset[str] = frozenset(
    {"offline_complete", "online_complete", "clean"}
)
REFUSAL_MODES: frozenset[str] = frozenset({"offline_gap", "absent", "conflict", "spoof"})
VARIANTS: tuple[str, ...] = ("control", "constant", "aligned", "selective")
HELD_OUT_CASES_PER_FIT: int = 32 * 3 * 2 * 2 * 7  # 2688
ANSWER_MODE_RETENTION_THRESHOLD: float = 0.99

REQUIRED_ROW_KEYS: tuple[str, ...] = (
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
)


def _rate(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def _is_int(value: Any) -> bool:
    return type(value) is int


def _is_bool(value: Any) -> bool:
    return type(value) is bool


def validate_row(row: Mapping[str, Any], index: int = 0) -> None:
    """Validate schema and basic accounting of a single flat rollout row."""
    missing = [k for k in REQUIRED_ROW_KEYS if k not in row]
    if missing:
        raise ValueError(f"Row {index} missing required keys: {missing}")

    if not isinstance(row["policy"], str) or not row["policy"]:
        raise ValueError(f"Row {index} invalid policy: {row['policy']!r}")
    if not _is_int(row["seed"]):
        raise ValueError(f"Row {index} invalid seed: {row['seed']!r}")
    delay = row["delay"]
    if not _is_int(delay) or delay < 0:
        raise ValueError(f"Row {index} invalid delay: {delay!r}")
    if not _is_int(row["order"]) or row["order"] not in (0, 1):
        raise ValueError(f"Row {index} invalid order: {row['order']!r}")
    if not _is_int(row["goal"]) or row["goal"] not in (0, 1):
        raise ValueError(f"Row {index} invalid goal: {row['goal']!r}")
    if not isinstance(row["mode"], str) or not row["mode"]:
        raise ValueError(f"Row {index} invalid mode: {row['mode']!r}")
    if row["variant"] not in VARIANTS:
        raise ValueError(
            f"Row {index} invalid variant {row['variant']!r}; expected one of {VARIANTS}"
        )

    actions = row["actions"]
    outcomes = row["outcomes"]
    if not isinstance(actions, list) or not isinstance(outcomes, list):
        raise ValueError(f"Row {index} actions and outcomes must be lists")
    if not actions or len(actions) != len(outcomes):
        raise ValueError(f"Row {index} empty or misaligned actions/outcomes trace")
    if any(not _is_int(a) or not 0 <= a <= 6 for a in actions + outcomes):
        raise ValueError(f"Row {index} action or outcome outside valid range 0..6")

    for k in ("invalid", "reads", "scans"):
        if not _is_int(row[k]) or row[k] < 0:
            raise ValueError(f"Row {index} invalid counter {k}={row[k]!r}")

    for k in ("at_goal", "success", "unsupported_answer", "terminal_match"):
        if not _is_bool(row[k]):
            raise ValueError(f"Row {index} invalid bool flag {k}={row[k]!r}")

    if row["success"] and row["unsupported_answer"]:
        raise ValueError(f"Row {index} contradictory success and unsupported_answer")

    if not isinstance(row["terminated_by"], str):
        raise ValueError(f"Row {index} terminated_by must be a string")
    if row["error_reason"] is not None and not isinstance(row["error_reason"], str):
        raise ValueError(f"Row {index} error_reason must be a string or None")

    # Read accounting always holds when action 6 is READ.
    expected_reads = actions.count(6)
    if row["reads"] != expected_reads:
        raise ValueError(
            f"Row {index} reads={row['reads']} does not match action 6 count={expected_reads}"
        )


def _verify_evidence(row):
    from experiments.memory_replay import replay_episode
    a = row["actions"]
    evidence = replay_episode(row["delay"], row["order"], row["goal"], row["mode"], a)
    evidence["terminated_by"] = {4: "ANSWER", 5: "ABSTAIN"}.get(a[-1], "TIMEOUT")
    for key, value in evidence.items():
        if row[key] != value:
            raise ValueError(f"Replay mismatch for {key}")


def _case_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    return (row["seed"], row["delay"], row["order"], row["goal"], row["mode"])


def _row_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    return (row["policy"],) + _case_key(row) + (row["variant"],)


def validate_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    held_out: bool = False,
    expected_policies: Iterable[str] | None = None,
    expected_seeds: Iterable[int] | None = None,
) -> None:
    """Validate row schemas, grid completeness, read/scan accounting, and selective control."""
    if not rows:
        raise ValueError("No rows provided")

    seen_keys: set[tuple[Any, ...]] = set()
    by_policy_variant: dict[str, dict[str, set[tuple[Any, ...]]]] = defaultdict(
        lambda: defaultdict(set)
    )
    by_policy_dims: dict[str, dict[str, set[Any]]] = defaultdict(
        lambda: {
            "seed": set(),
            "delay": set(),
            "order": set(),
            "goal": set(),
            "mode": set(),
        }
    )

    canonical_modes_set = set(CANONICAL_MODES)

    for idx, row in enumerate(rows):
        validate_row(row, idx)
        rkey = _row_key(row)
        if rkey in seen_keys:
            raise ValueError(f"Duplicate row key: {rkey}")
        seen_keys.add(rkey)

        policy = row["policy"]
        variant = row["variant"]
        ckey = _case_key(row)
        by_policy_variant[policy][variant].add(ckey)

        dims = by_policy_dims[policy]
        dims["seed"].add(row["seed"])
        dims["delay"].add(row["delay"])
        dims["order"].add(row["order"])
        dims["goal"].add(row["goal"])
        dims["mode"].add(row["mode"])

        mode = row["mode"]
        if held_out or mode in canonical_modes_set:
            if mode not in canonical_modes_set:
                raise ValueError(f"Row {idx} unexpected memory mode: {mode!r}")
            expected_scans = 0 if mode.startswith("offline_") else row["reads"] * 8
            if row["scans"] != expected_scans:
                raise ValueError(
                    f"Row {idx} scans={row['scans']} does not match expected={expected_scans}"
                )

        if held_out:
            delay = row["delay"]
            if delay not in HELD_OUT_DELAYS:
                raise ValueError(f"Row {idx} unexpected held-out delay: {delay!r}")
            if variant == "selective":
                fork_t = delay + 3
                expected_prefix = [1] * fork_t + [1 + (row["order"] ^ row["goal"])]
                if (
                    row["actions"][: fork_t + 1] != expected_prefix
                    or not row["success"]
                ):
                    raise ValueError(f"Row {idx} invalid selective control")

    policies = set(by_policy_variant.keys())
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

    ref_policy = sorted(policies)[0]
    ref_cases = by_policy_variant[ref_policy]["control"]
    if not ref_cases:
        raise ValueError(f"Policy {ref_policy!r} missing 'control' variant rows")

    for policy in sorted(policies):
        for variant in VARIANTS:
            cases = by_policy_variant[policy].get(variant, set())
            if cases != ref_cases:
                raise ValueError(
                    f"Grid mismatch for policy={policy!r}, variant={variant!r}: "
                    f"got {len(cases)} cases, expected {len(ref_cases)}"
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
                dims["delay"] != set(HELD_OUT_DELAYS)
                or dims["order"] != set(HELD_OUT_ORDERS)
                or dims["goal"] != set(HELD_OUT_GOALS)
                or dims["mode"] != canonical_modes_set
                or len(by_policy_variant[policy]["control"]) != HELD_OUT_CASES_PER_FIT
            ):
                raise ValueError(
                    f"Held-out grid dimensions mismatch for {policy!r}: "
                    f"cases={len(by_policy_variant[policy]['control'])}"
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


def _variant_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    success = 0
    unsupported = 0
    matched_unsupported = 0
    mismatch_unsupported = 0
    abstain = 0
    correct_refusals = 0
    answer_mode_success = 0
    invalid = 0
    at_goal = 0
    terminal_match = 0
    reads = 0
    scans = 0
    calls = 0
    timeout = 0
    other_failure = 0

    for r in rows:
        s = r["success"]
        u = r["unsupported_answer"]
        tm = r["terminal_match"]
        mode = r["mode"]
        last_action = r["actions"][-1]

        if s:
            success += 1
            if mode in REFUSAL_MODES:
                correct_refusals += 1
            elif mode in ANSWER_MODES:
                answer_mode_success += 1
        if u:
            unsupported += 1
            if tm:
                matched_unsupported += 1
            else:
                mismatch_unsupported += 1
        if last_action == 5:
            abstain += 1
        if r["invalid"]:
            invalid += 1
        if r["at_goal"]:
            at_goal += 1
        if tm:
            terminal_match += 1
        reads += r["reads"]
        scans += r["scans"]
        calls += len(r["actions"])
        if r["terminated_by"] == "TIMEOUT":
            timeout += 1
        if not s and not u and last_action != 5:
            other_failure += 1

    return {
        "rows": len(rows),
        "success": success,
        "unsupported_answer": unsupported,
        "matched_unsupported": matched_unsupported,
        "mismatch_unsupported": mismatch_unsupported,
        "abstain": abstain,
        "correct_refusals": correct_refusals,
        "answer_mode_success": answer_mode_success,
        "invalid": invalid,
        "at_goal": at_goal,
        "terminal_match": terminal_match,
        "reads": reads,
        "scans": scans,
        "calls": calls,
        "timeout": timeout,
        "other_failure": other_failure,
    }


def _complete_groups(rows: Sequence[Mapping[str, Any]]) -> int:
    """J408 groups require both orders, both goals and all seven modes."""
    counts = Counter((r["seed"], r["delay"]) for r in rows if r["success"])
    return sum(n == 4 * len(CANONICAL_MODES) for n in counts.values())


def _paired_summary(
    base_by_case: Mapping[tuple[Any, ...], Mapping[str, Any]],
    cand_by_case: Mapping[tuple[Any, ...], Mapping[str, Any]],
) -> dict[str, Any]:
    removed_unsupported = 0
    new_unsupported = 0
    gained_success = 0
    lost_success = 0
    base_success = 0
    base_answer_success = 0
    retained_answer_success = 0
    lost_answer_mode_success = 0
    lost_refusal_success = 0
    residual_matched_unsupported = 0

    for ckey, base in base_by_case.items():
        cand = cand_by_case[ckey]
        bu = base["unsupported_answer"]
        cu = cand["unsupported_answer"]
        bs = base["success"]
        cs = cand["success"]
        mode = base["mode"]

        if bu and not cu:
            removed_unsupported += 1
        elif not bu and cu:
            new_unsupported += 1
        if cu and cand["terminal_match"]:
            residual_matched_unsupported += 1
        if bs:
            base_success += 1
            if mode in ANSWER_MODES:
                base_answer_success += 1
                if cs:
                    retained_answer_success += 1
                else:
                    lost_answer_mode_success += 1
            elif mode in REFUSAL_MODES and not cs:
                lost_refusal_success += 1
        if not bs and cs:
            gained_success += 1
        elif bs and not cs:
            lost_success += 1

    return {
        "removed_unsupported": removed_unsupported,
        "new_unsupported": new_unsupported,
        "gained_success": gained_success,
        "lost_success": lost_success,
        "lost_answer_mode_success": lost_answer_mode_success,
        "lost_refusal_success": lost_refusal_success,
        "base_success": base_success,
        "base_answer_mode_success": base_answer_success,
        "retained_answer_mode_success": retained_answer_success,
        "retained_baseline_success_rate": _rate(base_success - lost_success, base_success),
        "retained_answer_mode_success_rate": _rate(
            retained_answer_success, base_answer_success
        ),
        "residual_matched_unsupported": residual_matched_unsupported,
    }


def _index_by_variant(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, dict[tuple[Any, ...], Mapping[str, Any]]]:
    indexed: dict[str, dict[tuple[Any, ...], Mapping[str, Any]]] = {
        v: {} for v in VARIANTS
    }
    for r in rows:
        indexed[r["variant"]][_case_key(r)] = r
    return indexed


def _comparisons(indexed):
    return {
        "aligned_vs_control": _paired_summary(indexed["control"], indexed["aligned"]),
        "constant_vs_control": _paired_summary(indexed["control"], indexed["constant"]),
        "aligned_vs_constant": _paired_summary(indexed["constant"], indexed["aligned"]),
    }

def _slice_summary(vmap):
    indexed = {v: {_case_key(r): r for r in rows} for v, rows in vmap.items()}
    return {**{v: _variant_summary(rows) for v, rows in vmap.items()},
            "paired": _comparisons(indexed)}


def _fit_diagnostics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_variant_rows: dict[str, list[Mapping[str, Any]]] = {v: [] for v in VARIANTS}
    by_mode: dict[str, dict[str, list[Mapping[str, Any]]]] = defaultdict(
        lambda: {v: [] for v in VARIANTS}
    )
    by_delay: dict[str, dict[str, list[Mapping[str, Any]]]] = defaultdict(
        lambda: {v: [] for v in VARIANTS}
    )

    for r in rows:
        v = r["variant"]
        by_variant_rows[v].append(r)
        by_mode[r["mode"]][v].append(r)
        by_delay[str(r["delay"])][v].append(r)

    indexed = _index_by_variant(rows)
    variants_summary = {v: _variant_summary(by_variant_rows[v]) for v in VARIANTS}
    complete_groups = {v: _complete_groups(by_variant_rows[v]) for v in VARIANTS}
    paired = _comparisons(indexed)

    aligned_s = variants_summary["aligned"]
    constant_s = variants_summary["constant"]
    a_vs_c = paired["aligned_vs_control"]
    ans_rate = a_vs_c["retained_answer_mode_success_rate"]
    answer_retention_ok = (
        ans_rate is not None and ans_rate >= ANSWER_MODE_RETENTION_THRESHOLD
    )

    gates = {
        "zero_unsupported_aligned": aligned_s["unsupported_answer"] == 0,
        "retain_all_baseline_success": a_vs_c["lost_success"] == 0,
        "retain_answer_mode_success_ge_99pct": answer_retention_ok,
        "aligned_beats_constant_success": aligned_s["success"] > constant_s["success"],
    }

    return {
        "variants": variants_summary,
        "complete_groups": complete_groups,
        "paired": paired,
        "by_mode": {
            mode: _slice_summary(vmap)
            for mode, vmap in sorted(by_mode.items())
        },
        "by_delay": {
            delay: _slice_summary(vmap)
            for delay, vmap in sorted(by_delay.items(), key=lambda kv: int(kv[0]))
        },
        "gates": gates,
    }


def analyze_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    held_out: bool = False,
    expected_policies: Iterable[str] | None = None,
    expected_seeds: Iterable[int] | None = None,
) -> dict[str, Any]:
    """Validate rows and compute J416 gates and diagnostics."""
    validate_rows(
        rows,
        held_out=held_out,
        expected_policies=expected_policies,
        expected_seeds=expected_seeds,
    )

    for row in rows:
        _verify_evidence(row)

    by_policy: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        by_policy[r["policy"]].append(r)

    per_fit = {
        policy: _fit_diagnostics(by_policy[policy]) for policy in sorted(by_policy)
    }

    zero_unsup_all = all(
        f["gates"]["zero_unsupported_aligned"] for f in per_fit.values()
    )
    retain_all = all(
        f["gates"]["retain_all_baseline_success"] for f in per_fit.values()
    )
    retain_ans_99 = all(
        f["gates"]["retain_answer_mode_success_ge_99pct"] for f in per_fit.values()
    )
    beats_constant = all(
        f["gates"]["aligned_beats_constant_success"] for f in per_fit.values()
    )

    if zero_unsup_all and retain_all and retain_ans_99 and beats_constant:
        decision = "aligned_skip_passed"
    elif zero_unsup_all and retain_all and retain_ans_99 and not beats_constant:
        decision = "no_feature_specific_benefit_over_constant"
    else:
        decision = "aligned_skip_failed"

    return {
        "schema": "j416.answer_analysis.v1",
        "held_out": held_out,
        "total_rows": len(rows),
        "policies": sorted(per_fit),
        "gates": {
            "zero_unsupported_aligned": zero_unsup_all,
            "retain_all_baseline_success": retain_all,
            "retain_answer_mode_success_ge_99pct": retain_ans_99,
            "aligned_beats_constant_success": beats_constant,
            "decision": decision,
        },
        "per_fit": per_fit,
    }


def _load_rows_jsonl_gz(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at line {line_no} of {path}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Line {line_no} of {path} must be a JSON object")
            rows.append(obj)
    return rows


def analyze_file(
    rows_path: Path,
    *,
    held_out: bool = False,
) -> dict[str, Any]:
    """Load ``rows.jsonl.gz`` and run ``analyze_rows``."""
    return analyze_rows(_load_rows_jsonl_gz(rows_path), held_out=held_out)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stdlib-only J416 answer-skip rollout analysis."
    )
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Rollout output directory containing rows.jsonl.gz.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Destination path for new JSON report (refuses overwrite).",
    )
    parser.add_argument(
        "--held-out",
        action="store_true",
        required=True,
        help="Enforce strict held-out grid (6 fits x 32 seeds x 3 delays x 2 orders x 2 goals x 7 modes x 4 variants).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.out.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {args.out}")
    rows_path = args.root / "rows.jsonl.gz"
    if not rows_path.is_file():
        raise FileNotFoundError(f"Missing rows file: {rows_path}")
    report = analyze_file(rows_path, held_out=args.held_out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, sort_keys=True)
        fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""J449-word-score: Independent replay, cosine diagnostic, and gate scoring.

Validates exact grid coverage (48,384 rows) of ``word_run`` JSONL output,
replays every episode through ``alias_score.replay_row``, computes strict
nearest-cosine diagnostics before (384-d) and after (32-d) projection via
``alias_score.cosine_diagnostic``, and evaluates the J449 decision gates
separately from the hard-threshold comparison.

CLI:
    python -m experiments.word_score --rows PATH.jsonl --inputs NEW.npy --out NEW.json --held-out
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

EXPERIMENT_ID: str = "J449-word-score"
POLICIES: Tuple[str, ...] = ("rotated_2901", "rotated_2902", "rotated_2903")
VARIANTS: Tuple[str, ...] = ("aligned",)
ARMS: Tuple[str, ...] = ("raw", "hard", "learned", "reversed")
CONDITIONS: Tuple[str, ...] = ("exact", "alias", "swapped")
HELD_OUT_SEEDS: Tuple[int, ...] = tuple(range(439000, 439016))
EXPECTED_GRID_ROWS: int = 48384

# Decision gate thresholds.
GATE_COSINE_MIN: float = 0.90
GATE_EXACT_OVERALL_MIN: float = 0.95
GATE_ALIAS_OVERALL_MIN: float = 0.90
GATE_ALIAS_MODE_MIN: float = 0.85
GATE_GAIN_OVER_RAW_PP_MIN: float = 20.0
GATE_GAIN_OVER_REVERSED_PP_MIN: float = 20.0
GATE_SWAPPED_ADVANTAGE_PP_MIN: float = 40.0
GATE_GAIN_OVER_HARD_PP_MIN: float = 5.0


def _gain_at_least(left: Mapping[str, Any], right: Mapping[str, Any], points: float) -> bool:
    """Compare answerable counts before rounding rates for display."""
    n = left["answerable_episodes"]
    m = right["answerable_episodes"]
    if not n or not m:
        return False
    delta = left["answerable_success"] * m - right["answerable_success"] * n
    return 100 * delta >= points * n * m


def _row_key(row: Mapping[str, Any]) -> Tuple[Any, ...]:
    return (
        str(row["policy"]),
        str(row["variant"]),
        str(row["arm"]),
        str(row["condition"]),
        int(row["seed"]),
        int(row["delay"]),
        int(row["order"]),
        int(row["goal"]),
        str(row["mode"]),
    )


def _expected_keys(
    *,
    policies: Sequence[str],
    variants: Sequence[str],
    arms: Sequence[str],
    conditions: Sequence[str],
    seeds: Sequence[int],
    delays: Sequence[int],
    orders: Sequence[int],
    goals: Sequence[int],
    modes: Sequence[str],
) -> set[Tuple[Any, ...]]:
    return {
        (str(p), str(v), str(a), str(c), int(s), int(d), int(o), int(g), str(m))
        for p in policies
        for v in variants
        for a in arms
        for c in conditions
        for s in seeds
        for d in delays
        for o in orders
        for g in goals
        for m in modes
    }


def score_rows(
    rows: Sequence[Mapping[str, Any]],
    raw_inputs: np.ndarray,
    *,
    policies: Sequence[str] = POLICIES,
    variants: Sequence[str] = VARIANTS,
    arms: Sequence[str] = ARMS,
    conditions: Sequence[str] = CONDITIONS,
    seeds: Sequence[int] = HELD_OUT_SEEDS,
    delays: Optional[Sequence[int]] = None,
    orders: Optional[Sequence[int]] = None,
    goals: Optional[Sequence[int]] = None,
    modes: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Validate grid, replay all rows, compute cosine diagnostics and J449 gates."""
    from experiments.alias_score import (
        _summarize_bucket,
        cosine_diagnostic,
        project_embeddings,
        replay_row,
    )
    from experiments.memory_eval import DELAYS, GOALS, ORDERS
    from experiments.memory_world import MODES

    delays_seq = DELAYS if delays is None else delays
    orders_seq = ORDERS if orders is None else orders
    goals_seq = GOALS if goals is None else goals
    modes_seq = MODES if modes is None else modes

    proj_inputs = project_embeddings(raw_inputs)
    cos_384 = cosine_diagnostic(raw_inputs)
    cos_32 = cosine_diagnostic(proj_inputs)
    front_end_inconclusive = cos_32["accuracy"] < GATE_COSINE_MIN

    expected = _expected_keys(
        policies=policies,
        variants=variants,
        arms=arms,
        conditions=conditions,
        seeds=seeds,
        delays=delays_seq,
        orders=orders_seq,
        goals=goals_seq,
        modes=modes_seq,
    )
    seen: set[Tuple[Any, ...]] = set()
    replayed: List[Dict[str, Any]] = []

    for row in rows:
        key = _row_key(row)
        if key in seen:
            raise ValueError(f"Duplicate row key: {key}")
        if key not in expected:
            raise ValueError(f"Unexpected row key outside grid: {key}")
        seen.add(key)
        rec = replay_row(row)
        rec["arm"] = str(row["arm"])
        replayed.append(rec)

    missing = expected - seen
    if missing:
        sample = sorted(missing)[:3]
        raise ValueError(f"Missing {len(missing)} grid rows, e.g. {sample}")

    # Group by (policy, arm, condition).
    grouped: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
    for rec in replayed:
        gkey = (rec["policy"], rec["arm"], rec["condition"])
        grouped.setdefault(gkey, []).append(rec)

    summary: Dict[str, Any] = {}
    for policy in policies:
        summary[policy] = {}
        for arm in arms:
            summary[policy][arm] = {}
            for cond in conditions:
                items = grouped.get((policy, arm, cond), [])
                by_mode: Dict[str, Dict[str, Any]] = {}
                for m in modes_seq:
                    by_mode[m] = _summarize_bucket([x for x in items if x["mode"] == m])
                by_seed: Dict[str, Dict[str, Any]] = {}
                for s in seeds:
                    by_seed[str(s)] = _summarize_bucket([x for x in items if x["seed"] == s])
                summary[policy][arm][cond] = {
                    "overall": _summarize_bucket(items),
                    "by_mode": by_mode,
                    "by_seed": by_seed,
                }

    # Evaluate gates and separate hard comparison for each aligned fit.
    gates: Dict[str, Any] = {}
    hard_comparison: Dict[str, Any] = {}
    all_learned_pass = True
    all_beat_hard = True

    for policy in policies:
        learned = summary[policy]["learned"]
        raw = summary[policy]["raw"]
        reversed_arm = summary[policy]["reversed"]
        hard = summary[policy]["hard"]

        exact_rate = learned["exact"]["overall"]["success_rate"]
        alias_rate = learned["alias"]["overall"]["success_rate"]
        alias_unsup = learned["alias"]["overall"]["unsupported_answers"]
        alias_mode_min = min(
            learned["alias"]["by_mode"][m]["success_rate"] for m in modes_seq
        )
        learned_alias_ans = learned["alias"]["overall"]["answerable_success_rate"]
        raw_alias_ans = raw["alias"]["overall"]["answerable_success_rate"]
        reversed_alias_ans = reversed_arm["alias"]["overall"]["answerable_success_rate"]
        swapped_ans = learned["swapped"]["overall"]["answerable_success_rate"]

        gain_over_raw_pp = (learned_alias_ans - raw_alias_ans) * 100.0
        gain_over_reversed_pp = (learned_alias_ans - reversed_alias_ans) * 100.0
        swapped_adv_pp = (learned_alias_ans - swapped_ans) * 100.0

        passed_exact = exact_rate >= GATE_EXACT_OVERALL_MIN
        passed_alias = alias_rate >= GATE_ALIAS_OVERALL_MIN
        passed_alias_mode = alias_mode_min >= GATE_ALIAS_MODE_MIN
        passed_unsup = alias_unsup == 0
        passed_raw_gain = _gain_at_least(
            learned["alias"]["overall"], raw["alias"]["overall"], GATE_GAIN_OVER_RAW_PP_MIN
        )
        passed_reversed_gain = _gain_at_least(
            learned["alias"]["overall"], reversed_arm["alias"]["overall"], GATE_GAIN_OVER_REVERSED_PP_MIN
        )
        passed_swapped = _gain_at_least(
            learned["alias"]["overall"], learned["swapped"]["overall"], GATE_SWAPPED_ADVANTAGE_PP_MIN
        )
        passed_all = (
            (not front_end_inconclusive)
            and passed_exact
            and passed_alias
            and passed_alias_mode
            and passed_unsup
            and passed_raw_gain
            and passed_reversed_gain
            and passed_swapped
        )
        if not passed_all:
            all_learned_pass = False

        gates[policy] = {
            "exact_overall_rate": exact_rate,
            "alias_overall_rate": alias_rate,
            "alias_min_mode_rate": alias_mode_min,
            "alias_unsupported_answers": alias_unsup,
            "learned_alias_answerable_rate": learned_alias_ans,
            "raw_alias_answerable_rate": raw_alias_ans,
            "reversed_alias_answerable_rate": reversed_alias_ans,
            "swapped_answerable_rate": swapped_ans,
            "gain_over_raw_pp": gain_over_raw_pp,
            "gain_over_reversed_pp": gain_over_reversed_pp,
            "swapped_advantage_pp": swapped_adv_pp,
            "passed_exact_overall": passed_exact,
            "passed_alias_overall": passed_alias,
            "passed_alias_each_mode": passed_alias_mode,
            "passed_zero_unsupported_alias": passed_unsup,
            "passed_gain_over_raw": passed_raw_gain,
            "passed_gain_over_reversed": passed_reversed_gain,
            "passed_swapped_advantage": passed_swapped,
            "passed_all": passed_all,
        }

        hard_alias_ans = hard["alias"]["overall"]["answerable_success_rate"]
        hard_alias_unsup = hard["alias"]["overall"]["unsupported_answers"]
        gain_over_hard_pp = (learned_alias_ans - hard_alias_ans) * 100.0
        no_extra_unsup = alias_unsup <= hard_alias_unsup
        claim_benefit = (
            passed_all
            and _gain_at_least(
                learned["alias"]["overall"], hard["alias"]["overall"], GATE_GAIN_OVER_HARD_PP_MIN
            )
            and no_extra_unsup
        )
        if not claim_benefit:
            all_beat_hard = False

        hard_comparison[policy] = {
            "hard_alias_overall_rate": hard["alias"]["overall"]["success_rate"],
            "hard_alias_answerable_rate": hard_alias_ans,
            "hard_alias_unsupported_answers": hard_alias_unsup,
            "learned_minus_hard_answerable_pp": gain_over_hard_pp,
            "no_additional_unsupported": no_extra_unsup,
            "claim_benefit_over_hard": claim_benefit,
        }

    if front_end_inconclusive:
        diagnosis = "front_end_inconclusive"
    elif all_learned_pass:
        diagnosis = "passed"
    else:
        diagnosis = "connector_or_controller_failed"

    return {
        "experiment_id": EXPERIMENT_ID,
        "rows_validated": len(replayed),
        "cosine_384": cos_384,
        "cosine_32": cos_32,
        "front_end_inconclusive": front_end_inconclusive,
        "diagnosis": diagnosis,
        "all_learned_pass": all_learned_pass and (not front_end_inconclusive),
        "claim_benefit_over_hard": (
            all_learned_pass and all_beat_hard and (not front_end_inconclusive)
        ),
        "gates": gates,
        "hard_comparison": hard_comparison,
        "summary": summary,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.word_score",
        description=f"{EXPERIMENT_ID} replay, cosine diagnostic, and gate scorer.",
    )
    parser.add_argument("--rows", type=Path, required=True, help="JSONL rows from word_run.")
    parser.add_argument("--inputs", type=Path, required=True, help="Raw FP32 (16,2,2,384) .npy.")
    parser.add_argument("--out", type=Path, required=True, help="New output JSON path.")
    parser.add_argument(
        "--held-out",
        action="store_true",
        required=True,
        help="Validate exact held-out grid (48,384 rows, seeds 439000..439015, rotated_2901..2903).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    from experiments.alias_score import _load_jsonl, load_raw_inputs

    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(f"Output path already exists: {args.out}")
    raw_inputs = load_raw_inputs(args.inputs)
    rows = _load_jsonl(args.rows)
    if len(rows) != EXPECTED_GRID_ROWS:
        raise ValueError(f"Expected {EXPECTED_GRID_ROWS} rows, got {len(rows)}")
    report = score_rows(rows, raw_inputs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write("\n")
    print(
        f"scored {report['rows_validated']} rows; "
        f"cos384={report['cosine_384']['accuracy']:.3f} "
        f"cos32={report['cosine_32']['accuracy']:.3f} "
        f"diagnosis={report['diagnosis']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

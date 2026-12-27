"""J563-fork-locus: Localize J555 delayed-goal failures at delay=1.

Reads J557 evaluation output directories containing ``{arm}/episodes.jsonl``
for ``arm`` in ``reveal_eval.ARMS`` without loading any checkpoints.

Validates full episode records via ``experiments.late_score`` and
``experiments.reveal_eval`` constants, checks expected policy names and exact
case coverage, then for ``delay == 1`` and ``variant == "late"`` episodes
measures:
    - total episodes and total failed (``not success`` or ``invalid != 0`` or
      ``reads != 0`` or ``unsupported_answer``)
    - among failures, the first deviation relative to the expert sequence:
      ``[INSPECT_0]*4 + [INSPECT_1 if (order ^ goal) else INSPECT_0] + [INSPECT_0]*2 + [ANSWER]``
      classified as ``before_fork`` (i < 4), ``at_fork`` (i == 4),
      ``after_fork`` (i > 4), or ``exact_match``.

CLI:
    python -m experiments.fork_locus --eval EVAL
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from experiments import late_score, reveal_eval
from experiments.branch_env import ANSWER, INSPECT_0, INSPECT_1

EXPERIMENT_ID: str = "J563-fork-locus"
FORK_INDEX: int = 4
TARGET_DELAY: int = 1
TARGET_VARIANT: str = "late"


def expert_actions(order: int, goal: int) -> List[int]:
    """Return the expert action sequence for a delay=1 late episode."""
    fork_action = INSPECT_1 if (int(order) ^ int(goal)) else INSPECT_0
    return [
        INSPECT_0,
        INSPECT_0,
        INSPECT_0,
        INSPECT_0,
        fork_action,
        INSPECT_0,
        INSPECT_0,
        ANSWER,
    ]


def classify_deviation(actions: Sequence[int], order: int, goal: int) -> str:
    """Classify the first deviation of ``actions`` vs the delay=1 late expert."""
    expected = expert_actions(order, goal)
    actual = [int(a) for a in actions]
    if actual == expected:
        return "exact_match"

    min_len = min(len(actual), len(expected))
    first_diff = min_len
    for idx in range(min_len):
        if actual[idx] != expected[idx]:
            first_diff = idx
            break

    if first_diff < FORK_INDEX:
        return "before_fork"
    if first_diff == FORK_INDEX:
        return "at_fork"
    return "after_fork"


def is_failed(rec: Mapping[str, Any]) -> bool:
    """Return True if an episode record is counted as failed."""
    return (
        not bool(rec["success"])
        or int(rec["invalid"]) != 0
        or int(rec["reads"]) != 0
        or bool(rec["unsupported_answer"])
    )


def analyze_records(
    records: Iterable[Mapping[str, Any]],
    *,
    policies: Sequence[str] = reveal_eval.POLICIES,
    seeds: Sequence[int] = reveal_eval.TEST_SEEDS,
    delays: Sequence[int] = reveal_eval.DELAYS,
    orders: Sequence[int] = reveal_eval.ORDERS,
    goals: Sequence[int] = reveal_eval.GOALS,
    variants: Sequence[str] = reveal_eval.VARIANTS,
) -> Dict[str, Any]:
    """Validate records and summarize delay=1 late failure loci per policy."""
    rec_list = [dict(r) for r in records]
    if not rec_list:
        raise ValueError("No episode records provided")

    actual_policies = {str(r["policy"]) for r in rec_list}
    expected_policies = set(policies)
    if actual_policies != expected_policies:
        missing = sorted(expected_policies - actual_policies)
        extra = sorted(actual_policies - expected_policies)
        raise ValueError(
            f"Policy mismatch (missing={missing}, extra={extra})"
        )

    # Full schema, uniqueness, case-coverage, and paired-trace validation.
    late_score.score_records(
        rec_list,
        seeds=seeds,
        delays=delays,
        orders=orders,
        goals=goals,
        variants=variants,
    )

    by_policy: Dict[str, Dict[str, Any]] = {}
    for policy in policies:
        counts = {
            "before_fork": 0,
            "at_fork": 0,
            "after_fork": 0,
            "exact_match": 0,
        }
        total = 0
        failed = 0
        for rec in rec_list:
            if (
                str(rec["policy"]) != policy
                or int(rec["delay"]) != TARGET_DELAY
                or str(rec["variant"]) != TARGET_VARIANT
            ):
                continue
            total += 1
            if is_failed(rec):
                failed += 1
                cls = classify_deviation(
                    rec["actions"], int(rec["order"]), int(rec["goal"])
                )
                counts[cls] += 1

        expected_total = len(seeds) * len(orders) * len(goals)
        if total != expected_total:
            raise ValueError(
                f"Policy {policy!r}: expected {expected_total} delay={TARGET_DELAY} "
                f"{TARGET_VARIANT} episodes, got {total}"
            )

        by_policy[policy] = {
            "total": total,
            "failed": failed,
            "before_fork": counts["before_fork"],
            "at_fork": counts["at_fork"],
            "after_fork": counts["after_fork"],
            "exact_match": counts["exact_match"],
            "at_fork_frac": (counts["at_fork"] / failed) if failed else None,
        }

    return by_policy


def analyze_eval_dir(
    eval_dir: Path | str,
    *,
    arms: Sequence[str] = reveal_eval.ARMS,
    policies: Sequence[str] = reveal_eval.POLICIES,
    seeds: Sequence[int] = reveal_eval.TEST_SEEDS,
    delays: Sequence[int] = reveal_eval.DELAYS,
    orders: Sequence[int] = reveal_eval.ORDERS,
    goals: Sequence[int] = reveal_eval.GOALS,
    variants: Sequence[str] = reveal_eval.VARIANTS,
) -> Dict[str, Any]:
    """Load and analyze J557 evaluation output directory by arm and policy."""
    root = Path(eval_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Eval directory not found: {root}")

    arms_out: Dict[str, Any] = {}
    for arm in arms:
        episodes_path = root / arm / "episodes.jsonl"
        if not episodes_path.is_file():
            raise FileNotFoundError(f"Episodes file not found: {episodes_path}")
        records = late_score.load_episodes(episodes_path)
        arms_out[arm] = analyze_records(
            records,
            policies=policies,
            seeds=seeds,
            delays=delays,
            orders=orders,
            goals=goals,
            variants=variants,
        )

    return {
        "experiment": EXPERIMENT_ID,
        "delay": TARGET_DELAY,
        "variant": TARGET_VARIANT,
        "fork_index": FORK_INDEX,
        "arms": arms_out,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.fork_locus",
        description=f"{EXPERIMENT_ID} delay=1 late-episode failure localization.",
    )
    parser.add_argument(
        "--eval",
        type=Path,
        required=True,
        help="Path to J557 evaluation output directory.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    payload = analyze_eval_dir(args.eval)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Scorer for J618 predictor memory evaluation (J617 normal vs zero map).

Reads ``normal.jsonl`` and ``zero.jsonl`` from ``--root`` and prints a JSON
report to stdout.

Reuses ``experiments.persistence_score.score_memory_rows`` (which replays
every episode via ``experiments.memory_replay.replay_episode``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from experiments import persistence_score

EXPERIMENT_ID: str = "J618-memory-score"

MEMORY_SEEDS: Tuple[int, ...] = tuple(range(617000, 617016))
MEMORY_DELAYS: Tuple[int, ...] = (1, 2, 3)
MEMORY_ORDERS: Tuple[int, ...] = (0, 1)
MEMORY_GOALS: Tuple[int, ...] = (0, 1)
MEMORY_MODES: Tuple[str, ...] = persistence_score.MEMORY_MODES
EXPECTED_POLICIES: Tuple[str, ...] = persistence_score.EXPECTED_POLICIES
MEMORY_VARIANT: str = "feedback"

FILE_NAMES: Dict[str, str] = {
    "normal": "normal.jsonl",
    "zero": "zero.jsonl",
}

MEMORY_OVERALL_MIN: float = persistence_score.MEMORY_OVERALL_MIN
MEMORY_MODE_MIN: float = persistence_score.MEMORY_MODE_MIN
MEMORY_MAX_LOSS_VS_ZERO: float = persistence_score.MEMORY_MAX_LOSS_VS_PROBE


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


def score_predictor_memory(
    normal_rows: Iterable[Mapping[str, Any]],
    zero_rows: Iterable[Mapping[str, Any]],
    *,
    expected_policies: Sequence[str] = EXPECTED_POLICIES,
    seeds: Sequence[int] = MEMORY_SEEDS,
    delays: Sequence[int] = MEMORY_DELAYS,
    orders: Sequence[int] = MEMORY_ORDERS,
    goals: Sequence[int] = MEMORY_GOALS,
    modes: Sequence[str] = MEMORY_MODES,
    variant: str = MEMORY_VARIANT,
    replay_fn: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Validate, replay, compare paired policies, and evaluate J464 memory gates."""
    normal_score = persistence_score.score_memory_rows(
        normal_rows,
        expected_policies=expected_policies,
        seeds=seeds,
        delays=delays,
        orders=orders,
        goals=goals,
        modes=modes,
        variant=variant,
        replay_fn=replay_fn,
    )
    zero_score = persistence_score.score_memory_rows(
        zero_rows,
        expected_policies=expected_policies,
        seeds=seeds,
        delays=delays,
        orders=orders,
        goals=goals,
        modes=modes,
        variant=variant,
        replay_fn=replay_fn,
    )

    policies_report: Dict[str, Any] = {}
    overall_pass = True

    for policy in sorted(expected_policies):
        norm_p = normal_score["policies"][policy]
        zero_p = zero_score["policies"][policy]

        norm_ep = {
            k: v for k, v in normal_score["episodes"].items() if k[0] == policy
        }
        zero_ep = {
            k: v for k, v in zero_score["episodes"].items() if k[0] == policy
        }
        paired = persistence_score._paired_counts(zero_ep, norm_ep)

        norm_overall = norm_p["overall"]
        zero_overall = zero_p["overall"]
        overall_delta = norm_overall["success_rate"] - zero_overall["success_rate"]

        per_mode_ok = all(
            norm_p["by_mode"][m]["success_rate"] >= MEMORY_MODE_MIN for m in modes
        )
        gates = {
            "overall_min_ok": norm_overall["success_rate"] >= MEMORY_OVERALL_MIN,
            "per_mode_min_ok": per_mode_ok,
            "loss_vs_zero_ok": overall_delta >= -MEMORY_MAX_LOSS_VS_ZERO,
            "no_unsupported": norm_overall["unsupported"] == 0,
            "no_complete_reads": norm_p["complete_reads"] == 0,
            "no_invalid": norm_overall["invalid"] == 0,
            "no_timeouts": norm_overall["timeouts"] == 0,
        }
        gates["pass"] = all(gates.values())
        if not gates["pass"]:
            overall_pass = False

        policies_report[policy] = {
            "normal": norm_p,
            "zero": zero_p,
            "paired_normal_vs_zero": paired,
            "overall_delta_vs_zero": overall_delta,
            "gates": gates,
        }

    return {
        "experiment_id": EXPERIMENT_ID,
        "variant": variant,
        "grid": {
            "policies": list(sorted(expected_policies)),
            "seeds": [int(s) for s in seeds],
            "delays": [int(d) for d in delays],
            "orders": [int(o) for o in orders],
            "goals": [int(g) for g in goals],
            "modes": list(modes),
        },
        "thresholds": {
            "overall_min": MEMORY_OVERALL_MIN,
            "per_mode_min": MEMORY_MODE_MIN,
            "max_loss_vs_zero": MEMORY_MAX_LOSS_VS_ZERO,
        },
        "policies": policies_report,
        "overall_pass": overall_pass,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Score J618 predictor memory JSONL logs.")
    parser.add_argument("--root", type=Path, required=True, help="Directory with normal.jsonl and zero.jsonl")
    args = parser.parse_args(argv)

    normal_rows = _load_jsonl(args.root / FILE_NAMES["normal"])
    zero_rows = _load_jsonl(args.root / FILE_NAMES["zero"])
    report = score_predictor_memory(normal_rows, zero_rows)
    json.dump(report, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

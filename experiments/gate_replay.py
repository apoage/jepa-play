"""J321-gate-replay: Independent pure-stdlib checker for J320 acquisition traces.

Validates full Cartesian coverage of J320 traces.jsonl, checks unmasked action
IDs (0..6) and finite nonnegative margins, independently derives target fork
actions by swapping preview identities and swapping leaf sides on flip, checks
the recorded correct bit, computes exact quartet counts and paired changes
(closed vs each control arm), verifies script / first-only / reply-only
controls, and applies the J319 exact acquisition gate.

CLI:
    python3 experiments/gate_replay.py traces.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

ARMS: Tuple[str, ...] = ("aligned", "neutral", "open", "closed")
CONTROL_ARMS: Tuple[str, ...] = ("aligned", "neutral", "open")
FITS: Tuple[int, ...] = (2501, 2502, 2503)
SEEDS: Tuple[int, ...] = tuple(range(313000, 313032))
DELAYS: Tuple[int, ...] = (1, 2)
GOALS: Tuple[int, ...] = (0, 1)
ORDERS: Tuple[int, ...] = (0, 1)
MODES: Tuple[str, ...] = ("flip", "keep")

REQUIRED_FIELDS: Tuple[str, ...] = (
    "arm",
    "fit",
    "seed",
    "d1",
    "d2",
    "goal",
    "order",
    "mode",
    "choice",
    "correct",
    "margin",
)

MIN_CLOSED_QUARTETS_PER_FIT: int = 231
MIN_POOLED_GAIN_QUARTETS: int = 77
QUARTETS_PER_FIT: int = len(SEEDS) * len(DELAYS) * len(DELAYS) * len(GOALS)  # 256
POOLED_QUARTETS_PER_ARM: int = QUARTETS_PER_FIT * len(FITS)  # 768
CHOICES_PER_FIT: int = QUARTETS_PER_FIT * len(ORDERS) * len(MODES)  # 1024

ACTION_INSPECT_0: int = 1
ACTION_INSPECT_1: int = 2


class ReplayError(ValueError):
    """Raised when traces fail schema, coverage, or consistency validation."""


def _is_exact_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_exact_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def derive_target_action(goal: int, order: int, mode: str) -> int:
    """Independently derive the correct fork action ID (1 or 2).

    Preview order 0 maps leaf 0 -> identity 0, leaf 1 -> identity 1.
    Order 1 swaps preview identities. Mode 'flip' swaps leaf sides.
    """
    side = int(goal)
    if order == 1:
        side = 1 - side
    if mode == "flip":
        side = 1 - side
    return ACTION_INSPECT_0 if side == 0 else ACTION_INSPECT_1


def _validate_record(raw: Any, line_no: int) -> Tuple[Tuple[Any, ...], Dict[str, Any]]:
    if not isinstance(raw, dict):
        raise ReplayError(f"line {line_no}: record must be a JSON object")

    missing = [k for k in REQUIRED_FIELDS if k not in raw]
    if missing:
        raise ReplayError(f"line {line_no}: missing required fields: {missing}")

    arm = raw["arm"]
    fit = raw["fit"]
    seed = raw["seed"]
    d1 = raw["d1"]
    d2 = raw["d2"]
    goal = raw["goal"]
    order = raw["order"]
    mode = raw["mode"]
    choice = raw["choice"]
    correct = raw["correct"]
    margin = raw["margin"]

    if not isinstance(arm, str) or arm not in ARMS:
        raise ReplayError(f"line {line_no}: invalid arm {arm!r}")
    if not _is_exact_int(fit) or fit not in FITS:
        raise ReplayError(f"line {line_no}: invalid fit {fit!r}")
    if not _is_exact_int(seed) or seed not in SEEDS:
        raise ReplayError(f"line {line_no}: invalid seed {seed!r}")
    if not _is_exact_int(d1) or d1 not in DELAYS:
        raise ReplayError(f"line {line_no}: invalid d1 {d1!r}")
    if not _is_exact_int(d2) or d2 not in DELAYS:
        raise ReplayError(f"line {line_no}: invalid d2 {d2!r}")
    if not _is_exact_int(goal) or goal not in GOALS:
        raise ReplayError(f"line {line_no}: invalid goal {goal!r}")
    if not _is_exact_int(order) or order not in ORDERS:
        raise ReplayError(f"line {line_no}: invalid order {order!r}")
    if not isinstance(mode, str) or mode not in MODES:
        raise ReplayError(f"line {line_no}: invalid mode {mode!r}")

    if not _is_exact_int(choice) or not (0 <= choice <= 6):
        raise ReplayError(f"line {line_no}: invalid unmasked action choice {choice!r}")
    if not isinstance(correct, bool):
        raise ReplayError(f"line {line_no}: correct must be a bool, got {correct!r}")
    if not _is_exact_number(margin):
        raise ReplayError(f"line {line_no}: margin must be numeric, got {margin!r}")
    margin_f = float(margin)
    if not math.isfinite(margin_f) or margin_f < 0.0:
        raise ReplayError(f"line {line_no}: margin must be finite and nonnegative, got {margin!r}")

    target = derive_target_action(goal, order, mode)
    expected_correct = choice == target
    if correct != expected_correct:
        raise ReplayError(
            f"line {line_no}: correct bit mismatch for key "
            f"({arm},{fit},{seed},{d1},{d2},{goal},{order},{mode}): "
            f"choice={choice}, derived_target={target}, recorded_correct={correct}"
        )

    key = (arm, fit, seed, d1, d2, goal, order, mode)
    parsed = {
        "choice": choice,
        "correct": correct,
        "margin": margin_f,
        "target": target,
    }
    return key, parsed


def _evaluate_control_quartets(choice_fn: Any) -> Dict[str, Any]:
    """Score a deterministic control over the full 256-quartet grid."""
    quartets_passed = 0
    choices_passed = 0
    for seed in SEEDS:
        for d1 in DELAYS:
            for d2 in DELAYS:
                for goal in GOALS:
                    ok_all = True
                    for order in ORDERS:
                        for mode in MODES:
                            target = derive_target_action(goal, order, mode)
                            if choice_fn(goal, order, mode) == target:
                                choices_passed += 1
                            else:
                                ok_all = False
                    if ok_all:
                        quartets_passed += 1
    return {
        "quartets_passed": quartets_passed,
        "quartets_total": QUARTETS_PER_FIT,
        "choices_passed": choices_passed,
        "choices_total": CHOICES_PER_FIT,
    }


def replay_records(records: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    """Validate streamed J320 trace records and compute the independent report."""
    seen: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    for line_no, raw in enumerate(records, start=1):
        key, parsed = _validate_record(raw, line_no)
        if key in seen:
            raise ReplayError(f"line {line_no}: duplicate record key {key}")
        seen[key] = parsed

    expected_keys = {
        (arm, fit, seed, d1, d2, goal, order, mode)
        for arm in ARMS
        for fit in FITS
        for seed in SEEDS
        for d1 in DELAYS
        for d2 in DELAYS
        for goal in GOALS
        for order in ORDERS
        for mode in MODES
    }
    missing_keys = expected_keys - seen.keys()
    if missing_keys:
        sample = sorted(missing_keys)[0]
        raise ReplayError(
            f"incomplete Cartesian coverage: {len(missing_keys)} missing keys "
            f"(first missing: {sample})"
        )

    # Compute per-arm, per-fit quartet and choice counts.
    quartet_ok: Dict[Tuple[str, int], Dict[Tuple[int, int, int, int], bool]] = {}
    arms_report: Dict[str, Dict[str, Any]] = {}

    for arm in ARMS:
        by_fit: Dict[str, Dict[str, int]] = {}
        pooled_quartets = 0
        pooled_choices = 0
        for fit in FITS:
            q_map: Dict[Tuple[int, int, int, int], bool] = {}
            fit_quartets = 0
            fit_choices = 0
            for seed in SEEDS:
                for d1 in DELAYS:
                    for d2 in DELAYS:
                        for goal in GOALS:
                            all_four = True
                            for order in ORDERS:
                                for mode in MODES:
                                    rec = seen[(arm, fit, seed, d1, d2, goal, order, mode)]
                                    if rec["correct"]:
                                        fit_choices += 1
                                    else:
                                        all_four = False
                            q_map[(seed, d1, d2, goal)] = all_four
                            if all_four:
                                fit_quartets += 1
            quartet_ok[(arm, fit)] = q_map
            by_fit[str(fit)] = {
                "quartets_correct": fit_quartets,
                "quartets_total": QUARTETS_PER_FIT,
                "choices_correct": fit_choices,
                "choices_total": CHOICES_PER_FIT,
            }
            pooled_quartets += fit_quartets
            pooled_choices += fit_choices
        arms_report[arm] = {
            "by_fit": by_fit,
            "pooled_quartets_correct": pooled_quartets,
            "pooled_quartets_total": POOLED_QUARTETS_PER_ARM,
            "pooled_choices_correct": pooled_choices,
            "pooled_choices_total": CHOICES_PER_FIT * len(FITS),
        }

    # Paired comparisons: closed vs each control arm.
    paired_vs_closed: Dict[str, Dict[str, Any]] = {}
    for ctrl in CONTROL_ARMS:
        pooled_corrected = 0
        pooled_lost = 0
        by_fit_paired: Dict[str, Dict[str, int]] = {}
        for fit in FITS:
            closed_q = quartet_ok[("closed", fit)]
            ctrl_q = quartet_ok[(ctrl, fit)]
            corrected = 0
            lost = 0
            for q_key in closed_q:
                c_ok = closed_q[q_key]
                r_ok = ctrl_q[q_key]
                if c_ok and not r_ok:
                    corrected += 1
                elif not c_ok and r_ok:
                    lost += 1
            by_fit_paired[str(fit)] = {
                "corrected": corrected,
                "lost": lost,
                "net": corrected - lost,
            }
            pooled_corrected += corrected
            pooled_lost += lost
        paired_vs_closed[ctrl] = {
            "by_fit": by_fit_paired,
            "corrected": pooled_corrected,
            "lost": pooled_lost,
            "net": pooled_corrected - pooled_lost,
        }

    # Controls: script must pass all 256; first-only and reply-only must pass 0.
    controls = {
        "script": _evaluate_control_quartets(derive_target_action),
        "first_only": _evaluate_control_quartets(lambda g, o, _m: derive_target_action(g, o, "keep")),
        "reply_only": _evaluate_control_quartets(lambda _g, _o, m: ACTION_INSPECT_1 if m == "flip" else ACTION_INSPECT_0),
    }

    # Exact J319 acquisition gate (no new thresholds).
    closed_fits_ok = {
        str(fit): arms_report["closed"]["by_fit"][str(fit)]["quartets_correct"]
        >= MIN_CLOSED_QUARTETS_PER_FIT
        for fit in FITS
    }
    pooled_gains_ok = {
        ctrl: paired_vs_closed[ctrl]["net"] >= MIN_POOLED_GAIN_QUARTETS
        for ctrl in CONTROL_ARMS
    }
    gate_passed = all(closed_fits_ok.values()) and all(pooled_gains_ok.values())

    return {
        "records_validated": len(seen),
        "arms": arms_report,
        "paired_vs_closed": paired_vs_closed,
        "controls": controls,
        "gate": {
            "rule": {
                "min_closed_quartets_per_fit": MIN_CLOSED_QUARTETS_PER_FIT,
                "min_pooled_gain_quartets": MIN_POOLED_GAIN_QUARTETS,
            },
            "closed_fits_ok": closed_fits_ok,
            "pooled_gains_ok": pooled_gains_ok,
            "passed": gate_passed,
        },
    }


def _iter_jsonl(path: Path) -> Iterable[Any]:
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                raise ReplayError(f"line {line_no}: empty line in traces JSONL")
            try:
                yield json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ReplayError(f"line {line_no}: malformed JSON: {exc}") from exc


def replay_file(path: Path) -> Dict[str, Any]:
    """Stream and validate a J320 traces.jsonl file."""
    return replay_records(_iter_jsonl(path))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Independently check J320 paired acquisition traces."
    )
    parser.add_argument("traces", type=Path, help="Path to J320 traces.jsonl")
    args = parser.parse_args(argv)
    try:
        report = replay_file(args.traces)
    except (OSError, ReplayError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

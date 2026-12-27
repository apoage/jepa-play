"""Validate and score J650 scaling and sample-efficiency grid (6 cells).

Usage:
    python -m experiments.scale_score --root ROOT

Reads ROOT/w{width}_n{N}/{fit/metrics.json,eval/scores.json} for
width in (38, 112, 256) and N in (32, 128). Re-runs J601
``predictive_eval.evaluate_gate_for_seed`` unchanged on every fit and layout,
checks protocol invariants (seeds, batches, grid, finite metrics, active param
counts), reports supervised comparisons separately, and prints JSON to stdout.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Sequence

from experiments import predictive_eval

WIDTHS: tuple[int, ...] = (38, 112, 256)
BUDGETS: tuple[int, ...] = (32, 128)
ARMS: tuple[str, ...] = ("jepa", "supervised")
MODEL_SEEDS: tuple[int, ...] = (11, 12, 13)
TRAIN_SEED_START: int = 649000
TEST_SEED_START: int = 650000
TEST_SEED_END: int = 650031
TRAIN_DELAYS: tuple[int, ...] = (1, 2)
TRAIN_LAYOUTS: tuple[int, ...] = (0,)
TEST_DELAYS: tuple[int, ...] = (1, 3)
TEST_LAYOUTS: tuple[int, ...] = (0, 1)
EXPECTED_STEPS: int = 1500
EXPECTED_BATCH_SIZE: int = 128
EXPECTED_LR: float = 0.001


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return math.isfinite(float(value))
    return False


def _cell_name(width: int, budget: int) -> str:
    return f"w{width}_n{budget}"


def _expected_train_seed_end(budget: int) -> int:
    return TRAIN_SEED_START + budget - 1


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _validate_fit_metrics(
    fit_metrics: dict[str, Any],
    *,
    width: int,
    budget: int,
) -> tuple[list[str], dict[str, str], dict[str, int]]:
    errors: list[str] = []
    cfg = fit_metrics.get("config")
    if not isinstance(cfg, dict):
        return ["fit/metrics.json: missing config object"], {}, {}

    expected_end = _expected_train_seed_end(budget)
    checks = {
        "width": width,
        "seeds": list(MODEL_SEEDS),
        "arms": list(ARMS),
        "steps": EXPECTED_STEPS,
        "batch_size": EXPECTED_BATCH_SIZE,
        "precision": "highest",
        "train_seed_start": TRAIN_SEED_START,
        "train_seed_end": expected_end,
        "train_delays": list(TRAIN_DELAYS),
        "train_layouts": list(TRAIN_LAYOUTS),
    }
    for key, exp in checks.items():
        if cfg.get(key) != exp:
            errors.append(f"fit config.{key}={cfg.get(key)!r} != {exp!r}")

    lr = cfg.get("lr")
    if not _is_finite_number(lr) or not math.isclose(float(lr), EXPECTED_LR, rel_tol=1e-9, abs_tol=1e-12):
        errors.append(f"fit config.lr={lr!r} != {EXPECTED_LR!r}")

    batch_hashes = fit_metrics.get("batch_hashes")
    normalized_hashes: dict[str, str] = {}
    if not isinstance(batch_hashes, dict):
        errors.append("fit/metrics.json: missing batch_hashes")
    else:
        for seed in MODEL_SEEDS:
            sk = str(seed)
            h = batch_hashes.get(sk)
            if not isinstance(h, str) or not h:
                errors.append(f"fit batch_hashes[{sk!r}] missing or empty")
            else:
                normalized_hashes[sk] = h

    runs = fit_metrics.get("runs")
    active_counts: dict[str, int] = {}
    if not isinstance(runs, dict):
        errors.append("fit/metrics.json: missing runs object")
        return errors, normalized_hashes, active_counts

    for arm in ARMS:
        arm_runs = runs.get(arm)
        if not isinstance(arm_runs, dict):
            errors.append(f"fit runs[{arm!r}] missing")
            continue
        for seed in MODEL_SEEDS:
            sk = str(seed)
            rec = arm_runs.get(sk)
            if not isinstance(rec, dict):
                errors.append(f"fit runs[{arm!r}][{sk!r}] missing")
                continue
            if rec.get("seed") != seed:
                errors.append(f"fit runs[{arm}][{sk}].seed={rec.get('seed')!r} != {seed}")
            if rec.get("width") != width:
                errors.append(f"fit runs[{arm}][{sk}].width={rec.get('width')!r} != {width}")
            if rec.get("finite") is not True:
                errors.append(f"fit runs[{arm}][{sk}].finite={rec.get('finite')!r} is not True")
            if sk in normalized_hashes and rec.get("batch_hash") != normalized_hashes[sk]:
                errors.append(
                    f"fit runs[{arm}][{sk}].batch_hash mismatch with top-level batch_hashes"
                )
            losses = rec.get("losses")
            if not isinstance(losses, dict) or not losses:
                errors.append(f"fit runs[{arm}][{sk}].losses missing or empty")
            else:
                for step_k, val in losses.items():
                    if not _is_finite_number(val):
                        errors.append(f"fit runs[{arm}][{sk}].losses[{step_k!r}] not finite: {val!r}")
            pc = rec.get("param_count")
            tpc = rec.get("target_param_count")
            # Both stored models contain both heads. Only one head is active.
            encoder = 4256
            shared = encoder + 3 * width * (width + 33)
            predictor = 96 * (width + 1)
            classifier = 32 * (width + 35) + 2
            online = shared + predictor + classifier
            if pc != online or tpc != encoder:
                errors.append(f"Unexpected checkpoint counts for {arm}/{sk}: {pc}, {tpc}")
            active_counts.update(
                online_jepa=shared + predictor, ema_target=encoder,
                supervised=shared + classifier, stored_jepa=online + encoder,
                stored_supervised=online + encoder,
            )

    return errors, normalized_hashes, active_counts


def _validate_eval_scores(
    eval_scores: dict[str, Any],
    *,
    budget: int,
) -> tuple[list[str], dict[str, dict[str, Any]], dict[str, Any]]:
    errors: list[str] = []
    cfg = eval_scores.get("config")
    if not isinstance(cfg, dict):
        return ["eval/scores.json: missing config object"], {}, {}

    checks = {
        "arms": list(ARMS),
        "model_seeds": list(MODEL_SEEDS),
        "test_seeds": [TEST_SEED_START, TEST_SEED_END],
        "delays": list(TEST_DELAYS),
        "layouts": list(TEST_LAYOUTS),
        "precision": "float32_highest",
    }
    for key, exp in checks.items():
        if cfg.get(key) != exp:
            errors.append(f"eval config.{key}={cfg.get(key)!r} != {exp!r}")

    train_end = _expected_train_seed_end(budget)
    if train_end >= TEST_SEED_START:
        errors.append(f"train seeds [{TRAIN_SEED_START}, {train_end}] overlap test seeds")

    arms_data = eval_scores.get("arms")
    if not isinstance(arms_data, dict):
        errors.append("eval/scores.json: missing arms object")
        return errors, {}, {}

    gates: dict[str, dict[str, Any]] = {}
    supervised_summary: dict[str, Any] = {}

    for arm in ARMS:
        arm_res = arms_data.get(arm)
        if not isinstance(arm_res, dict):
            errors.append(f"eval arms[{arm!r}] missing")
            continue
        gates[arm] = {}
        for seed in MODEL_SEEDS:
            sk = str(seed)
            seed_cells = arm_res.get(sk)
            if not isinstance(seed_cells, dict):
                errors.append(f"eval arms[{arm!r}][{sk!r}] missing")
                gates[arm][sk] = {"passed": False, "failures": [f"missing seed {sk}"]}
                continue
            for delay in TEST_DELAYS:
                for layout in TEST_LAYOUTS:
                    ck = f"d{delay}_l{layout}"
                    cell = seed_cells.get(ck)
                    if not isinstance(cell, dict):
                        errors.append(f"eval arms[{arm}][{sk}][{ck}] missing")
                        continue
                    if cell.get("total_groups") != 32:
                        errors.append(f"Incomplete group grid for {arm}/{sk}/{ck}")
                    for metric_k, metric_v in cell.items():
                        if not _is_finite_number(metric_v):
                            errors.append(
                                f"eval arms[{arm}][{sk}][{ck}][{metric_k!r}] not finite: {metric_v!r}"
                            )
            ok, failures = predictive_eval.evaluate_gate_for_seed(
                seed_cells,
                delays=TEST_DELAYS,
                layouts=TEST_LAYOUTS,
            )
            gates[arm][sk] = {"passed": ok, "failures": failures}

            if arm == "supervised":
                supervised_summary[sk] = {
                    f"d{d}_l{l}": {
                        "supervised_groups": seed_cells.get(f"d{d}_l{l}", {}).get("supervised_groups"),
                        "supervised_item_acc": seed_cells.get(f"d{d}_l{l}", {}).get("supervised_item_acc"),
                    }
                    for d in TEST_DELAYS
                    for l in TEST_LAYOUTS
                }

    return errors, gates, supervised_summary


def score_root(root: Path) -> dict[str, Any]:
    """Validate and score all 6 cells under ROOT."""
    root = Path(root)
    cells: dict[str, dict[str, Any]] = {}
    all_errors: list[str] = []
    hashes_by_budget: dict[int, dict[str, str]] = {}

    for width in WIDTHS:
        for budget in BUDGETS:
            cname = _cell_name(width, budget)
            cell_dir = root / cname
            fit_path = cell_dir / "fit" / "metrics.json"
            eval_path = cell_dir / "eval" / "scores.json"
            cell_errors: list[str] = []

            if not fit_path.is_file():
                cell_errors.append(f"missing {fit_path}")
            if not eval_path.is_file():
                cell_errors.append(f"missing {eval_path}")

            if cell_errors:
                all_errors.extend(f"{cname}: {e}" for e in cell_errors)
                cells[cname] = {
                    "width": width,
                    "budget": budget,
                    "valid": False,
                    "errors": cell_errors,
                    "jepa_passed": False,
                    "supervised_unused_predictor_passed": False,
                }
                continue

            fit_metrics = _load_json(fit_path)
            eval_scores = _load_json(eval_path)

            fit_errs, b_hashes, active_counts = _validate_fit_metrics(
                fit_metrics, width=width, budget=budget
            )
            eval_errs, gates, sup_summary = _validate_eval_scores(
                eval_scores, budget=budget
            )
            cell_errors.extend(fit_errs)
            cell_errors.extend(eval_errs)

            if b_hashes:
                if budget not in hashes_by_budget:
                    hashes_by_budget[budget] = b_hashes
                elif hashes_by_budget[budget] != b_hashes:
                    cell_errors.append(
                        f"batch_hashes for budget={budget} differ across widths"
                    )

            jepa_passed = (
                "jepa" in gates
                and len(gates["jepa"]) == len(MODEL_SEEDS)
                and all(gates["jepa"][str(s)]["passed"] for s in MODEL_SEEDS)
            )
            supervised_unused_predictor_passed = (
                "supervised" in gates
                and len(gates["supervised"]) == len(MODEL_SEEDS)
                and all(gates["supervised"][str(s)]["passed"] for s in MODEL_SEEDS)
            )

            all_errors.extend(f"{cname}: {e}" for e in cell_errors)
            cells[cname] = {
                "width": width,
                "budget": budget,
                "valid": len(cell_errors) == 0,
                "errors": cell_errors,
                "batch_hashes": b_hashes,
                "active_counts": active_counts,
                "gates": gates,
                "jepa_passed": jepa_passed,
                "supervised_unused_predictor_passed": supervised_unused_predictor_passed,
                "supervised_choice": sup_summary,
            }

    smallest_passing: dict[str, int | None] = {}
    for width in WIDTHS:
        passing = [
            b for b in BUDGETS
            if cells[_cell_name(width, b)]["valid"] and cells[_cell_name(width, b)]["jepa_passed"]
        ]
        smallest_passing[str(width)] = min(passing) if passing else None

    valid_all = len(all_errors) == 0
    scaling_candidate = bool(
        valid_all
        and cells["w256_n32"]["jepa_passed"]
        and not cells["w112_n32"]["jepa_passed"]
        and cells["w256_n128"]["jepa_passed"]
    )
    compression_candidate = bool(
        valid_all
        and cells["w38_n32"]["jepa_passed"]
        and cells["w38_n128"]["jepa_passed"]
    )

    return {
        "root": str(root),
        "valid": valid_all,
        "errors": all_errors,
        "grid": {
            "widths": list(WIDTHS),
            "budgets": list(BUDGETS),
            "model_seeds": list(MODEL_SEEDS),
            "train_seed_start": TRAIN_SEED_START,
            "test_seeds": [TEST_SEED_START, TEST_SEED_END],
        },
        "cells": cells,
        "decisions": {
            "smallest_passing_budget": smallest_passing,
            "scaling_candidate": scaling_candidate,
            "compression_candidate": compression_candidate,
            "requires_two_devices": True,
            "notes": [
                "Single-root score only: scaling/compression claims require confirmation on both devices.",
                "No claim that both previews are required (#112 shortcut) or of autonomous approach.",
                "Supervised choice metrics are reported separately from JEPA gates.",
            ],
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Score J650 scaling grid.")
    parser.add_argument("--root", type=Path, required=True, help="Root containing w{width}_n{N}/{fit,eval}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = score_root(args.root)
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

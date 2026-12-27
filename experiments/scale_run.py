"""Scale and sample-efficiency runner for action-conditioned JEPA (J649).

Runs a single cell (one width, one distinct-world budget, one stage) using
existing ``experiments.predictive_fit.run_fit`` and
``experiments.predictive_eval.evaluate_fit`` with ``experiments.mixed_world``.

Usage:
    python -m experiments.scale_run --root ROOT --width W --worlds N --stage fit|eval
"""
from __future__ import annotations

import argparse
import importlib
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import jax

WIDTHS: tuple[int, ...] = (38, 112, 256)
WORLDS: tuple[int, ...] = (32, 128)
STAGES: tuple[str, ...] = ("fit", "eval")

ARMS: tuple[str, ...] = ("jepa", "supervised")
SEEDS: tuple[int, ...] = (11, 12, 13)
STEPS: int = 1500
BATCH_SIZE: int = 128
LR: float = 0.001
PRECISION: str = "highest"

TRAIN_SEED_START: int = 649000
TEST_SEEDS: tuple[int, ...] = tuple(range(650000, 650032))


def _get_mixed_world():
    return importlib.import_module("experiments.mixed_world")


def _get_predictive_fit():
    return importlib.import_module("experiments.predictive_fit")


def _get_predictive_eval():
    return importlib.import_module("experiments.predictive_eval")


def cell_dir(root: str | Path, width: int, worlds: int) -> Path:
    """Return output directory ``ROOT/w{width}_n{worlds}`` for one cell."""
    return Path(root) / f"w{width}_n{worlds}"


def validate_config(width: int, worlds: int, stage: str) -> tuple[int, int]:
    """Validate cell parameters and enforce disjoint train/test seed grids."""
    if width not in WIDTHS:
        raise ValueError(f"Unsupported width {width}; expected one of {WIDTHS}")
    if worlds not in WORLDS:
        raise ValueError(f"Unsupported worlds budget {worlds}; expected one of {WORLDS}")
    if stage not in STAGES:
        raise ValueError(f"Unsupported stage {stage!r}; expected one of {STAGES}")

    train_seed_start = TRAIN_SEED_START
    train_seed_end = TRAIN_SEED_START + worlds - 1
    train_set = set(range(train_seed_start, train_seed_end + 1))
    test_set = set(TEST_SEEDS)
    if train_set & test_set:
        raise ValueError(
            f"Train seeds {train_seed_start}..{train_seed_end} overlap test seeds "
            f"{TEST_SEEDS[0]}..{TEST_SEEDS[-1]}"
        )
    return train_seed_start, train_seed_end


def _ensure_finite(value: Any, path: str = "metrics") -> None:
    """Recursively verify that all floating-point metrics are finite."""
    if isinstance(value, bool):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise FloatingPointError(f"Non-finite metric at {path}: {value}")
        return
    if isinstance(value, Mapping):
        for k, v in value.items():
            _ensure_finite(v, f"{path}.{k}")
        return
    if isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            _ensure_finite(item, f"{path}[{idx}]")


def run_cell(
    root: str | Path,
    *,
    width: int,
    worlds: int,
    stage: str,
    predictive_fit=None,
    predictive_eval=None,
    world=None,
) -> dict[str, Any]:
    """Run one stage (``fit`` or ``eval``) for a single ``(width, worlds)`` cell."""
    train_seed_start, train_seed_end = validate_config(width, worlds, stage)
    jax.config.update("jax_default_matmul_precision", PRECISION)

    out_root = cell_dir(root, width, worlds)
    fit_dir = out_root / "fit"
    eval_dir = out_root / "eval"

    if world is None:
        world = _get_mixed_world()

    if stage == "fit":
        if fit_dir.exists():
            raise FileExistsError(f"Refusing to overwrite existing fit directory: {fit_dir}")
        if predictive_fit is None:
            predictive_fit = _get_predictive_fit()
        result = predictive_fit.run_fit(
            fit_dir,
            width=width,
            seeds=SEEDS,
            arms=ARMS,
            steps=STEPS,
            batch_size=BATCH_SIZE,
            lr=LR,
            train_seed_start=train_seed_start,
            train_seed_end=train_seed_end,
            world=world,
        )
        _ensure_finite(result, "fit_metrics")
        return result

    if eval_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing eval directory: {eval_dir}")
    if predictive_eval is None:
        predictive_eval = _get_predictive_eval()
    result = predictive_eval.evaluate_fit(
        fit_dir,
        eval_dir,
        arms=ARMS,
        model_seeds=SEEDS,
        test_seeds=TEST_SEEDS,
        world=world,
    )
    _ensure_finite(result, "eval_scores")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run one JEPA scale/sample-efficiency cell (J649)."
    )
    parser.add_argument("--root", required=True, help="Root output directory")
    parser.add_argument("--width", type=int, required=True, choices=WIDTHS, help="Recurrent width")
    parser.add_argument("--worlds", type=int, required=True, choices=WORLDS, help="Distinct training worlds")
    parser.add_argument("--stage", required=True, choices=STAGES, help="Stage to execute: fit or eval")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    run_cell(
        args.root,
        width=args.width,
        worlds=args.worlds,
        stage=args.stage,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

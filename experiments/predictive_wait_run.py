"""Recurrent stability runner under active waits (J664).

Reuses ``experiments.scale_run`` for training on ``wait_world.make_world("train")``
with J649 ``w38_n128`` settings, and ``experiments.predictive_eval.evaluate_fit``
for paired evaluation of both ``augmented`` and ``original`` fits across
``("base", "repeat", "varied")`` conditions on fresh seeds ``664000..664031``.

Usage:
    python -m experiments.predictive_wait_run --root NEW_ROOT --grid J649_ROOT --stage fit|eval
"""
from __future__ import annotations

import argparse
import importlib
from pathlib import Path
from typing import Any, Sequence

import jax

WIDTH: int = 38
WORLDS: int = 128
STAGES: tuple[str, ...] = ("fit", "eval")
CONDITIONS: tuple[str, ...] = ("base", "repeat", "varied")
SOURCES: tuple[str, ...] = ("augmented", "original")

ARMS: tuple[str, ...] = ("jepa", "supervised")
SEEDS: tuple[int, ...] = (11, 12, 13)
PRECISION: str = "highest"

TRAIN_SEED_START: int = 649000
TRAIN_SEED_END: int = TRAIN_SEED_START + WORLDS - 1
TEST_SEEDS: tuple[int, ...] = tuple(range(664000, 664032))


def _get_scale_run():
    return importlib.import_module("experiments.scale_run")


def _get_wait_world():
    return importlib.import_module("experiments.wait_world")


def _get_predictive_eval():
    return importlib.import_module("experiments.predictive_eval")


def validate_config(stage: str) -> None:
    """Validate stage and enforce disjoint train/test seed grids."""
    if stage not in STAGES:
        raise ValueError(f"Unsupported stage {stage!r}; expected one of {STAGES}")
    train_set = set(range(TRAIN_SEED_START, TRAIN_SEED_END + 1))
    test_set = set(TEST_SEEDS)
    if train_set & test_set:
        raise ValueError(
            f"Train seeds {TRAIN_SEED_START}..{TRAIN_SEED_END} overlap test seeds "
            f"{TEST_SEEDS[0]}..{TEST_SEEDS[-1]}"
        )


def run_wait(
    root: str | Path,
    grid: str | Path,
    *,
    stage: str,
    scale_run=None,
    wait_world=None,
    predictive_eval=None,
) -> dict[str, Any]:
    """Run one stage (``fit`` or ``eval``) for J664 active-wait stability."""
    validate_config(stage)
    jax.config.update("jax_default_matmul_precision", PRECISION)

    out_root = Path(root)
    grid_root = Path(grid)

    if scale_run is None:
        scale_run = _get_scale_run()
    if wait_world is None:
        wait_world = _get_wait_world()

    aug_root = out_root / "augmented"
    aug_fit_dir = scale_run.cell_dir(aug_root, WIDTH, WORLDS) / "fit"
    orig_fit_dir = scale_run.cell_dir(grid_root, WIDTH, WORLDS) / "fit"

    if stage == "fit":
        if aug_fit_dir.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing fit directory: {aug_fit_dir}"
            )
        train_world = wait_world.make_world("train")
        return scale_run.run_cell(
            aug_root,
            width=WIDTH,
            worlds=WORLDS,
            stage="fit",
            world=train_world,
        )

    if predictive_eval is None:
        predictive_eval = _get_predictive_eval()

    fit_dirs = {
        "augmented": aug_fit_dir,
        "original": orig_fit_dir,
    }

    for source in SOURCES:
        for condition in CONDITIONS:
            out_dir = out_root / source / condition
            if out_dir.exists():
                raise FileExistsError(
                    f"Refusing to overwrite existing eval directory: {out_dir}"
                )

    results: dict[str, dict[str, Any]] = {}
    for source in SOURCES:
        src_results: dict[str, Any] = {}
        fit_dir = fit_dirs[source]
        for condition in CONDITIONS:
            world = wait_world.make_world(condition)
            out_dir = out_root / source / condition
            src_results[condition] = predictive_eval.evaluate_fit(
                fit_dir,
                out_dir,
                arms=ARMS,
                model_seeds=SEEDS,
                test_seeds=TEST_SEEDS,
                world=world,
            )
        results[source] = src_results
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run active-wait recurrent stability experiment (J664)."
    )
    parser.add_argument("--root", required=True, help="New root output directory")
    parser.add_argument("--grid", required=True, help="Existing J649 root directory")
    parser.add_argument(
        "--stage", required=True, choices=STAGES, help="Stage to execute: fit or eval"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    run_wait(
        args.root,
        args.grid,
        stage=args.stage,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

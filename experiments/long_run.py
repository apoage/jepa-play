"""Run J659 long-run evaluation on frozen J649 n128 fits.

Evaluates widths 38, 112, and 256 (seeds 11..13, both arms) from
``J649_ROOT/w{width}_n128/fit`` on held-out worlds ``658000..658031``
(layouts 0, 1; base delays 1, 3) under both ``base`` (``experiments.mixed_world``)
and ``extended`` (``experiments.long_world``) conditions.

Usage:
    python -m experiments.long_run --grid J649_ROOT --root NEW_ROOT
"""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path
from typing import Any

from experiments import predictive_eval

WIDTHS = (38, 112, 256)
ARMS = ("jepa", "supervised")
MODEL_SEEDS = (11, 12, 13)
TEST_SEEDS = tuple(range(658000, 658032))
DELAYS = (1, 3)
LAYOUTS = (0, 1)
CONDITIONS = (
    ("base", "experiments.mixed_world"),
    ("extended", "experiments.long_world"),
)


def _load_world(module_name: str) -> Any:
    return importlib.import_module(module_name)


def run_grid(grid: Path, root: Path) -> dict[str, dict[str, Any]]:
    """Evaluate every frozen width under both base and extended conditions."""
    if root.exists():
        raise FileExistsError(f"Output root already exists: {root}")

    results: dict[str, dict[str, Any]] = {}
    for width in WIDTHS:
        fit_dir = grid / f"w{width}_n128" / "fit"
        width_res: dict[str, Any] = {}
        for cond, module_name in CONDITIONS:
            world = _load_world(module_name)
            out_dir = root / f"w{width}" / cond
            width_res[cond] = predictive_eval.evaluate_fit(
                fit_dir,
                out_dir,
                arms=ARMS,
                model_seeds=MODEL_SEEDS,
                test_seeds=TEST_SEEDS,
                delays=DELAYS,
                layouts=LAYOUTS,
                world=world,
            )
        results[f"w{width}"] = width_res
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=Path, required=True, help="J649 grid root directory")
    parser.add_argument("--root", type=Path, required=True, help="New output root directory")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_grid(args.grid, args.root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

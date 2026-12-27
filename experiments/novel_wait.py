"""Novel-wait evaluation dataset and suite runner (J668).

Extends ``experiments.mixed_world.build`` by appending eight independent
active unit vectors (via ``experiments.branch_env._unit_vec``) to ``delay == 3``
rows using a fresh ``numpy.random.default_rng(10_000_000 + world_seed)`` per row,
while leaving ``delay == 1`` rows masked-padded. Labels, future leaves, goals,
and metadata are preserved unchanged.

Usage:
    python -m experiments.novel_wait \\
        --grid J649_ROOT --augmented J663_ROOT/augmented --root NEW_ROOT
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Sequence

import numpy as np

from experiments import mixed_world, predictive_eval
from experiments.branch_env import _unit_vec

NOVEL_EXTRA_STEPS: int = 8
NOVEL_RNG_OFFSET: int = 10_000_000

TEST_SEEDS: tuple[int, ...] = tuple(range(668000, 668032))
TEST_DELAYS: tuple[int, ...] = (1, 3)
TEST_LAYOUTS: tuple[int, ...] = (0, 1)
MODEL_SEEDS: tuple[int, ...] = (11, 12, 13)


def build(
    seeds: Sequence[int],
    delays: Sequence[int],
    layouts: Sequence[int],
) -> Dict[str, np.ndarray]:
    """Build the novel-wait predictive dataset compatible with ``mixed_world.build``.

    For ``delay == 3`` rows, appends ``NOVEL_EXTRA_STEPS`` (8) independent unit
    vectors drawn from ``np.random.default_rng(10_000_000 + world_seed)`` fresh
    per row (identical across layout and order) with ``mask = True``.
    For other delays (e.g. ``delay == 1``), the appended positions are zeroed
    with ``mask = False``.
    """
    base = mixed_world.build(seeds, delays, layouts)
    base_x = np.asarray(base["x"], dtype=np.float32)
    base_mask = np.asarray(base["mask"], dtype=bool)
    n, seq_len, vec_dim = base_x.shape

    x = np.zeros((n, seq_len + NOVEL_EXTRA_STEPS, vec_dim), dtype=np.float32)
    mask = np.zeros((n, seq_len + NOVEL_EXTRA_STEPS), dtype=bool)
    x[:, :seq_len, :] = base_x
    mask[:, :seq_len] = base_mask

    seed_arr = np.asarray(base["seed"], dtype=np.int32)
    delay_arr = np.asarray(base["delay"], dtype=np.int32)

    for i in range(n):
        if int(delay_arr[i]) == 3:
            rng = np.random.default_rng(NOVEL_RNG_OFFSET + int(seed_arr[i]))
            for t in range(NOVEL_EXTRA_STEPS):
                x[i, seq_len + t] = _unit_vec(rng, dim=vec_dim)
                mask[i, seq_len + t] = True

    return {
        "x": x,
        "mask": mask,
        "future": np.asarray(base["future"], dtype=np.float32).copy(),
        "goals": np.asarray(base["goals"], dtype=np.float32).copy(),
        "labels": np.asarray(base["labels"], dtype=np.int32).copy(),
        "seed": seed_arr.copy(),
        "delay": delay_arr.copy(),
        "layout": np.asarray(base["layout"], dtype=np.int32).copy(),
        "order": np.asarray(base["order"], dtype=np.int32).copy(),
    }


def run_suite(
    grid_root: Path,
    augmented_root: Path,
    out_root: Path,
    *,
    test_seeds: tuple[int, ...] = TEST_SEEDS,
    delays: tuple[int, ...] = TEST_DELAYS,
    layouts: tuple[int, ...] = TEST_LAYOUTS,
    model_seeds: tuple[int, ...] = MODEL_SEEDS,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Run ``predictive_eval.evaluate_fit`` for small, large, and augmented on base and novel."""
    if out_root.exists():
        raise FileExistsError(f"Output root already exists: {out_root}")
    out_root.mkdir(parents=True, exist_ok=False)

    sources: tuple[tuple[str, Path], ...] = (
        ("small", grid_root / "w38_n128" / "fit"),
        ("large", grid_root / "w112_n128" / "fit"),
        ("augmented", augmented_root / "w38_n128" / "fit"),
    )
    novel_mod = sys.modules[__name__]
    conditions: tuple[tuple[str, Any], ...] = (
        ("base", mixed_world),
        ("novel", novel_mod),
    )

    all_results: dict[str, dict[str, dict[str, Any]]] = {}
    for source_name, fit_dir in sources:
        source_res: dict[str, dict[str, Any]] = {}
        for cond_name, world_mod in conditions:
            cond_out = out_root / source_name / cond_name
            source_res[cond_name] = predictive_eval.evaluate_fit(
                fit_dir,
                cond_out,
                model_seeds=model_seeds,
                test_seeds=test_seeds,
                delays=delays,
                layouts=layouts,
                world=world_mod,
            )
        all_results[source_name] = source_res
    return all_results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate frozen checkpoints on base and novel-wait datasets (J668)."
    )
    parser.add_argument(
        "--grid",
        type=Path,
        required=True,
        help="J649_ROOT containing w38_n128/fit and w112_n128/fit",
    )
    parser.add_argument(
        "--augmented",
        type=Path,
        required=True,
        help="J663_ROOT/augmented containing w38_n128/fit",
    )
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="NEW_ROOT output directory (must not exist)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_suite(args.grid, args.augmented, args.root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

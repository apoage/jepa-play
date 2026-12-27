"""Compact width-38 raw-outcome JEPA predictor with short active waits (J674).

Trains paired ``plain`` and ``augmented`` JEPA-only width-38 models on J598 raw
``predictive_world`` defaults (canonical layout 0, delays 1 and 2, seeds
598000..598511, 1500 steps, Adam 0.001, batch size 128, FP32 highest).

The ``augmented`` variant applies the same active-wait transform as J663
(``experiments.wait_world``): on ``layout == 0`` and ``delay == 2`` only,
append 2 active copies of the final neutral vector; ``delay == 1`` and other
rows are zero-padded and masked ``False``.

Writes outputs to ``OUT/{plain,augmented}/jepa/{seed}.npz`` and
``OUT/{plain,augmented}/metrics.json`` via ``experiments.predictive_fit.run_fit``.

Usage:
    python -m experiments.compact_raw --out NEW_DIR
"""
from __future__ import annotations

import argparse
import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Sequence

import numpy as np

VARIANTS: tuple[str, ...] = ("plain", "augmented")
ARMS: tuple[str, ...] = ("jepa",)
DEFAULT_WIDTH: int = 38
DEFAULT_SEEDS: tuple[int, ...] = (11, 12, 13)
DEFAULT_STEPS: int = 1500
DEFAULT_BATCH_SIZE: int = 128
DEFAULT_LR: float = 0.001
DEFAULT_EMA_DECAY: float = 0.99
DEFAULT_TRAIN_SEED_START: int = 598000
DEFAULT_TRAIN_SEED_END: int = 598511
DEFAULT_TRAIN_DELAYS: tuple[int, ...] = (1, 2)
DEFAULT_TRAIN_LAYOUTS: tuple[int, ...] = (0,)
TRAIN_APPEND_STEPS: int = 2


def _get_predictive_world():
    return importlib.import_module("experiments.predictive_world")


def _get_predictive_fit():
    return importlib.import_module("experiments.predictive_fit")


def _parse_int_list(raw: str) -> tuple[int, ...]:
    items = [part.strip() for part in raw.split(",") if part.strip()]
    if not items:
        raise ValueError(f"Expected non-empty comma-separated int list, got {raw!r}")
    return tuple(int(item) for item in items)


def _augment_raw_sequences(
    x_base: np.ndarray,
    mask_base: np.ndarray,
    delay: np.ndarray,
    layout: np.ndarray,
    variant: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return newly allocated ``(x, mask)`` for ``variant`` without mutating inputs."""
    if variant == "plain":
        return x_base.copy(), mask_base.copy()
    if variant != "augmented":
        raise ValueError(f"Unknown variant {variant!r}; expected one of {VARIANTS}")

    n, seq_len, vec_dim = x_base.shape
    out_len = seq_len + TRAIN_APPEND_STEPS
    x_out = np.zeros((n, out_len, vec_dim), dtype=x_base.dtype)
    mask_out = np.zeros((n, out_len), dtype=bool)
    x_out[:, :seq_len, :] = x_base
    mask_out[:, :seq_len] = mask_base

    for i in range(n):
        active_len = int(np.sum(mask_base[i]))
        if active_len == 0:
            continue
        if int(layout[i]) != 0 or int(delay[i]) != 2:
            continue
        final_vec = x_base[i, active_len - 1]
        for k in range(TRAIN_APPEND_STEPS):
            x_out[i, active_len + k] = final_vec
            mask_out[i, active_len + k] = True

    return x_out, mask_out


@dataclass(frozen=True)
class RawWaitWorld:
    """World adapter wrapping ``predictive_world.build`` with raw wait transform."""

    variant: str
    base_world: Any = None

    def build(
        self,
        seeds: Sequence[int],
        delays: Sequence[int],
        layouts: Sequence[int],
    ) -> Dict[str, np.ndarray]:
        """Build raw dataset for ``variant`` without mutating base output."""
        bw = self.base_world if self.base_world is not None else _get_predictive_world()
        base = bw.build(seeds, delays, layouts)
        x_out, mask_out = _augment_raw_sequences(
            base["x"],
            base["mask"],
            base["delay"],
            base["layout"],
            self.variant,
        )
        return {
            "x": x_out,
            "mask": mask_out,
            "future": base["future"].copy(),
            "goals": base["goals"].copy(),
            "labels": base["labels"].copy(),
            "seed": base["seed"].copy(),
            "delay": base["delay"].copy(),
            "layout": base["layout"].copy(),
            "order": base["order"].copy(),
        }


def make_world(variant: str, *, base_world: Any = None) -> RawWaitWorld:
    """Create a ``RawWaitWorld`` for ``'plain'`` or ``'augmented'``."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; expected one of {VARIANTS}")
    return RawWaitWorld(variant=variant, base_world=base_world)


def _refuse_overwrite(out_dir: Path) -> None:
    if out_dir.exists():
        if out_dir.is_file():
            raise FileExistsError(f"Output path exists and is a file: {out_dir}")
        if any(out_dir.iterdir()):
            raise FileExistsError(f"Output directory exists and is not empty: {out_dir}")


def run_compact_raw(
    out_dir: str | Path,
    *,
    width: int = DEFAULT_WIDTH,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    steps: int = DEFAULT_STEPS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    ema_decay: float = DEFAULT_EMA_DECAY,
    train_seed_start: int = DEFAULT_TRAIN_SEED_START,
    train_seed_end: int = DEFAULT_TRAIN_SEED_END,
    train_delays: Sequence[int] = DEFAULT_TRAIN_DELAYS,
    train_layouts: Sequence[int] = DEFAULT_TRAIN_LAYOUTS,
    predictive=None,
    world=None,
    predictive_fit=None,
) -> dict[str, Any]:
    """Fit paired ``plain`` and ``augmented`` width-38 raw JEPA models."""
    out_path = Path(out_dir)
    _refuse_overwrite(out_path)
    for variant in VARIANTS:
        v_dir = out_path / variant
        if v_dir.exists():
            raise FileExistsError(f"Refusing to overwrite existing variant directory: {v_dir}")

    if predictive_fit is None:
        predictive_fit = _get_predictive_fit()

    results: dict[str, Any] = {}
    for variant in VARIANTS:
        variant_world = make_world(variant, base_world=world)
        results[variant] = predictive_fit.run_fit(
            out_dir=out_path / variant,
            width=width,
            seeds=seeds,
            arms=ARMS,
            steps=steps,
            batch_size=batch_size,
            lr=lr,
            ema_decay=ema_decay,
            train_seed_start=train_seed_start,
            train_seed_end=train_seed_end,
            train_delays=train_delays,
            train_layouts=train_layouts,
            predictive=predictive,
            world=variant_world,
        )

    plain_m = results["plain"]
    aug_m = results["augmented"]
    if plain_m["n_train"] != aug_m["n_train"]:
        raise AssertionError(
            f"n_train mismatch: plain={plain_m['n_train']} augmented={aug_m['n_train']}"
        )
    if plain_m["batch_hashes"] != aug_m["batch_hashes"]:
        raise AssertionError(
            f"batch_hashes mismatch: plain={plain_m['batch_hashes']} "
            f"augmented={aug_m['batch_hashes']}"
        )

    return {
        "plain": plain_m,
        "augmented": aug_m,
        "n_train_match": True,
        "batch_hashes_match": True,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fit paired plain and augmented width-38 raw JEPA predictors (J674)."
    )
    parser.add_argument("--out", required=True, help="New output directory")
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH, help="Model width (default: 38)")
    parser.add_argument(
        "--seeds",
        type=str,
        default=",".join(str(s) for s in DEFAULT_SEEDS),
        help="Comma-separated training seeds (default: 11,12,13)",
    )
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS, help="Optimizer steps per seed")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Minibatch size")
    parser.add_argument("--lr", type=float, default=DEFAULT_LR, help="Adam learning rate")
    parser.add_argument("--ema-decay", type=float, default=DEFAULT_EMA_DECAY, help="EMA target decay")
    parser.add_argument("--train-seed-start", type=int, default=DEFAULT_TRAIN_SEED_START)
    parser.add_argument("--train-seed-end", type=int, default=DEFAULT_TRAIN_SEED_END)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    run_compact_raw(
        out_dir=args.out,
        width=args.width,
        seeds=_parse_int_list(args.seeds),
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        ema_decay=args.ema_decay,
        train_seed_start=args.train_seed_start,
        train_seed_end=args.train_seed_end,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

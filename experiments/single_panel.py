"""J747-single-panel: Compare dual, mixed, and pulse controllers on one panel.

Evaluates three frozen checkpoints loaded via ``experiments.checkpoint_panel``:
  - ``dual``: ``model="dual"``, register ``INPUT/gate.npz``
  - ``mixed``: ``model="register"``, register ``FIT/mixed.npz``
  - ``pulse``: ``model="register"``, register ``FIT/pulse.npz``

For each model, runs:
  1. ``revision_memory.episodes`` with all five (schedule, relation) conditions:
     pulse/retain, pulse/revise, erased/revise, sustained/retain, sustained/revise.
     Writes ``OUT/{dual,mixed,pulse}/rows.jsonl`` preserving ``schedule`` and ``relation``.
  2. ``checkpoint_panel.run_panel`` on the exact same frozen ``params`` into
     ``OUT/{dual,mixed,pulse}/panel/``.

Checks ``checkpoint_panel.numeric_tree_digest(params)`` before and after both
evaluations and raises ``RuntimeError`` if frozen weights change. Refuses to
overwrite an existing output directory. Does not score results.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

import jax

from experiments import checkpoint_panel as panel
from experiments import revision_memory

DEFAULT_NAME: str = "rotated_2902"
DEFAULT_SEEDS: Tuple[int, ...] = (11,)

CONDITIONS: Tuple[Tuple[str, str], ...] = (
    ("pulse", "retain"),
    ("pulse", "revise"),
    ("erased", "revise"),
    ("sustained", "retain"),
    ("sustained", "revise"),
)

ARMS: Tuple[Tuple[str, str, str, str], ...] = (
    ("dual", "dual", "input", "gate.npz"),
    ("mixed", "register", "fit", "mixed.npz"),
    ("pulse", "register", "fit", "pulse.npz"),
)


def _model_namespace(
    input_dir: Path,
    fit_dir: Path,
    model: str,
    source: str,
    gate_file: str,
    name: str,
) -> argparse.Namespace:
    register_path = (input_dir if source == "input" else fit_dir) / gate_file
    return argparse.Namespace(
        model=model,
        checkpoint=None,
        base=input_dir / "base",
        predictive=input_dir / "pred",
        fit=input_dir / "read",
        compact=input_dir / "compact",
        trained=input_dir / "trained",
        register=register_path,
        router=None,
        name=name,
    )


def run_single_panel(
    input_dir: Path | str,
    fit_dir: Path | str,
    out_dir: Path | str,
    *,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    name: str = DEFAULT_NAME,
    conditions: Tuple[Tuple[str, str], ...] = CONDITIONS,
) -> Dict[str, Dict[str, Any]]:
    """Run all three arms (dual, mixed, pulse) into a new output directory."""
    in_path = Path(input_dir)
    fit_path = Path(fit_dir)
    out_path = Path(out_dir)

    out_path.mkdir(parents=True, exist_ok=False)

    seed_list = [int(s) for s in seeds]
    if not seed_list or len(set(seed_list)) != len(seed_list):
        raise ValueError("seeds must be non-empty and unique")

    results: Dict[str, Dict[str, Any]] = {}
    for arm_name, model_type, source, gate_file in ARMS:
        ns = _model_namespace(in_path, fit_path, model_type, source, gate_file, name)
        params, step, label = panel._load_model(ns)
        digest_before = panel.numeric_tree_digest(params)

        arm_dir = out_path / arm_name
        arm_dir.mkdir(parents=True, exist_ok=False)
        rows_path = arm_dir / "rows.jsonl"
        panel_dir = arm_dir / "panel"

        row_count = 0
        with jax.default_matmul_precision("highest"), rows_path.open(
            "x", encoding="utf-8"
        ) as fh:
            for row in revision_memory.episodes(
                params, step, label, seed_list, conditions=conditions
            ):
                if "schedule" not in row or "relation" not in row:
                    raise ValueError("Episode row missing schedule or relation")
                fh.write(json.dumps(row) + "\n")
                row_count += 1

        panel_summary = panel.run_panel(
            params,
            step,
            model=model_type,
            checkpoint_label=label,
            out_dir=panel_dir,
            seeds=seed_list,
        )

        digest_after = panel.numeric_tree_digest(params)
        if digest_after != digest_before:
            raise RuntimeError(
                f"Frozen weights changed for arm {arm_name!r}: "
                f"{digest_before} != {digest_after}"
            )

        results[arm_name] = {
            "model": model_type,
            "label": label,
            "digest": digest_before,
            "rows": row_count,
            "rows_path": str(rows_path),
            "panel_dir": str(panel_dir),
            "panel_summary": panel_summary,
        }

    return results


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.single_panel",
        description="Run dual, mixed, and pulse checkpoints on revision_memory + checkpoint_panel.",
    )
    parser.add_argument("input", type=Path, help="Input directory (base, pred, read, compact, trained, gate.npz).")
    parser.add_argument("fit", type=Path, help="Fit directory (mixed.npz, pulse.npz).")
    parser.add_argument("out", type=Path, help="New output directory.")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_SEEDS),
        help="Explicit integer seeds (default: 11).",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=DEFAULT_NAME,
        help=f"Checkpoint policy name (default: {DEFAULT_NAME}).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    run_single_panel(
        args.input,
        args.fit,
        args.out,
        seeds=args.seeds,
        name=args.name,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

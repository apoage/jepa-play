"""J678-breadth-fit: Matched-budget narrow vs wide supervised fine-tuning.

Replaces the J598 predictor+EMA in each J621 visibility policy bundle with the
J674 compact width-38 ``augmented`` predictor+EMA BEFORE fine-tuning via
``compact_live.swap_predictor_bundle``.

Trains two matched-budget conditions per policy (``rotated_2901``,
``rotated_2902``, ``rotated_2903``) using ``timing_fit.train_policy``:
  - ``narrow``: seeds ``640000..640031`` (32 seeds) x 8 epochs
  - ``wide``:   seeds ``640000..640127`` (128 seeds) x 2 epochs

Writes ``OUT/{narrow,wide}/<name>.npz`` in J641 format (``base`` keys plus
``read_map``, FP32/non-object dtypes) and ``OUT/metrics.json`` with budget
verification.

All sibling ``experiments.*`` imports are lazy for mock testing.

CLI:
    python -m experiments.breadth_fit \\
        --base DIR --predictive DIR --fit DIR --compact J674_OUT --out NEW_DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

EXPERIMENT_ID: str = "J678-breadth-fit"
FAMILY: str = "visibility"
COMPACT_SOURCE: str = "augmented"
CONDITIONS: Tuple[str, ...] = ("narrow", "wide")

EXPECTED_POLICIES: Tuple[str, ...] = (
    "rotated_2901",
    "rotated_2902",
    "rotated_2903",
)
NARROW_SEEDS: Tuple[int, ...] = tuple(range(640000, 640032))
WIDE_SEEDS: Tuple[int, ...] = tuple(range(640000, 640128))
NARROW_EPOCHS: int = 8
WIDE_EPOCHS: int = 2
BATCH_SIZE: int = 64
LEARNING_RATE: float = 3e-4
COMPACT_STATE_SIZE: int = 71


def _get_timing_fit() -> Any:
    from experiments import timing_fit

    return timing_fit


def _get_timing_batch() -> Any:
    from experiments import timing_batch

    return timing_batch


def _get_joint_goal_memory() -> Any:
    from experiments import joint_goal_memory

    return joint_goal_memory


def _get_compact_live() -> Any:
    from experiments import compact_live

    return compact_live


def _get_predictive_eval() -> Any:
    from experiments import predictive_eval

    return predictive_eval


def _refuse_overwrite(out_dir: Path) -> None:
    if out_dir.exists():
        if out_dir.is_file():
            raise FileExistsError(f"Output path exists and is a file: {out_dir}")
        if any(out_dir.iterdir()):
            raise FileExistsError(
                f"Output directory exists and is not empty: {out_dir}"
            )


def _load_compact_bundle(
    base_dir: Path | str,
    predictive_dir: Path | str,
    fit_dir: Path | str,
    compact_dir: Path | str,
    name: str,
    *,
    compact_source: str = COMPACT_SOURCE,
    expected_h0_size: int = COMPACT_STATE_SIZE,
) -> Tuple[Dict[str, Any], int]:
    """Load J621 visibility bundle and swap in the J674 compact predictor+EMA."""
    jgm = _get_joint_goal_memory()
    cl = _get_compact_live()
    pe = _get_predictive_eval()

    orig = jgm.load_policy(base_dir, predictive_dir, fit_dir, FAMILY, name)
    pred_seed = int(cl.POLICY_TO_PREDICTIVE_SEED[name])
    ckpt_path = Path(compact_dir) / compact_source / "jepa" / f"{pred_seed}.npz"
    params, target = pe.load_checkpoint(ckpt_path)
    swapped = cl.swap_predictor_bundle(
        orig,
        params,
        target,
        name=name,
        expected_h0_size=expected_h0_size,
    )
    h0_size = int(swapped["h0"].shape[0])
    if h0_size != expected_h0_size:
        raise ValueError(
            f"Expected compact h0 size {expected_h0_size} for {name!r}, got {h0_size}"
        )
    return swapped, h0_size


def run_breadth_fit(
    base_dir: Path | str,
    predictive_dir: Path | str,
    fit_dir: Path | str,
    compact_dir: Path | str,
    *,
    out_dir: Path | str,
    expected_names: Sequence[str] = EXPECTED_POLICIES,
    narrow_seeds: Sequence[int] = NARROW_SEEDS,
    wide_seeds: Sequence[int] = WIDE_SEEDS,
    narrow_epochs: int = NARROW_EPOCHS,
    wide_epochs: int = WIDE_EPOCHS,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
    compact_source: str = COMPACT_SOURCE,
    expected_h0_size: int = COMPACT_STATE_SIZE,
) -> Dict[str, Any]:
    """Run J678 matched-budget narrow vs wide fine-tuning for all policies."""
    out_path = Path(out_dir)
    _refuse_overwrite(out_path)

    tf = _get_timing_fit()
    tb = _get_timing_batch()

    condition_specs = {
        "narrow": {"seeds": tuple(int(s) for s in narrow_seeds), "epochs": int(narrow_epochs)},
        "wide": {"seeds": tuple(int(s) for s in wide_seeds), "epochs": int(wide_epochs)},
    }
    batches = {cond: tb.build(seeds=spec["seeds"]) for cond, spec in condition_specs.items()}

    out_path.mkdir(parents=True, exist_ok=True)
    for cond in CONDITIONS:
        (out_path / cond).mkdir(parents=True, exist_ok=True)

    policies_summary: Dict[str, Dict[str, Any]] = {cond: {} for cond in CONDITIONS}
    saved_paths: Dict[str, Dict[str, str]] = {cond: {} for cond in CONDITIONS}
    compact_h0_sizes: Dict[str, int] = {}
    budgets_matched: Dict[str, bool] = {}

    for name in expected_names:
        name_str = str(name)
        fit_seed = tf._fit_seed_from_name(name_str)
        bundle, h0_size = _load_compact_bundle(
            base_dir,
            predictive_dir,
            fit_dir,
            compact_dir,
            name_str,
            compact_source=compact_source,
            expected_h0_size=expected_h0_size,
        )
        compact_h0_sizes[name_str] = h0_size

        for cond in CONDITIONS:
            spec = condition_specs[cond]
            trained_base, trained_rm, metrics = tf.train_policy(
                bundle,
                batches[cond],
                fit_seed=fit_seed,
                epochs=spec["epochs"],
                batch_size=batch_size,
                learning_rate=learning_rate,
            )
            metrics["compact_source"] = compact_source
            metrics["compact_h0_size"] = h0_size
            metrics["n_seeds"] = len(spec["seeds"])
            npz_path = out_path / cond / f"{name_str}.npz"
            tf._save_policy_npz(npz_path, trained_base, trained_rm)
            policies_summary[cond][name_str] = metrics
            saved_paths[cond][name_str] = str(npz_path)

        narrow_steps = int(policies_summary["narrow"][name_str]["total_steps"])
        wide_steps = int(policies_summary["wide"][name_str]["total_steps"])
        matched = narrow_steps == wide_steps
        budgets_matched[name_str] = matched
        if not matched:
            raise ValueError(
                f"Unmatched update budget for {name_str!r}: "
                f"narrow={narrow_steps} steps vs wide={wide_steps} steps"
            )

    summary: Dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "family": FAMILY,
        "compact_source": compact_source,
        "expected_h0_size": int(expected_h0_size),
        "compact_h0_sizes": compact_h0_sizes,
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "conditions": {
            cond: {
                "n_seeds": len(spec["seeds"]),
                "seed_start": int(spec["seeds"][0]) if spec["seeds"] else None,
                "seed_end": int(spec["seeds"][-1]) if spec["seeds"] else None,
                "epochs": int(spec["epochs"]),
            }
            for cond, spec in condition_specs.items()
        },
        "budgets_matched": budgets_matched,
        "all_budgets_matched": all(budgets_matched.values()),
        "policies": policies_summary,
        "paths": saved_paths,
    }
    metrics_path = out_path / "metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.breadth_fit",
        description=f"{EXPERIMENT_ID} matched-budget narrow vs wide fine-tuning.",
    )
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--predictive", type=Path, required=True)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--compact", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _refuse_overwrite(args.out)
    result = run_breadth_fit(
        args.base,
        args.predictive,
        args.fit,
        args.compact,
        out_dir=args.out,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

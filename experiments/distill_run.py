"""Predictive distillation runner across recurrent widths (J654).

Compares width-38 JEPA students trained on 32 mixed_world training worlds:
  - plain: existing J649 run at GRID/w38_n32/fit
  - aligned: distilled from fixed width-256 n128 teacher at GRID/w256_n128/fit/jepa/{seed}.npz
  - shuffled: control with teacher predictions permuted along axis 0 (PRNGKey(653)), preserving action pairs

Sibling modules ``experiments.distill_signal``, ``experiments.mixed_world``,
``experiments.predictive_fit``, and ``experiments.predictive_eval`` are imported
lazily so unit tests can mock them via package/module attributes.
"""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np

MODEL_SEEDS: tuple[int, ...] = (11, 12, 13)
STUDENT_WIDTH: int = 38
TEACHER_DIR_NAME: str = "w256_n128"
PLAIN_DIR_NAME: str = "w38_n32"
TRAIN_SEEDS: tuple[int, ...] = tuple(range(649000, 649032))
TEST_SEEDS: tuple[int, ...] = tuple(range(654000, 654032))
TRAIN_DELAYS: tuple[int, ...] = (1, 2)
TRAIN_LAYOUTS: tuple[int, ...] = (0,)
TEST_DELAYS: tuple[int, ...] = (1, 3)
TEST_LAYOUTS: tuple[int, ...] = (0, 1)
SHUFFLE_KEY_SEED: int = 653
MIN_CHOICE_GAIN: int = 8
MAX_TOTAL_GROUPS: int = 128


def _get_distill_signal():
    return importlib.import_module("experiments.distill_signal")


def _get_mixed_world():
    return importlib.import_module("experiments.mixed_world")


def _get_predictive_fit():
    return importlib.import_module("experiments.predictive_fit")


def _get_predictive_eval():
    return importlib.import_module("experiments.predictive_eval")


def _save_npz(path: Path, params: Mapping[str, Any], target: Mapping[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing checkpoint: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    for k, v in params.items():
        arrays[f"p__{k}"] = np.asarray(v)
    for k, v in target.items():
        arrays[f"t__{k}"] = np.asarray(v)
    np.savez(path, **arrays)


def _to_jax_dataset(raw: Mapping[str, Any]) -> dict[str, jnp.ndarray]:
    keys = ("x", "mask", "future", "goals", "labels", "seed", "delay", "layout", "order")
    return {k: jnp.asarray(raw[k]) for k in keys if k in raw}


def _make_fixed_subset(
    data: Mapping[str, jnp.ndarray], max_rows: int
) -> dict[str, jnp.ndarray]:
    n_rows = int(data["x"].shape[0])
    size = min(n_rows, max_rows)
    return {k: v[:size] for k, v in data.items()}


def _sum_cell_metric(cells: Mapping[str, Mapping[str, Any]], key: str) -> int:
    return int(sum(int(cell[key]) for cell in cells.values()))


def run_fit(
    grid: str | Path,
    root: str | Path,
    *,
    seeds: Sequence[int] = MODEL_SEEDS,
    student_width: int = STUDENT_WIDTH,
    train_seeds: Sequence[int] = TRAIN_SEEDS,
    train_delays: Sequence[int] = TRAIN_DELAYS,
    train_layouts: Sequence[int] = TRAIN_LAYOUTS,
    shuffle_seed: int = SHUFFLE_KEY_SEED,
    distill_signal=None,
    mixed_world=None,
    predictive_fit=None,
    predictive_eval=None,
) -> dict[str, Any]:
    """Fit aligned and shuffled distilled width-38 students on the 32 train worlds."""
    jax.config.update("jax_default_matmul_precision", "highest")

    grid_path = Path(grid)
    root_path = Path(root)

    if distill_signal is None:
        distill_signal = _get_distill_signal()
    if mixed_world is None:
        mixed_world = _get_mixed_world()
    if predictive_fit is None:
        predictive_fit = _get_predictive_fit()
    if predictive_eval is None:
        predictive_eval = _get_predictive_eval()

    modes = ("aligned", "shuffled")
    for mode in modes:
        metrics_path = root_path / mode / "fit" / "metrics.json"
        if metrics_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing metrics: {metrics_path}")
        for seed in seeds:
            ckpt_path = root_path / mode / "fit" / "jepa" / f"{seed}.npz"
            if ckpt_path.exists():
                raise FileExistsError(f"Refusing to overwrite existing checkpoint: {ckpt_path}")

    raw_train = mixed_world.build(list(train_seeds), list(train_delays), list(train_layouts))
    base_data = _to_jax_dataset(raw_train)
    n_train = int(base_data["x"].shape[0])
    subset_size = int(getattr(predictive_fit, "FIXED_SUBSET_SIZE", 256))
    steps = int(getattr(predictive_fit, "DEFAULT_STEPS", 1500))
    batch_size = int(getattr(predictive_fit, "DEFAULT_BATCH_SIZE", 128))
    lr = float(getattr(predictive_fit, "DEFAULT_LR", 0.001))
    ema_decay = float(getattr(predictive_fit, "DEFAULT_EMA_DECAY", 0.99))
    report_steps = tuple(getattr(predictive_fit, "DEFAULT_REPORT_STEPS", (0, 100, 500, 1500)))

    student_model = distill_signal.make_model()
    summary: dict[str, Any] = {mode: {} for mode in modes}

    for seed in seeds:
        teacher_ckpt = grid_path / TEACHER_DIR_NAME / "fit" / "jepa" / f"{seed}.npz"
        teacher_params, _ = predictive_eval.load_checkpoint(teacher_ckpt)
        teacher_preds = jnp.asarray(
            distill_signal.teacher_predictions(teacher_params, base_data),
            dtype=jnp.float32,
        )
        shuffled_preds = jax.random.permutation(
            jax.random.PRNGKey(shuffle_seed), teacher_preds, axis=0
        )

        for mode, t_preds in (("aligned", teacher_preds), ("shuffled", shuffled_preds)):
            data = dict(base_data)
            data["teacher"] = t_preds
            subset = _make_fixed_subset(data, subset_size)

            result = predictive_fit.fit_single(
                arm="jepa",
                seed=int(seed),
                width=int(student_width),
                data=data,
                subset=subset,
                steps=steps,
                batch_size=batch_size,
                lr=lr,
                ema_decay=ema_decay,
                report_steps=report_steps,
                predictive=student_model,
            )

            ckpt_path = root_path / mode / "fit" / "jepa" / f"{seed}.npz"
            _save_npz(ckpt_path, result["params"], result["target"])
            summary[mode][str(seed)] = {
                "seed": int(seed),
                "width": int(student_width),
                "losses": result["losses"],
                "finite": result["finite"],
                "param_count": result["param_count"],
                "target_param_count": result["target_param_count"],
                "n_train": n_train,
                "teacher_checkpoint": str(teacher_ckpt),
                "checkpoint": str(ckpt_path),
            }

    for mode in modes:
        metrics_path = root_path / mode / "fit" / "metrics.json"
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        if metrics_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing metrics: {metrics_path}")
        payload = {
            "mode": mode,
            "config": {
                "grid": str(grid_path),
                "root": str(root_path),
                "width": int(student_width),
                "seeds": [int(s) for s in seeds],
                "arm": "jepa",
                "steps": steps,
                "batch_size": batch_size,
                "lr": lr,
                "ema_decay": ema_decay,
                "precision": "highest",
                "shuffle_seed": int(shuffle_seed),
                "train_seed_start": int(train_seeds[0]),
                "train_seed_end": int(train_seeds[-1]),
                "train_delays": [int(d) for d in train_delays],
                "train_layouts": [int(l) for l in train_layouts],
                "teacher_extra_worlds": 96,
            },
            "n_train": n_train,
            "runs": {"jepa": summary[mode]},
        }
        metrics_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return summary


def run_eval(
    grid: str | Path,
    root: str | Path,
    *,
    seeds: Sequence[int] = MODEL_SEEDS,
    test_seeds: Sequence[int] = TEST_SEEDS,
    delays: Sequence[int] = TEST_DELAYS,
    layouts: Sequence[int] = TEST_LAYOUTS,
    mixed_world=None,
    predictive_eval=None,
) -> dict[str, Any]:
    """Evaluate aligned, shuffled, plain, and teacher fits on test worlds 654000..654031."""
    jax.config.update("jax_default_matmul_precision", "highest")

    grid_path = Path(grid)
    root_path = Path(root)

    if mixed_world is None:
        mixed_world = _get_mixed_world()
    if predictive_eval is None:
        predictive_eval = _get_predictive_eval()

    fit_dirs = {
        "aligned": root_path / "aligned" / "fit",
        "shuffled": root_path / "shuffled" / "fit",
        "plain": grid_path / PLAIN_DIR_NAME / "fit",
        "teacher": grid_path / TEACHER_DIR_NAME / "fit",
    }

    for name in fit_dirs:
        eval_dir = root_path / name / "eval"
        if eval_dir.exists():
            raise FileExistsError(f"Refusing to overwrite existing eval directory: {eval_dir}")

    decision_path = root_path / "decision.json"
    if decision_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing decision: {decision_path}")

    for name, fit_dir in fit_dirs.items():
        eval_dir = root_path / name / "eval"
        predictive_eval.evaluate_fit(
            fit_dir,
            eval_dir,
            arms=("jepa",),
            model_seeds=tuple(seeds),
            test_seeds=tuple(test_seeds),
            delays=tuple(delays),
            layouts=tuple(layouts),
            world=mixed_world,
        )

    return score(root_path, seeds=seeds, write=True)


def score(
    root: str | Path,
    *,
    seeds: Sequence[int] = MODEL_SEEDS,
    min_choice_gain: int = MIN_CHOICE_GAIN,
    write: bool = False,
) -> dict[str, Any]:
    """Read eval scores under root and compute the J654 distillation decision gate."""
    root_path = Path(root)
    names = ("aligned", "shuffled", "plain", "teacher")
    scores_by_name: dict[str, dict[str, Any]] = {}
    for name in names:
        p = root_path / name / "eval" / "scores.json"
        scores_by_name[name] = json.loads(p.read_text(encoding="utf-8"))

    counts: dict[str, dict[str, dict[str, int]]] = {name: {} for name in names}
    for name in names:
        report = scores_by_name[name]
        expected = {
            "arms": ["jepa"], "model_seeds": list(MODEL_SEEDS),
            "test_seeds": [TEST_SEEDS[0], TEST_SEEDS[-1]],
            "delays": list(TEST_DELAYS), "layouts": list(TEST_LAYOUTS),
            "precision": "float32_highest",
        }
        if tuple(seeds) != MODEL_SEEDS or any(
            report.get("config", {}).get(k) != v for k, v in expected.items()
        ) or type(report.get("gate_passed")) is not bool:
            raise ValueError(f"{name}: wrong evaluation protocol")
        arm_res = report["arms"]["jepa"]
        if set(arm_res) != set(map(str, seeds)) or set(report["arms"]) != {"jepa"}:
            raise ValueError(f"{name}: wrong arms or fits")
        for seed in seeds:
            s_key = str(seed)
            cells = arm_res[s_key]
            if set(cells) != {f"d{d}_l{l}" for d in TEST_DELAYS for l in TEST_LAYOUTS}:
                raise ValueError(f"{name}: wrong partition")
            for cell in cells.values():
                if cell["total_groups"] != len(TEST_SEEDS) or any(
                    type(cell[k]) is not int or not 0 <= cell[k] <= len(TEST_SEEDS)
                    for k in ("total_groups", "match_groups", "choice_groups")
                ):
                    raise ValueError(f"{name}: invalid counts")
            counts[name][s_key] = {
                "total_groups": _sum_cell_metric(cells, "total_groups"),
                "match_groups": _sum_cell_metric(cells, "match_groups"),
                "choice_groups": _sum_cell_metric(cells, "choice_groups"),
            }

    failures: list[str] = []
    if not scores_by_name["teacher"].get("gate_passed", False):
        failures.append("teacher: failed J601 gate")
    if not scores_by_name["aligned"].get("gate_passed", False):
        failures.append("aligned: failed J601 gate")

    baseline_saturated = False
    per_seed: dict[str, dict[str, Any]] = {}
    for seed in seeds:
        s_key = str(seed)
        a = counts["aligned"][s_key]
        sh = counts["shuffled"][s_key]
        pl = counts["plain"][s_key]
        gain_plain = a["choice_groups"] - pl["choice_groups"]
        gain_shuffled = a["choice_groups"] - sh["choice_groups"]
        match_diff_plain = a["match_groups"] - pl["match_groups"]
        if pl["choice_groups"] >= pl["total_groups"] and pl["total_groups"] > 0:
            baseline_saturated = True
        per_seed[s_key] = {
            "choice_gain_vs_plain": int(gain_plain),
            "choice_gain_vs_shuffled": int(gain_shuffled),
            "match_diff_vs_plain": int(match_diff_plain),
        }
        if gain_plain < min_choice_gain:
            failures.append(
                f"seed {s_key}: aligned choice gain vs plain {gain_plain} < {min_choice_gain}"
            )
        if gain_shuffled < min_choice_gain:
            failures.append(
                f"seed {s_key}: aligned choice gain vs shuffled {gain_shuffled} < {min_choice_gain}"
            )
        if match_diff_plain < 0:
            failures.append(
                f"seed {s_key}: aligned match regression vs plain {match_diff_plain} < 0"
            )

    if baseline_saturated:
        failures.append("plain baseline saturated: no advantage claim permitted")

    decision: dict[str, Any] = {
        "gate_passed": len(failures) == 0,
        "baseline_saturated": baseline_saturated,
        "failures": failures,
        "min_choice_gain": int(min_choice_gain),
        "teacher_extra_worlds": 96,
        "j601_gates": {
            name: bool(scores_by_name[name].get("gate_passed", False))
            for name in names
        },
        "counts": counts,
        "per_seed": per_seed,
    }

    if write:
        decision_path = root_path / "decision.json"
        if decision_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing decision: {decision_path}")
        decision_path.write_text(
            json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    return decision


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Distillation runner across widths (J654).")
    parser.add_argument("--grid", required=True, type=Path, help="Existing J649 grid root directory")
    parser.add_argument("--root", required=True, type=Path, help="New output root directory")
    parser.add_argument(
        "--stage",
        required=True,
        choices=("fit", "eval"),
        help="Stage to run: fit or eval",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.stage == "fit":
        run_fit(args.grid, args.root)
    else:
        run_eval(args.grid, args.root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

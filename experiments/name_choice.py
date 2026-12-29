"""Evaluate frozen predictive checkpoints on multi-token name choice (J703).

Usage:
    python -m experiments.name_choice --data PREPARED_DIR --root J649_ROOT --out OUT

Loads ``PREPARED_DIR/{exact,alternate,shuffled,random}.npz`` (numeric arrays
only, no pickle) and evaluates checkpoints at
``J649_ROOT/w{38,112,256}_n128/fit/{jepa,supervised}/{11,12,13}.npz`` using
``experiments.predictive_eval.load_checkpoint`` and ``run_policy``.
Writes ``scores.json`` with strict group counts (92 groups: 23 pairs x 2 delays
x 2 layouts, requiring both orders and both goals), supervised controls,
direct-cosine baseline on ordered previews, reversed-action control, and
per-width gate status.
"""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np

from experiments import predictive_eval

MODES: tuple[str, ...] = ("exact", "alternate", "shuffled", "random")
WIDTHS: tuple[int, ...] = (38, 112, 256)
N_TRAIN: int = 128
ARMS: tuple[str, ...] = ("jepa", "supervised")
MODEL_SEEDS: tuple[int, ...] = (11, 12, 13)

EXPECTED_DELAYS: tuple[int, ...] = (1, 3)
EXPECTED_LAYOUTS: tuple[int, ...] = (0, 1)
EXPECTED_ORDERS: tuple[int, ...] = (0, 1)
EXPECTED_SEEDS_COUNT: int = 23
EXPECTED_GROUPS: int = 92
EXPECTED_ROWS: int = EXPECTED_GROUPS * 2

GATE_MIN_ALT: int = 69
GATE_MIN_EXACT: int = 82
GATE_MIN_MARGIN: int = 23

REQUIRED_KEYS: tuple[str, ...] = (
    "x",
    "mask",
    "future",
    "goals",
    "labels",
    "seed",
    "delay",
    "layout",
    "order",
)


def load_mode_dataset(path: Path) -> dict[str, np.ndarray]:
    """Load a single prepared mode ``.npz`` without pickle."""
    dataset: dict[str, np.ndarray] = {}
    with np.load(path, allow_pickle=False) as data:
        for key in REQUIRED_KEYS:
            if key not in data.files:
                raise ValueError(f"Missing required key {key!r} in {path}")
            arr = data[key]
            if key == "mask":
                dataset[key] = np.asarray(arr, dtype=bool)
            elif key in ("labels", "seed", "delay", "layout", "order"):
                dataset[key] = np.asarray(arr, dtype=np.int32)
            else:
                dataset[key] = np.asarray(arr, dtype=np.float32)
    return dataset


def validate_dataset(dataset: dict[str, np.ndarray], *, mode: str = "") -> None:
    """Validate shapes, finiteness, and exact 92-group structure."""
    prefix = f"[{mode}] " if mode else ""
    for key in REQUIRED_KEYS:
        if key not in dataset:
            raise ValueError(f"{prefix}Missing key {key!r}")

    for key in ("x", "future", "goals"):
        arr = dataset[key]
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{prefix}Non-finite values in {key!r}")

    n = int(dataset["x"].shape[0])
    if n != EXPECTED_ROWS:
        raise ValueError(f"{prefix}Expected {EXPECTED_ROWS} rows, got {n}")

    if dataset["x"].ndim != 3:
        raise ValueError(f"{prefix}Expected x.ndim == 3, got {dataset['x'].ndim}")
    vec_dim = int(dataset["x"].shape[2])
    if dataset["mask"].shape != dataset["x"].shape[:2]:
        raise ValueError(f"{prefix}mask shape {dataset['mask'].shape} mismatches x")
    if dataset["future"].shape != (n, 2, vec_dim):
        raise ValueError(f"{prefix}future shape {dataset['future'].shape} mismatches (N, 2, D)")
    if dataset["goals"].shape != (n, 2, vec_dim):
        raise ValueError(f"{prefix}goals shape {dataset['goals'].shape} mismatches (N, 2, D)")
    if dataset["labels"].shape != (n, 2):
        raise ValueError(f"{prefix}labels shape {dataset['labels'].shape} mismatches (N, 2)")
    if not np.all((dataset["labels"] == 0) | (dataset["labels"] == 1)):
        raise ValueError(f"{prefix}labels must be in {{0, 1}}")

    seeds = np.unique(dataset["seed"])
    if seeds.shape[0] != EXPECTED_SEEDS_COUNT:
        raise ValueError(
            f"{prefix}Expected {EXPECTED_SEEDS_COUNT} unique seeds, got {seeds.shape[0]}"
        )
    delays = tuple(sorted(int(d) for d in np.unique(dataset["delay"])))
    if delays != EXPECTED_DELAYS:
        raise ValueError(f"{prefix}Expected delays {EXPECTED_DELAYS}, got {delays}")
    layouts = tuple(sorted(int(l) for l in np.unique(dataset["layout"])))
    if layouts != EXPECTED_LAYOUTS:
        raise ValueError(f"{prefix}Expected layouts {EXPECTED_LAYOUTS}, got {layouts}")
    orders = tuple(sorted(int(o) for o in np.unique(dataset["order"])))
    if orders != EXPECTED_ORDERS:
        raise ValueError(f"{prefix}Expected orders {EXPECTED_ORDERS}, got {orders}")

    expected = set(product(seeds.tolist(), EXPECTED_DELAYS, EXPECTED_LAYOUTS, EXPECTED_ORDERS))
    observed = list(
        zip(
            *(dataset[k].tolist() for k in ("seed", "delay", "layout", "order")),
            strict=True,
        )
    )
    if len(observed) != len(expected) or set(observed) != expected:
        raise ValueError(
            f"{prefix}Expected each (seed, delay, layout, order) tuple exactly once"
        )


def validate_modes_aligned(datasets: dict[str, dict[str, np.ndarray]]) -> None:
    """Verify all modes share identical row metadata and labels."""
    ref_mode = MODES[0]
    ref = datasets[ref_mode]
    for mode in MODES[1:]:
        cur = datasets[mode]
        for key in ("seed", "delay", "layout", "order", "labels"):
            if not np.array_equal(ref[key], cur[key]):
                raise ValueError(f"Mode {mode!r} key {key!r} does not match {ref_mode!r}")


def count_strict_cell_groups(
    row_ok: np.ndarray,
    seed: np.ndarray,
    delay: np.ndarray,
    layout: np.ndarray,
) -> tuple[int, int]:
    """Count (seed, delay, layout) groups where every row (both orders) passes.

    Returns ``(passed_groups, total_groups)``.
    """
    keys = set(zip(seed.tolist(), delay.tolist(), layout.tolist(), strict=True))
    passed = 0
    for s, d, l in sorted(keys):
        mask = (seed == s) & (delay == d) & (layout == l)
        if np.all(row_ok[mask]):
            passed += 1
    return int(passed), int(len(keys))


def score_direct_cosine(
    x: np.ndarray,
    goals: np.ndarray,
    labels: np.ndarray,
    layout: np.ndarray,
) -> np.ndarray:
    """Strict direct-cosine baseline on ordered previews at 1+layout and 2+layout.

    Returns bool array [N] where True iff both goals strictly prefer the
    labeled preview side by cosine similarity. Ties and non-finite scores fail.
    """
    n = x.shape[0]
    idx = np.arange(n)
    p0 = np.asarray(x[idx, 1 + layout], dtype=np.float64)
    p1 = np.asarray(x[idx, 2 + layout], dtype=np.float64)
    n0 = np.linalg.norm(p0, axis=-1)
    n1 = np.linalg.norm(p1, axis=-1)

    row_ok = np.ones(n, dtype=bool)
    for g in (0, 1):
        goal = np.asarray(goals[:, g, :], dtype=np.float64)
        ng = np.linalg.norm(goal, axis=-1)
        denom0 = n0 * ng
        denom1 = n1 * ng
        valid = np.isfinite(denom0) & np.isfinite(denom1) & (denom0 > 0.0) & (denom1 > 0.0)
        c0 = np.where(valid, np.sum(p0 * goal, axis=-1) / np.where(valid, denom0, 1.0), np.nan)
        c1 = np.where(valid, np.sum(p1 * goal, axis=-1) / np.where(valid, denom1, 1.0), np.nan)
        finite = np.isfinite(c0) & np.isfinite(c1)
        y = labels[:, g]
        win = np.where(y == 0, c0 > c1, c1 > c0)
        row_ok &= finite & win
    return row_ok


def score_mode_outputs(
    outputs: dict[str, np.ndarray],
    dataset: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Score a single checkpoint's outputs on one mode dataset."""
    preds = outputs["preds"]
    target_goals = outputs["target_goals"]
    sup_logits = outputs["sup_logits"]
    labels = dataset["labels"]
    seed = dataset["seed"]
    delay = dataset["delay"]
    layout = dataset["layout"]

    choice_rows = predictive_eval.score_choice(preds, target_goals, labels)
    rev_choice_rows = predictive_eval.score_choice(preds[:, ::-1, :], target_goals, labels)
    sup_rows, sup_items = predictive_eval.score_supervised(sup_logits, labels)

    choice_g, total_g = count_strict_cell_groups(choice_rows, seed, delay, layout)
    rev_choice_g, _ = count_strict_cell_groups(rev_choice_rows, seed, delay, layout)
    sup_g, _ = count_strict_cell_groups(sup_rows, seed, delay, layout)

    return {
        "total_groups": total_g,
        "choice_groups": choice_g,
        "rev_choice_groups": rev_choice_g,
        "supervised_groups": sup_g,
        "supervised_item_acc": float(np.mean(sup_items)) if sup_items.size else 0.0,
    }


def evaluate_seed_gate(mode_scores: dict[str, dict[str, Any]]) -> tuple[bool, list[str]]:
    """Evaluate J703 pass criteria for one JEPA fit across the 4 modes."""
    failures: list[str] = []
    for m in MODES:
        if m not in mode_scores:
            failures.append(f"missing mode {m}")
    if failures:
        return False, failures

    alt = int(mode_scores["alternate"]["choice_groups"])
    exact = int(mode_scores["exact"]["choice_groups"])
    shuf = int(mode_scores["shuffled"]["choice_groups"])
    rand = int(mode_scores["random"]["choice_groups"])

    if alt < GATE_MIN_ALT:
        failures.append(f"alternate {alt} < {GATE_MIN_ALT}")
    if exact < GATE_MIN_EXACT:
        failures.append(f"exact {exact} < {GATE_MIN_EXACT}")
    if alt - shuf < GATE_MIN_MARGIN:
        failures.append(f"alternate-shuffled {alt - shuf} < {GATE_MIN_MARGIN}")
    if alt - rand < GATE_MIN_MARGIN:
        failures.append(f"alternate-random {alt - rand} < {GATE_MIN_MARGIN}")
    return len(failures) == 0, failures


def evaluate(
    data_dir: Path,
    root_dir: Path,
    out_path: Path,
    *,
    widths: tuple[int, ...] = WIDTHS,
    arms: tuple[str, ...] = ARMS,
    model_seeds: tuple[int, ...] = MODEL_SEEDS,
    loader=None,
    runner=None,
) -> dict[str, Any]:
    """Run full J703 evaluation and write ``scores.json``."""
    if loader is None:
        loader = predictive_eval.load_checkpoint
    if runner is None:
        runner = predictive_eval.run_policy

    datasets: dict[str, dict[str, np.ndarray]] = {}
    for mode in MODES:
        ds = load_mode_dataset(data_dir / f"{mode}.npz")
        validate_dataset(ds, mode=mode)
        datasets[mode] = ds
    validate_modes_aligned(datasets)

    direct_cosine: dict[str, dict[str, Any]] = {}
    for mode in MODES:
        ds = datasets[mode]
        dc_rows = score_direct_cosine(ds["x"], ds["goals"], ds["labels"], ds["layout"])
        dc_g, total_g = count_strict_cell_groups(
            dc_rows, ds["seed"], ds["delay"], ds["layout"]
        )
        direct_cosine[mode] = {
            "total_groups": total_g,
            "choice_groups": dc_g,
        }

    results: dict[str, Any] = {
        "config": {
            "data_dir": str(data_dir),
            "root_dir": str(root_dir),
            "widths": list(widths),
            "n_train": N_TRAIN,
            "arms": list(arms),
            "model_seeds": list(model_seeds),
            "modes": list(MODES),
            "expected_groups": EXPECTED_GROUPS,
            "thresholds": {
                "min_alternate": GATE_MIN_ALT,
                "min_exact": GATE_MIN_EXACT,
                "min_margin_over_controls": GATE_MIN_MARGIN,
            },
        },
        "direct_cosine": direct_cosine,
        "widths": {},
        "passing_widths": [],
    }

    for width in widths:
        wkey = f"w{width}_n{N_TRAIN}"
        fit_dir = root_dir / wkey / "fit"
        w_res: dict[str, Any] = {"arms": {}, "gate": {}}

        for arm in arms:
            arm_res: dict[str, Any] = {}
            for mseed in model_seeds:
                ckpt_path = fit_dir / arm / f"{mseed}.npz"
                params, target = loader(ckpt_path)
                m_res: dict[str, Any] = {}
                for mode in MODES:
                    outputs = runner(params, target, datasets[mode])
                    m_res[mode] = score_mode_outputs(outputs, datasets[mode])
                arm_res[str(mseed)] = m_res
            w_res["arms"][arm] = arm_res

        width_passed = True
        if "jepa" in w_res["arms"]:
            for mseed in model_seeds:
                ok, reasons = evaluate_seed_gate(w_res["arms"]["jepa"][str(mseed)])
                w_res["gate"][str(mseed)] = {"passed": ok, "failures": reasons}
                width_passed = width_passed and ok
        else:
            width_passed = False
        w_res["passed"] = width_passed
        if width_passed:
            results["passing_widths"].append(width)
        results["widths"][wkey] = w_res

    json_path = out_path if out_path.suffix == ".json" else out_path / "scores.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate frozen predictive checkpoints on multi-token name choice."
    )
    parser.add_argument(
        "--data", type=Path, required=True, help="Directory with {mode}.npz files"
    )
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Parent directory containing w{38,112,256}_n128/fit/{arm}/{seed}.npz",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output directory (writes scores.json) or .json file path",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    evaluate(args.data, args.root, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

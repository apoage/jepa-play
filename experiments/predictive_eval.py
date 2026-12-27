"""Evaluate action-conditioned JEPA and supervised checkpoints.

Usage:
    python -m experiments.predictive_eval --fit FIT --out OUT

Reads FIT/{arm}/{seed}.npz with keys p__NAME and t__NAME (no pickle),
evaluates on experiments.predictive_world.build test splits (both layouts
0/1, delays 1/3, seeds 599000..599031), and writes OUT/scores.json and
OUT/audit.npz.
"""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
from typing import Any

import numpy as np

ARMS = ("jepa", "supervised")
MODEL_SEEDS = (11, 12, 13)
TEST_SEEDS = tuple(range(599000, 599032))
TEST_DELAYS = (1, 3)
TEST_LAYOUTS = (0, 1)

GATE_THRESHOLDS = {1: 29, 3: 26}
GATE_MARGIN_OVER_CONTROL = 15
GATE_MIN_EFF_RANK = 8.0
GATE_MIN_MEAN_STD = 0.1


def _load_predictive_world():
    return importlib.import_module("experiments.predictive_world")


def _load_predictive_model():
    return importlib.import_module("jepa_play.predictive")


def load_checkpoint(path: Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Load p__NAME and t__NAME arrays from an npz file without pickle."""
    params: dict[str, np.ndarray] = {}
    target: dict[str, np.ndarray] = {}
    with np.load(path, allow_pickle=False) as data:
        for key in data.files:
            arr = np.asarray(data[key], dtype=np.float32)
            if key.startswith("p__"):
                params[key[3:]] = arr
            elif key.startswith("t__"):
                target[key[3:]] = arr
    if not params:
        raise ValueError(f"No p__* parameter arrays found in {path}")
    if not target:
        raise ValueError(f"No t__* target arrays found in {path}")
    return params, target


def effective_rank(vectors: np.ndarray) -> float:
    """Effective rank via exp(entropy) of normalized centered-cov eigenvalues.

    Accepts shape [..., D]. Returns 0.0 for degenerate or non-finite inputs.
    """
    arr = np.asarray(vectors, dtype=np.float64)
    if arr.ndim < 2 or arr.shape[-1] == 0:
        return 0.0
    flat = arr.reshape(-1, arr.shape[-1])
    n = flat.shape[0]
    if n < 2 or not np.all(np.isfinite(flat)):
        return 0.0
    centered = flat - np.mean(flat, axis=0, keepdims=True)
    cov = (centered.T @ centered) / float(n - 1)
    if not np.all(np.isfinite(cov)):
        return 0.0
    eigvals = np.linalg.eigvalsh(cov)
    eigvals = np.maximum(eigvals, 0.0)
    total = float(np.sum(eigvals))
    if total <= 0.0 or not np.isfinite(total):
        return 0.0
    probs = eigvals / total
    probs = probs[probs > 0.0]
    entropy = float(-np.sum(probs * np.log(probs)))
    if not np.isfinite(entropy):
        return 0.0
    return float(np.exp(entropy))


def mean_coord_std(vectors: np.ndarray) -> float:
    """Mean per-coordinate standard deviation across samples."""
    arr = np.asarray(vectors, dtype=np.float64)
    if arr.ndim < 2 or arr.shape[-1] == 0:
        return 0.0
    flat = arr.reshape(-1, arr.shape[-1])
    if flat.shape[0] < 1 or not np.all(np.isfinite(flat)):
        return 0.0
    val = float(np.mean(np.std(flat, axis=0)))
    return val if np.isfinite(val) else 0.0


def _sq_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.sum((a - b) ** 2, axis=-1)


def score_matching(preds: np.ndarray, target_future: np.ndarray) -> np.ndarray:
    """Strict per-row predictive matching: both actions strictly nearest own leaf.

    Args:
        preds: [N, 2, D]
        target_future: [N, 2, D]

    Returns:
        bool array [N] where True iff both action 0 and action 1 match strictly.
    """
    p0, p1 = preds[:, 0, :], preds[:, 1, :]
    f0, f1 = target_future[:, 0, :], target_future[:, 1, :]

    d00 = _sq_dist(p0, f0)
    d01 = _sq_dist(p0, f1)
    d11 = _sq_dist(p1, f1)
    d10 = _sq_dist(p1, f0)

    finite = np.isfinite(d00) & np.isfinite(d01) & np.isfinite(d11) & np.isfinite(d10)
    win0 = d00 < d01
    win1 = d11 < d10
    return finite & win0 & win1


def score_choice(
    preds: np.ndarray, target_goals: np.ndarray, labels: np.ndarray
) -> np.ndarray:
    """Strict per-row late-goal choice: both goals strictly nearest correct pred.

    Args:
        preds: [N, 2, D]
        target_goals: [N, 2, D]
        labels: int [N, 2] in {0, 1}

    Returns:
        bool array [N] where True iff both goals pick the labeled side strictly.
    """
    p0, p1 = preds[:, 0, :], preds[:, 1, :]
    row_ok = np.ones(preds.shape[0], dtype=bool)
    for g in (0, 1):
        goal = target_goals[:, g, :]
        d0 = _sq_dist(p0, goal)
        d1 = _sq_dist(p1, goal)
        finite = np.isfinite(d0) & np.isfinite(d1)
        y = labels[:, g]
        win = np.where(y == 0, d0 < d1, d1 < d0)
        row_ok &= finite & win
    return row_ok


def score_supervised(
    sup_logits: np.ndarray, labels: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Strict supervised logits scoring.

    Args:
        sup_logits: [N, 2, 2]
        labels: int [N, 2] in {0, 1}

    Returns:
        (row_both_ok bool[N], item_ok bool[N, 2])
    """
    l0 = sup_logits[:, :, 0]
    l1 = sup_logits[:, :, 1]
    finite = np.isfinite(l0) & np.isfinite(l1)
    win = np.where(labels == 0, l0 > l1, l1 > l0)
    item_ok = finite & win
    return np.all(item_ok, axis=1), item_ok


def count_strict_groups(row_ok: np.ndarray, world_seeds: np.ndarray) -> tuple[int, int]:
    """Count world-seed groups where every row in the group is True.

    Returns (passed_groups, total_groups).
    """
    unique_seeds = np.unique(world_seeds)
    passed = 0
    for s in unique_seeds:
        if np.all(row_ok[world_seeds == s]):
            passed += 1
    return int(passed), int(unique_seeds.shape[0])


def score_cell(
    preds: np.ndarray,
    target_future: np.ndarray,
    target_goals: np.ndarray,
    sup_logits: np.ndarray,
    labels: np.ndarray,
    world_seeds: np.ndarray,
) -> dict[str, Any]:
    """Compute all metrics for a single (delay, layout) cell."""
    mean_pred = np.broadcast_to(
        0.5 * (preds[:, 0:1, :] + preds[:, 1:2, :]), preds.shape
    )
    rev_pred = preds[:, ::-1, :]

    match_rows = score_matching(preds, target_future)
    choice_rows = score_choice(preds, target_goals, labels)
    mean_match_rows = score_matching(mean_pred, target_future)
    mean_choice_rows = score_choice(mean_pred, target_goals, labels)
    rev_match_rows = score_matching(rev_pred, target_future)
    rev_choice_rows = score_choice(rev_pred, target_goals, labels)
    sup_rows, sup_items = score_supervised(sup_logits, labels)

    match_g, total_g = count_strict_groups(match_rows, world_seeds)
    choice_g, _ = count_strict_groups(choice_rows, world_seeds)
    mean_match_g, _ = count_strict_groups(mean_match_rows, world_seeds)
    mean_choice_g, _ = count_strict_groups(mean_choice_rows, world_seeds)
    rev_match_g, _ = count_strict_groups(rev_match_rows, world_seeds)
    rev_choice_g, _ = count_strict_groups(rev_choice_rows, world_seeds)
    sup_g, _ = count_strict_groups(sup_rows, world_seeds)

    return {
        "total_groups": total_g,
        "match_groups": match_g,
        "choice_groups": choice_g,
        "mean_match_groups": mean_match_g,
        "mean_choice_groups": mean_choice_g,
        "rev_match_groups": rev_match_g,
        "rev_choice_groups": rev_choice_g,
        "supervised_groups": sup_g,
        "supervised_item_acc": float(np.mean(sup_items)) if sup_items.size else 0.0,
        "target_eff_rank": effective_rank(target_future),
        "pred_eff_rank": effective_rank(preds),
        "target_mean_std": mean_coord_std(target_future),
        "pred_mean_std": mean_coord_std(preds),
    }


def evaluate_gate_for_seed(
    seed_cells: dict[str, dict[str, Any]],
    *,
    delays: tuple[int, ...] = TEST_DELAYS,
    layouts: tuple[int, ...] = TEST_LAYOUTS,
    thresholds: dict[int, int] | None = None,
    margin: int = GATE_MARGIN_OVER_CONTROL,
    min_eff_rank: float = GATE_MIN_EFF_RANK,
    min_mean_std: float = GATE_MIN_MEAN_STD,
) -> tuple[bool, list[str]]:
    """Check the J601 decision gate for a single model seed.

    Returns (passed, list_of_failure_reasons).
    """
    thr = GATE_THRESHOLDS if thresholds is None else thresholds
    failures: list[str] = []
    for delay in delays:
        req = thr[delay]
        for layout in layouts:
            cell_key = f"d{delay}_l{layout}"
            if cell_key not in seed_cells:
                failures.append(f"{cell_key}: missing cell")
                continue
            m = seed_cells[cell_key]
            if m["match_groups"] < req:
                failures.append(
                    f"{cell_key}: match_groups {m['match_groups']} < {req}"
                )
            if m["choice_groups"] < req:
                failures.append(
                    f"{cell_key}: choice_groups {m['choice_groups']} < {req}"
                )
            if m["match_groups"] - m["mean_match_groups"] < margin:
                failures.append(
                    f"{cell_key}: match margin over mean "
                    f"{m['match_groups'] - m['mean_match_groups']} < {margin}"
                )
            if m["choice_groups"] - m["mean_choice_groups"] < margin:
                failures.append(
                    f"{cell_key}: choice margin over mean "
                    f"{m['choice_groups'] - m['mean_choice_groups']} < {margin}"
                )
            if m["match_groups"] - m["rev_match_groups"] < margin:
                failures.append(
                    f"{cell_key}: match margin over rev "
                    f"{m['match_groups'] - m['rev_match_groups']} < {margin}"
                )
            if m["choice_groups"] - m["rev_choice_groups"] < margin:
                failures.append(
                    f"{cell_key}: choice margin over rev "
                    f"{m['choice_groups'] - m['rev_choice_groups']} < {margin}"
                )
            if m["target_eff_rank"] < min_eff_rank:
                failures.append(
                    f"{cell_key}: target_eff_rank {m['target_eff_rank']:.3f} < {min_eff_rank}"
                )
            if m["pred_eff_rank"] < min_eff_rank:
                failures.append(
                    f"{cell_key}: pred_eff_rank {m['pred_eff_rank']:.3f} < {min_eff_rank}"
                )
            if m["target_mean_std"] < min_mean_std:
                failures.append(
                    f"{cell_key}: target_mean_std {m['target_mean_std']:.4f} < {min_mean_std}"
                )
            if m["pred_mean_std"] < min_mean_std:
                failures.append(
                    f"{cell_key}: pred_mean_std {m['pred_mean_std']:.4f} < {min_mean_std}"
                )
    return len(failures) == 0, failures


def run_policy(
    params: dict[str, np.ndarray],
    target: dict[str, np.ndarray],
    dataset: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Run a single checkpoint on the dataset using JAX FP32 highest precision."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_default_matmul_precision", "highest")
    predictive = _load_predictive_model()

    j_params = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in params.items()}
    j_target = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in target.items()}

    x = jnp.asarray(dataset["x"], dtype=jnp.float32)
    mask = jnp.asarray(dataset["mask"], dtype=bool)
    future = jnp.asarray(dataset["future"], dtype=jnp.float32)
    goals = jnp.asarray(dataset["goals"], dtype=jnp.float32)

    n = x.shape[0]
    h = predictive.context(j_params, x, mask)
    a0 = jnp.zeros((n,), dtype=jnp.int32)
    a1 = jnp.ones((n,), dtype=jnp.int32)
    pred0 = predictive.predict(j_params, h, a0)
    pred1 = predictive.predict(j_params, h, a1)
    preds = jnp.stack([pred0, pred1], axis=1)

    target_future = predictive.encode(j_target, future)
    target_goals = predictive.encode(j_target, goals)

    sup0 = predictive.supervised(j_params, h, goals[:, 0, :])
    sup1 = predictive.supervised(j_params, h, goals[:, 1, :])
    sup_logits = jnp.stack([sup0, sup1], axis=1)

    return {
        "preds": np.asarray(preds, dtype=np.float32),
        "target_future": np.asarray(target_future, dtype=np.float32),
        "target_goals": np.asarray(target_goals, dtype=np.float32),
        "sup_logits": np.asarray(sup_logits, dtype=np.float32),
    }


def evaluate_fit(
    fit_dir: Path,
    out_dir: Path,
    *,
    arms: tuple[str, ...] = ARMS,
    model_seeds: tuple[int, ...] = MODEL_SEEDS,
    test_seeds: tuple[int, ...] = TEST_SEEDS,
    delays: tuple[int, ...] = TEST_DELAYS,
    layouts: tuple[int, ...] = TEST_LAYOUTS,
    world=None,
) -> dict[str, Any]:
    """Evaluate all checkpoints under fit_dir and write scores.json and audit.npz."""
    if world is None:
        world = _load_predictive_world()
    dataset = world.build(list(test_seeds), list(delays), list(layouts))

    from itertools import product

    expected = set(product(test_seeds, delays, layouts, (0, 1)))
    observed = list(zip(*(dataset[k] for k in ("seed", "delay", "layout", "order")), strict=True))
    if len(observed) != len(expected) or set(observed) != expected:
        raise ValueError("Expected both orders exactly once for every test cell")
    labels = np.asarray(dataset["labels"], dtype=np.int32)
    seed_arr = np.asarray(dataset["seed"], dtype=np.int32)
    delay_arr = np.asarray(dataset["delay"], dtype=np.int32)
    layout_arr = np.asarray(dataset["layout"], dtype=np.int32)

    audit: dict[str, np.ndarray] = {
        "x": np.asarray(dataset["x"], dtype=np.float32),
        "mask": np.asarray(dataset["mask"], dtype=bool),
        "future": np.asarray(dataset["future"], dtype=np.float32),
        "goals": np.asarray(dataset["goals"], dtype=np.float32),
        "labels": labels,
        "seed": seed_arr,
        "delay": delay_arr,
        "layout": layout_arr,
        "order": np.asarray(dataset["order"], dtype=np.int32),
    }

    results: dict[str, Any] = {
        "config": {
            "fit_dir": str(fit_dir),
            "out_dir": str(out_dir),
            "arms": list(arms),
            "model_seeds": list(model_seeds),
            "test_seeds": [int(test_seeds[0]), int(test_seeds[-1])],
            "delays": list(delays),
            "layouts": list(layouts),
            "precision": "float32_highest",
        },
        "arms": {},
        "gate": {},
    }

    for arm in arms:
        arm_res: dict[str, Any] = {}
        for mseed in model_seeds:
            ckpt_path = fit_dir / arm / f"{mseed}.npz"
            params, target = load_checkpoint(ckpt_path)
            outputs = run_policy(params, target, dataset)

            prefix = f"{arm}_s{mseed}__"
            audit[prefix + "preds"] = outputs["preds"]
            audit[prefix + "target_future"] = outputs["target_future"]
            audit[prefix + "target_goals"] = outputs["target_goals"]
            audit[prefix + "sup_logits"] = outputs["sup_logits"]

            cells: dict[str, dict[str, Any]] = {}
            for delay in delays:
                for layout in layouts:
                    idx = (delay_arr == delay) & (layout_arr == layout)
                    cell_key = f"d{delay}_l{layout}"
                    cells[cell_key] = score_cell(
                        outputs["preds"][idx],
                        outputs["target_future"][idx],
                        outputs["target_goals"][idx],
                        outputs["sup_logits"][idx],
                        labels[idx],
                        seed_arr[idx],
                    )
            arm_res[str(mseed)] = cells
        results["arms"][arm] = arm_res

    gate_passed = True
    if "jepa" in results["arms"]:
        for mseed in model_seeds:
            ok, reasons = evaluate_gate_for_seed(
                results["arms"]["jepa"][str(mseed)],
                delays=delays,
                layouts=layouts,
            )
            results["gate"][str(mseed)] = {"passed": ok, "failures": reasons}
            gate_passed = gate_passed and ok
    else:
        gate_passed = False
    results["gate_passed"] = gate_passed

    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "scores.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    np.savez(out_dir / "audit.npz", **audit)
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate JEPA predictive checkpoints.")
    parser.add_argument("--fit", type=Path, required=True, help="Directory with {arm}/{seed}.npz")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for scores and audit")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    evaluate_fit(args.fit, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

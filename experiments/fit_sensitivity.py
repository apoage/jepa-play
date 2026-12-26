"""J197: Is seed 216 sensitive to initialization or minibatch order?

Retrospective matched training diagnostic after J196. Holds the world, data,
clean observations, evaluation and hyperparameters fixed and trains a
predeclared 2x2 grid of (init_key, batch_key) cells sequentially:
  - baseline   : (216005, 216004)
  - init_only  : (216105, 216004)
  - batch_only : (216005, 216104)
  - both       : (216105, 216104)

The J196 reference file (``notes/results/clean-gap.json``) is loaded strictly
after prediction for replay verification only.

Usage:
    XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 orch-res run gpu -- \\
        .venv/bin/python -m experiments.fit_sensitivity \\
        [--output-dir notes/results]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from experiments import action_gain as j185
from experiments import action_plans as j183
from experiments import latent_time as j171
from experiments import role_binding as j195
from jepa_play import core

EXPERIMENT_NAME = "J197-fit-sensitivity"
SEED = 216
ARM = j195.ARM
PROJECTION_KEY = 216001
TRAIN_KEY = 216002
TEST_KEY = 216003
TIE_KEY = 216008

GRID_CELLS: tuple[tuple[str, int, int], ...] = (
    ("baseline", 216005, 216004),
    ("init_only", 216105, 216004),
    ("batch_only", 216005, 216104),
    ("both", 216105, 216104),
)
CELL_NAMES: tuple[str, ...] = tuple(name for name, _, _ in GRID_CELLS)
BASELINE_CELL = "baseline"
SINGLE_KEY_CELLS: tuple[str, ...] = ("init_only", "batch_only")
METHODS: tuple[str, ...] = (*CELL_NAMES, "oracle")

# Sensitivity gate constants
BASELINE_CLEAN_SUCCESS = 447
MIN_IMPROVEMENT_COUNT = 26  # >= 5 percentage points (>= 26/512)
PASS_CLEAR_THRESHOLD = 461  # must clear 461/512

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = ROOT / "notes" / "results"
DEFAULT_REFERENCE_PATH = ROOT / "notes" / "results" / "clean-gap.json"


def protocol_config() -> dict[str, Any]:
    return {
        "seed": SEED,
        "arm": ARM,
        "state_dim": j195.STATE_DIM,
        "horizon": j195.HORIZON,
        "num_plans": j195.NUM_PLANS,
        "action_x": j195.ACTION_X,
        "action_y": j195.ACTION_Y,
        "endpoint_tol": j195.ENDPOINT_TOL,
        "leak_tol": j195.LEAK_TOL,
        "projection_key": PROJECTION_KEY,
        "train_key": TRAIN_KEY,
        "test_key": TEST_KEY,
        "tie_key": TIE_KEY,
        "train_sequences": j195.TRAIN_SEQUENCES,
        "train_per_plan": j195.TRAIN_PER_PLAN,
        "train_steps": j195.TRAIN_STEPS,
        "batch_sequences": j195.BATCH_SEQUENCES,
        "learning_rate": j195.LEARNING_RATE,
        "trainable_param_count": j195.TRAINABLE_PARAM_COUNT,
        "test_total": j195.TEST_TOTAL,
        "test_per_plan": j195.TEST_PER_PLAN,
        "grid": [
            {"cell": name, "init_key": init_k, "batch_key": batch_k}
            for name, init_k, batch_k in GRID_CELLS
        ],
        "baseline_clean_success": BASELINE_CLEAN_SUCCESS,
        "min_improvement_count": MIN_IMPROVEMENT_COUNT,
        "pass_clear_threshold": PASS_CLEAR_THRESHOLD,
    }


def _train_and_predict_grid() -> dict[str, Any]:
    """Generate J196 clean data once, train 4 planners sequentially, predict on clean inputs."""
    q_rng = np.random.default_rng(PROJECTION_KEY)
    train_rng = np.random.default_rng(TRAIN_KEY)
    test_rng = np.random.default_rng(TEST_KEY)
    tie_rng = np.random.default_rng(TIE_KEY)

    q = j171.make_projection(q_rng, j195.STATE_DIM)

    # Training data (exact J185 / J195 / J196 generation)
    tr_x0 = train_rng.uniform(0.0, j195.TWO_PI, size=j195.TRAIN_SEQUENCES)
    tr_y0 = train_rng.uniform(0.0, j195.TWO_PI, size=j195.TRAIN_SEQUENCES)
    tr_plan_ids = np.repeat(np.arange(j195.NUM_PLANS, dtype=np.int32), j195.TRAIN_PER_PLAN)
    train_rng.shuffle(tr_plan_ids)
    tr_actions = j183.ALL_PLANS[tr_plan_ids]
    tr_xs, tr_ys = j183.rollout_angles_actions(tr_x0, tr_y0, tr_actions)
    tr_z_traj = np.stack(
        [j171.project_angles(tr_xs[:, t], tr_ys[:, t], q) for t in range(j195.HORIZON + 1)],
        axis=1,
    )

    # Test data (exact J185 / J195 / J196 generation)
    te_x0 = test_rng.uniform(0.0, j195.TWO_PI, size=j195.TEST_TOTAL)
    te_y0 = test_rng.uniform(0.0, j195.TWO_PI, size=j195.TEST_TOTAL)
    hidden_plans = np.repeat(np.arange(j195.NUM_PLANS, dtype=np.int32), j195.TEST_PER_PLAN)
    test_rng.shuffle(hidden_plans)

    te_xs_all, te_ys_all = j183.rollout_all_plans_angles(te_x0, te_y0)
    te_z_all = np.stack(
        [
            j171.project_angles(te_xs_all[:, :, t], te_ys_all[:, :, t], q)
            for t in range(j195.HORIZON + 1)
        ],
        axis=2,
    )
    te_z_start = te_z_all[:, 0, 0, :]
    te_z_end = te_z_all[:, :, j195.HORIZON, :]
    goals = te_z_end[np.arange(j195.TEST_TOTAL), hidden_plans, :]

    split_check = j183.check_split_disjoint(tr_z_traj, te_z_all, j195.LEAK_TOL)
    candidate_order = np.stack(
        [tie_rng.permutation(j195.NUM_PLANS) for _ in range(j195.TEST_TOTAL)], axis=0
    ).astype(np.int32)

    # True clean simulator squared distances
    goals_f64 = goals.astype(np.float64)
    true_sq_dists = np.sum((te_z_end.astype(np.float64) - goals_f64[:, None, :]) ** 2, axis=-1)
    if not np.all(np.isfinite(true_sq_dists)):
        raise ValueError(f"seed {SEED}: nonfinite true squared distances")

    tr_z_jax = jnp.asarray(tr_z_traj)
    tr_actions_jax = jnp.asarray(tr_actions)
    cfg = core.Config(state=j195.STATE_DIM)

    cells: dict[str, Any] = {}
    pred_sq_dists: dict[str, Any] = {}
    for cell_name, init_seed, batch_seed in GRID_CELLS:
        init_key = jax.random.key(init_seed)
        batch_key = jax.random.key(batch_seed)

        init_model = core.Core(cfg, init_key)
        init_v = jnp.zeros((2 * j195.STATE_DIM,), dtype=jnp.float32)
        init_fp = j183.predictor_and_action_fingerprint(init_model, init_v)

        model, v, losses, param_count = j185._fit_arm(
            init_model, tr_z_jax, tr_actions_jax, batch_key, ARM
        )
        if not np.all(np.isfinite(losses)):
            raise ValueError(f"cell {cell_name}: nonfinite training loss")
        final_fp = j183.predictor_and_action_fingerprint(model, v)

        pred_sq = j195._predict_arm_sq_dists(
            model, v, te_z_start, goals, f"seed {SEED} {cell_name}"
        )
        eval_fp = j183.predictor_and_action_fingerprint(model, v)
        if eval_fp != final_fp:
            raise ValueError(f"cell {cell_name}: frozen planner fingerprint drifted during eval")

        cells[cell_name] = {
            "init_key": int(init_seed),
            "batch_key": int(batch_seed),
            "trainable_param_count": int(param_count),
            "init_fingerprint": init_fp,
            "final_fingerprint": final_fp,
            "eval_fingerprint": eval_fp,
            "losses": {
                "final_train_mse": round(float(losses[-1]), 8),
                "mean_last_50_train_mse": round(float(np.mean(losses[-50:])), 8),
                "all_losses_finite": True,
            },
        }
        pred_sq_dists[cell_name] = j195._round_matrix(pred_sq)

    return {
        "seed": SEED,
        "train_sequences": j195.TRAIN_SEQUENCES,
        "train_plan_counts": [int(np.sum(tr_plan_ids == p)) for p in range(j195.NUM_PLANS)],
        "split_check": split_check,
        "cells": cells,
        "hidden_plans": [int(p) for p in hidden_plans],
        "candidate_order": candidate_order.tolist(),
        "true_sq_dists": j195._round_matrix(true_sq_dists),
        "pred_sq_dists": pred_sq_dists,
    }


def _check_fingerprint_pattern(cells: dict[str, Any]) -> dict[str, bool]:
    init_fps = {name: cells[name]["init_fingerprint"] for name in CELL_NAMES}
    final_fps = {name: cells[name]["final_fingerprint"] for name in CELL_NAMES}
    init_pattern_ok = (
        init_fps["baseline"] == init_fps["batch_only"]
        and init_fps["init_only"] == init_fps["both"]
        and init_fps["baseline"] != init_fps["init_only"]
    )
    four_distinct_finals = len(set(final_fps.values())) == len(CELL_NAMES)
    return {
        "init_fingerprint_pattern_valid": bool(init_pattern_ok),
        "four_distinct_final_fingerprints": bool(four_distinct_finals),
    }


def _verify_against_reference(rec: dict[str, Any], reference_path: Path) -> dict[str, Any]:
    """Verify baseline cell against J196 clean-gap reference strictly after prediction."""
    ref_payload = json.loads(reference_path.read_text(encoding="utf-8"))
    ref_rec = ref_payload["record"]

    co = np.asarray(rec["candidate_order"], dtype=np.int32)
    ref_co = np.asarray(ref_rec["candidate_order"], dtype=np.int32)
    ref_clean_sq = np.asarray(ref_rec["pred_sq_dists"]["clean_clean"], dtype=np.float64)
    base_sq = np.asarray(rec["pred_sq_dists"][BASELINE_CELL], dtype=np.float64)

    ref_choices, _ = j195._choose_with_tie_order(ref_clean_sq, ref_co)
    base_choices, _ = j195._choose_with_tie_order(base_sq, co)

    fp_checks = _check_fingerprint_pattern(rec["cells"])
    checks = {
        "baseline_final_fingerprint_match": bool(
            rec["cells"][BASELINE_CELL]["final_fingerprint"]
            == ref_rec["planner"]["final_fingerprint"]
        ),
        "baseline_clean_choices_exact": bool(np.array_equal(base_choices, ref_choices)),
        "true_sq_dists_exact": bool(rec["true_sq_dists"] == ref_rec["true_sq_dists"]),
        "hidden_plans_exact": bool(rec["hidden_plans"] == ref_rec["hidden_plans"]),
        "candidate_order_exact": bool(rec["candidate_order"] == ref_rec["candidate_order"]),
        "split_passed": bool(rec["split_check"]["passed"]),
        "init_fingerprint_pattern_valid": fp_checks["init_fingerprint_pattern_valid"],
        "four_distinct_final_fingerprints": fp_checks["four_distinct_final_fingerprints"],
    }
    mismatches = [k for k, v in checks.items() if not v]
    return {
        "matched": bool(len(mismatches) == 0),
        "checks": checks,
        "mismatches": mismatches,
        "reference_final_planner_fingerprint": ref_rec["planner"]["final_fingerprint"],
    }


def _validate_record(rec: dict[str, Any]) -> None:
    if rec.get("seed") != SEED:
        raise ValueError(f"bad seed: {rec.get('seed')!r}")
    if rec.get("train_sequences") != j195.TRAIN_SEQUENCES:
        raise ValueError("bad train_sequences")
    tpc = rec.get("train_plan_counts", [])
    if len(tpc) != j195.NUM_PLANS or any(c != j195.TRAIN_PER_PLAN for c in tpc):
        raise ValueError("unbalanced train_plan_counts")

    split = rec.get("split_check", {})
    minima = [
        split.get("min_train_test_linf"),
        split.get("min_train_start_dup_linf"),
        split.get("min_test_start_dup_linf"),
    ]
    if (
        split.get("train_frames") != j195.HORIZON + 1
        or split.get("test_plans") != j195.NUM_PLANS
        or split.get("test_frames") != j195.HORIZON + 1
        or split.get("tolerance") != j195.LEAK_TOL
        or not all(j195._is_finite_number(m) and m >= 0 for m in minima)
        or split.get("passed") is not (min(minima) >= j195.LEAK_TOL)
    ):
        raise ValueError("inconsistent split_check")

    cells = rec.get("cells", {})
    if list(cells.keys()) != list(CELL_NAMES):
        raise ValueError("cells must match predeclared 2x2 grid order")
    for cell_name, init_k, batch_k in GRID_CELLS:
        c = cells[cell_name]
        if c.get("init_key") != init_k or c.get("batch_key") != batch_k:
            raise ValueError(f"bad keys for cell {cell_name}")
        if c.get("trainable_param_count") != j195.TRAINABLE_PARAM_COUNT:
            raise ValueError(f"bad trainable_param_count for cell {cell_name}")
        j195._check_fingerprint(c.get("init_fingerprint"), f"{cell_name}.init_fingerprint")
        j195._check_fingerprint(c.get("final_fingerprint"), f"{cell_name}.final_fingerprint")
        j195._check_fingerprint(c.get("eval_fingerprint"), f"{cell_name}.eval_fingerprint")
        if c["eval_fingerprint"] != c["final_fingerprint"]:
            raise ValueError(f"fingerprint drift in cell {cell_name}")
        loss = c.get("losses", {})
        if loss.get("all_losses_finite") is not True:
            raise ValueError(f"nonfinite loss flag in cell {cell_name}")
        for lk in ("final_train_mse", "mean_last_50_train_mse"):
            if not j195._is_finite_number(loss.get(lk)) or loss[lk] < 0:
                raise ValueError(f"invalid {lk} in cell {cell_name}")

    hp = rec.get("hidden_plans", [])
    if len(hp) != j195.TEST_TOTAL or not all(type(p) is int and 0 <= p < j195.NUM_PLANS for p in hp):
        raise ValueError("invalid hidden_plans")
    for p in range(j195.NUM_PLANS):
        if sum(1 for v in hp if v == p) != j195.TEST_PER_PLAN:
            raise ValueError(f"unbalanced hidden plan {p}")

    co = np.asarray(rec.get("candidate_order", []))
    if (
        co.dtype.kind not in "iu"
        or co.shape != (j195.TEST_TOTAL, j195.NUM_PLANS)
        or np.any(co < 0)
        or np.any(co >= j195.NUM_PLANS)
    ):
        raise ValueError("bad candidate_order")
    expected_perm = np.arange(j195.NUM_PLANS, dtype=np.int32)
    for i in range(j195.TEST_TOTAL):
        if not np.array_equal(np.sort(co[i]), expected_perm):
            raise ValueError(f"candidate_order[{i}] is not a permutation")

    td = np.asarray(rec.get("true_sq_dists", []), dtype=np.float64)
    if td.shape != (j195.TEST_TOTAL, j195.NUM_PLANS) or not np.all(np.isfinite(td)) or np.any(td < 0):
        raise ValueError("bad true_sq_dists")
    if np.any(td[np.arange(j195.TEST_TOTAL), hp] != 0):
        raise ValueError("hidden plan must reach its exact goal")

    pd_map = rec.get("pred_sq_dists", {})
    if set(pd_map.keys()) != set(CELL_NAMES):
        raise ValueError("incomplete pred_sq_dists")
    for name in CELL_NAMES:
        mat = np.asarray(pd_map.get(name, []), dtype=np.float64)
        if mat.shape != (j195.TEST_TOTAL, j195.NUM_PLANS) or not np.all(np.isfinite(mat)) or np.any(mat < 0):
            raise ValueError(f"bad pred_sq_dists[{name}]")


def evaluate_payload(
    payload: dict[str, Any], *, reference_path: Path | None = DEFAULT_REFERENCE_PATH
) -> dict[str, Any]:
    """Validate and independently replay a J197 payload from stored distances."""
    if payload.get("experiment") != EXPERIMENT_NAME:
        raise ValueError(f"bad experiment name: {payload.get('experiment')!r}")
    if payload.get("config") != protocol_config():
        raise ValueError("wrong config")

    rec = payload.get("record")
    if not isinstance(rec, dict):
        raise ValueError("missing record")
    _validate_record(rec)

    ref_ver = payload.get("reference_verification")
    if not isinstance(ref_ver, dict):
        raise ValueError("missing reference_verification")
    checks = ref_ver.get("checks", {})
    required_checks = (
        "baseline_final_fingerprint_match",
        "baseline_clean_choices_exact",
        "true_sq_dists_exact",
        "hidden_plans_exact",
        "candidate_order_exact",
        "split_passed",
        "init_fingerprint_pattern_valid",
        "four_distinct_final_fingerprints",
    )
    if set(checks.keys()) != set(required_checks) or not all(isinstance(v, bool) for v in checks.values()):
        raise ValueError("invalid reference_verification.checks")
    expected_mismatches = [k for k in required_checks if not checks[k]]
    if ref_ver.get("mismatches") != expected_mismatches:
        raise ValueError("inconsistent reference_verification.mismatches")
    matched = len(expected_mismatches) == 0
    if ref_ver.get("matched") is not matched:
        raise ValueError("inconsistent reference_verification.matched")

    if reference_path is not None and ref_ver != _verify_against_reference(rec, reference_path):
        raise ValueError("inconsistent reference_verification against J196")

    true_sq = np.asarray(rec["true_sq_dists"], dtype=np.float64)
    hidden = np.asarray(rec["hidden_plans"], dtype=np.int32)
    co = np.asarray(rec["candidate_order"], dtype=np.int32)
    tol_sq = j195.ENDPOINT_TOL ** 2
    rows = np.arange(j195.TEST_TOTAL)

    choices: dict[str, np.ndarray] = {}
    ties: dict[str, np.ndarray] = {}
    for name in CELL_NAMES:
        mat = np.asarray(rec["pred_sq_dists"][name], dtype=np.float64)
        choices[name], ties[name] = j195._choose_with_tie_order(mat, co)
    choices["oracle"], ties["oracle"] = j195._choose_with_tie_order(true_sq, co)

    ok_map: dict[str, np.ndarray] = {
        name: (true_sq[rows, choices[name]] <= tol_sq) for name in METHODS
    }
    base_ch = choices[BASELINE_CELL]
    base_ok = ok_map[BASELINE_CELL]
    base_miss = ~base_ok

    cells_summary: dict[str, Any] = {}
    for name in METHODS:
        ch = choices[name]
        ok = ok_map[name]
        h1 = int(np.sum(ch == hidden))
        agree = int(np.sum(ch == base_ch))
        repaired = int(np.sum(base_miss & ok))
        newly_broken = int(np.sum(base_ok & ~ok))
        cells_summary[name] = {
            "success_count": int(np.sum(ok)),
            "total": j195.TEST_TOTAL,
            "success_rate": float(np.mean(ok)),
            "hidden_top1_count": h1,
            "hidden_top1_rate": float(h1 / j195.TEST_TOTAL),
            "ties": int(np.sum(ties[name])),
            "baseline_agreement_count": agree,
            "baseline_agreement_rate": float(agree / j195.TEST_TOTAL),
            "repaired": repaired,
            "newly_broken": newly_broken,
            "delta_vs_baseline": int(np.sum(ok)) - int(np.sum(base_ok)),
        }

    c_base = cells_summary["baseline"]["success_count"]
    c_init = cells_summary["init_only"]["success_count"]
    c_batch = cells_summary["batch_only"]["success_count"]
    c_both = cells_summary["both"]["success_count"]

    paired_diffs = {
        "init_at_base_batch": c_init - c_base,
        "init_at_alt_batch": c_both - c_batch,
        "batch_at_base_init": c_batch - c_base,
        "batch_at_alt_init": c_both - c_init,
        "difference_in_differences": (c_both - c_batch) - (c_init - c_base),
    }

    init_pass = bool(
        (c_init - BASELINE_CLEAN_SUCCESS) >= MIN_IMPROVEMENT_COUNT and c_init >= PASS_CLEAR_THRESHOLD
    )
    batch_pass = bool(
        (c_batch - BASELINE_CLEAN_SUCCESS) >= MIN_IMPROVEMENT_COUNT and c_batch >= PASS_CLEAR_THRESHOLD
    )
    oracle_perfect = bool(cells_summary["oracle"]["success_count"] == j195.TEST_TOTAL)

    if not matched or not oracle_perfect:
        verdict = "INCONCLUSIVE"
        sensitive = False
    elif init_pass or batch_pass:
        verdict = "SENSITIVE"
        sensitive = True
    else:
        verdict = "NOT_SENSITIVE"
        sensitive = False

    computed_summary = {
        "verdict": verdict,
        "sensitive": sensitive,
        "matched_reference": matched,
        "oracle_perfect": oracle_perfect,
        "init_only_delta_vs_baseline": c_init - c_base,
        "init_only_passes_gate": init_pass,
        "batch_only_delta_vs_baseline": c_batch - c_base,
        "batch_only_passes_gate": batch_pass,
        "joint_change_delta_vs_baseline": c_both - c_base,
        "paired_differences": paired_diffs,
        "cells": cells_summary,
    }

    stored_summary = payload.get("summary")
    if stored_summary is not None and stored_summary != computed_summary:
        raise ValueError("inconsistent summary")

    return computed_summary


def _build_markdown(payload: dict[str, Any], summary: dict[str, Any]) -> str:
    rec = payload["record"]
    ref_ver = payload["reference_verification"]
    pd = summary["paired_differences"]

    lines = [
        f"# {EXPERIMENT_NAME}",
        "",
        f"Verdict: **{summary['verdict']}** (sensitive={summary['sensitive']})",
        f"Seed: {SEED} | Reference matched: {summary['matched_reference']} | Oracle perfect: {summary['oracle_perfect']}",
        "",
        "## Replay verification against J196",
        "",
    ]
    for k, v in ref_ver["checks"].items():
        lines.append(f"- `{k}`: {v}")
    lines.extend([
        "",
        "## 2x2 (init_key, batch_key) grid results",
        "",
        "| Cell | init_key | batch_key | Success | Rate | Ties | Base Agree | Repaired | New Errors | Delta | Final MSE | Mean Last 50 MSE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for name in CELL_NAMES:
        c = rec["cells"][name]
        s = summary["cells"][name]
        loss = c["losses"]
        lines.append(
            f"| `{name}` | {c['init_key']} | {c['batch_key']} "
            f"| {s['success_count']}/{s['total']} | {100*s['success_rate']:.2f}% "
            f"| {s['ties']} | {s['baseline_agreement_count']}/{s['total']} "
            f"| {s['repaired']} | {s['newly_broken']} | {s['delta_vs_baseline']:+d} "
            f"| {loss['final_train_mse']} | {loss['mean_last_50_train_mse']} |"
        )
    o = summary["cells"]["oracle"]
    lines.append(
        f"| `oracle` | - | - | {o['success_count']}/{o['total']} | {100*o['success_rate']:.2f}% "
        f"| {o['ties']} | {o['baseline_agreement_count']}/{o['total']} "
        f"| {o['repaired']} | {o['newly_broken']} | {o['delta_vs_baseline']:+d} | - | - |"
    )
    lines.extend([
        "",
        "## Sensitivity gate breakdown",
        "",
        f"- Gate: matched AND oracle perfect AND (>= +{MIN_IMPROVEMENT_COUNT} over {BASELINE_CLEAN_SUCCESS}/512 AND >= {PASS_CLEAR_THRESHOLD}/512) on at least one single-key change.",
        f"- `init_only` (216105, 216004): delta={summary['init_only_delta_vs_baseline']:+d}, passes={summary['init_only_passes_gate']}",
        f"- `batch_only` (216005, 216104): delta={summary['batch_only_delta_vs_baseline']:+d}, passes={summary['batch_only_passes_gate']}",
        f"- `both` (216105, 216104, descriptive only): delta={summary['joint_change_delta_vs_baseline']:+d}",
        "",
        "## Paired single-factor differences (counts)",
        "",
        f"- `init_at_base_batch` (`init_only - baseline`): {pd['init_at_base_batch']:+d}",
        f"- `init_at_alt_batch` (`both - batch_only`): {pd['init_at_alt_batch']:+d}",
        f"- `batch_at_base_init` (`batch_only - baseline`): {pd['batch_at_base_init']:+d}",
        f"- `batch_at_alt_init` (`both - init_only`): {pd['batch_at_alt_init']:+d}",
        f"- `difference_in_differences` (`(both - batch_only) - (init_only - baseline)`): {pd['difference_in_differences']:+d}",
        "",
        "## Fingerprints",
        "",
        "| Cell | Init Fingerprint | Final Fingerprint |",
        "|---|---|---|",
    ])
    for name in CELL_NAMES:
        c = rec["cells"][name]
        lines.append(f"| `{name}` | `{c['init_fingerprint']}` | `{c['final_fingerprint']}` |")
    lines.extend([
        "",
        "## Disclosures",
        "- Retrospective matched training diagnostic of J195/J196 seed 216 only.",
        "- No checkpoint selection, fresh generalization claim, or claim that one factor dominates across worlds.",
        "- J196 reference file is loaded only after prediction for replay verification.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=EXPERIMENT_NAME)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--reference-path", type=Path, default=DEFAULT_REFERENCE_PATH)
    args = parser.parse_args()

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Train all 4 grid cells sequentially and predict BEFORE touching reference file
    rec = _train_and_predict_grid()

    # 2) Verify baseline cell against J196 reference strictly after prediction
    ref_ver = _verify_against_reference(rec, args.reference_path)

    payload: dict[str, Any] = {
        "experiment": EXPERIMENT_NAME,
        "config": protocol_config(),
        "record": rec,
        "reference_verification": ref_ver,
    }
    summary = evaluate_payload(payload, reference_path=args.reference_path)
    payload["summary"] = summary
    evaluate_payload(payload, reference_path=args.reference_path)

    json_path = out_dir / "fit-sensitivity.json"
    md_path = out_dir / "fit-sensitivity.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_path.write_text(_build_markdown(payload, summary), encoding="utf-8")

    print(
        f"{EXPERIMENT_NAME}: {summary['verdict']} (matched={summary['matched_reference']}, "
        f"init_delta={summary['init_only_delta_vs_baseline']:+d}, "
        f"batch_delta={summary['batch_only_delta_vs_baseline']:+d}, "
        f"both_delta={summary['joint_change_delta_vs_baseline']:+d}) -> {json_path}"
    )
    for name in METHODS:
        s = summary["cells"][name]
        print(
            f"  {name:11s}: {s['success_count']:3d}/512 ({100*s['success_rate']:5.1f}%) "
            f"ties={s['ties']} agree={s['baseline_agreement_count']:3d} "
            f"repaired={s['repaired']:2d} broken={s['newly_broken']:2d} "
            f"delta={s['delta_vs_baseline']:+d}"
        )


if __name__ == "__main__":
    main()

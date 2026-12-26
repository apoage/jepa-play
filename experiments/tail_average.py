"""J198: Can one fixed tail weight average stabilize the weak J197 fit?

Retrospective paired intervention on J197. Holds the exact J197 world, data,
clean observations, evaluation, hyperparameters, and 2x2 (init_key, batch_key)
grid fixed. Instruments the J185 training loop locally to accumulate an
unweighted float32 arithmetic mean of all trainable predictor and action vector
leaves after updates 1801..2000 inclusive (zero-based indices 1800..1999) with
zero feedback into training.

The J197 reference file (``notes/results/fit-sensitivity.json``) is loaded
strictly after prediction for replay verification only.

Usage:
    XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 orch-res run gpu -- \\
        .venv/bin/python -m experiments.tail_average \\
        [--output-dir notes/results]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments import action_gain as j185
from experiments import action_plans as j183
from experiments import fit_sensitivity as j197
from experiments import latent_time as j171
from experiments import role_binding as j195
from jepa_play import core

EXPERIMENT_NAME = "J198-tail-average"
SEED = j197.SEED
ARM = j197.ARM
PROJECTION_KEY = j197.PROJECTION_KEY
TRAIN_KEY = j197.TRAIN_KEY
TEST_KEY = j197.TEST_KEY
TIE_KEY = j197.TIE_KEY

GRID_CELLS = j197.GRID_CELLS
CELL_NAMES = j197.CELL_NAMES
BASELINE_CELL = j197.BASELINE_CELL
OTHER_CELLS: tuple[str, ...] = tuple(name for name in CELL_NAMES if name != BASELINE_CELL)
VARIANTS: tuple[str, ...] = ("terminal", "averaged")

# Tail average window (zero-based inclusive start, exclusive end)
AVG_START_STEP = 1800  # after update 1801
AVG_END_STEP = 2000    # after update 2000 inclusive
AVG_COUNT = AVG_END_STEP - AVG_START_STEP  # 200

# Stabilization gate constants
BASELINE_CLEAN_SUCCESS = 447
MIN_BASELINE_IMPROVEMENT = 26  # >= +26 over 447/512
MAX_OTHER_LOSS = 5             # each other averaged cell loses <= 5 vs own terminal

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = ROOT / "notes" / "results"
DEFAULT_REFERENCE_PATH = ROOT / "notes" / "results" / "fit-sensitivity.json"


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
        "avg_start_step_zero_based": AVG_START_STEP,
        "avg_end_step_zero_based_exclusive": AVG_END_STEP,
        "avg_sample_count": AVG_COUNT,
        "baseline_clean_success": BASELINE_CLEAN_SUCCESS,
        "min_baseline_improvement": MIN_BASELINE_IMPROVEMENT,
        "max_other_loss": MAX_OTHER_LOSS,
    }


def _fit_arm_with_tail_avg(
    init_model: core.Core,
    j_train_z: jax.Array,
    j_train_actions: jax.Array,
    batch_key: jax.Array,
    arm: str,
    *,
    train_steps: int = j195.TRAIN_STEPS,
    batch_sequences: int = j195.BATCH_SEQUENCES,
    learning_rate: float = j195.LEARNING_RATE,
    avg_start_step: int = AVG_START_STEP,
    avg_end_step: int = AVG_END_STEP,
) -> tuple[core.Core, jax.Array, core.Core, jax.Array, np.ndarray, int, int]:
    """Train predictor + zero-init v with exact J185 equations and accumulate tail mean.

    Accumulates the unweighted float32 arithmetic mean of all trainable predictor
    and action vector leaves strictly after updates [avg_start_step, avg_end_step)
    with zero feedback into the training trajectory or optimizer state.
    """
    filter_spec = j171.make_predictor_filter_spec(init_model)
    init_pred_params, frozen = eqx.partition(init_model, filter_spec)
    init_action_vec = jnp.zeros((2 * j195.STATE_DIM,), dtype=jnp.float32)
    init_trainable = (init_pred_params, init_action_vec)
    trainable_param_count = j171.count_array_leaves(init_trainable)

    init_avg_sum = jax.tree_util.tree_map(
        lambda x: jnp.zeros_like(x, dtype=jnp.float32) if eqx.is_array(x) else x,
        init_trainable,
    )
    init_avg_count = jnp.array(0, dtype=jnp.int32)

    optimizer = optax.adam(learning_rate)
    opt_state = optimizer.init(init_trainable)
    n_seq = j_train_z.shape[0]

    def loss_fn(params, z_seq_b, acts_b):
        pred_p, v = params
        m = eqx.combine(pred_p, frozen)
        preds = j185.predict_action_batch(m, v, z_seq_b[:, 0, :], acts_b, arm)
        targets = z_seq_b[:, 1:, :]
        return jnp.mean((preds - targets) ** 2)

    @jax.jit
    def loop(params, state, key, avg_sum, avg_count):
        def body(carry, step_idx):
            p, s, a_sum, a_cnt = carry
            k = jax.random.fold_in(key, step_idx)
            idx = jax.random.randint(k, (batch_sequences,), 0, n_seq)
            loss, grads = jax.value_and_grad(loss_fn)(p, j_train_z[idx], j_train_actions[idx])
            updates, s = optimizer.update(grads, s, p)
            p = optax.apply_updates(p, updates)

            in_window = (step_idx >= avg_start_step) & (step_idx < avg_end_step)
            a_sum = jax.lax.cond(
                in_window,
                lambda acc: jax.tree_util.tree_map(
                    lambda x, y: x + y.astype(jnp.float32) if eqx.is_array(x) else x,
                    acc,
                    p,
                ),
                lambda acc: acc,
                a_sum,
            )
            a_cnt = a_cnt + in_window.astype(jnp.int32)
            return (p, s, a_sum, a_cnt), loss

        (p, s, a_sum, a_cnt), losses = jax.lax.scan(
            body, (params, state, avg_sum, avg_count), jnp.arange(train_steps)
        )
        return p, s, a_sum, a_cnt, losses

    (final_pred_params, final_v), _, avg_sum, avg_count, losses = loop(
        init_trainable, opt_state, batch_key, init_avg_sum, init_avg_count
    )
    count_int = int(avg_count)
    denom = jnp.float32(count_int)
    avg_trainable = jax.tree_util.tree_map(
        lambda x: (x / denom) if eqx.is_array(x) else x,
        avg_sum,
    )
    avg_pred_params, avg_v = avg_trainable

    terminal_model = eqx.combine(final_pred_params, frozen)
    avg_model = eqx.combine(avg_pred_params, frozen)
    return (
        terminal_model,
        final_v,
        avg_model,
        avg_v,
        np.asarray(losses, dtype=np.float64),
        trainable_param_count,
        count_int,
    )


def _train_and_predict_grid() -> dict[str, Any]:
    """Generate J197 clean data once, train 4 planners with tail averaging, predict on clean inputs."""
    q_rng = np.random.default_rng(PROJECTION_KEY)
    train_rng = np.random.default_rng(TRAIN_KEY)
    test_rng = np.random.default_rng(TEST_KEY)
    tie_rng = np.random.default_rng(TIE_KEY)

    q = j171.make_projection(q_rng, j195.STATE_DIM)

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

        term_model, term_v, avg_model, avg_v, losses, param_count, avg_count = _fit_arm_with_tail_avg(
            init_model, tr_z_jax, tr_actions_jax, batch_key, ARM
        )
        if not np.all(np.isfinite(losses)):
            raise ValueError(f"cell {cell_name}: nonfinite training loss")

        term_fp = j183.predictor_and_action_fingerprint(term_model, term_v)
        avg_fp = j183.predictor_and_action_fingerprint(avg_model, avg_v)

        term_pred_sq = j195._predict_arm_sq_dists(
            term_model, term_v, te_z_start, goals, f"seed {SEED} {cell_name} terminal"
        )
        avg_pred_sq = j195._predict_arm_sq_dists(
            avg_model, avg_v, te_z_start, goals, f"seed {SEED} {cell_name} averaged"
        )

        term_eval_fp = j183.predictor_and_action_fingerprint(term_model, term_v)
        avg_eval_fp = j183.predictor_and_action_fingerprint(avg_model, avg_v)
        if term_eval_fp != term_fp:
            raise ValueError(f"cell {cell_name}: terminal fingerprint drifted during eval")
        if avg_eval_fp != avg_fp:
            raise ValueError(f"cell {cell_name}: averaged fingerprint drifted during eval")

        cells[cell_name] = {
            "init_key": int(init_seed),
            "batch_key": int(batch_seed),
            "trainable_param_count": int(param_count),
            "avg_sample_count": int(avg_count),
            "init_fingerprint": init_fp,
            "final_fingerprint": term_fp,
            "eval_fingerprint": term_eval_fp,
            "averaged_fingerprint": avg_fp,
            "averaged_eval_fingerprint": avg_eval_fp,
            "losses": {
                "final_train_mse": round(float(losses[-1]), 8),
                "mean_last_50_train_mse": round(float(np.mean(losses[-50:])), 8),
                "mean_window_200_train_mse": round(float(np.mean(losses[AVG_START_STEP:AVG_END_STEP])), 8),
                "all_losses_finite": True,
            },
        }
        pred_sq_dists[cell_name] = {
            "terminal": j195._round_matrix(term_pred_sq),
            "averaged": j195._round_matrix(avg_pred_sq),
        }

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
    avg_count_ok = all(cells[name]["avg_sample_count"] == AVG_COUNT for name in CELL_NAMES)
    return {
        "init_fingerprint_pattern_valid": bool(init_pattern_ok),
        "four_distinct_final_fingerprints": bool(four_distinct_finals),
        "avg_sample_count_exact": bool(avg_count_ok),
    }


def _verify_against_reference(rec: dict[str, Any], reference_path: Path) -> dict[str, Any]:
    """Verify all 4 terminal cells against J197 reference strictly after prediction."""
    ref_payload = json.loads(reference_path.read_text(encoding="utf-8"))
    ref_rec = ref_payload["record"]

    co = np.asarray(rec["candidate_order"], dtype=np.int32)
    ref_co = np.asarray(ref_rec["candidate_order"], dtype=np.int32)

    all_final_fp_match = all(
        rec["cells"][name]["final_fingerprint"] == ref_rec["cells"][name]["final_fingerprint"]
        for name in CELL_NAMES
    )
    all_choices_exact = True
    for name in CELL_NAMES:
        ref_sq = np.asarray(ref_rec["pred_sq_dists"][name], dtype=np.float64)
        cur_sq = np.asarray(rec["pred_sq_dists"][name]["terminal"], dtype=np.float64)
        ref_ch, _ = j195._choose_with_tie_order(ref_sq, ref_co)
        cur_ch, _ = j195._choose_with_tie_order(cur_sq, co)
        if not np.array_equal(cur_ch, ref_ch):
            all_choices_exact = False
            break

    fp_checks = _check_fingerprint_pattern(rec["cells"])
    checks = {
        "all_four_final_fingerprints_match": bool(all_final_fp_match),
        "all_four_terminal_choices_exact": bool(all_choices_exact),
        "true_sq_dists_exact": bool(rec["true_sq_dists"] == ref_rec["true_sq_dists"]),
        "hidden_plans_exact": bool(rec["hidden_plans"] == ref_rec["hidden_plans"]),
        "candidate_order_exact": bool(rec["candidate_order"] == ref_rec["candidate_order"]),
        "split_passed": bool(rec["split_check"]["passed"]),
        "init_fingerprint_pattern_valid": fp_checks["init_fingerprint_pattern_valid"],
        "four_distinct_final_fingerprints": fp_checks["four_distinct_final_fingerprints"],
        "avg_sample_count_exact": fp_checks["avg_sample_count_exact"],
    }
    mismatches = [k for k, v in checks.items() if not v]
    return {
        "matched": bool(len(mismatches) == 0),
        "checks": checks,
        "mismatches": mismatches,
        "reference_final_fingerprints": {
            name: ref_rec["cells"][name]["final_fingerprint"] for name in CELL_NAMES
        },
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
        if not isinstance(c.get("avg_sample_count"), int) or isinstance(c.get("avg_sample_count"), bool):
            raise ValueError(f"bad avg_sample_count for cell {cell_name}")
        for fp_key in (
            "init_fingerprint",
            "final_fingerprint",
            "eval_fingerprint",
            "averaged_fingerprint",
            "averaged_eval_fingerprint",
        ):
            j195._check_fingerprint(c.get(fp_key), f"{cell_name}.{fp_key}")
        if c["eval_fingerprint"] != c["final_fingerprint"]:
            raise ValueError(f"fingerprint drift in cell {cell_name} terminal")
        if c["averaged_eval_fingerprint"] != c["averaged_fingerprint"]:
            raise ValueError(f"fingerprint drift in cell {cell_name} averaged")
        loss = c.get("losses", {})
        if loss.get("all_losses_finite") is not True:
            raise ValueError(f"nonfinite loss flag in cell {cell_name}")
        for lk in ("final_train_mse", "mean_last_50_train_mse", "mean_window_200_train_mse"):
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
        vmap = pd_map.get(name, {})
        if set(vmap.keys()) != set(VARIANTS):
            raise ValueError(f"bad pred_sq_dists variants for {name}")
        for var in VARIANTS:
            mat = np.asarray(vmap.get(var, []), dtype=np.float64)
            if mat.shape != (j195.TEST_TOTAL, j195.NUM_PLANS) or not np.all(np.isfinite(mat)) or np.any(mat < 0):
                raise ValueError(f"bad pred_sq_dists[{name}][{var}]")


def evaluate_payload(
    payload: dict[str, Any], *, reference_path: Path | None = DEFAULT_REFERENCE_PATH
) -> dict[str, Any]:
    """Validate and independently replay a J198 payload from stored distances."""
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
        "all_four_final_fingerprints_match",
        "all_four_terminal_choices_exact",
        "true_sq_dists_exact",
        "hidden_plans_exact",
        "candidate_order_exact",
        "split_passed",
        "init_fingerprint_pattern_valid",
        "four_distinct_final_fingerprints",
        "avg_sample_count_exact",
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
        raise ValueError("inconsistent reference_verification against J197")

    true_sq = np.asarray(rec["true_sq_dists"], dtype=np.float64)
    hidden = np.asarray(rec["hidden_plans"], dtype=np.int32)
    co = np.asarray(rec["candidate_order"], dtype=np.int32)
    tol_sq = j195.ENDPOINT_TOL ** 2
    rows = np.arange(j195.TEST_TOTAL)

    oracle_ch, oracle_ties = j195._choose_with_tie_order(true_sq, co)
    oracle_ok = true_sq[rows, oracle_ch] <= tol_sq
    oracle_count = int(np.sum(oracle_ok))
    oracle_perfect = bool(oracle_count == j195.TEST_TOTAL)

    cells_summary: dict[str, Any] = {}
    term_counts: dict[str, int] = {}
    avg_counts: dict[str, int] = {}

    for name in CELL_NAMES:
        t_mat = np.asarray(rec["pred_sq_dists"][name]["terminal"], dtype=np.float64)
        a_mat = np.asarray(rec["pred_sq_dists"][name]["averaged"], dtype=np.float64)
        t_ch, t_ties = j195._choose_with_tie_order(t_mat, co)
        a_ch, a_ties = j195._choose_with_tie_order(a_mat, co)
        t_ok = true_sq[rows, t_ch] <= tol_sq
        a_ok = true_sq[rows, a_ch] <= tol_sq

        t_sc = int(np.sum(t_ok))
        a_sc = int(np.sum(a_ok))
        term_counts[name] = t_sc
        avg_counts[name] = a_sc

        agree = int(np.sum(a_ch == t_ch))
        repaired = int(np.sum((~t_ok) & a_ok))
        newly_broken = int(np.sum(t_ok & (~a_ok)))
        t_h1 = int(np.sum(t_ch == hidden))
        a_h1 = int(np.sum(a_ch == hidden))

        cells_summary[name] = {
            "terminal": {
                "success_count": t_sc,
                "total": j195.TEST_TOTAL,
                "success_rate": float(t_sc / j195.TEST_TOTAL),
                "hidden_top1_count": t_h1,
                "hidden_top1_rate": float(t_h1 / j195.TEST_TOTAL),
                "ties": int(np.sum(t_ties)),
            },
            "averaged": {
                "success_count": a_sc,
                "total": j195.TEST_TOTAL,
                "success_rate": float(a_sc / j195.TEST_TOTAL),
                "hidden_top1_count": a_h1,
                "hidden_top1_rate": float(a_h1 / j195.TEST_TOTAL),
                "ties": int(np.sum(a_ties)),
            },
            "delta_avg_minus_terminal": a_sc - t_sc,
            "agreement_count": agree,
            "agreement_rate": float(agree / j195.TEST_TOTAL),
            "repaired": repaired,
            "newly_broken": newly_broken,
        }

    baseline_delta_vs_ref = avg_counts[BASELINE_CELL] - BASELINE_CLEAN_SUCCESS
    baseline_improves_ge_26 = bool(baseline_delta_vs_ref >= MIN_BASELINE_IMPROVEMENT)
    other_cell_losses = {
        name: term_counts[name] - avg_counts[name] for name in OTHER_CELLS
    }
    other_cells_within_limit = bool(
        all(loss <= MAX_OTHER_LOSS for loss in other_cell_losses.values())
    )

    worst_before = min(term_counts.values())
    worst_after = min(avg_counts.values())

    if not matched or not oracle_perfect:
        verdict = "INCONCLUSIVE"
        stabilized = False
    elif baseline_improves_ge_26 and other_cells_within_limit:
        verdict = "PASS"
        stabilized = True
    else:
        verdict = "FAIL"
        stabilized = False

    computed_summary = {
        "verdict": verdict,
        "stabilized": stabilized,
        "matched_reference": matched,
        "oracle_perfect": oracle_perfect,
        "oracle_success_count": oracle_count,
        "oracle_ties": int(np.sum(oracle_ties)),
        "baseline_avg_delta_vs_447": baseline_delta_vs_ref,
        "baseline_improves_ge_26": baseline_improves_ge_26,
        "other_cell_losses_vs_terminal": other_cell_losses,
        "other_cells_within_5_loss": other_cells_within_limit,
        "worst_cell_before": worst_before,
        "worst_cell_after": worst_after,
        "cells": cells_summary,
    }

    stored_summary = payload.get("summary")
    if stored_summary is not None and stored_summary != computed_summary:
        raise ValueError("inconsistent summary")

    return computed_summary


def _build_markdown(payload: dict[str, Any], summary: dict[str, Any]) -> str:
    rec = payload["record"]
    ref_ver = payload["reference_verification"]

    lines = [
        f"# {EXPERIMENT_NAME}",
        "",
        f"Verdict: **{summary['verdict']}** (stabilized={summary['stabilized']})",
        f"Seed: {SEED} | Reference matched: {summary['matched_reference']} | Oracle: {summary['oracle_success_count']}/512",
        f"Worst cell: **{summary['worst_cell_before']}/512** (terminal) -> **{summary['worst_cell_after']}/512** (averaged)",
        "",
        "## Replay verification against J197",
        "",
    ]
    for k, v in ref_ver["checks"].items():
        lines.append(f"- `{k}`: {v}")
    lines.extend([
        "",
        "## Paired terminal vs tail-averaged results (window 1800..1999, N=200)",
        "",
        "| Cell | init_key | batch_key | Terminal | Averaged | Delta | Ties (T/A) | Agree | Repaired | New Errors | Final MSE | Mean Last 50 | Mean Win 200 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for name in CELL_NAMES:
        c = rec["cells"][name]
        s = summary["cells"][name]
        t = s["terminal"]
        a = s["averaged"]
        loss = c["losses"]
        lines.append(
            f"| `{name}` | {c['init_key']} | {c['batch_key']} "
            f"| {t['success_count']}/{t['total']} ({100*t['success_rate']:.2f}%) "
            f"| {a['success_count']}/{a['total']} ({100*a['success_rate']:.2f}%) "
            f"| {s['delta_avg_minus_terminal']:+d} "
            f"| {t['ties']}/{a['ties']} "
            f"| {s['agreement_count']}/{t['total']} "
            f"| {s['repaired']} | {s['newly_broken']} "
            f"| {loss['final_train_mse']} | {loss['mean_last_50_train_mse']} | {loss['mean_window_200_train_mse']} |"
        )
    lines.extend([
        "",
        "## Stabilization gate breakdown",
        "",
        f"- Gate: matched AND oracle perfect AND baseline averaged >= {BASELINE_CLEAN_SUCCESS + MIN_BASELINE_IMPROVEMENT}/512 (+{MIN_BASELINE_IMPROVEMENT} over {BASELINE_CLEAN_SUCCESS}) AND each other averaged cell loses <= {MAX_OTHER_LOSS} vs its own terminal.",
        f"- `baseline` avg delta vs {BASELINE_CLEAN_SUCCESS}: {summary['baseline_avg_delta_vs_447']:+d} (passes={summary['baseline_improves_ge_26']})",
        f"- Other cell losses vs own terminal: {summary['other_cell_losses_vs_terminal']} (within_limit={summary['other_cells_within_5_loss']})",
        "",
        "## Fingerprints",
        "",
        "| Cell | Init Fingerprint | Terminal Fingerprint | Averaged Fingerprint |",
        "|---|---|---|---|",
    ])
    for name in CELL_NAMES:
        c = rec["cells"][name]
        lines.append(
            f"| `{name}` | `{c['init_fingerprint']}` | `{c['final_fingerprint']}` | `{c['averaged_fingerprint']}` |"
        )
    lines.extend([
        "",
        "## Disclosures",
        "- Retrospective paired intervention on J197 seed 216 only.",
        "- Unweighted float32 arithmetic mean of trainable predictor + action vector leaves over updates 1801..2000 inclusive (indices 1800..1999); no optimizer-state averaging, no feedback into training, no auxiliary fit, no other windows.",
        "- No test-based selection, no fresh generalization claim, and no claim of identification of failure mechanism.",
        "- J197 reference file is loaded only after prediction for replay verification.",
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

    # 1) Train all 4 grid cells sequentially with tail averaging and predict BEFORE touching reference
    rec = _train_and_predict_grid()

    # 2) Verify all 4 terminal cells against J197 reference strictly after prediction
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

    json_path = out_dir / "tail-average.json"
    md_path = out_dir / "tail-average.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_path.write_text(_build_markdown(payload, summary), encoding="utf-8")

    print(
        f"{EXPERIMENT_NAME}: {summary['verdict']} (matched={summary['matched_reference']}, "
        f"base_delta={summary['baseline_avg_delta_vs_447']:+d}, "
        f"worst={summary['worst_cell_before']}->{summary['worst_cell_after']}) -> {json_path}"
    )
    for name in CELL_NAMES:
        s = summary["cells"][name]
        t = s["terminal"]
        a = s["averaged"]
        print(
            f"  {name:11s}: term={t['success_count']:3d}/512 avg={a['success_count']:3d}/512 "
            f"delta={s['delta_avg_minus_terminal']:+d} agree={s['agreement_count']:3d} "
            f"repaired={s['repaired']:2d} broken={s['newly_broken']:2d} "
            f"ties={t['ties']}/{a['ties']}"
        )


if __name__ == "__main__":
    main()

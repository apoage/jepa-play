"""J222: Can frozen rollouts recover a plan from half a goal?

Core-first test of incomplete observations without supplied candidate situations.
Tests x-only and y-only continuous sin/cos goal projections separately using one
J198 tail-averaged J185 gain predictor per seed on fresh seeds (238, 239, 240).

Usage:
    XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 orch-res run gpu -- \\
        .venv/bin/python -m experiments.partial_goal \\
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
from experiments import tail_average as j198
from jepa_play import core

EXPERIMENT_NAME = "J222-partial-goal"
SEEDS = (238, 239, 240)
ARM = j195.ARM  # "gain"
VIEWS = ("x_only", "y_only")
VIEW_SLICES: dict[str, slice] = {
    "x_only": slice(0, 2),
    "y_only": slice(2, 4),
}

STATE_DIM = j195.STATE_DIM  # 64
HORIZON = j195.HORIZON  # 4
NUM_PLANS = j195.NUM_PLANS  # 16
ENDPOINT_TOL = j195.ENDPOINT_TOL  # 0.10
TOL_SQ = ENDPOINT_TOL ** 2  # 0.01
LEAK_TOL = j195.LEAK_TOL  # 1e-6

TRAIN_SEQUENCES = j195.TRAIN_SEQUENCES  # 1024
TRAIN_PER_PLAN = j195.TRAIN_PER_PLAN  # 64
TRAIN_STEPS = j195.TRAIN_STEPS  # 2000
BATCH_SEQUENCES = j195.BATCH_SEQUENCES  # 32
LEARNING_RATE = j195.LEARNING_RATE  # 1e-3
TRAINABLE_PARAM_COUNT = j195.TRAINABLE_PARAM_COUNT  # 16832

AVG_START_STEP = j198.AVG_START_STEP  # 1800
AVG_END_STEP = j198.AVG_END_STEP  # 2000
AVG_COUNT = j198.AVG_COUNT  # 200

TEST_TOTAL = j195.TEST_TOTAL  # 512
TEST_PER_PLAN = j195.TEST_PER_PLAN  # 32

MIN_FULL_SUCCESS = 0.95
MIN_VIEW_SUCCESS = 0.60
MIN_CONTROL_MARGIN = 0.30
MAX_FULL_GAP_STRONGER = 0.10

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = ROOT / "notes" / "results"


def protocol_config() -> dict[str, Any]:
    return {
        "seeds": list(SEEDS),
        "arm": ARM,
        "views": list(VIEWS),
        "state_dim": STATE_DIM,
        "horizon": HORIZON,
        "num_plans": NUM_PLANS,
        "action_x": j195.ACTION_X,
        "action_y": j195.ACTION_Y,
        "endpoint_tol": ENDPOINT_TOL,
        "leak_tol": LEAK_TOL,
        "train_sequences": TRAIN_SEQUENCES,
        "train_per_plan": TRAIN_PER_PLAN,
        "train_steps": TRAIN_STEPS,
        "batch_sequences": BATCH_SEQUENCES,
        "learning_rate": LEARNING_RATE,
        "trainable_param_count": TRAINABLE_PARAM_COUNT,
        "avg_start_step_zero_based": AVG_START_STEP,
        "avg_end_step_zero_based_exclusive": AVG_END_STEP,
        "avg_sample_count": AVG_COUNT,
        "test_total": TEST_TOTAL,
        "test_per_plan": TEST_PER_PLAN,
        "min_full_success": MIN_FULL_SUCCESS,
        "min_view_success": MIN_VIEW_SUCCESS,
        "min_control_margin": MIN_CONTROL_MARGIN,
        "max_full_gap_stronger": MAX_FULL_GAP_STRONGER,
    }


def select_min_sq_dist(
    pred_pairs: np.ndarray, obs_pairs: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select minimum squared distance plan per start in float64, tie smallest plan ID.

    Args:
        pred_pairs: (N, P, D) predicted endpoints in the observed subspace.
        obs_pairs: (N, D) observed target vector in the observed subspace.

    Returns:
        chosen: (N,) int32 plan IDs in 0..P-1.
        sq_dists: (N, P) float64 squared distances.
        gaps: (N,) float64 runner-up minus chosen squared distance.
    """
    p = np.asarray(pred_pairs, dtype=np.float64)
    g = np.asarray(obs_pairs, dtype=np.float64)
    if p.ndim != 3 or g.ndim != 2 or p.shape[0] != g.shape[0] or p.shape[2] != g.shape[1]:
        raise ValueError(f"shape mismatch: pred={p.shape}, obs={g.shape}")
    if not (np.all(np.isfinite(p)) and np.all(np.isfinite(g))):
        raise ValueError("nonfinite inputs to select_min_sq_dist")
    sq_dists = np.sum((p - g[:, None, :]) ** 2, axis=-1, dtype=np.float64)
    # numpy.argmin returns the first (smallest) index on exact ties.
    chosen = np.argmin(sq_dists, axis=1).astype(np.int32)
    sorted_d = np.sort(sq_dists, axis=1)
    gaps = sorted_d[:, 1] - sorted_d[:, 0] if p.shape[1] > 1 else np.zeros(p.shape[0], dtype=np.float64)
    return chosen, sq_dists, gaps


def run_seed(seed: int) -> dict[str, Any]:
    """Generate J204 continuous world, fit one J198 averaged J185 gain model, evaluate views."""
    q_rng = np.random.default_rng(seed * 1000 + 1)
    train_rng = np.random.default_rng(seed * 1000 + 2)
    test_rng = np.random.default_rng(seed * 1000 + 3)
    batch_key = jax.random.key(seed * 1000 + 4)
    init_key = jax.random.key(seed * 1000 + 5)

    q = j171.make_projection(q_rng, STATE_DIM)  # (4, 64) float64 orthonormal rows

    # Training data (complete clean frames only)
    tr_x0 = train_rng.uniform(0.0, j195.TWO_PI, size=TRAIN_SEQUENCES)
    tr_y0 = train_rng.uniform(0.0, j195.TWO_PI, size=TRAIN_SEQUENCES)
    tr_plan_ids = np.repeat(np.arange(NUM_PLANS, dtype=np.int32), TRAIN_PER_PLAN)
    train_rng.shuffle(tr_plan_ids)
    tr_actions = j183.ALL_PLANS[tr_plan_ids]
    tr_xs, tr_ys = j183.rollout_angles_actions(tr_x0, tr_y0, tr_actions)
    tr_z_traj = np.stack(
        [j171.project_angles(tr_xs[:, t], tr_ys[:, t], q) for t in range(HORIZON + 1)],
        axis=1,
    )

    # Test data (512 starts, balanced shuffled hidden plans)
    te_x0 = test_rng.uniform(0.0, j195.TWO_PI, size=TEST_TOTAL)
    te_y0 = test_rng.uniform(0.0, j195.TWO_PI, size=TEST_TOTAL)
    hidden_plans = np.repeat(np.arange(NUM_PLANS, dtype=np.int32), TEST_PER_PLAN)
    test_rng.shuffle(hidden_plans)

    te_xs_all, te_ys_all = j183.rollout_all_plans_angles(te_x0, te_y0)
    te_z_all = np.stack(
        [
            j171.project_angles(te_xs_all[:, :, t], te_ys_all[:, :, t], q)
            for t in range(HORIZON + 1)
        ],
        axis=2,
    )
    te_z_start = te_z_all[:, 0, 0, :]  # (512, 64)
    te_z_end = te_z_all[:, :, HORIZON, :]  # (512, 16, 64)
    goals = te_z_end[np.arange(TEST_TOTAL), hidden_plans, :]  # (512, 64)

    split_check = j183.check_split_disjoint(tr_z_traj, te_z_all, LEAK_TOL)

    # One J198 averaged J185 gain fit per seed
    cfg = core.Config(state=STATE_DIM)
    init_model = core.Core(cfg, init_key)
    init_v = jnp.zeros((2 * STATE_DIM,), dtype=jnp.float32)
    init_fp = j183.predictor_and_action_fingerprint(init_model, init_v)

    term_model, term_v, avg_model, avg_v, losses, param_count, avg_count = j198._fit_arm_with_tail_avg(
        init_model,
        jnp.asarray(tr_z_traj),
        jnp.asarray(tr_actions),
        batch_key,
        ARM,
        train_steps=TRAIN_STEPS,
        batch_sequences=BATCH_SEQUENCES,
        learning_rate=LEARNING_RATE,
        avg_start_step=AVG_START_STEP,
        avg_end_step=AVG_END_STEP,
    )
    if not np.all(np.isfinite(losses)):
        raise ValueError(f"seed {seed}: nonfinite training loss")

    term_fp = j183.predictor_and_action_fingerprint(term_model, term_v)
    avg_fp = j183.predictor_and_action_fingerprint(avg_model, avg_v)

    # Predict all 16 endpoints from clean full latent starts
    pred_end = np.asarray(
        j185.predict_all_plans(avg_model, avg_v, jnp.asarray(te_z_start), ARM),
        dtype=np.float64,
    )
    if not np.all(np.isfinite(pred_end)):
        raise ValueError(f"seed {seed}: nonfinite predicted endpoints")

    avg_fp_after = j183.predictor_and_action_fingerprint(avg_model, avg_v)
    if avg_fp_after != avg_fp:
        raise ValueError(f"seed {seed}: averaged planner fingerprint drifted during eval")

    # Full 64D simulator truth and unmasked full-latent baseline
    goals_f64 = goals.astype(np.float64)
    te_z_end_f64 = te_z_end.astype(np.float64)
    true_sq_dists = np.sum((te_z_end_f64 - goals_f64[:, None, :]) ** 2, axis=-1, dtype=np.float64)
    if not np.all(np.isfinite(true_sq_dists)):
        raise ValueError(f"seed {seed}: nonfinite true squared distances")

    full_choices, full_pred_sq, full_gaps = select_min_sq_dist(pred_end, goals_f64)

    # Partial views: project predicted endpoints, true endpoints, and goals by Q rows 0:2 / 2:4
    views_out: dict[str, Any] = {}
    for view_name in VIEWS:
        sl = VIEW_SLICES[view_name]
        q_cols = q[sl].T  # (64, 2)
        pred_pairs = pred_end @ q_cols  # (512, 16, 2)
        obs_pairs = goals_f64 @ q_cols  # (512, 2)
        sim_pairs = te_z_end_f64 @ q_cols  # (512, 16, 2)

        obs_choices, obs_sq, obs_gaps = select_min_sq_dist(pred_pairs, obs_pairs)
        gr_choices, gr_sq, gr_gaps = select_min_sq_dist(pred_pairs, np.roll(obs_pairs, 1, axis=0))
        pr_choices, pr_sq, pr_gaps = select_min_sq_dist(np.roll(pred_pairs, 1, axis=1), obs_pairs)
        sim_choices, sim_sq, sim_gaps = select_min_sq_dist(sim_pairs, obs_pairs)

        views_out[view_name] = {
            "pred_pairs": pred_pairs.tolist(),
            "obs_pairs": obs_pairs.tolist(),
            "sim_pairs": sim_pairs.tolist(),
            "observed": {
                "choices": obs_choices.tolist(),
                "sq_dists": obs_sq.tolist(),
                "gaps": obs_gaps.tolist(),
            },
            "goal_roll": {
                "choices": gr_choices.tolist(),
                "sq_dists": gr_sq.tolist(),
                "gaps": gr_gaps.tolist(),
            },
            "plan_roll": {
                "choices": pr_choices.tolist(),
                "sq_dists": pr_sq.tolist(),
                "gaps": pr_gaps.tolist(),
            },
            "sim_ceiling": {
                "choices": sim_choices.tolist(),
                "sq_dists": sim_sq.tolist(),
                "gaps": sim_gaps.tolist(),
            },
        }

    return {
        "seed": int(seed),
        "train_sequences": TRAIN_SEQUENCES,
        "train_plan_counts": [int(np.sum(tr_plan_ids == p)) for p in range(NUM_PLANS)],
        "split_check": split_check,
        "planner": {
            "trainable_param_count": int(param_count),
            "avg_sample_count": int(avg_count),
            "init_fingerprint": init_fp,
            "final_fingerprint": term_fp,
            "averaged_fingerprint": avg_fp,
            "averaged_fingerprint_after_eval": avg_fp_after,
            "loss_first": float(losses[0]),
            "loss_last": float(losses[-1]),
            "loss_min": float(np.min(losses)),
            "loss_tail_mean": float(np.mean(losses[AVG_START_STEP:AVG_END_STEP])),
            "all_losses_finite": True,
        },
        "hidden_plans": hidden_plans.tolist(),
        "true_sq_dists": true_sq_dists.tolist(),
        "full": {
            "choices": full_choices.tolist(),
            "sq_dists": full_pred_sq.tolist(),
            "gaps": full_gaps.tolist(),
        },
        "views": views_out,
    }


def _score_choices(
    choices: np.ndarray,
    true_sq_dists: np.ndarray,
    hidden_plans: np.ndarray,
    gaps: np.ndarray,
    full_ok: np.ndarray | None = None,
) -> dict[str, Any]:
    rows = np.arange(len(choices))
    chosen_sq = true_sq_dists[rows, choices]
    ok = chosen_sq <= TOL_SQ
    h1 = choices == hidden_plans
    res: dict[str, Any] = {
        "success_count": int(np.sum(ok)),
        "total": int(len(choices)),
        "success_rate": float(np.mean(ok)),
        "hidden_top1_count": int(np.sum(h1)),
        "hidden_top1_rate": float(np.mean(h1)),
        "mean_gap": float(np.mean(gaps)),
        "min_gap": float(np.min(gaps)),
        "zero_gap_count": int(np.sum(gaps == 0.0)),
    }
    if full_ok is not None:
        res["gains_vs_full"] = int(np.sum(ok & ~full_ok))
        res["losses_vs_full"] = int(np.sum(~ok & full_ok))
    return res


def _check_fp(fp: Any, label: str) -> None:
    if not isinstance(fp, str) or len(fp) != 64 or set(fp) - set("0123456789abcdef"):
        raise ValueError(f"invalid {label}")


def evaluate_seed_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Validate and independently replay one seed record from stored projected pairs and targets."""
    seed = int(rec["seed"])
    n = TEST_TOTAL
    if rec.get("train_sequences") != TRAIN_SEQUENCES:
        raise ValueError(f"seed {seed}: bad train_sequences")
    tpc = rec.get("train_plan_counts", [])
    if len(tpc) != NUM_PLANS or any(c != TRAIN_PER_PLAN for c in tpc):
        raise ValueError(f"seed {seed}: unbalanced train_plan_counts")

    split = rec["split_check"]
    minima = [
        split["min_train_test_linf"],
        split["min_train_start_dup_linf"],
        split["min_test_start_dup_linf"],
    ]
    if (
        split["tolerance"] != LEAK_TOL
        or split["train_frames"] != HORIZON + 1
        or split["test_plans"] != NUM_PLANS
        or split["test_frames"] != HORIZON + 1
        or not all(isinstance(m, (int, float)) and not isinstance(m, bool) and np.isfinite(m) and m >= 0 for m in minima)
        or split["passed"] is not (min(minima) >= LEAK_TOL)
    ):
        raise ValueError(f"seed {seed}: inconsistent split_check")

    p = rec["planner"]
    if p["trainable_param_count"] != TRAINABLE_PARAM_COUNT:
        raise ValueError(f"seed {seed}: bad trainable_param_count")
    if type(p["avg_sample_count"]) is not int or p["avg_sample_count"] != AVG_COUNT:
        raise ValueError(f"seed {seed}: bad avg_sample_count")
    if p["all_losses_finite"] is not True:
        raise ValueError(f"seed {seed}: nonfinite loss flag")
    for fp_k in ("init_fingerprint", "final_fingerprint", "averaged_fingerprint", "averaged_fingerprint_after_eval"):
        _check_fp(p[fp_k], f"seed {seed}.{fp_k}")
    if p["averaged_fingerprint"] != p["averaged_fingerprint_after_eval"]:
        raise ValueError(f"seed {seed}: averaged planner fingerprint drifted")

    hidden = np.asarray(rec["hidden_plans"])
    if hidden.shape != (n,) or hidden.dtype.kind not in "iu":
        raise ValueError(f"seed {seed}: invalid hidden_plans")
    if not np.array_equal(np.sort(hidden), np.repeat(np.arange(NUM_PLANS), TEST_PER_PLAN)):
        raise ValueError(f"seed {seed}: unbalanced hidden_plans")

    true_sq = np.asarray(rec["true_sq_dists"], dtype=np.float64)
    if true_sq.shape != (n, NUM_PLANS) or not np.all(np.isfinite(true_sq)) or np.any(true_sq < 0):
        raise ValueError(f"seed {seed}: invalid true_sq_dists")
    rows = np.arange(n)
    if np.any(true_sq[rows, hidden] != 0.0):
        raise ValueError(f"seed {seed}: hidden plan must reach its exact goal")

    oracle_choices = np.argmin(true_sq, axis=1).astype(np.int32)
    oracle_ok = true_sq[rows, oracle_choices] <= TOL_SQ
    oracle_perfect = bool(np.all(oracle_ok))

    # Expected uniform success over 16 plans (exact fraction of equivalent plans per start)
    eq_counts = np.sum(true_sq <= TOL_SQ, axis=1)
    uniform_rate = float(np.mean(eq_counts / NUM_PLANS))

    # Validate full-latent baseline
    full_rec = rec["full"]
    full_sq = np.asarray(full_rec["sq_dists"], dtype=np.float64)
    full_ch = np.asarray(full_rec["choices"], dtype=np.int32)
    full_gaps = np.asarray(full_rec["gaps"], dtype=np.float64)
    if full_sq.shape != (n, NUM_PLANS) or not np.all(np.isfinite(full_sq)) or np.any(full_sq < 0):
        raise ValueError(f"seed {seed}: invalid full sq_dists")
    re_full_ch = np.argmin(full_sq, axis=1).astype(np.int32)
    re_full_sorted = np.sort(full_sq, axis=1)
    re_full_gaps = re_full_sorted[:, 1] - re_full_sorted[:, 0]
    if not np.array_equal(full_ch, re_full_ch):
        raise ValueError(f"seed {seed}: full choices mismatch")
    if not np.allclose(full_gaps, re_full_gaps, rtol=0.0, atol=1e-12):
        raise ValueError(f"seed {seed}: full gaps mismatch")

    full_ok = true_sq[rows, full_ch] <= TOL_SQ
    full_stats = _score_choices(full_ch, true_sq, hidden, full_gaps)

    # Validate and independently replay each partial view
    views_rec = rec["views"]
    if set(views_rec.keys()) != set(VIEWS):
        raise ValueError(f"seed {seed}: expected views {VIEWS}")

    views_summary: dict[str, Any] = {}
    view_gates: dict[str, dict[str, bool]] = {}
    for view_name in VIEWS:
        vr = views_rec[view_name]
        pred_pairs = np.asarray(vr["pred_pairs"], dtype=np.float64)
        obs_pairs = np.asarray(vr["obs_pairs"], dtype=np.float64)
        sim_pairs = np.asarray(vr["sim_pairs"], dtype=np.float64)
        if pred_pairs.shape != (n, NUM_PLANS, 2) or obs_pairs.shape != (n, 2) or sim_pairs.shape != (n, NUM_PLANS, 2):
            raise ValueError(f"seed {seed} {view_name}: bad projected array shapes")
        if not (np.all(np.isfinite(pred_pairs)) and np.all(np.isfinite(obs_pairs)) and np.all(np.isfinite(sim_pairs))):
            raise ValueError(f"seed {seed} {view_name}: nonfinite projected arrays")

        re_obs = select_min_sq_dist(pred_pairs, obs_pairs)
        re_gr = select_min_sq_dist(pred_pairs, np.roll(obs_pairs, 1, axis=0))
        re_pr = select_min_sq_dist(np.roll(pred_pairs, 1, axis=1), obs_pairs)
        re_sim = select_min_sq_dist(sim_pairs, obs_pairs)

        sub_stats: dict[str, Any] = {}
        for sub_name, (r_ch, r_sq, r_gap) in (
            ("observed", re_obs),
            ("goal_roll", re_gr),
            ("plan_roll", re_pr),
            ("sim_ceiling", re_sim),
        ):
            sr = vr[sub_name]
            s_ch = np.asarray(sr["choices"], dtype=np.int32)
            s_sq = np.asarray(sr["sq_dists"], dtype=np.float64)
            s_gap = np.asarray(sr["gaps"], dtype=np.float64)
            if not np.array_equal(s_ch, r_ch):
                raise ValueError(f"seed {seed} {view_name}.{sub_name}: choices mismatch")
            if not np.allclose(s_sq, r_sq, rtol=0.0, atol=1e-12):
                raise ValueError(f"seed {seed} {view_name}.{sub_name}: sq_dists mismatch")
            if not np.allclose(s_gap, r_gap, rtol=0.0, atol=1e-12):
                raise ValueError(f"seed {seed} {view_name}.{sub_name}: gaps mismatch")
            sub_stats[sub_name] = _score_choices(r_ch, true_sq, hidden, r_gap, full_ok=full_ok)

        sub_stats["uniform_expected_rate"] = uniform_rate
        obs_rate = sub_stats["observed"]["success_rate"]
        gr_rate = sub_stats["goal_roll"]["success_rate"]
        pr_rate = sub_stats["plan_roll"]["success_rate"]
        full_rate = full_stats["success_rate"]

        vg = {
            "ge_60": bool(obs_rate >= MIN_VIEW_SUCCESS),
            "beats_goal_roll_30pp": bool((obs_rate - gr_rate) >= MIN_CONTROL_MARGIN),
            "beats_plan_roll_30pp": bool((obs_rate - pr_rate) >= MIN_CONTROL_MARGIN),
            "beats_uniform_30pp": bool((obs_rate - uniform_rate) >= MIN_CONTROL_MARGIN),
            "within_10pp_of_full": bool((full_rate - obs_rate) <= MAX_FULL_GAP_STRONGER),
        }
        view_gates[view_name] = vg
        views_summary[view_name] = sub_stats

    full_ge_95 = bool(full_stats["success_rate"] >= MIN_FULL_SUCCESS)
    seed_main = bool(
        split["passed"]
        and oracle_perfect
        and full_ge_95
        and all(
            vg["ge_60"] and vg["beats_goal_roll_30pp"] and vg["beats_plan_roll_30pp"] and vg["beats_uniform_30pp"]
            for vg in view_gates.values()
        )
    )
    seed_stronger = bool(
        seed_main and all(vg["within_10pp_of_full"] for vg in view_gates.values())
    )

    return {
        "seed": seed,
        "split_passed": bool(split["passed"]),
        "oracle_perfect": oracle_perfect,
        "oracle_success_count": int(np.sum(oracle_ok)),
        "uniform_expected_rate": uniform_rate,
        "full": full_stats,
        "full_ge_95": full_ge_95,
        "views": views_summary,
        "view_gates": view_gates,
        "main_passed": seed_main,
        "stronger_passed": seed_stronger,
    }


def evaluate_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate and summarize the full J222 payload."""
    if payload.get("experiment") != EXPERIMENT_NAME or payload.get("config") != protocol_config():
        raise ValueError("invalid experiment or protocol")
    seeds = payload.get("seeds")
    if not isinstance(seeds, list) or tuple(int(r["seed"]) for r in seeds) != SEEDS:
        raise ValueError(f"expected seeds {SEEDS}")

    per_seed = [evaluate_seed_record(r) for r in seeds]
    distinct_final = len({r["planner"]["final_fingerprint"] for r in seeds}) == len(SEEDS)
    distinct_avg = len({r["planner"]["averaged_fingerprint"] for r in seeds}) == len(SEEDS)
    main_passed = bool(distinct_final and distinct_avg and all(s["main_passed"] for s in per_seed))
    stronger_passed = bool(main_passed and all(s["stronger_passed"] for s in per_seed))

    computed = {
        "per_seed": per_seed,
        "distinct_final_fingerprints": bool(distinct_final),
        "distinct_averaged_fingerprints": bool(distinct_avg),
        "main_passed": main_passed,
        "stronger_passed": stronger_passed,
    }
    if "summary" in payload and payload["summary"] != computed:
        raise ValueError("inconsistent summary in payload")
    return computed


def render_markdown(payload: dict[str, Any]) -> str:
    s = payload["summary"]
    lines = [
        f"# {EXPERIMENT_NAME}: Partial Goal Recovery (`x_only` and `y_only`)",
        "",
        f"- **Main gate:** {'PASS' if s['main_passed'] else 'FAIL'}",
        f"- **Stronger gate (within 10pp of full in every cell):** {'PASS' if s['stronger_passed'] else 'FAIL'}",
        f"- **Distinct final / averaged fingerprints:** `{s['distinct_final_fingerprints']}` / `{s['distinct_averaged_fingerprints']}`",
        "",
        "## Protocol",
        "- J204 continuous world generator and split checks (no store, teacher, word front end, or question selector).",
        f"- Seeds `{list(SEEDS)}`, one J198 tail-averaged J185 `gain` fit per seed (`{TRAINABLE_PARAM_COUNT}` params, `{TRAIN_STEPS}` Adam steps, lr `{LEARNING_RATE}`, batch `{BATCH_SEQUENCES}`, average updates `1801..2000`).",
        f"- Test: `{TEST_TOTAL}` clean latent starts (`{TEST_PER_PLAN}` per hidden plan), full 64D simulator endpoint tolerance `L2 <= {ENDPOINT_TOL}`.",
        "- Partial view planner receives ONLY projected predicted endpoints `(512, 16, 2)` and observed goal pair `(512, 2)`; argmin float64 squared distance, tie smallest plan ID.",
        "- Gates: full `>=95%`; each seed/view `>=60%` and `>=30pp` above `goal_roll`, `plan_roll`, and exact `uniform`. Stronger also requires within `10pp` of `full`.",
        "",
        "## Per-Seed Results",
        "",
        "| Seed | View | Method | Success | Hidden Top-1 | Gain/Loss vs Full | Mean Gap | Min Gap | Zero Gaps |",
        "|---:|:---|:---|---:|---:|---:|---:|---:|---:|",
    ]
    for rep in s["per_seed"]:
        fm = rep["full"]
        lines.append(
            f"| {rep['seed']} | full | full | "
            f"{fm['success_count']}/{fm['total']} ({100*fm['success_rate']:.2f}%) | "
            f"{fm['hidden_top1_count']}/{fm['total']} ({100*fm['hidden_top1_rate']:.2f}%) | "
            f"- | {fm['mean_gap']:.6f} | {fm['min_gap']:.6f} | {fm['zero_gap_count']} |"
        )
        for view_name in VIEWS:
            vm = rep["views"][view_name]
            for sub in ("observed", "goal_roll", "plan_roll", "sim_ceiling"):
                m = vm[sub]
                lines.append(
                    f"| {rep['seed']} | {view_name} | {sub} | "
                    f"{m['success_count']}/{m['total']} ({100*m['success_rate']:.2f}%) | "
                    f"{m['hidden_top1_count']}/{m['total']} ({100*m['hidden_top1_rate']:.2f}%) | "
                    f"+{m['gains_vs_full']}/-{m['losses_vs_full']} | "
                    f"{m['mean_gap']:.6f} | {m['min_gap']:.6f} | {m['zero_gap_count']} |"
                )
            u = vm["uniform_expected_rate"]
            lines.append(f"| {rep['seed']} | {view_name} | uniform | ({100*u:.2f}%) | - | - | - | - | - |")

    lines.extend(["", "## Gate Summary", ""])
    for rep in s["per_seed"]:
        lines.append(
            f"- Seed {rep['seed']}: main=`{rep['main_passed']}`, stronger=`{rep['stronger_passed']}`, "
            f"split=`{rep['split_passed']}`, oracle=`{rep['oracle_success_count']}/{TEST_TOTAL}`, "
            f"full>=95%=`{rep['full_ge_95']}`"
        )
        for view_name in VIEWS:
            vg = rep["view_gates"][view_name]
            lines.append(f"  - `{view_name}`: {vg}")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=EXPERIMENT_NAME)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)

    seed_records = [run_seed(seed) for seed in SEEDS]
    payload: dict[str, Any] = {
        "experiment": EXPERIMENT_NAME,
        "config": protocol_config(),
        "seeds": seed_records,
    }
    summary = evaluate_payload(payload)
    payload["summary"] = summary
    evaluate_payload(payload)

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "partial-goal.json"
    out_md = out_dir / "partial-goal.md"
    out_json.write_text(json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n", encoding="utf-8")
    out_md.write_text(render_markdown(payload), encoding="utf-8")

    print(
        f"{EXPERIMENT_NAME}: main={'PASS' if summary['main_passed'] else 'FAIL'} "
        f"stronger={'PASS' if summary['stronger_passed'] else 'FAIL'} -> {out_json}"
    )
    for rep in summary["per_seed"]:
        f_r = rep["full"]["success_rate"]
        x_r = rep["views"]["x_only"]["observed"]["success_rate"]
        y_r = rep["views"]["y_only"]["observed"]["success_rate"]
        print(f"  seed {rep['seed']}: full={100*f_r:.2f}% x_only={100*x_r:.2f}% y_only={100*y_r:.2f}%")


if __name__ == "__main__":
    main()

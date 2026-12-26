"""J199: Does fixed tail averaging transfer to fresh word-conditioned planners?

Roadmap 04. Tests the exact J195 role-binding protocol on fresh seeds
(217, 218, 219) with J198 fixed parameter averaging over updates 1801..2000
inclusive (zero-based indices 1800..1999) from the same training trajectory.

Distinguishes two separate questions:
1. Primary PASS: does the averaged planner clear every J195 gate on every seed
   without losing more than 5 successes vs its own terminal planner?
2. Improvement evidence: does tail averaging yield a measurable paired
   improvement (>= +16 pooled successes over 1536, positive gain on >= 2 seeds)
   on top of primary PASS?

Disclosures:
- Circular rotations of the withheld linear order ``("dax", "zup", "wug")``
  appear in training.
- Supplied token classes (markers ``dax``, ``wug``, known nuisance ``zup``,
  and shared value tokens ``v000..v255``).
- Explicit two-hypothesis local circular offset class (-1 or +1).
- Paired clean training states supervise the ridge embedding fits.
- Exhaustive search enumerates all 16 supplied 4-step action strings.
- No autonomous parsing, general syntax, or natural language claim.

Usage:
    XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 orch-res run gpu -- \\
        .venv/bin/python -m experiments.averaged_roles \\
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

from experiments import action_plans as j183
from experiments import latent_time as j171
from experiments import role_binding as j195
from experiments import tail_average as j198
from experiments import word_resolution as j191
from jepa_play import core

EXPERIMENT_NAME = "J199-averaged-roles"
SEEDS = (217, 218, 219)
ARM = j195.ARM

AVG_START_STEP = j198.AVG_START_STEP  # 1800
AVG_END_STEP = j198.AVG_END_STEP      # 2000
AVG_COUNT = j198.AVG_COUNT            # 200

MAX_LOSS_VS_TERMINAL = 5
MIN_POOLED_GAIN = 16       # >= 1pp over 1536
MIN_POSITIVE_SEEDS = 2     # positive gain on >= 2 seeds

TOTAL_POOLED_QUERIES = len(SEEDS) * j195.TEST_TOTAL  # 1536

EVAL_ARMS = j195.EVAL_ARMS
CONTROL_ARMS = j195.CONTROL_ARMS
METHODS = j195.METHODS

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = ROOT / "notes" / "results"


def protocol_config() -> dict[str, Any]:
    return {
        "seeds": list(SEEDS),
        "arm": ARM,
        "n_bins": j195.N_BINS,
        "state_dim": j195.STATE_DIM,
        "ridge_lambda": j195.RIDGE_LAMBDA,
        "horizon": j195.HORIZON,
        "num_plans": j195.NUM_PLANS,
        "action_x": j195.ACTION_X,
        "action_y": j195.ACTION_Y,
        "endpoint_tol": j195.ENDPOINT_TOL,
        "leak_tol": j195.LEAK_TOL,
        "train_sequences": j195.TRAIN_SEQUENCES,
        "train_per_plan": j195.TRAIN_PER_PLAN,
        "train_steps": j195.TRAIN_STEPS,
        "batch_sequences": j195.BATCH_SEQUENCES,
        "learning_rate": j195.LEARNING_RATE,
        "trainable_param_count": j195.TRAINABLE_PARAM_COUNT,
        "avg_start_step_zero_based": AVG_START_STEP,
        "avg_end_step_zero_based_exclusive": AVG_END_STEP,
        "avg_sample_count": AVG_COUNT,
        "test_total": j195.TEST_TOTAL,
        "test_per_plan": j195.TEST_PER_PLAN,
        "primary_order": list(j195.PRIMARY_ORDER),
        "reordered_order": list(j195.REORDERED_ORDER),
        "min_primary_success": j195.MIN_PRIMARY_SUCCESS,
        "min_control_margin": j195.MIN_CONTROL_MARGIN,
        "max_loss_vs_terminal": MAX_LOSS_VS_TERMINAL,
        "min_pooled_gain": MIN_POOLED_GAIN,
        "min_positive_seeds": MIN_POSITIVE_SEEDS,
    }


def run_seed(seed: int) -> dict[str, Any]:
    """Run one fresh-seed world, J198 tail-averaged planner, and J195 word-only eval."""
    # Exact J195 RNG offsets: +1,+2,+3,+4,+5,+8,+20..+25
    q_rng = np.random.default_rng(seed * 1000 + 1)
    train_rng = np.random.default_rng(seed * 1000 + 2)
    test_rng = np.random.default_rng(seed * 1000 + 3)
    batch_key = jax.random.key(seed * 1000 + 4)
    init_key = jax.random.key(seed * 1000 + 5)
    tie_rng = np.random.default_rng(seed * 1000 + 8)
    perm_rng = np.random.default_rng(seed * 1000 + 20)
    tr_filler_rng = np.random.default_rng(seed * 1000 + 21)
    te_start_filler_rng = np.random.default_rng(seed * 1000 + 22)
    te_goal_filler_rng = np.random.default_rng(seed * 1000 + 23)
    te_start_redraw_rng = np.random.default_rng(seed * 1000 + 24)
    te_goal_redraw_rng = np.random.default_rng(seed * 1000 + 25)

    q = j171.make_projection(q_rng, j195.STATE_DIM)
    marker_first = seed % 2 == 0
    truth_offset = j195.truth_offset_for_seed(seed)

    # Training data (exact J195 / J183 generation)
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

    # Render training strings: 6 tokens on even flattened rows, 4 on odd; hold out PRIMARY_ORDER
    tr_xs_flat = tr_xs.reshape(-1)
    tr_ys_flat = tr_ys.reshape(-1)
    tr_z_flat = tr_z_traj.reshape(-1, j195.STATE_DIM)
    tr_bx = np.asarray(j191.angle_to_bin(tr_xs_flat, j195.N_BINS), dtype=np.int64)
    tr_by = np.asarray(j191.angle_to_bin(tr_ys_flat, j195.N_BINS), dtype=np.int64)
    tr_fillers = tr_filler_rng.integers(0, j195.N_BINS, size=j195.TRAIN_FRAMES_TOTAL)

    tr_descs: list[str] = []
    train_six_order_counts: dict[str, int] = {",".join(o): 0 for o in j195.TRAIN_SIX_ORDERS}
    held_out_seen_in_train = 0
    for i in range(j195.TRAIN_FRAMES_TOTAL):
        if i % 2 == 0:
            ord_idx = int(perm_rng.integers(0, len(j195.TRAIN_SIX_ORDERS)))
            order = j195.TRAIN_SIX_ORDERS[ord_idx]
            if order == j195.PRIMARY_ORDER:
                held_out_seen_in_train += 1
            train_six_order_counts[",".join(order)] += 1
            tr_descs.append(
                j195.render_state_string(
                    int(tr_bx[i]), int(tr_by[i]), order, marker_first, int(tr_fillers[i])
                )
            )
        else:
            ord_idx = int(perm_rng.integers(0, len(j195.TRAIN_FOUR_ORDERS)))
            order = j195.TRAIN_FOUR_ORDERS[ord_idx]
            tr_descs.append(
                j195.render_state_string(int(tr_bx[i]), int(tr_by[i]), order, marker_first, None)
            )

    # Test data (exact J195 / J183 generation)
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
    te_z_end = te_z_all[:, :, j195.HORIZON, :]
    goals = te_z_end[np.arange(j195.TEST_TOTAL), hidden_plans, :]

    te_gx = te_xs_all[np.arange(j195.TEST_TOTAL), hidden_plans, j195.HORIZON]
    te_gy = te_ys_all[np.arange(j195.TEST_TOTAL), hidden_plans, j195.HORIZON]

    split_check = j183.check_split_disjoint(tr_z_traj, te_z_all, j195.LEAK_TOL)
    candidate_order = np.stack(
        [tie_rng.permutation(j195.NUM_PLANS) for _ in range(j195.TEST_TOTAL)], axis=0
    ).astype(np.int32)

    # Render test 6-token strings on all surfaces (no clean test inputs for non-oracle arms)
    te_sx = np.asarray(j191.angle_to_bin(te_x0, j195.N_BINS), dtype=np.int64)
    te_sy = np.asarray(j191.angle_to_bin(te_y0, j195.N_BINS), dtype=np.int64)
    te_gxb = np.asarray(j191.angle_to_bin(te_gx, j195.N_BINS), dtype=np.int64)
    te_gyb = np.asarray(j191.angle_to_bin(te_gy, j195.N_BINS), dtype=np.int64)

    sf_1 = te_start_filler_rng.integers(0, j195.N_BINS, size=j195.TEST_TOTAL)
    gf_1 = te_goal_filler_rng.integers(0, j195.N_BINS, size=j195.TEST_TOTAL)
    sf_2 = te_start_redraw_rng.integers(0, j195.N_BINS, size=j195.TEST_TOTAL)
    gf_2 = te_goal_redraw_rng.integers(0, j195.N_BINS, size=j195.TEST_TOTAL)

    s_primary = [
        j195.render_state_string(int(te_sx[i]), int(te_sy[i]), j195.PRIMARY_ORDER, marker_first, int(sf_1[i]))
        for i in range(j195.TEST_TOTAL)
    ]
    g_primary = [
        j195.render_state_string(int(te_gxb[i]), int(te_gyb[i]), j195.PRIMARY_ORDER, marker_first, int(gf_1[i]))
        for i in range(j195.TEST_TOTAL)
    ]
    s_reordered = [
        j195.render_state_string(int(te_sx[i]), int(te_sy[i]), j195.REORDERED_ORDER, marker_first, int(sf_1[i]))
        for i in range(j195.TEST_TOTAL)
    ]
    g_reordered = [
        j195.render_state_string(int(te_gxb[i]), int(te_gyb[i]), j195.REORDERED_ORDER, marker_first, int(gf_1[i]))
        for i in range(j195.TEST_TOTAL)
    ]
    s_redrawn = [
        j195.render_state_string(int(te_sx[i]), int(te_sy[i]), j195.PRIMARY_ORDER, marker_first, int(sf_2[i]))
        for i in range(j195.TEST_TOTAL)
    ]
    g_redrawn = [
        j195.render_state_string(int(te_gxb[i]), int(te_gyb[i]), j195.PRIMARY_ORDER, marker_first, int(gf_2[i]))
        for i in range(j195.TEST_TOTAL)
    ]
    g_swapped = [j195.swap_role_markers(d) for d in g_primary]

    # Fit candidate role-binding rules and bag baseline strictly on training data
    cand = j195.fit_offset_candidates(tr_descs, tr_z_flat, ridge_lambda=j195.RIDGE_LAMBDA)
    chosen_offset = int(cand["chosen_offset"])
    opposite_offset = int(cand["opposite_offset"])
    chosen_fit = cand["fits"][chosen_offset]
    opposite_fit = cand["fits"][opposite_offset]
    bag_fit = j195.fit_bag_baseline(tr_descs, tr_z_flat, ridge_lambda=j195.RIDGE_LAMBDA)

    # Encode all word-only arms
    enc_s_pri, m_sp = j195.encode_role_descriptions(s_primary, chosen_offset, chosen_fit["w_mat"], chosen_fit["vocab"])
    enc_g_pri, m_gp = j195.encode_role_descriptions(g_primary, chosen_offset, chosen_fit["w_mat"], chosen_fit["vocab"])
    enc_s_reo, m_sr = j195.encode_role_descriptions(s_reordered, chosen_offset, chosen_fit["w_mat"], chosen_fit["vocab"])
    enc_g_reo, m_gr = j195.encode_role_descriptions(g_reordered, chosen_offset, chosen_fit["w_mat"], chosen_fit["vocab"])
    enc_s_red, m_sd = j195.encode_role_descriptions(s_redrawn, chosen_offset, chosen_fit["w_mat"], chosen_fit["vocab"])
    enc_g_red, m_gd = j195.encode_role_descriptions(g_redrawn, chosen_offset, chosen_fit["w_mat"], chosen_fit["vocab"])
    enc_s_opp, m_so = j195.encode_role_descriptions(s_primary, opposite_offset, opposite_fit["w_mat"], opposite_fit["vocab"])
    enc_g_opp, m_go = j195.encode_role_descriptions(g_primary, opposite_offset, opposite_fit["w_mat"], opposite_fit["vocab"])
    enc_s_bag, m_sb = j195.encode_bag_descriptions(s_primary, bag_fit["w_mat"], bag_fit["vocab"])
    enc_g_bag, m_gb = j195.encode_bag_descriptions(g_primary, bag_fit["w_mat"], bag_fit["vocab"])
    enc_g_swp, m_gs = j195.encode_role_descriptions(g_swapped, chosen_offset, chosen_fit["w_mat"], chosen_fit["vocab"])

    missing_selected = int(m_sp + m_gp + m_sr + m_gr + m_sd + m_gd + m_gs)
    missing_opposite = int(m_so + m_go)
    missing_bag = int(m_sb + m_gb)

    # ONE clean planner fit per seed using J198 _fit_arm_with_tail_avg unchanged
    cfg = core.Config(state=j195.STATE_DIM)
    init_model = core.Core(cfg, init_key)
    init_v = jnp.zeros((2 * j195.STATE_DIM,), dtype=jnp.float32)
    init_fp = j183.predictor_and_action_fingerprint(init_model, init_v)

    term_model, term_v, avg_model, avg_v, losses, param_count, avg_count = j198._fit_arm_with_tail_avg(
        init_model,
        jnp.asarray(tr_z_traj),
        jnp.asarray(tr_actions),
        batch_key,
        ARM,
        train_steps=j195.TRAIN_STEPS,
        batch_sequences=j195.BATCH_SEQUENCES,
        learning_rate=j195.LEARNING_RATE,
        avg_start_step=AVG_START_STEP,
        avg_end_step=AVG_END_STEP,
    )
    if not np.all(np.isfinite(losses)):
        raise ValueError(f"seed {seed}: nonfinite training loss")

    term_fp = j183.predictor_and_action_fingerprint(term_model, term_v)
    avg_fp = j183.predictor_and_action_fingerprint(avg_model, avg_v)

    # True clean simulator squared distances (oracle only)
    goals_f64 = goals.astype(np.float64)
    true_sq_dists = np.sum((te_z_end.astype(np.float64) - goals_f64[:, None, :]) ** 2, axis=-1)
    if not np.all(np.isfinite(true_sq_dists)):
        raise ValueError(f"seed {seed}: nonfinite true squared distances")

    # Evaluate all six J195 arms on AVERAGED planner
    pred_sq_by_arm: dict[str, np.ndarray] = {}
    arm_fingerprints: dict[str, str] = {}
    arm_specs = (
        ("selected_primary", enc_s_pri, enc_g_pri),
        ("selected_reordered", enc_s_reo, enc_g_reo),
        ("selected_redrawn", enc_s_red, enc_g_red),
        ("opposite_primary", enc_s_opp, enc_g_opp),
        ("bag_primary", enc_s_bag, enc_g_bag),
        ("swapped_goal_primary", enc_s_pri, enc_g_swp),
    )
    for arm_name, s_enc, g_enc in arm_specs:
        pred_sq_by_arm[arm_name] = j195._predict_arm_sq_dists(
            avg_model, avg_v, s_enc, g_enc, f"seed {seed} averaged {arm_name}"
        )
        arm_fingerprints[arm_name] = j183.predictor_and_action_fingerprint(avg_model, avg_v)

    if any(fp != avg_fp for fp in arm_fingerprints.values()):
        raise ValueError(f"seed {seed}: averaged planner fingerprint drifted across arms")

    # Evaluate selected_primary on TERMINAL planner
    term_pred_sq = j195._predict_arm_sq_dists(
        term_model, term_v, enc_s_pri, enc_g_pri, f"seed {seed} terminal selected_primary"
    )
    term_eval_fp = j183.predictor_and_action_fingerprint(term_model, term_v)
    if term_eval_fp != term_fp:
        raise ValueError(f"seed {seed}: terminal planner fingerprint drifted during eval")

    binding_diagnostics = {
        "truth_offset": int(truth_offset),
        "chosen_offset": int(chosen_offset),
        "opposite_offset": int(opposite_offset),
        "offset_correct": bool(chosen_offset == truth_offset),
        "train_mse_offset_minus1": round(float(cand["fits"][-1]["train_mse"]), 8),
        "train_mse_offset_plus1": round(float(cand["fits"][1]["train_mse"]), 8),
        "train_mse_bag": round(float(bag_fit["train_mse"]), 8),
        "chosen_vocab_size": int(chosen_fit["vocab_size"]),
        "opposite_vocab_size": int(opposite_fit["vocab_size"]),
        "bag_vocab_size": int(bag_fit["vocab_size"]),
        "expected_role_keys": j195.EXPECTED_ROLE_KEYS,
        "chosen_embed_param_count": int(chosen_fit["embed_param_count"]),
        "opposite_embed_param_count": int(opposite_fit["embed_param_count"]),
        "bag_embed_param_count": int(bag_fit["embed_param_count"]),
        "chosen_embedding_fingerprint": chosen_fit["embedding_fingerprint"],
        "opposite_embedding_fingerprint": opposite_fit["embedding_fingerprint"],
        "bag_embedding_fingerprint": bag_fit["embedding_fingerprint"],
        "missing_selected_tokens": missing_selected,
        "missing_opposite_tokens": missing_opposite,
        "missing_bag_tokens": missing_bag,
        "all_role_keys_covered": bool(
            chosen_fit["vocab_size"] == j195.EXPECTED_ROLE_KEYS and missing_selected == 0
        ),
        "held_out_order_seen_in_train": int(held_out_seen_in_train),
        "train_six_order_counts": train_six_order_counts,
    }

    return {
        "seed": seed,
        "train_sequences": j195.TRAIN_SEQUENCES,
        "train_plan_counts": [int(np.sum(tr_plan_ids == p)) for p in range(j195.NUM_PLANS)],
        "split_check": split_check,
        "binding": binding_diagnostics,
        "planner": {
            "trainable_param_count": int(param_count),
            "avg_sample_count": int(avg_count),
            "init_fingerprint": init_fp,
            "final_fingerprint": term_fp,
            "terminal_eval_fingerprint": term_eval_fp,
            "averaged_fingerprint": avg_fp,
            "arm_fingerprints": arm_fingerprints,
            "losses": {
                "final_train_mse": round(float(losses[-1]), 8),
                "mean_last_50_train_mse": round(float(np.mean(losses[-50:])), 8),
                "mean_window_200_train_mse": round(float(np.mean(losses[AVG_START_STEP:AVG_END_STEP])), 8),
                "all_losses_finite": True,
            },
        },
        "hidden_plans": [int(p) for p in hidden_plans],
        "candidate_order": candidate_order.tolist(),
        "true_sq_dists": j195._round_matrix(true_sq_dists),
        "pred_sq_dists": {
            name: j195._round_matrix(pred_sq_by_arm[name])
            for name in EVAL_ARMS
        },
        "terminal_pred_sq_dists": {
            "selected_primary": j195._round_matrix(term_pred_sq),
        },
    }


def _validate_seed_record(rec: dict[str, Any]) -> None:
    seed = rec.get("seed")
    if type(seed) is not int:
        raise ValueError(f"invalid seed: {seed!r}")
    if rec.get("train_sequences") != j195.TRAIN_SEQUENCES:
        raise ValueError(f"seed {seed}: bad train_sequences")
    tpc = rec.get("train_plan_counts", [])
    if len(tpc) != j195.NUM_PLANS or any(c != j195.TRAIN_PER_PLAN for c in tpc):
        raise ValueError(f"seed {seed}: unbalanced train plan counts")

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
        raise ValueError(f"seed {seed}: inconsistent split_check")

    b = rec.get("binding", {})
    if b.get("truth_offset") not in j195.CANDIDATE_OFFSETS:
        raise ValueError(f"seed {seed}: bad truth_offset")
    if b.get("chosen_offset") not in j195.CANDIDATE_OFFSETS:
        raise ValueError(f"seed {seed}: bad chosen_offset")
    if b.get("opposite_offset") != -b.get("chosen_offset"):
        raise ValueError(f"seed {seed}: inconsistent opposite_offset")
    if b.get("offset_correct") is not (b.get("chosen_offset") == b.get("truth_offset")):
        raise ValueError(f"seed {seed}: inconsistent offset_correct")
    for mk in ("train_mse_offset_minus1", "train_mse_offset_plus1", "train_mse_bag"):
        if not j195._is_finite_number(b.get(mk)) or b[mk] < 0:
            raise ValueError(f"seed {seed}: invalid {mk}")
    if b["truth_offset"] != j195.truth_offset_for_seed(seed):
        raise ValueError("incorrect renderer truth")
    minus, plus = b["train_mse_offset_minus1"], b["train_mse_offset_plus1"]
    if minus != plus and b["chosen_offset"] != (-1 if minus < plus else 1):
        raise ValueError("chosen offset contradicts training errors")
    counts = b.get("train_six_order_counts", {})
    if (
        set(counts) != {",".join(o) for o in j195.TRAIN_SIX_ORDERS}
        or any(type(v) is not int or v < 0 for v in counts.values())
        or sum(counts.values()) != j195.TRAIN_FRAMES_TOTAL // 2
    ):
        raise ValueError("invalid training order counts")
    if b.get("expected_role_keys") != j195.EXPECTED_ROLE_KEYS:
        raise ValueError(f"seed {seed}: bad expected_role_keys")
    cvs = b.get("chosen_vocab_size")
    if type(cvs) is not int or cvs < 0 or cvs > j195.EXPECTED_ROLE_KEYS:
        raise ValueError(f"seed {seed}: bad chosen_vocab_size")
    mst = b.get("missing_selected_tokens")
    if type(mst) is not int or mst < 0 or mst > 14 * j195.TEST_TOTAL:
        raise ValueError(f"seed {seed}: bad missing_selected_tokens")
    if b.get("all_role_keys_covered") is not (cvs == j195.EXPECTED_ROLE_KEYS and mst == 0):
        raise ValueError(f"seed {seed}: inconsistent all_role_keys_covered")
    if b.get("chosen_embed_param_count") != cvs * j195.STATE_DIM:
        raise ValueError(f"seed {seed}: bad chosen_embed_param_count")
    for control, capacity, tokens in (("opposite", j195.EXPECTED_ROLE_KEYS, 4), ("bag", j195.N_BINS, 6)):
        size = b.get(f"{control}_vocab_size")
        missing = b.get(f"missing_{control}_tokens")
        params = b.get(f"{control}_embed_param_count")
        if type(size) is not int or not 1 <= size <= capacity:
            raise ValueError(f"invalid {control}_vocab_size")
        if type(missing) is not int or not 0 <= missing <= tokens * j195.TEST_TOTAL:
            raise ValueError(f"invalid missing_{control}_tokens")
        if size == capacity and missing:
            raise ValueError(f"inconsistent missing_{control}_tokens")
        if type(params) is not int or params != size * j195.STATE_DIM:
            raise ValueError(f"invalid {control}_embed_param_count")
    for fpk in ("chosen_embedding_fingerprint", "opposite_embedding_fingerprint", "bag_embedding_fingerprint"):
        j195._check_fingerprint(b.get(fpk), f"seed {seed} {fpk}")
    if b.get("held_out_order_seen_in_train") != 0:
        raise ValueError(f"seed {seed}: held-out order leaked into training")

    planner = rec.get("planner", {})
    if planner.get("trainable_param_count") != j195.TRAINABLE_PARAM_COUNT:
        raise ValueError(f"seed {seed}: bad trainable_param_count")
    if not isinstance(planner.get("avg_sample_count"), int) or isinstance(planner.get("avg_sample_count"), bool):
        raise ValueError(f"seed {seed}: bad avg_sample_count")
    for fpk in ("init_fingerprint", "final_fingerprint", "terminal_eval_fingerprint", "averaged_fingerprint"):
        j195._check_fingerprint(planner.get(fpk), f"seed {seed} {fpk}")
    if planner["terminal_eval_fingerprint"] != planner["final_fingerprint"]:
        raise ValueError(f"seed {seed}: terminal fingerprint drift")
    afp = planner.get("arm_fingerprints", {})
    if set(afp.keys()) != set(EVAL_ARMS):
        raise ValueError(f"seed {seed}: incomplete arm_fingerprints")
    for name in EVAL_ARMS:
        j195._check_fingerprint(afp.get(name), f"seed {seed} arm_fingerprints[{name}]")
        if afp[name] != planner["averaged_fingerprint"]:
            raise ValueError(f"seed {seed}: averaged fingerprint drift in arm {name}")

    loss = planner.get("losses", {})
    if loss.get("all_losses_finite") is not True:
        raise ValueError(f"seed {seed}: nonfinite loss flag")
    for lk in ("final_train_mse", "mean_last_50_train_mse", "mean_window_200_train_mse"):
        v = loss.get(lk)
        if not j195._is_finite_number(v) or v < 0:
            raise ValueError(f"seed {seed}: invalid {lk}")

    hp = rec.get("hidden_plans", [])
    if len(hp) != j195.TEST_TOTAL or not all(type(p) is int and 0 <= p < j195.NUM_PLANS for p in hp):
        raise ValueError(f"seed {seed}: invalid hidden_plans")
    for p in range(j195.NUM_PLANS):
        if sum(1 for v in hp if v == p) != j195.TEST_PER_PLAN:
            raise ValueError(f"seed {seed}: unbalanced hidden plan {p}")

    co = np.asarray(rec.get("candidate_order", []))
    if (
        co.dtype.kind not in "iu"
        or co.shape != (j195.TEST_TOTAL, j195.NUM_PLANS)
        or np.any(co < 0)
        or np.any(co >= j195.NUM_PLANS)
    ):
        raise ValueError(f"seed {seed}: bad candidate_order")
    expected_perm = np.arange(j195.NUM_PLANS, dtype=np.int32)
    for i in range(j195.TEST_TOTAL):
        if not np.array_equal(np.sort(co[i]), expected_perm):
            raise ValueError(f"seed {seed}: candidate_order[{i}] is not a permutation")

    td = np.asarray(rec.get("true_sq_dists", []), dtype=np.float64)
    if td.shape != (j195.TEST_TOTAL, j195.NUM_PLANS) or not np.all(np.isfinite(td)) or np.any(td < 0):
        raise ValueError(f"seed {seed}: bad true_sq_dists")
    if np.any(td[np.arange(j195.TEST_TOTAL), hp] != 0):
        raise ValueError(f"seed {seed}: hidden plan must reach its exact goal")

    pd_map = rec.get("pred_sq_dists", {})
    if set(pd_map.keys()) != set(EVAL_ARMS):
        raise ValueError(f"seed {seed}: incomplete pred_sq_dists")
    for name in EVAL_ARMS:
        mat = np.asarray(pd_map.get(name, []), dtype=np.float64)
        if mat.shape != (j195.TEST_TOTAL, j195.NUM_PLANS) or not np.all(np.isfinite(mat)) or np.any(mat < 0):
            raise ValueError(f"seed {seed}: bad pred_sq_dists[{name}]")

    tpd_map = rec.get("terminal_pred_sq_dists", {})
    if set(tpd_map.keys()) != {"selected_primary"}:
        raise ValueError(f"seed {seed}: bad terminal_pred_sq_dists keys")
    tmat = np.asarray(tpd_map.get("selected_primary", []), dtype=np.float64)
    if tmat.shape != (j195.TEST_TOTAL, j195.NUM_PLANS) or not np.all(np.isfinite(tmat)) or np.any(tmat < 0):
        raise ValueError(f"seed {seed}: bad terminal_pred_sq_dists[selected_primary]")


def evaluate_seed_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Validate and replay a single J199 seed record from stored distances."""
    _validate_seed_record(rec)
    true_sq = np.asarray(rec["true_sq_dists"], dtype=np.float64)
    hidden = np.asarray(rec["hidden_plans"], dtype=np.int32)
    co = np.asarray(rec["candidate_order"], dtype=np.int32)
    tol_sq = j195.ENDPOINT_TOL ** 2
    rows = np.arange(j195.TEST_TOTAL)

    choices: dict[str, np.ndarray] = {}
    ties: dict[str, np.ndarray] = {}
    for name in EVAL_ARMS:
        mat = np.asarray(rec["pred_sq_dists"][name], dtype=np.float64)
        choices[name], ties[name] = j195._choose_with_tie_order(mat, co)
    choices["oracle"], ties["oracle"] = j195._choose_with_tie_order(true_sq, co)

    term_mat = np.asarray(rec["terminal_pred_sq_dists"]["selected_primary"], dtype=np.float64)
    term_ch, term_ties = j195._choose_with_tie_order(term_mat, co)
    term_ok = true_sq[rows, term_ch] <= tol_sq
    term_sc = int(np.sum(term_ok))
    term_h1 = int(np.sum(term_ch == hidden))

    pri_ch = choices["selected_primary"]
    success_map: dict[str, np.ndarray] = {}
    arms_summary: dict[str, Any] = {}
    for name in METHODS:
        ch = choices[name]
        ok = true_sq[rows, ch] <= tol_sq
        success_map[name] = ok
        h1 = int(np.sum(ch == hidden))
        agree = int(np.sum(ch == pri_ch))
        arms_summary[name] = {
            "success_count": int(np.sum(ok)),
            "total": j195.TEST_TOTAL,
            "success_rate": float(np.mean(ok)),
            "hidden_top1_count": h1,
            "hidden_top1_rate": float(h1 / j195.TEST_TOTAL),
            "ties": int(np.sum(ties[name])),
            "primary_agreement_count": agree,
            "primary_agreement_rate": float(agree / j195.TEST_TOTAL),
        }

    pri_ok = success_map["selected_primary"]
    avg_sc = arms_summary["selected_primary"]["success_count"]
    delta_vs_term = avg_sc - term_sc
    loss_vs_term = term_sc - avg_sc
    agree_term = int(np.sum(pri_ch == term_ch))
    repaired = int(np.sum((~term_ok) & pri_ok))
    newly_broken = int(np.sum(term_ok & (~pri_ok)))

    paired_vs_controls = {
        ctrl: {
            "wins": int(np.sum(pri_ok & ~success_map[ctrl])),
            "losses": int(np.sum(~pri_ok & success_map[ctrl])),
        }
        for ctrl in CONTROL_ARMS
    }

    b = rec["binding"]
    pri_rate = arms_summary["selected_primary"]["success_rate"]
    reo_agree = arms_summary["selected_reordered"]["primary_agreement_count"]
    red_agree = arms_summary["selected_redrawn"]["primary_agreement_count"]
    ora_rate = arms_summary["oracle"]["success_rate"]

    margins = {
        ctrl: float(pri_rate - arms_summary[ctrl]["success_rate"])
        for ctrl in CONTROL_ARMS
    }

    gates = {
        "split_passed": bool(rec["split_check"]["passed"]),
        "role_keys_covered": bool(b["all_role_keys_covered"]),
        "avg_sample_count_200": bool(rec["planner"]["avg_sample_count"] == AVG_COUNT),
        "oracle_perfect": bool(ora_rate == 1.0),
        "offset_matches_truth": bool(b["offset_correct"]),
        "primary_ge_90": bool(pri_rate >= j195.MIN_PRIMARY_SUCCESS),
        "reordered_identical": bool(reo_agree == j195.TEST_TOTAL),
        "redrawn_identical": bool(red_agree == j195.TEST_TOTAL),
        "margins_ge_20_pts": bool(all(m >= j195.MIN_CONTROL_MARGIN for m in margins.values())),
        "loss_vs_terminal_le_5": bool(loss_vs_term <= MAX_LOSS_VS_TERMINAL),
    }

    return {
        "seed": rec["seed"],
        "arms": arms_summary,
        "terminal_selected_primary": {
            "success_count": term_sc,
            "total": j195.TEST_TOTAL,
            "success_rate": float(term_sc / j195.TEST_TOTAL),
            "hidden_top1_count": term_h1,
            "hidden_top1_rate": float(term_h1 / j195.TEST_TOTAL),
            "ties": int(np.sum(term_ties)),
        },
        "paired_vs_terminal": {
            "delta_avg_minus_terminal": delta_vs_term,
            "loss_vs_terminal": loss_vs_term,
            "agreement_count": agree_term,
            "agreement_rate": float(agree_term / j195.TEST_TOTAL),
            "repaired": repaired,
            "newly_broken": newly_broken,
        },
        "paired_vs_controls": paired_vs_controls,
        "margins_vs_controls": margins,
        "gates": gates,
        "passed": bool(all(gates.values())),
    }


def evaluate_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate and replay an entire multi-seed J199 payload."""
    if payload.get("experiment") != EXPERIMENT_NAME:
        raise ValueError(f"bad experiment name: {payload.get('experiment')!r}")
    seeds_data = payload.get("seeds", [])
    if not isinstance(seeds_data, list) or len(seeds_data) == 0:
        raise ValueError("payload missing seeds list")
    seen_seeds = [r.get("seed") for r in seeds_data]
    if seen_seeds != list(SEEDS) or payload.get("config") != protocol_config():
        raise ValueError("wrong seeds or config")

    per_seed = [evaluate_seed_record(rec) for rec in seeds_data]
    term_fps = [rec["planner"]["final_fingerprint"] for rec in seeds_data]
    avg_fps = [rec["planner"]["averaged_fingerprint"] for rec in seeds_data]
    distinct_terminal = len(set(term_fps)) == len(term_fps)
    distinct_averaged = len(set(avg_fps)) == len(avg_fps)
    distinct_planners = bool(distinct_terminal and distinct_averaged)

    pooled_term = sum(s["terminal_selected_primary"]["success_count"] for s in per_seed)
    pooled_avg = sum(s["arms"]["selected_primary"]["success_count"] for s in per_seed)
    pooled_delta = pooled_avg - pooled_term
    pooled_repaired = sum(s["paired_vs_terminal"]["repaired"] for s in per_seed)
    pooled_broken = sum(s["paired_vs_terminal"]["newly_broken"] for s in per_seed)
    pooled_agree = sum(s["paired_vs_terminal"]["agreement_count"] for s in per_seed)
    pooled_term_ties = sum(s["terminal_selected_primary"]["ties"] for s in per_seed)
    pooled_avg_ties = sum(s["arms"]["selected_primary"]["ties"] for s in per_seed)
    positive_gain_seeds = sum(
        1 for s in per_seed if s["paired_vs_terminal"]["delta_avg_minus_terminal"] > 0
    )
    headroom = TOTAL_POOLED_QUERIES - pooled_term

    pooled_controls = {}
    for ctrl in CONTROL_ARMS:
        ctrl_sc = sum(s["arms"][ctrl]["success_count"] for s in per_seed)
        pooled_controls[ctrl] = {
            "success_count": ctrl_sc,
            "total": TOTAL_POOLED_QUERIES,
            "success_rate": float(ctrl_sc / TOTAL_POOLED_QUERIES),
            "margin": float((pooled_avg - ctrl_sc) / TOTAL_POOLED_QUERIES),
            "wins": sum(s["paired_vs_controls"][ctrl]["wins"] for s in per_seed),
            "losses": sum(s["paired_vs_controls"][ctrl]["losses"] for s in per_seed),
        }

    primary_pass = bool(distinct_planners and all(s["passed"] for s in per_seed))
    improvement_evidence = bool(
        primary_pass
        and pooled_delta >= MIN_POOLED_GAIN
        and positive_gain_seeds >= MIN_POSITIVE_SEEDS
    )

    computed_summary = {
        "primary_pass": primary_pass,
        "improvement_evidence": improvement_evidence,
        "distinct_planners": distinct_planners,
        "distinct_terminal_planners": distinct_terminal,
        "distinct_averaged_planners": distinct_averaged,
        "pooled": {
            "total": TOTAL_POOLED_QUERIES,
            "terminal_success_count": pooled_term,
            "terminal_success_rate": float(pooled_term / TOTAL_POOLED_QUERIES),
            "averaged_success_count": pooled_avg,
            "averaged_success_rate": float(pooled_avg / TOTAL_POOLED_QUERIES),
            "delta_avg_minus_terminal": pooled_delta,
            "headroom_remaining": headroom,
            "positive_gain_seeds": positive_gain_seeds,
            "repaired": pooled_repaired,
            "newly_broken": pooled_broken,
            "agreement_count": pooled_agree,
            "terminal_ties": pooled_term_ties,
            "averaged_ties": pooled_avg_ties,
            "controls": pooled_controls,
        },
        "per_seed": per_seed,
    }

    stored_summary = payload.get("summary")
    if stored_summary is not None and stored_summary != computed_summary:
        raise ValueError("inconsistent summary")

    return computed_summary


def _build_markdown(payload: dict[str, Any], summary: dict[str, Any]) -> str:
    p = summary["pooled"]
    lines = [
        f"# {EXPERIMENT_NAME}",
        "",
        f"Primary gate: **{'PASS' if summary['primary_pass'] else 'FAIL'}** | "
        f"Improvement evidence: **{'PASS' if summary['improvement_evidence'] else 'FAIL'}**",
        f"Seeds: {list(SEEDS)} | Distinct planners: term={summary['distinct_terminal_planners']}, avg={summary['distinct_averaged_planners']}",
        f"Pooled: terminal **{p['terminal_success_count']}/{p['total']}** ({100*p['terminal_success_rate']:.2f}%) "
        f"-> averaged **{p['averaged_success_count']}/{p['total']}** ({100*p['averaged_success_rate']:.2f}%) "
        f"(delta={p['delta_avg_minus_terminal']:+d}, headroom={p['headroom_remaining']}, positive_seeds={p['positive_gain_seeds']}/3)",
        "",
    ]
    if p["headroom_remaining"] < MIN_POOLED_GAIN:
        lines.extend([
            f"> **Ceiling note:** terminal headroom is {p['headroom_remaining']}/{p['total']}, "
            f"which is below the {MIN_POOLED_GAIN}-success improvement threshold.",
            "",
        ])
    lines.extend([
        "## Per-seed paired terminal vs averaged (window 1800..1999, N=200)",
        "",
        "| Seed | Truth | Chosen | Terminal | Averaged | Delta | Agree | Repaired | Broken | Ties (T/A) | Final MSE | Mean Last 50 | Mean Win 200 | Pass |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ])
    for rec, ev in zip(payload["seeds"], summary["per_seed"]):
        b = rec["binding"]
        t = ev["terminal_selected_primary"]
        a = ev["arms"]["selected_primary"]
        pv = ev["paired_vs_terminal"]
        loss = rec["planner"]["losses"]
        lines.append(
            f"| {rec['seed']} | {b['truth_offset']:+d} | {b['chosen_offset']:+d} "
            f"| {t['success_count']}/{t['total']} ({100*t['success_rate']:.2f}%) "
            f"| {a['success_count']}/{a['total']} ({100*a['success_rate']:.2f}%) "
            f"| {pv['delta_avg_minus_terminal']:+d} "
            f"| {pv['agreement_count']}/{t['total']} "
            f"| {pv['repaired']} | {pv['newly_broken']} "
            f"| {t['ties']}/{a['ties']} "
            f"| {loss['final_train_mse']} | {loss['mean_last_50_train_mse']} | {loss['mean_window_200_train_mse']} "
            f"| {'PASS' if ev['passed'] else 'FAIL'} |"
        )
    lines.extend([
        "",
        "## Averaged planner arms and margins",
        "",
        "| Seed | Keys | Primary | Reord Agree | Redraw Agree | Opp Ctrl (Margin) | Bag Ctrl (Margin) | Swp Goal (Margin) | Oracle |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for rec, ev in zip(payload["seeds"], summary["per_seed"]):
        b = rec["binding"]
        a = ev["arms"]
        m = ev["margins_vs_controls"]
        lines.append(
            f"| {rec['seed']} | {b['chosen_vocab_size']}/{b['expected_role_keys']} "
            f"| {100*a['selected_primary']['success_rate']:.1f}% "
            f"| {a['selected_reordered']['primary_agreement_count']}/{j195.TEST_TOTAL} "
            f"| {a['selected_redrawn']['primary_agreement_count']}/{j195.TEST_TOTAL} "
            f"| {100*a['opposite_primary']['success_rate']:.1f}% ({100*m['opposite_primary']:+.1f}pp) "
            f"| {100*a['bag_primary']['success_rate']:.1f}% ({100*m['bag_primary']:+.1f}pp) "
            f"| {100*a['swapped_goal_primary']['success_rate']:.1f}% ({100*m['swapped_goal_primary']:+.1f}pp) "
            f"| {100*a['oracle']['success_rate']:.1f}% |"
        )
    lines.extend([
        "",
        "## Fingerprints",
        "",
        "| Seed | Init Fingerprint | Terminal Fingerprint | Averaged Fingerprint |",
        "|---:|---|---|---|",
    ])
    for rec in payload["seeds"]:
        pl = rec["planner"]
        lines.append(
            f"| {rec['seed']} | `{pl['init_fingerprint']}` | `{pl['final_fingerprint']}` | `{pl['averaged_fingerprint']}` |"
        )
    lines.extend([
        "",
        "## Disclosures",
        "- Circular rotations of the withheld linear order `('dax', 'zup', 'wug')` appear in training.",
        "- Token classes (`dax`, `wug`, known nuisance `zup`, and shared `v000..v255`) are supplied.",
        "- Binding hypothesis class is restricted to two local circular offsets (`-1` vs `+1`).",
        "- Ridge fits use paired clean training states and ignore `zup`.",
        "- Planning uses exhaustive search over all 16 supplied 4-step action strings.",
        "- No autonomous parsing, general syntax, or natural language claim.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=EXPERIMENT_NAME)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    seeds_records = [run_seed(seed) for seed in SEEDS]
    payload: dict[str, Any] = {
        "experiment": EXPERIMENT_NAME,
        "config": protocol_config(),
        "seeds": seeds_records,
    }
    summary = evaluate_payload(payload)
    payload["summary"] = summary
    evaluate_payload(payload)

    json_path = out_dir / "averaged-roles.json"
    md_path = out_dir / "averaged-roles.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_path.write_text(_build_markdown(payload, summary), encoding="utf-8")

    p = summary["pooled"]
    print(
        f"{EXPERIMENT_NAME}: primary={'PASS' if summary['primary_pass'] else 'FAIL'} "
        f"improvement={'PASS' if summary['improvement_evidence'] else 'FAIL'} "
        f"pooled={p['terminal_success_count']}->{p['averaged_success_count']}/{p['total']} "
        f"(delta={p['delta_avg_minus_terminal']:+d}, pos_seeds={p['positive_gain_seeds']}/3) -> {json_path}"
    )
    for ev in summary["per_seed"]:
        t = ev["terminal_selected_primary"]
        a = ev["arms"]["selected_primary"]
        pv = ev["paired_vs_terminal"]
        print(
            f"  seed={ev['seed']} pass={ev['passed']} term={t['success_count']}/512 "
            f"avg={a['success_count']}/512 delta={pv['delta_avg_minus_terminal']:+d} "
            f"agree={pv['agreement_count']} repaired={pv['repaired']} broken={pv['newly_broken']}"
        )


if __name__ == "__main__":
    main()

"""J193: Does recurrent lookahead add value from word observations?

Roadmap 04. Compares J192 four-step predicted futures against single-depth
additive deltas, greedy one-step lookahead, and a direct supervised RBF kernel
ridge classifier using identical learned word observations on fresh seeds
(211, 212, 213).

Uses paired clean training frames to supervise the word embedding and, for
the direct classifier control only, paired one-hot 16-plan labels from the 1024
training sequences. Controlled synthetic descriptions only; supplied exhaustive
search over 16 action strings. No natural language, autonomous planning,
general reasoning, or compute parity claim.

Usage:
    XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 orch-res run gpu -- \\
        .venv/bin/python -m experiments.word_lookahead \\
        [--output-dir notes/results]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from experiments import action_gain as j185
from experiments import action_plans as j183
from experiments import latent_time as j171
from experiments import word_resolution as j191
from experiments import word_transfer as j192
from jepa_play import core

EXPERIMENT_NAME = "J193-word-lookahead"
SEEDS = (211, 212, 213)
ARM = j192.ARM  # "gain"

N_BINS = j192.N_BINS  # 256
VOCAB_SIZE = j192.VOCAB_SIZE  # 512
STATE_DIM = j192.STATE_DIM  # 64
EMBED_PARAM_COUNT = j192.EMBED_PARAM_COUNT  # 32768
RIDGE_LAMBDA = j192.RIDGE_LAMBDA  # 1e-3
DIRECT_RIDGE_LAMBDA = 1e-3

HORIZON = j183.HORIZON  # 4
NUM_PLANS = j183.NUM_PLANS  # 16
ACTION_X = j183.ACTION_X  # 0.4
ACTION_Y = j183.ACTION_Y  # -0.3
ENDPOINT_TOL = j183.ENDPOINT_TOL  # 0.10
LEAK_TOL = j192.LEAK_TOL  # 1e-6
TWO_PI = j192.TWO_PI

TRAIN_SEQUENCES = j192.TRAIN_SEQUENCES  # 1024
TRAIN_PER_PLAN = j192.TRAIN_PER_PLAN  # 64
TRAIN_FRAMES_TOTAL = j192.TRAIN_FRAMES_TOTAL  # 5120
TRAIN_STEPS = j192.TRAIN_STEPS  # 2000
BATCH_SEQUENCES = j192.BATCH_SEQUENCES  # 32
LEARNING_RATE = j192.LEARNING_RATE  # 1e-3
TRAINABLE_PARAM_COUNT = j192.TRAINABLE_PARAM_COUNT  # 16832

TEST_TOTAL = j183.TEST_TOTAL  # 512
TEST_PER_PLAN = j183.TEST_PER_PLAN  # 32

CONTROLS = ("single_depth", "greedy", "direct_rbf")
METHODS = ("four_step", *CONTROLS, "oracle")
FINGERPRINT_ARMS = ("four_step", "single_depth", "greedy")

MIN_SUCCESS = 0.90
MIN_NOVEL_COUNT = 350
MIN_CONTROL_MARGIN = 0.05

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = ROOT / "notes" / "results"

# Precompute action counts (-1, +1) per supplied plan so permutations tie exactly
PLAN_NEG_COUNTS = np.sum(j183.ALL_PLANS == -1.0, axis=1).astype(np.float64)
PLAN_POS_COUNTS = np.sum(j183.ALL_PLANS == 1.0, axis=1).astype(np.float64)


def _round_matrix(mat: np.ndarray) -> list[list[float]]:
    return [[round(float(val), 8) for val in row] for row in mat]


def _sq_euclidean_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Float64 pairwise squared Euclidean distances between rows of a and b."""
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    diff = a64[:, None, :] - b64[None, :, :]
    sq = np.sum(diff * diff, axis=-1)
    return np.maximum(sq, 0.0)


def predict_single_depth_plans(
    model: core.Core,
    v: jnp.ndarray,
    starts_enc: np.ndarray,
    arm: str = ARM,
) -> np.ndarray:
    """Evaluate each action once on original encoded start z and sum deltas by count.

    Computes z + n_neg * (step(z, -1) - z) + n_pos * (step(z, +1) - z) in float64
    so that all permutations of the same action counts produce identical endpoints.
    """
    z_j = jnp.asarray(starts_enc, dtype=jnp.float32)
    neg_one = jnp.float32(-1.0)
    pos_one = jnp.float32(1.0)
    s_neg = np.asarray(
        jax.vmap(lambda z: j185.action_step(model, v, z, neg_one, arm))(z_j),
        dtype=np.float64,
    )
    s_pos = np.asarray(
        jax.vmap(lambda z: j185.action_step(model, v, z, pos_one, arm))(z_j),
        dtype=np.float64,
    )
    z64 = np.asarray(starts_enc, dtype=np.float64)
    d_neg = s_neg - z64  # (N, D)
    d_pos = s_pos - z64  # (N, D)
    # (N, 16, D) computed strictly from counts -> exact permutation ties
    pred_end = (
        z64[:, None, :]
        + PLAN_NEG_COUNTS[None, :, None] * d_neg[:, None, :]
        + PLAN_POS_COUNTS[None, :, None] * d_pos[:, None, :]
    )
    if not np.all(np.isfinite(pred_end)):
        raise ValueError("nonfinite single_depth predicted endpoints")
    return pred_end


def fit_and_score_direct_rbf(
    train_starts_enc: np.ndarray,
    train_goals_enc: np.ndarray,
    train_plan_ids: np.ndarray,
    test_starts_enc: np.ndarray,
    test_goals_enc: np.ndarray,
    ridge_lambda: float = DIRECT_RIDGE_LAMBDA,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Direct supervised RBF kernel ridge classifier on concatenated (start, goal).

    Trains strictly on paired (enc_start, enc_goal) -> one-hot plan_id of the
    1024 training sequences. Returns (test_scores (N_test, 16), diagnostics).
    """
    x_tr = np.concatenate(
        [np.asarray(train_starts_enc, dtype=np.float64), np.asarray(train_goals_enc, dtype=np.float64)],
        axis=-1,
    )
    x_te = np.concatenate(
        [np.asarray(test_starts_enc, dtype=np.float64), np.asarray(test_goals_enc, dtype=np.float64)],
        axis=-1,
    )
    n_tr, d_feat = x_tr.shape
    y_ids = np.asarray(train_plan_ids, dtype=np.int32)
    if y_ids.shape != (n_tr,) or np.any((y_ids < 0) | (y_ids >= NUM_PLANS)):
        raise ValueError("invalid train_plan_ids for direct RBF classifier")

    sq_tr = _sq_euclidean_matrix(x_tr, x_tr)
    off_mask = ~np.eye(n_tr, dtype=bool)
    median_sq = float(np.median(sq_tr[off_mask]))
    if not np.isfinite(median_sq) or median_sq <= 0.0:
        raise ValueError(f"invalid median_offdiagonal_train_squared_distance: {median_sq}")

    k_tr = np.exp(-sq_tr / median_sq)
    y_onehot = np.zeros((n_tr, NUM_PLANS), dtype=np.float64)
    y_onehot[np.arange(n_tr), y_ids] = 1.0

    lhs = k_tr + float(ridge_lambda) * np.eye(n_tr, dtype=np.float64)
    alpha = np.linalg.solve(lhs, y_onehot)
    if not np.all(np.isfinite(alpha)):
        raise ValueError("nonfinite direct RBF dual weights")

    sq_te = _sq_euclidean_matrix(x_te, x_tr)
    k_te = np.exp(-sq_te / median_sq)
    scores = k_te @ alpha
    if not np.all(np.isfinite(scores)):
        raise ValueError("nonfinite direct RBF test scores")

    stats = {
        "train_sequences": int(n_tr),
        "feature_dim": int(d_feat),
        "support_feature_count": int(n_tr * d_feat),
        "dual_weight_count": int(n_tr * NUM_PLANS),
        "total_stored_floats": int(n_tr * (d_feat + NUM_PLANS)),
        "median_offdiag_sq_dist": round(median_sq, 8),
        "ridge_lambda": float(ridge_lambda),
        "extra_supervision": "one-hot 16 plan labels on 1024 paired train (start, goal) sequences",
    }
    return scores, stats


def run_seed(seed: int) -> dict[str, Any]:
    """Run J193 comparison for one seed using frozen J185 gain model and J192 word embeddings."""
    q_rng = np.random.default_rng(seed * 1000 + 1)
    train_rng = np.random.default_rng(seed * 1000 + 2)
    test_rng = np.random.default_rng(seed * 1000 + 3)
    batch_key = jax.random.key(seed * 1000 + 4)
    init_key = jax.random.key(seed * 1000 + 5)
    tie_rng = np.random.default_rng(seed * 1000 + 8)

    q = j171.make_projection(q_rng, STATE_DIM)

    # Training data (exact J192 generation)
    tr_x0 = train_rng.uniform(0.0, TWO_PI, size=TRAIN_SEQUENCES)
    tr_y0 = train_rng.uniform(0.0, TWO_PI, size=TRAIN_SEQUENCES)
    tr_plan_ids = np.repeat(np.arange(NUM_PLANS, dtype=np.int32), TRAIN_PER_PLAN)
    train_rng.shuffle(tr_plan_ids)
    tr_actions = j183.ALL_PLANS[tr_plan_ids]
    tr_xs, tr_ys = j183.rollout_angles_actions(tr_x0, tr_y0, tr_actions)
    tr_z_traj = np.stack(
        [j171.project_angles(tr_xs[:, t], tr_ys[:, t], q) for t in range(HORIZON + 1)],
        axis=1,
    )  # (1024, 5, 64)

    # Render J191 256-bin axis words for all 5120 training frames
    tr_xs_flat = tr_xs.reshape(-1)
    tr_ys_flat = tr_ys.reshape(-1)
    tr_z_flat = tr_z_traj.reshape(-1, STATE_DIM)
    tr_descs = [
        j191.describe_state(float(tr_xs_flat[i]), float(tr_ys_flat[i]), N_BINS, reverse=False)
        for i in range(TRAIN_FRAMES_TOTAL)
    ]
    tr_pair_set = {frozenset(d.split()) for d in tr_descs}

    # Test data (exact J192 generation)
    te_x0 = test_rng.uniform(0.0, TWO_PI, size=TEST_TOTAL)
    te_y0 = test_rng.uniform(0.0, TWO_PI, size=TEST_TOTAL)
    hidden_plans = np.repeat(np.arange(NUM_PLANS, dtype=np.int32), TEST_PER_PLAN)
    test_rng.shuffle(hidden_plans)

    te_xs_all, te_ys_all = j183.rollout_all_plans_angles(te_x0, te_y0)
    te_z_all = np.stack(
        [j171.project_angles(te_xs_all[:, :, t], te_ys_all[:, :, t], q) for t in range(HORIZON + 1)],
        axis=2,
    )  # (512, 16, 5, 64)
    te_z_end = te_z_all[:, :, HORIZON, :]
    goals = te_z_end[np.arange(TEST_TOTAL), hidden_plans, :]

    te_gx = te_xs_all[np.arange(TEST_TOTAL), hidden_plans, HORIZON]
    te_gy = te_ys_all[np.arange(TEST_TOTAL), hidden_plans, HORIZON]

    split_check = j183.check_split_disjoint(tr_z_traj, te_z_all, LEAK_TOL)
    candidate_order = np.stack(
        [tie_rng.permutation(NUM_PLANS) for _ in range(TEST_TOTAL)], axis=0
    ).astype(np.int32)

    # Render test word descriptions
    s_fwd = [j191.describe_state(float(te_x0[i]), float(te_y0[i]), N_BINS, reverse=False) for i in range(TEST_TOTAL)]
    g_fwd = [j191.describe_state(float(te_gx[i]), float(te_gy[i]), N_BINS, reverse=False) for i in range(TEST_TOTAL)]

    # Render train start and final goal word descriptions for direct RBF classifier
    tr_s_descs = [j191.describe_state(float(tr_x0[i]), float(tr_y0[i]), N_BINS, reverse=False) for i in range(TRAIN_SEQUENCES)]
    tr_g_descs = [
        j191.describe_state(float(tr_xs[i, HORIZON]), float(tr_ys[i, HORIZON]), N_BINS, reverse=False)
        for i in range(TRAIN_SEQUENCES)
    ]

    # Novel mask: BOTH unordered state word pairs individually absent from training
    novel_mask = [
        (frozenset(s_fwd[i].split()) not in tr_pair_set)
        and (frozenset(g_fwd[i].split()) not in tr_pair_set)
        for i in range(TEST_TOTAL)
    ]

    # Fit additive word embeddings strictly from training descriptions and clean training frames
    w_mat, vocab, emb_stats = j192.fit_word_embeddings(tr_descs, tr_z_flat, ridge_lambda=RIDGE_LAMBDA)

    # Encode train (start, goal) and test (start, goal) strictly from words using frozen W
    enc_tr_s, miss_tr_s = j192.encode_descriptions(tr_s_descs, w_mat, vocab)
    enc_tr_g, miss_tr_g = j192.encode_descriptions(tr_g_descs, w_mat, vocab)
    enc_s_fwd, miss_s_fwd = j192.encode_descriptions(s_fwd, w_mat, vocab)
    enc_g_fwd, miss_g_fwd = j192.encode_descriptions(g_fwd, w_mat, vocab)
    missing_test_tokens = int(miss_s_fwd + miss_g_fwd)
    if miss_tr_s + miss_tr_g != 0:
        raise ValueError(f"seed {seed}: unexpected missing tokens in train start/goal encoding")

    w_fp_after = hashlib.sha256(np.ascontiguousarray(w_mat, dtype=np.float64).tobytes()).hexdigest()
    if w_fp_after != emb_stats["embedding_fingerprint"]:
        raise ValueError(f"seed {seed}: embedding matrix changed after encoding")

    # Shared initialization and ONE clean J185 gain planner fit per seed
    cfg = core.Config(state=STATE_DIM)
    init_model = core.Core(cfg, init_key)
    init_v = jnp.zeros((2 * STATE_DIM,), dtype=jnp.float32)
    init_fp = j183.predictor_and_action_fingerprint(init_model, init_v)

    clean_model, clean_v, clean_losses, clean_params = j185._fit_arm(
        init_model, jnp.asarray(tr_z_traj), jnp.asarray(tr_actions), batch_key, ARM
    )
    if not np.all(np.isfinite(clean_losses)):
        raise ValueError(f"seed {seed}: nonfinite training loss")
    clean_fp = j183.predictor_and_action_fingerprint(clean_model, clean_v)

    # True clean simulator squared distances (evaluation oracle only)
    goals_f64 = goals.astype(np.float64)
    true_sq_dists = np.sum((te_z_end.astype(np.float64) - goals_f64[:, None, :]) ** 2, axis=-1)
    if not np.all(np.isfinite(true_sq_dists)):
        raise ValueError(f"seed {seed}: nonfinite true squared distances")

    arm_fingerprints: dict[str, str] = {}

    # Arm 1: Full four-step J185 predict_all_plans on word inputs
    four_pred_end = np.asarray(j185.predict_all_plans(clean_model, clean_v, jnp.asarray(enc_s_fwd), ARM))
    if not np.all(np.isfinite(four_pred_end)):
        raise ValueError(f"seed {seed} four_step: nonfinite predicted endpoints")
    four_pred_sq = np.sum(
        (four_pred_end.astype(np.float64) - enc_g_fwd.astype(np.float64)[:, None, :]) ** 2,
        axis=-1,
    )
    if not np.all(np.isfinite(four_pred_sq)):
        raise ValueError(f"seed {seed} four_step: nonfinite predicted squared distances")
    arm_fingerprints["four_step"] = j183.predictor_and_action_fingerprint(clean_model, clean_v)

    # Arm 2: Single-depth additive deltas on word inputs (exact permutation ties)
    sd_pred_end = predict_single_depth_plans(clean_model, clean_v, enc_s_fwd, ARM)
    sd_pred_sq = np.sum(
        (sd_pred_end - enc_g_fwd.astype(np.float64)[:, None, :]) ** 2,
        axis=-1,
    )
    if not np.all(np.isfinite(sd_pred_sq)):
        raise ValueError(f"seed {seed} single_depth: nonfinite predicted squared distances")
    arm_fingerprints["single_depth"] = j183.predictor_and_action_fingerprint(clean_model, clean_v)

    # Arm 3: J185 greedy_rollout_batch on word inputs
    greedy_choices_j, greedy_ties_j = j185.greedy_rollout_batch(
        clean_model, clean_v, jnp.asarray(enc_s_fwd), jnp.asarray(enc_g_fwd), ARM
    )
    greedy_choices = np.asarray(greedy_choices_j, dtype=np.int32)
    greedy_step_ties = np.asarray(greedy_ties_j, dtype=np.int32)
    arm_fingerprints["greedy"] = j183.predictor_and_action_fingerprint(clean_model, clean_v)

    if any(fp != clean_fp for fp in arm_fingerprints.values()):
        raise ValueError(f"seed {seed}: frozen planner fingerprint changed across arms")

    # Arm 4: Direct supervised RBF kernel ridge classifier on word (start, goal)
    direct_scores, direct_stats = fit_and_score_direct_rbf(
        enc_tr_s, enc_tr_g, tr_plan_ids, enc_s_fwd, enc_g_fwd, ridge_lambda=DIRECT_RIDGE_LAMBDA
    )

    diagnostics = {
        **emb_stats,
        "missing_test_tokens": missing_test_tokens,
        "all_words_covered": bool(emb_stats["train_vocab_seen"] == VOCAB_SIZE and missing_test_tokens == 0),
        "train_unique_state_pairs": int(len(tr_pair_set)),
        "novel_count": int(sum(novel_mask)),
        "direct_rbf": direct_stats,
    }

    return {
        "seed": seed,
        "train_sequences": TRAIN_SEQUENCES,
        "train_plan_counts": [int(np.sum(tr_plan_ids == p)) for p in range(NUM_PLANS)],
        "split_check": split_check,
        "diagnostics": diagnostics,
        "planner": {
            "trainable_param_count": int(clean_params),
            "init_fingerprint": init_fp,
            "final_fingerprint": clean_fp,
            "arm_fingerprints": arm_fingerprints,
            "losses": {
                "final_train_mse": round(float(clean_losses[-1]), 8),
                "mean_last_50_train_mse": round(float(np.mean(clean_losses[-50:])), 8),
                "all_losses_finite": True,
            },
        },
        "hidden_plans": [int(p) for p in hidden_plans],
        "novel_mask": novel_mask,
        "candidate_order": candidate_order.tolist(),
        "true_sq_dists": _round_matrix(true_sq_dists),
        "pred_sq_dists": {
            "four_step": _round_matrix(four_pred_sq),
            "single_depth": _round_matrix(sd_pred_sq),
        },
        "direct_scores": _round_matrix(direct_scores),
        "greedy_choices": [int(p) for p in greedy_choices],
        "greedy_step_tie_counts": [int(t) for t in greedy_step_ties],
    }


# --- Validation, replay, and gating ---


def _is_finite_number(val: Any) -> bool:
    return type(val) in (int, float) and bool(np.isfinite(val))


def _check_fingerprint(fp: Any, label: str) -> None:
    if not isinstance(fp, str) or len(fp) != 64 or set(fp) - set("0123456789abcdef"):
        raise ValueError(f"invalid {label}")


def _validate_seed_record(rec: dict[str, Any]) -> None:
    seed = rec.get("seed")
    if rec.get("train_sequences") != TRAIN_SEQUENCES:
        raise ValueError(f"seed {seed}: bad train_sequences")
    tpc = rec.get("train_plan_counts", [])
    if len(tpc) != NUM_PLANS or any(c != TRAIN_PER_PLAN for c in tpc):
        raise ValueError(f"seed {seed}: unbalanced train plan counts")

    split = rec.get("split_check", {})
    minima = [
        split.get("min_train_test_linf"),
        split.get("min_train_start_dup_linf"),
        split.get("min_test_start_dup_linf"),
    ]
    if (
        split.get("train_frames") != HORIZON + 1
        or split.get("test_plans") != NUM_PLANS
        or split.get("test_frames") != HORIZON + 1
        or split.get("tolerance") != LEAK_TOL
        or not all(_is_finite_number(m) and m >= 0 for m in minima)
        or split.get("passed") is not (min(minima) >= LEAK_TOL)
    ):
        raise ValueError(f"seed {seed}: inconsistent split_check")

    diag = rec.get("diagnostics", {})
    if diag.get("expected_vocab_size") != VOCAB_SIZE:
        raise ValueError(f"seed {seed}: bad expected_vocab_size")
    tvs = diag.get("train_vocab_seen")
    if type(tvs) is not int or tvs < 0 or tvs > VOCAB_SIZE:
        raise ValueError(f"seed {seed}: bad train_vocab_seen")
    mtt = diag.get("missing_test_tokens")
    if type(mtt) is not int or mtt < 0:
        raise ValueError(f"seed {seed}: bad missing_test_tokens")
    if diag.get("all_words_covered") is not (tvs == VOCAB_SIZE and mtt == 0):
        raise ValueError(f"seed {seed}: inconsistent all_words_covered")
    if diag.get("embed_param_count") != tvs * STATE_DIM:
        raise ValueError(f"seed {seed}: bad embed_param_count")
    _check_fingerprint(diag.get("embedding_fingerprint"), f"seed {seed} embedding_fingerprint")

    nm = rec.get("novel_mask", [])
    if len(nm) != TEST_TOTAL or not all(type(v) is bool for v in nm):
        raise ValueError(f"seed {seed}: invalid novel_mask")
    if diag.get("novel_count") != sum(nm):
        raise ValueError(f"seed {seed}: inconsistent novel_count")

    planner = rec.get("planner", {})
    if planner.get("trainable_param_count") != TRAINABLE_PARAM_COUNT:
        raise ValueError(f"seed {seed}: bad trainable_param_count")
    _check_fingerprint(planner.get("init_fingerprint"), f"seed {seed} init_fingerprint")
    _check_fingerprint(planner.get("final_fingerprint"), f"seed {seed} final_fingerprint")
    afp = planner.get("arm_fingerprints", {})
    if set(afp.keys()) != set(FINGERPRINT_ARMS):
        raise ValueError(f"seed {seed}: incomplete arm_fingerprints")
    for name in FINGERPRINT_ARMS:
        _check_fingerprint(afp.get(name), f"seed {seed} arm_fingerprints[{name}]")
        if afp[name] != planner["final_fingerprint"]:
            raise ValueError(f"seed {seed}: fingerprint drift in arm {name}")

    loss = planner.get("losses", {})
    if loss.get("all_losses_finite") is not True:
        raise ValueError(f"seed {seed}: nonfinite loss flag")
    for lk in ("final_train_mse", "mean_last_50_train_mse"):
        v = loss.get(lk)
        if not _is_finite_number(v) or v < 0:
            raise ValueError(f"seed {seed}: invalid {lk}")

    hp = rec.get("hidden_plans", [])
    if len(hp) != TEST_TOTAL or not all(type(p) is int and 0 <= p < NUM_PLANS for p in hp):
        raise ValueError(f"seed {seed}: invalid hidden_plans")
    for p in range(NUM_PLANS):
        if sum(1 for v in hp if v == p) != TEST_PER_PLAN:
            raise ValueError(f"seed {seed}: unbalanced hidden plan {p}")

    co = np.asarray(rec.get("candidate_order", []))
    if (
        co.dtype.kind not in "iu"
        or co.shape != (TEST_TOTAL, NUM_PLANS)
        or np.any(co < 0)
        or np.any(co >= NUM_PLANS)
    ):
        raise ValueError(f"seed {seed}: bad candidate_order")
    expected_perm = np.arange(NUM_PLANS, dtype=np.int32)
    for i in range(TEST_TOTAL):
        if not np.array_equal(np.sort(co[i]), expected_perm):
            raise ValueError(f"seed {seed}: candidate_order[{i}] is not a permutation")

    td = np.asarray(rec.get("true_sq_dists", []), dtype=np.float64)
    if td.shape != (TEST_TOTAL, NUM_PLANS) or not np.all(np.isfinite(td)) or np.any(td < 0):
        raise ValueError(f"seed {seed}: bad true_sq_dists")
    if np.any(td[np.arange(TEST_TOTAL), hp] != 0):
        raise ValueError(f"seed {seed}: hidden plan must reach its exact goal")

    pd_map = rec.get("pred_sq_dists", {})
    if set(pd_map.keys()) != {"four_step", "single_depth"}:
        raise ValueError(f"seed {seed}: incomplete pred_sq_dists")
    for name in ("four_step", "single_depth"):
        mat = np.asarray(pd_map.get(name, []), dtype=np.float64)
        if mat.shape != (TEST_TOTAL, NUM_PLANS) or not np.all(np.isfinite(mat)) or np.any(mat < 0):
            raise ValueError(f"seed {seed}: bad pred_sq_dists[{name}]")

    ds = np.asarray(rec.get("direct_scores", []), dtype=np.float64)
    if ds.shape != (TEST_TOTAL, NUM_PLANS) or not np.all(np.isfinite(ds)):
        raise ValueError(f"seed {seed}: bad direct_scores")

    gc = np.asarray(rec.get("greedy_choices", []))
    if gc.dtype.kind not in "iu" or gc.shape != (TEST_TOTAL,) or np.any((gc < 0) | (gc >= NUM_PLANS)):
        raise ValueError(f"seed {seed}: bad greedy_choices")
    gst = np.asarray(rec.get("greedy_step_tie_counts", []))
    if gst.dtype.kind not in "iu" or gst.shape != (TEST_TOTAL,) or np.any((gst < 0) | (gst > HORIZON)):
        raise ValueError(f"seed {seed}: bad greedy_step_tie_counts")


def _subset_stats(
    choices: dict[str, np.ndarray],
    ties: dict[str, np.ndarray],
    true_sq: np.ndarray,
    hidden: np.ndarray,
    mask: np.ndarray,
) -> tuple[dict[str, Any], dict[str, Any]]:
    tol_sq = ENDPOINT_TOL ** 2
    idxs = np.nonzero(mask)[0]
    n = int(len(idxs))
    success_map: dict[str, np.ndarray] = {}
    stats: dict[str, Any] = {}
    for name in METHODS:
        ch = choices[name][idxs]
        chosen_sq = true_sq[idxs, ch]
        ok = chosen_sq <= tol_sq
        success_map[name] = ok
        h1 = int(np.sum(ch == hidden[idxs]))
        stats[name] = {
            "success_count": int(np.sum(ok)),
            "total": n,
            "success_rate": float(np.mean(ok)) if n > 0 else 0.0,
            "hidden_top1_count": h1,
            "hidden_top1_rate": float(h1 / n) if n > 0 else 0.0,
            "ties": int(np.sum(ties[name][idxs])),
        }
    f_ok = success_map["four_step"]
    paired: dict[str, Any] = {}
    for ctrl in CONTROLS:
        c_ok = success_map[ctrl]
        paired[f"four_step_vs_{ctrl}"] = {
            "wins": int(np.sum(f_ok & ~c_ok)),
            "losses": int(np.sum(~f_ok & c_ok)),
        }
    return stats, paired


def summarize_seed_replay(seed_rec: dict[str, Any]) -> dict[str, Any]:
    """Compute all/novel metrics, paired comparisons, and per-seed gates from replay JSON."""
    _validate_seed_record(seed_rec)
    hidden = np.asarray(seed_rec["hidden_plans"], dtype=np.int32)
    cand_order = np.asarray(seed_rec["candidate_order"], dtype=np.int32)
    true_sq = np.asarray(seed_rec["true_sq_dists"], dtype=np.float64)
    novel_mask = np.asarray(seed_rec["novel_mask"], dtype=bool)
    all_mask = np.ones(TEST_TOTAL, dtype=bool)

    choices: dict[str, np.ndarray] = {}
    ties: dict[str, np.ndarray] = {}
    for name in ("four_step", "single_depth"):
        sq = np.asarray(seed_rec["pred_sq_dists"][name], dtype=np.float64)
        ch, t = j183.select_plan_with_order(sq, cand_order)
        choices[name] = ch
        ties[name] = t

    # Direct RBF picks HIGHEST score, same tie order -> minimize negated scores
    direct_scores = np.asarray(seed_rec["direct_scores"], dtype=np.float64)
    d_ch, d_t = j183.select_plan_with_order(-direct_scores, cand_order)
    choices["direct_rbf"] = d_ch
    ties["direct_rbf"] = d_t

    choices["greedy"] = np.asarray(seed_rec["greedy_choices"], dtype=np.int32)
    ties["greedy"] = np.asarray(seed_rec["greedy_step_tie_counts"], dtype=np.int32)

    oracle_ch, oracle_t = j183.select_plan_with_order(true_sq, cand_order)
    choices["oracle"] = oracle_ch
    ties["oracle"] = oracle_t

    all_stats, all_paired = _subset_stats(choices, ties, true_sq, hidden, all_mask)
    novel_stats, novel_paired = _subset_stats(choices, ties, true_sq, hidden, novel_mask)

    fp_final = seed_rec["planner"]["final_fingerprint"]
    frozen_ok = all(v == fp_final for v in seed_rec["planner"]["arm_fingerprints"].values())
    novel_cnt = int(np.sum(novel_mask))

    f_all = all_stats["four_step"]["success_rate"]
    f_nov = novel_stats["four_step"]["success_rate"]

    gates: dict[str, bool] = {
        "split_ok": bool(seed_rec["split_check"]["passed"]),
        "all_words_covered": bool(seed_rec["diagnostics"]["all_words_covered"]),
        "frozen_ok": bool(frozen_ok),
        "oracle_perfect": bool(all_stats["oracle"]["success_count"] == TEST_TOTAL),
        "novel_count_ge_350": bool(novel_cnt >= MIN_NOVEL_COUNT),
        "four_step_all_ge_90": bool(f_all >= MIN_SUCCESS),
        "four_step_novel_ge_90": bool(f_nov >= MIN_SUCCESS),
    }
    for ctrl in CONTROLS:
        gates[f"all_beats_{ctrl}_5pp"] = bool(
            (f_all - all_stats[ctrl]["success_rate"]) >= MIN_CONTROL_MARGIN
        )
        gates[f"novel_beats_{ctrl}_5pp"] = bool(
            (f_nov - novel_stats[ctrl]["success_rate"]) >= MIN_CONTROL_MARGIN
        )
    gates["passed"] = all(gates.values())

    return {
        "seed": seed_rec["seed"],
        "diagnostics": seed_rec["diagnostics"],
        "methods": all_stats,
        "novel_methods": novel_stats,
        "paired": all_paired,
        "novel_paired": novel_paired,
        "gates": gates,
    }


def protocol_config() -> dict[str, Any]:
    return {
        "seeds": list(SEEDS),
        "arm": ARM,
        "n_bins": N_BINS,
        "vocab_size": VOCAB_SIZE,
        "state_dim": STATE_DIM,
        "embed_param_count": EMBED_PARAM_COUNT,
        "ridge_lambda": RIDGE_LAMBDA,
        "direct_ridge_lambda": DIRECT_RIDGE_LAMBDA,
        "horizon": HORIZON,
        "num_plans": NUM_PLANS,
        "action_x": ACTION_X,
        "action_y": ACTION_Y,
        "endpoint_tol": ENDPOINT_TOL,
        "leak_tol": LEAK_TOL,
        "train_sequences": TRAIN_SEQUENCES,
        "train_per_plan": TRAIN_PER_PLAN,
        "train_frames_total": TRAIN_FRAMES_TOTAL,
        "train_steps": TRAIN_STEPS,
        "batch_sequences": BATCH_SEQUENCES,
        "learning_rate": LEARNING_RATE,
        "trainable_param_count": TRAINABLE_PARAM_COUNT,
        "test_total": TEST_TOTAL,
        "test_per_plan": TEST_PER_PLAN,
        "min_success": MIN_SUCCESS,
        "min_novel_count": MIN_NOVEL_COUNT,
        "min_control_margin": MIN_CONTROL_MARGIN,
    }


def _pool_subset(per_seed: list[dict[str, Any]], key: str) -> dict[str, Any]:
    pooled: dict[str, Any] = {}
    for name in METHODS:
        sc = sum(s[key][name]["success_count"] for s in per_seed)
        tot = sum(s[key][name]["total"] for s in per_seed)
        h1 = sum(s[key][name]["hidden_top1_count"] for s in per_seed)
        pooled[name] = {
            "success_count": sc,
            "total": tot,
            "success_rate": sc / tot if tot > 0 else 0.0,
            "hidden_top1_count": h1,
            "hidden_top1_rate": h1 / tot if tot > 0 else 0.0,
            "ties": sum(s[key][name]["ties"] for s in per_seed),
        }
    return pooled


def summarize_and_gate(payload: dict[str, Any]) -> dict[str, Any]:
    """Pool across seeds and evaluate overall J193 pass gate."""
    if payload.get("experiment") != EXPERIMENT_NAME or payload.get("config") != protocol_config():
        raise ValueError("wrong or missing protocol")
    rows = payload.get("seeds", [])
    if tuple(r.get("seed") for r in rows) != tuple(SEEDS):
        raise ValueError("wrong seed coverage")

    per_seed = [summarize_seed_replay(r) for r in rows]
    final_fps = [r["planner"]["final_fingerprint"] for r in rows]
    distinct_fits = len(set(final_fps)) == len(SEEDS)

    pooled = _pool_subset(per_seed, "methods")
    novel_pooled = _pool_subset(per_seed, "novel_methods")
    paired_pooled = {
        f"four_step_vs_{ctrl}": {
            "wins": sum(s["paired"][f"four_step_vs_{ctrl}"]["wins"] for s in per_seed),
            "losses": sum(s["paired"][f"four_step_vs_{ctrl}"]["losses"] for s in per_seed),
        }
        for ctrl in CONTROLS
    }
    novel_paired_pooled = {
        f"four_step_vs_{ctrl}": {
            "wins": sum(s["novel_paired"][f"four_step_vs_{ctrl}"]["wins"] for s in per_seed),
            "losses": sum(s["novel_paired"][f"four_step_vs_{ctrl}"]["losses"] for s in per_seed),
        }
        for ctrl in CONTROLS
    }

    all_seeds_passed = all(s["gates"]["passed"] for s in per_seed)
    overall_pass = bool(distinct_fits and all_seeds_passed)
    summary = {
        "per_seed": per_seed,
        "pooled": pooled,
        "novel_pooled": novel_pooled,
        "paired_pooled": paired_pooled,
        "novel_paired_pooled": novel_paired_pooled,
        "gates": {
            "distinct_fits_across_seeds": distinct_fits,
            "all_seeds_passed": all_seeds_passed,
        },
        "overall_pass": overall_pass,
    }
    if "summary" in payload and payload["summary"] != summary:
        raise ValueError("inconsistent saved summary")
    return summary


def render_markdown(payload: dict[str, Any], summary: dict[str, Any]) -> str:
    cfg = payload["config"]
    lines = [
        "# J193: Recurrent Lookahead vs Controls from Word Observations",
        "",
        f"**Overall gate:** {'PASS' if summary['overall_pass'] else 'FAIL'}",
        "",
        "## Scope & Disclosures",
        f"- Fresh seeds `{cfg['seeds']}` with exact J192 protocol (`state={cfg['state_dim']}`, `{TRAINABLE_PARAM_COUNT}` trainable params in predictor + `v`, Adam `{cfg['learning_rate']}`, `{cfg['train_steps']}` updates, batch `{cfg['batch_sequences']}`).",
        f"- Word interface: `{cfg['vocab_size']} x {cfg['state_dim']} = {EMBED_PARAM_COUNT}` additive embedding params fit in float64 via ridge (`lambda={cfg['ridge_lambda']}`) on `5120` paired training frames. Frozen across all arms.",
        f"- Direct RBF classifier control: float64 kernel `exp(-sq_dist / median_offdiag_sq_dist)`, `(K + {cfg['direct_ridge_lambda']} I) alpha = Y` on `1024` paired `(enc_start, enc_goal)` vectors (`128` dims) with one-hot 16-plan labels. Model size: `1024*128 + 1024*16 = {TRAIN_SEQUENCES * (2 * STATE_DIM + NUM_PLANS)}` stored floats. Extra supervision disclosed; no compute parity claim.",
        "- All non-oracle arms receive word-encoded starts and goals only. Supplied exhaustive search over 16 action strings. No natural language, autonomous planning, or general reasoning claim.",
        "",
        "## Per-Seed Results (All Queries)",
        "",
        "| Seed | Method | Success | Hidden Top-1 | Ties |",
        "|---:|:---|---:|---:|---:|",
    ]
    for sr in summary["per_seed"]:
        for name in METHODS:
            m = sr["methods"][name]
            lines.append(
                f"| {sr['seed']} | {name} | "
                f"{m['success_count']}/{m['total']} ({100*m['success_rate']:.2f}%) | "
                f"{m['hidden_top1_count']}/{m['total']} ({100*m['hidden_top1_rate']:.2f}%) | "
                f"{m['ties']} |"
            )

    lines.extend([
        "",
        "## Per-Seed Results (Novel Subset: Both State Pairs Unseen)",
        "",
        "| Seed | Method | Success | Hidden Top-1 | Ties |",
        "|---:|:---|---:|---:|---:|",
    ])
    for sr in summary["per_seed"]:
        for name in METHODS:
            m = sr["novel_methods"][name]
            lines.append(
                f"| {sr['seed']} | {name} | "
                f"{m['success_count']}/{m['total']} ({100*m['success_rate']:.2f}%) | "
                f"{m['hidden_top1_count']}/{m['total']} ({100*m['hidden_top1_rate']:.2f}%) | "
                f"{m['ties']} |"
            )

    lines.extend([
        "",
        "## Pooled Results",
        "",
        "| Subset | Method | Success | Hidden Top-1 | Ties |",
        "|:---|:---|---:|---:|---:|",
    ])
    for label, pmap in (("all", summary["pooled"]), ("novel", summary["novel_pooled"])):
        for name in METHODS:
            m = pmap[name]
            lines.append(
                f"| {label} | {name} | "
                f"{m['success_count']}/{m['total']} ({100*m['success_rate']:.2f}%) | "
                f"{m['hidden_top1_count']}/{m['total']} ({100*m['hidden_top1_rate']:.2f}%) | "
                f"{m['ties']} |"
            )

    lines.extend([
        "",
        "## Paired Wins / Losses (Pooled)",
        "",
        "| Subset | Comparison | Wins | Losses |",
        "|:---|:---|---:|---:|",
    ])
    for label, pmap in (("all", summary["paired_pooled"]), ("novel", summary["novel_paired_pooled"])):
        for ctrl in CONTROLS:
            k = f"four_step_vs_{ctrl}"
            lines.append(f"| {label} | {k} | {pmap[k]['wins']} | {pmap[k]['losses']} |")

    lines.extend([
        "",
        "## Gate Summary",
        f"- Distinct fits across seeds: `{summary['gates']['distinct_fits_across_seeds']}`",
    ])
    for sr in summary["per_seed"]:
        g = sr["gates"]
        status = "PASS" if g["passed"] else "FAIL"
        details = ", ".join(f"{k}={v}" for k, v in g.items() if k != "passed")
        lines.append(f"- Seed {sr['seed']}: {status} ({details})")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="J193 recurrent lookahead vs controls from word observations")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write word-lookahead.json and word-lookahead.md",
    )
    args = parser.parse_args(argv)

    seed_records = [run_seed(seed) for seed in SEEDS]
    payload: dict[str, Any] = {
        "experiment": EXPERIMENT_NAME,
        "config": protocol_config(),
        "seeds": seed_records,
    }
    summary = summarize_and_gate(payload)
    payload["summary"] = summary

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "word-lookahead.json"
    out_md = out_dir / "word-lookahead.md"
    out_json.write_text(json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n")
    out_md.write_text(render_markdown(payload, summary))


if __name__ == "__main__":
    main()

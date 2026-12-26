"""J188: Can an observation encoder learned from paired views preserve planning?

First observation diagnostic toward roadmap 04 (not the language gate).
Tests a simple linear invariance baseline (bottom-4 eigenvectors of the uncentered
paired-difference second moment restricted to the top-12 data span of the
uncentered stacked training second moment) in a deliberately favorable,
identifiable linear-mixing setting with known dimensions and paired views.

No theorem, image understanding, or general reasoning claim.

Usage:
    XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 orch-res run gpu -- \\
        .venv/bin/python -m experiments.paired_views [--output-dir notes/results]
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
from jepa_play import core

SEEDS = (199, 200, 201)
ARM = "gain"
METHODS = ("clean", "learned_nominal", "learned_shifted", "shifted_greedy", "oracle")

STATE_DIM = j185.STATE_DIM  # 64
NUISANCE_DIM = 8
OBS_DIM = STATE_DIM + NUISANCE_DIM  # 72
BOTTLENECK_DIM = 4
DATA_SPAN_DIM = 12  # 4 signal + 8 nuisance

NOMINAL_NOISE_STD = 2.0
SHIFTED_NOISE_STD = 8.0
RANK_REL_TOL = 1e-5

HORIZON = j185.HORIZON  # 4
NUM_PLANS = j185.NUM_PLANS  # 16
ACTION_X = j185.ACTION_X  # 0.4
ACTION_Y = j185.ACTION_Y  # -0.3
ENDPOINT_TOL = j185.ENDPOINT_TOL  # 0.10
LEAK_TOL = j185.LEAK_TOL  # 1e-6

TRAIN_SEQUENCES = j185.TRAIN_SEQUENCES  # 1024
TRAIN_PER_PLAN = j185.TRAIN_PER_PLAN  # 64
TRAIN_STEPS = j185.TRAIN_STEPS  # 2000
BATCH_SEQUENCES = j185.BATCH_SEQUENCES  # 32
LEARNING_RATE = j185.LEARNING_RATE  # 1e-3
TRAINABLE_PARAM_COUNT = 16832

TEST_TOTAL = j185.TEST_TOTAL  # 512
TEST_PER_PLAN = j185.TEST_PER_PLAN  # 32

MIN_SUCCESS = 0.90
MIN_RETENTION = 0.95
MIN_AGREEMENT = 0.95
MIN_GREEDY_MARGIN = 0.15

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = ROOT / "notes" / "results"


# --- Observations & paired-view linear encoder ---


def make_mixing_matrix(rng: np.random.Generator, obs_dim: int = OBS_DIM) -> np.ndarray:
    """Fixed orthogonal obs_dim x obs_dim mixing matrix via QR in float64."""
    mat = rng.standard_normal((obs_dim, obs_dim))
    q, _ = np.linalg.qr(mat)
    return q.astype(np.float64)


def render_observations(
    z: np.ndarray,
    mix: np.ndarray,
    noise_rng: np.random.Generator,
    noise_std: float,
    nuisance_dim: int = NUISANCE_DIM,
) -> np.ndarray:
    """Concatenate z with iid Gaussian nuisance channels and apply orthogonal mix."""
    noise = noise_rng.normal(0.0, noise_std, size=(*z.shape[:-1], nuisance_dim))
    aug = np.concatenate([z.astype(np.float64), noise], axis=-1)
    return aug @ mix


def numerical_rank(mat: np.ndarray, rel_tol: float = RANK_REL_TOL) -> int:
    """Count singular values strictly greater than rel_tol * largest."""
    sv = np.linalg.svd(mat.astype(np.float64), compute_uv=False)
    if sv.size == 0 or not np.all(np.isfinite(sv)) or sv[0] <= 0.0:
        return 0
    return int(np.sum(sv > rel_tol * sv[0]))


def rms_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Root-mean-square Euclidean distance between paired rows."""
    diff = a.astype(np.float64) - b.astype(np.float64)
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=-1))))


def fit_paired_view_encoder(
    v1_flat: np.ndarray,
    v2_flat: np.ndarray,
    *,
    data_span_dim: int = DATA_SPAN_DIM,
    bottleneck_dim: int = BOTTLENECK_DIM,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit invariance encoder E and PCA control P ONLY from flattened paired training views.

    No labels, actions, goals, simulator z/Q, mix matrix, or test data are passed.
    No centering or whitening is performed.

    Returns:
        E: (obs_dim, bottleneck_dim) float64 - bottom bottleneck_dim eigenvectors of
           uncentered paired-difference second moment restricted to top data_span_dim
           eigenvectors of uncentered stacked training second moment.
        P: (obs_dim, bottleneck_dim) float64 - top bottleneck_dim eigenvectors of
           uncentered stacked training second moment (PCA control).
    """
    v1 = np.asarray(v1_flat, dtype=np.float64)
    v2 = np.asarray(v2_flat, dtype=np.float64)
    if v1.ndim != 2 or v1.shape != v2.shape:
        raise ValueError(f"Expected matching 2D view arrays, got {v1.shape} and {v2.shape}")

    stacked = np.concatenate([v1, v2], axis=0)
    c_stack = (stacked.T @ stacked) / float(stacked.shape[0])
    _, eigvecs_stack = np.linalg.eigh(c_stack)
    u_span = eigvecs_stack[:, -data_span_dim:]  # top data_span_dim
    pca_proj = eigvecs_stack[:, -bottleneck_dim:]  # top bottleneck_dim

    diff = v1 - v2
    c_diff = (diff.T @ diff) / float(diff.shape[0])
    c_diff_sub = u_span.T @ c_diff @ u_span
    _, eigvecs_sub = np.linalg.eigh(c_diff_sub)
    w_sub = eigvecs_sub[:, :bottleneck_dim]  # bottom bottleneck_dim (least changing)

    enc_proj = u_span @ w_sub
    return enc_proj.astype(np.float64), pca_proj.astype(np.float64)


def encode_obs(obs: np.ndarray, enc_proj: np.ndarray, lift: np.ndarray) -> np.ndarray:
    """Project observations through bottleneck enc_proj and lift to STATE_DIM float32."""
    return ((obs.astype(np.float64) @ enc_proj) @ lift).astype(np.float32)


# --- Per-seed experiment ---


def run_seed(seed: int) -> dict[str, Any]:
    """Run clean reference and paired-view learned fit for one seed."""
    q_rng = np.random.default_rng(seed * 1000 + 1)
    train_rng = np.random.default_rng(seed * 1000 + 2)
    test_rng = np.random.default_rng(seed * 1000 + 3)
    batch_key = jax.random.key(seed * 1000 + 4)
    init_key = jax.random.key(seed * 1000 + 5)
    tie_rng = np.random.default_rng(seed * 1000 + 8)

    mix_rng = np.random.default_rng(seed * 1000 + 10)
    tr_n1_rng = np.random.default_rng(seed * 1000 + 11)
    tr_n2_rng = np.random.default_rng(seed * 1000 + 12)
    lift_rng = np.random.default_rng(seed * 1000 + 13)
    partner_rng = np.random.default_rng(seed * 1000 + 14)
    te_s_nom_rng = np.random.default_rng(seed * 1000 + 15)
    te_g_nom_rng = np.random.default_rng(seed * 1000 + 16)
    te_s_sh_rng = np.random.default_rng(seed * 1000 + 17)
    te_g_sh_rng = np.random.default_rng(seed * 1000 + 18)

    q = j171.make_projection(q_rng, STATE_DIM)
    mix = make_mixing_matrix(mix_rng, OBS_DIM)
    lift = j171.make_projection(lift_rng, STATE_DIM)  # (4, 64) orthonormal rows

    # Training data (exact J185 generation)
    tr_x0 = train_rng.uniform(0.0, 2.0 * np.pi, size=TRAIN_SEQUENCES)
    tr_y0 = train_rng.uniform(0.0, 2.0 * np.pi, size=TRAIN_SEQUENCES)
    tr_plan_ids = np.repeat(np.arange(NUM_PLANS, dtype=np.int32), TRAIN_PER_PLAN)
    train_rng.shuffle(tr_plan_ids)
    tr_actions = j183.ALL_PLANS[tr_plan_ids]  # (1024, 4)

    tr_xs, tr_ys = j183.rollout_angles_actions(tr_x0, tr_y0, tr_actions)
    tr_z_traj = np.stack(
        [j171.project_angles(tr_xs[:, t], tr_ys[:, t], q) for t in range(HORIZON + 1)],
        axis=1,
    )  # (1024, 5, 64)

    # Test data (exact J185 generation)
    te_x0 = test_rng.uniform(0.0, 2.0 * np.pi, size=TEST_TOTAL)
    te_y0 = test_rng.uniform(0.0, 2.0 * np.pi, size=TEST_TOTAL)
    hidden_plans = np.repeat(np.arange(NUM_PLANS, dtype=np.int32), TEST_PER_PLAN)
    test_rng.shuffle(hidden_plans)

    te_xs_all, te_ys_all = j183.rollout_all_plans_angles(te_x0, te_y0)  # (512, 16, 5)
    te_z_all = np.stack(
        [j171.project_angles(te_xs_all[:, :, t], te_ys_all[:, :, t], q) for t in range(HORIZON + 1)],
        axis=2,
    )  # (512, 16, 5, 64)
    te_z0 = te_z_all[:, 0, 0, :]  # (512, 64)
    te_z_end = te_z_all[:, :, HORIZON, :]  # (512, 16, 64)
    goals = te_z_end[np.arange(TEST_TOTAL), hidden_plans, :]  # (512, 64)

    split_check = j183.check_split_disjoint(tr_z_traj, te_z_all, LEAK_TOL)
    candidate_order = np.stack(
        [tie_rng.permutation(NUM_PLANS) for _ in range(TEST_TOTAL)], axis=0
    ).astype(np.int32)

    # Render paired training views (nominal std 2)
    tr_v1_obs = render_observations(tr_z_traj, mix, tr_n1_rng, NOMINAL_NOISE_STD)
    tr_v2_obs = render_observations(tr_z_traj, mix, tr_n2_rng, NOMINAL_NOISE_STD)
    v1_flat = tr_v1_obs.reshape(-1, OBS_DIM)
    v2_flat = tr_v2_obs.reshape(-1, OBS_DIM)
    stacked_flat = np.concatenate([v1_flat, v2_flat], axis=0)
    diff_flat = v1_flat - v2_flat

    # Fit linear encoder and PCA control ONLY on flattened paired training observations
    enc_proj, pca_proj = fit_paired_view_encoder(v1_flat, v2_flat)

    # Encoded training trajectory (view 1 only as inputs and targets, no z supervision)
    enc_tr_v1_traj = encode_obs(tr_v1_obs, enc_proj, lift)

    # Rank and distance diagnostics
    v1_enc_code = v1_flat @ enc_proj
    v2_enc_code = v2_flat @ enc_proj
    v1_pca_code = v1_flat @ pca_proj
    v2_pca_code = v2_flat @ pca_proj
    v1_lifted = enc_tr_v1_traj.reshape(-1, STATE_DIM)

    shuf_partner = partner_rng.permutation(v1_flat.shape[0])
    diagnostics = {
        "obs_rank": numerical_rank(stacked_flat),
        "diff_rank": numerical_rank(diff_flat),
        "bottleneck_rank": numerical_rank(v1_enc_code),
        "projected_rank": numerical_rank(v1_lifted),
        "learned_matched_rms": round(rms_distance(v1_enc_code, v2_enc_code), 8),
        "learned_shuffled_rms": round(rms_distance(v1_enc_code, v2_enc_code[shuf_partner]), 8),
        "pca_matched_rms": round(rms_distance(v1_pca_code, v2_pca_code), 8),
        "pca_shuffled_rms": round(rms_distance(v1_pca_code, v2_pca_code[shuf_partner]), 8),
    }

    # Test observations (nominal std 2 and shifted std 8)
    te_z0_nom_obs = render_observations(te_z0, mix, te_s_nom_rng, NOMINAL_NOISE_STD)
    te_g_nom_obs = render_observations(goals, mix, te_g_nom_rng, NOMINAL_NOISE_STD)
    te_z0_sh_obs = render_observations(te_z0, mix, te_s_sh_rng, SHIFTED_NOISE_STD)
    te_g_sh_obs = render_observations(goals, mix, te_g_sh_rng, SHIFTED_NOISE_STD)

    enc_te_z0_nom = encode_obs(te_z0_nom_obs, enc_proj, lift)
    enc_te_g_nom = encode_obs(te_g_nom_obs, enc_proj, lift)
    enc_te_z0_sh = encode_obs(te_z0_sh_obs, enc_proj, lift)
    enc_te_g_sh = encode_obs(te_g_sh_obs, enc_proj, lift)

    # Shared initialization
    cfg = core.Config(state=STATE_DIM)
    init_model = core.Core(cfg, init_key)
    init_v = jnp.zeros((2 * STATE_DIM,), dtype=jnp.float32)
    init_fp = j183.predictor_and_action_fingerprint(init_model, init_v)

    j_train_actions = jnp.asarray(tr_actions)
    goals_f64 = goals.astype(np.float64)
    true_sq_dists = np.sum((te_z_end.astype(np.float64) - goals_f64[:, None, :]) ** 2, axis=-1)
    if not np.all(np.isfinite(true_sq_dists)):
        raise ValueError(f"seed {seed}: nonfinite true squared distances")

    # Fit 1: Clean reference (J185 rendered states z)
    clean_model, clean_v, clean_losses, clean_params = j185._fit_arm(
        init_model, jnp.asarray(tr_z_traj), j_train_actions, batch_key, ARM
    )
    if not np.all(np.isfinite(clean_losses)):
        raise ValueError(f"seed {seed} clean: nonfinite training loss")
    clean_fp = j183.predictor_and_action_fingerprint(clean_model, clean_v)
    clean_pred_end = np.asarray(j185.predict_all_plans(clean_model, clean_v, jnp.asarray(te_z0), ARM))
    if not np.all(np.isfinite(clean_pred_end)):
        raise ValueError(f"seed {seed} clean: nonfinite predicted endpoints")
    clean_pred_sq = np.sum((clean_pred_end.astype(np.float64) - goals_f64[:, None, :]) ** 2, axis=-1)
    if not np.all(np.isfinite(clean_pred_sq)):
        raise ValueError(f"seed {seed} clean: nonfinite predicted squared distances")

    # Fit 2: Learned encoder (encoded observations as both inputs and targets, no z supervision)
    enc_model, enc_v, enc_losses, enc_params = j185._fit_arm(
        init_model, jnp.asarray(enc_tr_v1_traj), j_train_actions, batch_key, ARM
    )
    if not np.all(np.isfinite(enc_losses)):
        raise ValueError(f"seed {seed} learned: nonfinite training loss")
    enc_fp = j183.predictor_and_action_fingerprint(enc_model, enc_v)

    nom_pred_end = np.asarray(j185.predict_all_plans(enc_model, enc_v, jnp.asarray(enc_te_z0_nom), ARM))
    sh_pred_end = np.asarray(j185.predict_all_plans(enc_model, enc_v, jnp.asarray(enc_te_z0_sh), ARM))
    if not (np.all(np.isfinite(nom_pred_end)) and np.all(np.isfinite(sh_pred_end))):
        raise ValueError(f"seed {seed} learned: nonfinite predicted endpoints")

    nom_pred_sq = np.sum(
        (nom_pred_end.astype(np.float64) - enc_te_g_nom.astype(np.float64)[:, None, :]) ** 2, axis=-1
    )
    sh_pred_sq = np.sum(
        (sh_pred_end.astype(np.float64) - enc_te_g_sh.astype(np.float64)[:, None, :]) ** 2, axis=-1
    )
    if not (np.all(np.isfinite(nom_pred_sq)) and np.all(np.isfinite(sh_pred_sq))):
        raise ValueError(f"seed {seed} learned: nonfinite predicted squared distances")

    sh_greedy_choices_j, sh_greedy_ties_j = j185.greedy_rollout_batch(
        enc_model, enc_v, jnp.asarray(enc_te_z0_sh), jnp.asarray(enc_te_g_sh), ARM
    )
    sh_greedy_choices = np.asarray(sh_greedy_choices_j, dtype=np.int32)
    sh_greedy_ties = np.asarray(sh_greedy_ties_j, dtype=np.int32)

    return {
        "seed": seed,
        "train_sequences": TRAIN_SEQUENCES,
        "train_plan_counts": [int(np.sum(tr_plan_ids == p)) for p in range(NUM_PLANS)],
        "split_check": split_check,
        "diagnostics": diagnostics,
        "hidden_plans": [int(p) for p in hidden_plans],
        "candidate_order": candidate_order.tolist(),
        "true_sq_dists": [[round(float(v), 8) for v in row] for row in true_sq_dists],
        "clean": {
            "trainable_param_count": clean_params,
            "init_fingerprint": init_fp,
            "final_fingerprint": clean_fp,
            "losses": {
                "final_train_mse": round(float(clean_losses[-1]), 8),
                "mean_last_50_train_mse": round(float(np.mean(clean_losses[-50:])), 8),
                "all_losses_finite": True,
            },
            "pred_sq_dists": [[round(float(v), 8) for v in row] for row in clean_pred_sq],
        },
        "learned": {
            "trainable_param_count": enc_params,
            "init_fingerprint": init_fp,
            "final_fingerprint": enc_fp,
            "losses": {
                "final_train_mse": round(float(enc_losses[-1]), 8),
                "mean_last_50_train_mse": round(float(np.mean(enc_losses[-50:])), 8),
                "all_losses_finite": True,
            },
            "nominal_pred_sq_dists": [[round(float(v), 8) for v in row] for row in nom_pred_sq],
            "shifted_pred_sq_dists": [[round(float(v), 8) for v in row] for row in sh_pred_sq],
            "shifted_greedy_choices": [int(p) for p in sh_greedy_choices],
            "shifted_greedy_step_tie_counts": [int(t) for t in sh_greedy_ties],
        },
    }


# --- Validation, replay, and gating ---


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
        or not all(type(m) in (int, float) and np.isfinite(m) and m >= 0 for m in minima)
        or split.get("passed") is not (min(minima) >= LEAK_TOL)
    ):
        raise ValueError(f"seed {seed}: inconsistent split_check")

    diag = rec.get("diagnostics", {})
    for rk in ("obs_rank", "diff_rank", "bottleneck_rank", "projected_rank"):
        v = diag.get(rk)
        if type(v) is not int or v < 0 or v > OBS_DIM:
            raise ValueError(f"seed {seed}: invalid diagnostic {rk}")
    for dk in ("learned_matched_rms", "learned_shuffled_rms", "pca_matched_rms", "pca_shuffled_rms"):
        v = diag.get(dk)
        if type(v) not in (int, float) or not np.isfinite(v) or v < 0:
            raise ValueError(f"seed {seed}: invalid diagnostic {dk}")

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

    for fit_name in ("clean", "learned"):
        f = rec.get(fit_name, {})
        if f.get("trainable_param_count") != TRAINABLE_PARAM_COUNT:
            raise ValueError(f"seed {seed} {fit_name}: bad trainable_param_count")
        _check_fingerprint(f.get("init_fingerprint"), f"seed {seed} {fit_name} init_fingerprint")
        _check_fingerprint(f.get("final_fingerprint"), f"seed {seed} {fit_name} final_fingerprint")
        loss = f.get("losses", {})
        if loss.get("all_losses_finite") is not True:
            raise ValueError(f"seed {seed} {fit_name}: nonfinite loss flag")
        for lk in ("final_train_mse", "mean_last_50_train_mse"):
            v = loss.get(lk)
            if type(v) not in (int, float) or not np.isfinite(v) or v < 0:
                raise ValueError(f"seed {seed} {fit_name}: invalid {lk}")

    if rec["clean"]["init_fingerprint"] != rec["learned"]["init_fingerprint"]:
        raise ValueError(f"seed {seed}: init_fingerprint mismatch between clean and learned")

    clean_pd = np.asarray(rec["clean"].get("pred_sq_dists", []), dtype=np.float64)
    nom_pd = np.asarray(rec["learned"].get("nominal_pred_sq_dists", []), dtype=np.float64)
    sh_pd = np.asarray(rec["learned"].get("shifted_pred_sq_dists", []), dtype=np.float64)
    for label, mat in (("clean", clean_pd), ("nominal", nom_pd), ("shifted", sh_pd)):
        if mat.shape != (TEST_TOTAL, NUM_PLANS) or not np.all(np.isfinite(mat)) or np.any(mat < 0):
            raise ValueError(f"seed {seed}: bad {label} pred_sq_dists")

    gc = np.asarray(rec["learned"].get("shifted_greedy_choices", []))
    if gc.dtype.kind not in "iu" or gc.shape != (TEST_TOTAL,) or np.any((gc < 0) | (gc >= NUM_PLANS)):
        raise ValueError(f"seed {seed}: bad shifted_greedy_choices")
    gst = np.asarray(rec["learned"].get("shifted_greedy_step_tie_counts", []))
    if gst.dtype.kind not in "iu" or gst.shape != (TEST_TOTAL,) or np.any((gst < 0) | (gst > HORIZON)):
        raise ValueError(f"seed {seed}: bad shifted_greedy_step_tie_counts")


def summarize_seed_replay(seed_rec: dict[str, Any]) -> dict[str, Any]:
    """Compute metrics, paired comparisons, agreement, and per-seed gates from replay JSON."""
    _validate_seed_record(seed_rec)
    hidden = np.asarray(seed_rec["hidden_plans"], dtype=np.int32)
    cand_order = np.asarray(seed_rec["candidate_order"], dtype=np.int32)
    true_sq = np.asarray(seed_rec["true_sq_dists"], dtype=np.float64)
    clean_sq = np.asarray(seed_rec["clean"]["pred_sq_dists"], dtype=np.float64)
    nom_sq = np.asarray(seed_rec["learned"]["nominal_pred_sq_dists"], dtype=np.float64)
    sh_sq = np.asarray(seed_rec["learned"]["shifted_pred_sq_dists"], dtype=np.float64)
    sh_greedy_choice = np.asarray(seed_rec["learned"]["shifted_greedy_choices"], dtype=np.int32)
    sh_greedy_ties = np.asarray(seed_rec["learned"]["shifted_greedy_step_tie_counts"], dtype=np.int32)

    clean_ch, clean_t = j183.select_plan_with_order(clean_sq, cand_order)
    nom_ch, nom_t = j183.select_plan_with_order(nom_sq, cand_order)
    sh_ch, sh_t = j183.select_plan_with_order(sh_sq, cand_order)
    oracle_ch, oracle_t = j183.select_plan_with_order(true_sq, cand_order)

    choices = {
        "clean": clean_ch,
        "learned_nominal": nom_ch,
        "learned_shifted": sh_ch,
        "shifted_greedy": sh_greedy_choice,
        "oracle": oracle_ch,
    }
    ties = {
        "clean": int(np.sum(clean_t)),
        "learned_nominal": int(np.sum(nom_t)),
        "learned_shifted": int(np.sum(sh_t)),
        "shifted_greedy": int(np.sum(sh_greedy_ties)),
        "oracle": int(np.sum(oracle_t)),
    }

    tol_sq = ENDPOINT_TOL ** 2
    idx = np.arange(TEST_TOTAL)
    success_map: dict[str, np.ndarray] = {}
    method_stats: dict[str, Any] = {}
    for name in METHODS:
        ch = choices[name]
        chosen_true_sq = true_sq[idx, ch]
        ok = chosen_true_sq <= tol_sq
        success_map[name] = ok
        top1_hidden = ch == hidden
        ranks = 1 + np.sum(true_sq < chosen_true_sq[:, None], axis=1)
        method_stats[name] = {
            "success_count": int(np.sum(ok)),
            "total": TEST_TOTAL,
            "success_rate": float(np.mean(ok)),
            "hidden_top1_count": int(np.sum(top1_hidden)),
            "hidden_top1_rate": float(np.mean(top1_hidden)),
            "mean_true_rank": float(np.mean(ranks)),
            "ties": ties[name],
        }

    c_ok = success_map["clean"]
    n_ok = success_map["learned_nominal"]
    s_ok = success_map["learned_shifted"]
    g_ok = success_map["shifted_greedy"]
    paired = {
        "nominal_vs_clean": {"wins": int(np.sum(n_ok & ~c_ok)), "losses": int(np.sum(~n_ok & c_ok))},
        "shifted_vs_clean": {"wins": int(np.sum(s_ok & ~c_ok)), "losses": int(np.sum(~s_ok & c_ok))},
        "shifted_vs_nominal": {"wins": int(np.sum(s_ok & ~n_ok)), "losses": int(np.sum(~s_ok & n_ok))},
        "shifted_vs_greedy": {"wins": int(np.sum(s_ok & ~g_ok)), "losses": int(np.sum(~s_ok & g_ok))},
    }
    nom_shift_agree_count = int(np.sum(nom_ch == sh_ch))
    nom_shift_agree_rate = nom_shift_agree_count / TEST_TOTAL

    diag = seed_rec["diagnostics"]
    clean_cnt = method_stats["clean"]["success_count"]
    nom_cnt = method_stats["learned_nominal"]["success_count"]
    sh_cnt = method_stats["learned_shifted"]["success_count"]
    clean_rate = method_stats["clean"]["success_rate"]
    nom_rate = method_stats["learned_nominal"]["success_rate"]
    sh_rate = method_stats["learned_shifted"]["success_rate"]
    sg_rate = method_stats["shifted_greedy"]["success_rate"]

    gates = {
        "split_ok": bool(seed_rec["split_check"]["passed"]),
        "matched_init": bool(seed_rec["clean"]["init_fingerprint"] == seed_rec["learned"]["init_fingerprint"]),
        "ranks_ok": bool(diag["bottleneck_rank"] == BOTTLENECK_DIM and diag["projected_rank"] == BOTTLENECK_DIM),
        "oracle_perfect": bool(method_stats["oracle"]["success_count"] == TEST_TOTAL),
        "clean_ge_90": bool(clean_rate >= MIN_SUCCESS),
        "nominal_ge_90": bool(nom_rate >= MIN_SUCCESS),
        "shifted_ge_90": bool(sh_rate >= MIN_SUCCESS),
        "nominal_retains_95": bool(nom_cnt >= MIN_RETENTION * clean_cnt),
        "shifted_retains_95": bool(sh_cnt >= MIN_RETENTION * clean_cnt),
        "nominal_shifted_agree_95": bool(nom_shift_agree_rate >= MIN_AGREEMENT),
        "shifted_beats_greedy_15pp": bool((sh_rate - sg_rate) >= MIN_GREEDY_MARGIN),
    }
    gates["passed"] = all(gates.values())

    return {
        "seed": seed_rec["seed"],
        "diagnostics": diag,
        "methods": method_stats,
        "paired": paired,
        "nominal_shifted_agreement_count": nom_shift_agree_count,
        "nominal_shifted_agreement_rate": float(nom_shift_agree_rate),
        "gates": gates,
    }


def protocol_config() -> dict[str, Any]:
    return {
        "seeds": list(SEEDS),
        "arm": ARM,
        "state_dim": STATE_DIM,
        "nuisance_dim": NUISANCE_DIM,
        "obs_dim": OBS_DIM,
        "bottleneck_dim": BOTTLENECK_DIM,
        "data_span_dim": DATA_SPAN_DIM,
        "nominal_noise_std": NOMINAL_NOISE_STD,
        "shifted_noise_std": SHIFTED_NOISE_STD,
        "rank_rel_tol": RANK_REL_TOL,
        "horizon": HORIZON,
        "num_plans": NUM_PLANS,
        "action_x": ACTION_X,
        "action_y": ACTION_Y,
        "endpoint_tol": ENDPOINT_TOL,
        "leak_tol": LEAK_TOL,
        "train_sequences": TRAIN_SEQUENCES,
        "train_per_plan": TRAIN_PER_PLAN,
        "train_steps": TRAIN_STEPS,
        "batch_sequences": BATCH_SEQUENCES,
        "learning_rate": LEARNING_RATE,
        "test_total": TEST_TOTAL,
        "test_per_plan": TEST_PER_PLAN,
    }


def summarize_and_gate(payload: dict[str, Any]) -> dict[str, Any]:
    """Pool across seeds and evaluate overall J188 pass gate."""
    if payload.get("experiment") != "J188-paired-views" or payload.get("config") != protocol_config():
        raise ValueError("wrong or missing protocol")
    rows = payload.get("seeds", [])
    if tuple(r.get("seed") for r in rows) != tuple(SEEDS):
        raise ValueError("wrong seed coverage")

    per_seed = [summarize_seed_replay(r) for r in rows]

    pooled: dict[str, Any] = {}
    for name in METHODS:
        sc = sum(s["methods"][name]["success_count"] for s in per_seed)
        tot = sum(s["methods"][name]["total"] for s in per_seed)
        h1 = sum(s["methods"][name]["hidden_top1_count"] for s in per_seed)
        pooled[name] = {
            "success_count": sc,
            "total": tot,
            "success_rate": sc / tot,
            "hidden_top1_count": h1,
            "hidden_top1_rate": h1 / tot,
            "mean_true_rank": float(np.mean([s["methods"][name]["mean_true_rank"] for s in per_seed])),
            "ties": sum(s["methods"][name]["ties"] for s in per_seed),
        }

    paired_pooled = {
        key: {
            "wins": sum(s["paired"][key]["wins"] for s in per_seed),
            "losses": sum(s["paired"][key]["losses"] for s in per_seed),
        }
        for key in ("nominal_vs_clean", "shifted_vs_clean", "shifted_vs_nominal", "shifted_vs_greedy")
    }
    agree_cnt = sum(s["nominal_shifted_agreement_count"] for s in per_seed)
    agree_tot = sum(s["methods"]["clean"]["total"] for s in per_seed)

    all_seeds_passed = all(s["gates"]["passed"] for s in per_seed)
    return {
        "per_seed": per_seed,
        "pooled": pooled,
        "paired_pooled": paired_pooled,
        "pooled_nominal_shifted_agreement_count": agree_cnt,
        "pooled_nominal_shifted_agreement_rate": agree_cnt / agree_tot,
        "gates": {"all_seeds_passed": all_seeds_passed},
        "overall_pass": bool(all_seeds_passed),
    }


def render_markdown(payload: dict[str, Any], summary: dict[str, Any]) -> str:
    cfg = payload["config"]
    lines = [
        "# J188: Paired-View Linear Encoder Observation Diagnostic",
        "",
        f"**Overall gate:** {'PASS' if summary['overall_pass'] else 'FAIL'}",
        "",
        "## Protocol & Disclosures",
        "- First observation diagnostic toward roadmap 04, not the language gate.",
        f"- Fresh seeds `{cfg['seeds']}`, J185 `gain` arm (`state={cfg['state_dim']}`, `{TRAINABLE_PARAM_COUNT}` trainable params).",
        f"- Observation: concatenate `z` ({cfg['state_dim']}) with {cfg['nuisance_dim']} iid Gaussian nuisance channels (nominal std `{cfg['nominal_noise_std']}`, shifted std `{cfg['shifted_noise_std']}`), then fixed `{cfg['obs_dim']}x{cfg['obs_dim']}` orthogonal mixing matrix.",
        f"- Encoder: bottom `{cfg['bottleneck_dim']}` eigenvectors of uncentered paired-difference second moment restricted to top `{cfg['data_span_dim']}` eigenvectors of uncentered stacked training second moment. No labels, actions, goals, simulator `z`/`Q`, mix matrix, or test data in fitter. No centering or whitening.",
        "- Explicitly disclosed: known dimensions (`data_span_dim=12`, `bottleneck_dim=4`), linear orthogonal mixing, and paired views with identical signal `z` and independent noise.",
        "- Also fits top-4 PCA on the same stacked training observations as a descriptive representation control (no third predictor).",
        "- No theorem, image understanding, or general reasoning claim.",
        "",
        "## Per-Seed Ranks & View Distances",
        "",
        "| Seed | Obs Rank | Diff Rank | Bottleneck Rank | Projected Rank | Learned Matched RMS | Learned Shuffled RMS | PCA Matched RMS | PCA Shuffled RMS |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sr in summary["per_seed"]:
        d = sr["diagnostics"]
        lines.append(
            f"| {sr['seed']} | {d['obs_rank']} | {d['diff_rank']} | {d['bottleneck_rank']} | {d['projected_rank']} | "
            f"{d['learned_matched_rms']:.6f} | {d['learned_shuffled_rms']:.6f} | "
            f"{d['pca_matched_rms']:.6f} | {d['pca_shuffled_rms']:.6f} |"
        )

    lines.extend([
        "",
        "## Per-Seed Planning Results",
        "",
        "| Seed | Method | Success | Hidden Top-1 | Mean Rank | Ties | Final MSE |",
        "|---:|:---|---:|---:|---:|---:|---:|",
    ])
    for sr, s_raw in zip(summary["per_seed"], payload["seeds"]):
        for name in METHODS:
            m = sr["methods"][name]
            if name == "clean":
                fmse = f"{s_raw['clean']['losses']['final_train_mse']:.6f}"
            elif name == "learned_nominal":
                fmse = f"{s_raw['learned']['losses']['final_train_mse']:.6f}"
            else:
                fmse = "-"
            lines.append(
                f"| {sr['seed']} | {name} | "
                f"{m['success_count']}/{m['total']} ({100*m['success_rate']:.1f}%) | "
                f"{m['hidden_top1_count']}/{m['total']} ({100*m['hidden_top1_rate']:.1f}%) | "
                f"{m['mean_true_rank']:.3f} | {m['ties']} | {fmse} |"
            )

    lines.extend([
        "",
        "## Pooled Results (3 seeds, 1536 queries)",
        "",
        "| Method | Success | Hidden Top-1 | Mean Rank | Ties |",
        "|:---|---:|---:|---:|---:|",
    ])
    for name in METHODS:
        m = summary["pooled"][name]
        lines.append(
            f"| {name} | "
            f"{m['success_count']}/{m['total']} ({100*m['success_rate']:.1f}%) | "
            f"{m['hidden_top1_count']}/{m['total']} ({100*m['hidden_top1_rate']:.1f}%) | "
            f"{m['mean_true_rank']:.3f} | {m['ties']} |"
        )

    lines.extend([
        "",
        "## Paired Wins / Losses (Pooled)",
        "",
        "| Comparison | Wins | Losses |",
        "|:---|---:|---:|",
    ])
    for key in ("nominal_vs_clean", "shifted_vs_clean", "shifted_vs_nominal", "shifted_vs_greedy"):
        p = summary["paired_pooled"][key]
        lines.append(f"| {key} | {p['wins']} | {p['losses']} |")

    lines.extend([
        "",
        "## Nominal / Shifted Choice Agreement",
        f"- Pooled: `{summary['pooled_nominal_shifted_agreement_count']}/{3 * TEST_TOTAL}` ({100*summary['pooled_nominal_shifted_agreement_rate']:.2f}%)",
    ])
    for sr in summary["per_seed"]:
        lines.append(
            f"- Seed {sr['seed']}: `{sr['nominal_shifted_agreement_count']}/{TEST_TOTAL}` ({100*sr['nominal_shifted_agreement_rate']:.2f}%)"
        )

    lines.extend(["", "## Gate Summary", ""])
    for sr in summary["per_seed"]:
        g = sr["gates"]
        lines.append(
            f"- Seed {sr['seed']}: {'PASS' if g['passed'] else 'FAIL'} "
            f"(split={g['split_ok']}, matched_init={g['matched_init']}, ranks={g['ranks_ok']}, "
            f"oracle={g['oracle_perfect']}, clean>=90={g['clean_ge_90']}, "
            f"nom>=90={g['nominal_ge_90']}, sh>=90={g['shifted_ge_90']}, "
            f"nom>=95%clean={g['nominal_retains_95']}, sh>=95%clean={g['shifted_retains_95']}, "
            f"agree>=95={g['nominal_shifted_agree_95']}, sh>=greedy+15pp={g['shifted_beats_greedy_15pp']})"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="J188 paired-view linear encoder diagnostic")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write paired-views.json and paired-views.md",
    )
    args = parser.parse_args(argv)

    seed_records = [run_seed(seed) for seed in SEEDS]
    payload: dict[str, Any] = {
        "experiment": "J188-paired-views",
        "config": protocol_config(),
        "seeds": seed_records,
    }
    summary = summarize_and_gate(payload)
    payload["summary"] = summary

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "paired-views.json"
    out_md = out_dir / "paired-views.md"
    out_json.write_text(json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n")
    out_md.write_text(render_markdown(payload, summary))


if __name__ == "__main__":
    main()

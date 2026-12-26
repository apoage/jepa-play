"""J190: Can a frozen clean planner use orthogonally aligned noisy observations?

Tests functional transfer on fresh seeds (202, 203, 204) with ONE frozen clean
J185 ``gain`` planner per seed. Fits the J188 paired-view linear encoder strictly
from paired training observations, then fits a training-only uncentered
orthogonal Procrustes row map R in float64 from encoded view-1 training frames
to the corresponding clean training frames.

This uses privileged paired clean training anchors. It is not end-to-end
observation learning and does not explain the J188 predictor-training gap.

Usage:
    XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 orch-res run gpu -- \\
        .venv/bin/python -m experiments.frozen_transfer \\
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
from experiments import paired_views as j188
from experiments import view_alignment as j189
from jepa_play import core

EXPERIMENT_NAME = "J190-frozen-transfer"
SEEDS = (202, 203, 204)
ARM = j188.ARM  # "gain"
METHODS = (
    "clean",
    "aligned_nominal",
    "aligned_shifted",
    "identity_shifted",
    "permuted_shifted",
    "oracle",
)
EVAL_ARMS = (
    "aligned_nominal",
    "aligned_shifted",
    "identity_shifted",
    "permuted_shifted",
)
MAP_NAMES = ("learned", "identity", "permuted")

STATE_DIM = j188.STATE_DIM  # 64
NUISANCE_DIM = j188.NUISANCE_DIM  # 8
OBS_DIM = j188.OBS_DIM  # 72
BOTTLENECK_DIM = j188.BOTTLENECK_DIM  # 4
DATA_SPAN_DIM = j188.DATA_SPAN_DIM  # 12

NOMINAL_NOISE_STD = j188.NOMINAL_NOISE_STD  # 2.0
SHIFTED_NOISE_STD = j188.SHIFTED_NOISE_STD  # 8.0
RANK_REL_TOL = j188.RANK_REL_TOL  # 1e-5
PERMUTED_RNG_OFFSET = j189.PERMUTED_RNG_OFFSET  # 19
ORTHO_TOL = j189.ORTHO_TOL  # 1e-10

HORIZON = j188.HORIZON  # 4
NUM_PLANS = j188.NUM_PLANS  # 16
ACTION_X = j188.ACTION_X  # 0.4
ACTION_Y = j188.ACTION_Y  # -0.3
ENDPOINT_TOL = j188.ENDPOINT_TOL  # 0.10
LEAK_TOL = j188.LEAK_TOL  # 1e-6

TRAIN_SEQUENCES = j188.TRAIN_SEQUENCES  # 1024
TRAIN_PER_PLAN = j188.TRAIN_PER_PLAN  # 64
TRAIN_FRAMES_TOTAL = TRAIN_SEQUENCES * (HORIZON + 1)  # 5120
TRAIN_STEPS = j188.TRAIN_STEPS  # 2000
BATCH_SEQUENCES = j188.BATCH_SEQUENCES  # 32
LEARNING_RATE = j188.LEARNING_RATE  # 1e-3
TRAINABLE_PARAM_COUNT = j188.TRAINABLE_PARAM_COUNT  # 16832

TEST_TOTAL = j188.TEST_TOTAL  # 512
TEST_PER_PLAN = j188.TEST_PER_PLAN  # 32

MIN_SUCCESS = 0.90
MIN_RETENTION = 0.95
MIN_CLEAN_AGREEMENT = 0.99
MIN_CONTROL_MARGIN = 0.30

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = ROOT / "notes" / "results"


# --- Transformation & scoring helpers ---


def apply_map_and_cast(arr: np.ndarray, mat: np.ndarray) -> np.ndarray:
    """Apply float64 row map R to encoded observations and cast to float32."""
    src = np.asarray(arr, dtype=np.float64)
    r = np.asarray(mat, dtype=np.float64)
    if src.ndim != 2 or r.ndim != 2 or src.shape[1] != r.shape[0] or r.shape[0] != r.shape[1]:
        raise ValueError(f"Incompatible shapes for map application: {src.shape} and {r.shape}")
    if not (np.all(np.isfinite(src)) and np.all(np.isfinite(r))):
        raise ValueError("Nonfinite input to apply_map_and_cast")
    return (src @ r).astype(np.float32)


def _predict_arm_sq_dists(
    model: core.Core,
    v: jnp.ndarray,
    starts_enc: np.ndarray,
    goals_enc: np.ndarray,
    mat: np.ndarray,
    label: str,
) -> np.ndarray:
    """Transform both starts and goals with fixed map, run frozen planner, return sq dists."""
    mapped_starts = apply_map_and_cast(starts_enc, mat)
    mapped_goals = apply_map_and_cast(goals_enc, mat)
    pred_end = np.asarray(j185.predict_all_plans(model, v, jnp.asarray(mapped_starts), ARM))
    if not np.all(np.isfinite(pred_end)):
        raise ValueError(f"{label}: nonfinite predicted endpoints")
    pred_sq = np.sum(
        (pred_end.astype(np.float64) - mapped_goals.astype(np.float64)[:, None, :]) ** 2,
        axis=-1,
    )
    if not np.all(np.isfinite(pred_sq)):
        raise ValueError(f"{label}: nonfinite predicted squared distances")
    return pred_sq


def _round_matrix(mat: np.ndarray) -> list[list[float]]:
    return [[round(float(val), 8) for val in row] for row in mat]


# --- Per-seed experiment ---


def run_seed(seed: int) -> dict[str, Any]:
    """Run one frozen clean planner and aligned observation transfer arms for one seed."""
    # Exact J188 RNG offsets + J189 permutation offset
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
    perm_rng = np.random.default_rng(seed * 1000 + PERMUTED_RNG_OFFSET)

    q = j171.make_projection(q_rng, STATE_DIM)
    mix = j188.make_mixing_matrix(mix_rng, OBS_DIM)
    lift = j171.make_projection(lift_rng, STATE_DIM)

    # Training data (exact J185 / J188 generation)
    tr_x0 = train_rng.uniform(0.0, 2.0 * np.pi, size=TRAIN_SEQUENCES)
    tr_y0 = train_rng.uniform(0.0, 2.0 * np.pi, size=TRAIN_SEQUENCES)
    tr_plan_ids = np.repeat(np.arange(NUM_PLANS, dtype=np.int32), TRAIN_PER_PLAN)
    train_rng.shuffle(tr_plan_ids)
    tr_actions = j183.ALL_PLANS[tr_plan_ids]
    tr_xs, tr_ys = j183.rollout_angles_actions(tr_x0, tr_y0, tr_actions)
    tr_z_traj = np.stack(
        [j171.project_angles(tr_xs[:, t], tr_ys[:, t], q) for t in range(HORIZON + 1)],
        axis=1,
    )  # (1024, 5, 64)

    # Test data (exact J185 / J188 generation)
    te_x0 = test_rng.uniform(0.0, 2.0 * np.pi, size=TEST_TOTAL)
    te_y0 = test_rng.uniform(0.0, 2.0 * np.pi, size=TEST_TOTAL)
    hidden_plans = np.repeat(np.arange(NUM_PLANS, dtype=np.int32), TEST_PER_PLAN)
    test_rng.shuffle(hidden_plans)

    te_xs_all, te_ys_all = j183.rollout_all_plans_angles(te_x0, te_y0)
    te_z_all = np.stack(
        [j171.project_angles(te_xs_all[:, :, t], te_ys_all[:, :, t], q) for t in range(HORIZON + 1)],
        axis=2,
    )  # (512, 16, 5, 64)
    te_z0 = te_z_all[:, 0, 0, :]
    te_z_end = te_z_all[:, :, HORIZON, :]
    goals = te_z_end[np.arange(TEST_TOTAL), hidden_plans, :]

    split_check = j183.check_split_disjoint(tr_z_traj, te_z_all, LEAK_TOL)
    candidate_order = np.stack(
        [tie_rng.permutation(NUM_PLANS) for _ in range(TEST_TOTAL)], axis=0
    ).astype(np.int32)

    # Render paired training views (nominal std 2)
    tr_v1_obs = j188.render_observations(tr_z_traj, mix, tr_n1_rng, NOMINAL_NOISE_STD)
    tr_v2_obs = j188.render_observations(tr_z_traj, mix, tr_n2_rng, NOMINAL_NOISE_STD)
    v1_flat = tr_v1_obs.reshape(-1, OBS_DIM)
    v2_flat = tr_v2_obs.reshape(-1, OBS_DIM)
    stacked_flat = np.concatenate([v1_flat, v2_flat], axis=0)
    diff_flat = v1_flat - v2_flat

    # Fit linear encoder strictly from paired training observations
    enc_proj, _ = j188.fit_paired_view_encoder(v1_flat, v2_flat)
    enc_tr_v1_flat = j188.encode_obs(v1_flat, enc_proj, lift)
    clean_tr_flat = tr_z_traj.reshape(-1, STATE_DIM)

    # Fit orthogonal maps strictly from training frames (float64)
    perm_idx = perm_rng.permutation(clean_tr_flat.shape[0])
    maps = {
        "learned": j189.fit_orthogonal_procrustes(enc_tr_v1_flat, clean_tr_flat),
        "identity": np.eye(STATE_DIM, dtype=np.float64),
        "permuted": j189.fit_orthogonal_procrustes(enc_tr_v1_flat, clean_tr_flat[perm_idx]),
    }
    ortho_errs = {name: float(j189.orthogonality_error(maps[name])) for name in MAP_NAMES}

    # Test observations (nominal std 2 and shifted std 8)
    te_z0_nom_obs = j188.render_observations(te_z0, mix, te_s_nom_rng, NOMINAL_NOISE_STD)
    te_g_nom_obs = j188.render_observations(goals, mix, te_g_nom_rng, NOMINAL_NOISE_STD)
    te_z0_sh_obs = j188.render_observations(te_z0, mix, te_s_sh_rng, SHIFTED_NOISE_STD)
    te_g_sh_obs = j188.render_observations(goals, mix, te_g_sh_rng, SHIFTED_NOISE_STD)

    enc_te_z0_nom = j188.encode_obs(te_z0_nom_obs, enc_proj, lift)
    enc_te_g_nom = j188.encode_obs(te_g_nom_obs, enc_proj, lift)
    enc_te_z0_sh = j188.encode_obs(te_z0_sh_obs, enc_proj, lift)
    enc_te_g_sh = j188.encode_obs(te_g_sh_obs, enc_proj, lift)

    # Alignment diagnostics on test rows (starts + goals)
    clean_test = np.concatenate([te_z0, goals], axis=0).astype(np.float64)
    enc_test_nom = np.concatenate([enc_te_z0_nom, enc_te_g_nom], axis=0).astype(np.float64)
    enc_test_sh = np.concatenate([enc_te_z0_sh, enc_te_g_sh], axis=0).astype(np.float64)
    align_stats = {
        "aligned_nominal": j189.row_l2_stats(enc_test_nom @ maps["learned"], clean_test),
        "aligned_shifted": j189.row_l2_stats(enc_test_sh @ maps["learned"], clean_test),
        "identity_shifted": j189.row_l2_stats(enc_test_sh @ maps["identity"], clean_test),
        "permuted_shifted": j189.row_l2_stats(enc_test_sh @ maps["permuted"], clean_test),
    }

    # Encoder diagnostics
    v1_enc_code = v1_flat @ enc_proj
    v2_enc_code = v2_flat @ enc_proj
    shuf_partner = partner_rng.permutation(v1_flat.shape[0])
    diagnostics = {
        "obs_rank": j188.numerical_rank(stacked_flat),
        "diff_rank": j188.numerical_rank(diff_flat),
        "bottleneck_rank": j188.numerical_rank(v1_enc_code),
        "projected_rank": j188.numerical_rank(enc_tr_v1_flat),
        "learned_matched_rms": round(j188.rms_distance(v1_enc_code, v2_enc_code), 8),
        "learned_shuffled_rms": round(j188.rms_distance(v1_enc_code, v2_enc_code[shuf_partner]), 8),
        "orthogonality_errors": ortho_errs,
        "alignment_errors": align_stats,
    }

    # Shared initialization and ONE clean planner fit per seed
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

    # True clean simulator squared distances
    goals_f64 = goals.astype(np.float64)
    true_sq_dists = np.sum((te_z_end.astype(np.float64) - goals_f64[:, None, :]) ** 2, axis=-1)
    if not np.all(np.isfinite(true_sq_dists)):
        raise ValueError(f"seed {seed}: nonfinite true squared distances")

    # Clean reference evaluation
    clean_pred_end = np.asarray(j185.predict_all_plans(clean_model, clean_v, jnp.asarray(te_z0), ARM))
    if not np.all(np.isfinite(clean_pred_end)):
        raise ValueError(f"seed {seed} clean: nonfinite predicted endpoints")
    clean_pred_sq = np.sum((clean_pred_end.astype(np.float64) - goals_f64[:, None, :]) ** 2, axis=-1)
    if not np.all(np.isfinite(clean_pred_sq)):
        raise ValueError(f"seed {seed} clean: nonfinite predicted squared distances")

    arm_fingerprints: dict[str, str] = {
        "clean": j183.predictor_and_action_fingerprint(clean_model, clean_v)
    }

    # Evaluate frozen planner on transformed noisy starts and goals (NO clean test inputs)
    arm_specs = (
        ("aligned_nominal", enc_te_z0_nom, enc_te_g_nom, maps["learned"]),
        ("aligned_shifted", enc_te_z0_sh, enc_te_g_sh, maps["learned"]),
        ("identity_shifted", enc_te_z0_sh, enc_te_g_sh, maps["identity"]),
        ("permuted_shifted", enc_te_z0_sh, enc_te_g_sh, maps["permuted"]),
    )
    pred_sq_by_arm: dict[str, np.ndarray] = {"clean": clean_pred_sq}
    for arm_name, s_enc, g_enc, r_mat in arm_specs:
        pred_sq_by_arm[arm_name] = _predict_arm_sq_dists(
            clean_model, clean_v, s_enc, g_enc, r_mat, f"seed {seed} {arm_name}"
        )
        arm_fingerprints[arm_name] = j183.predictor_and_action_fingerprint(clean_model, clean_v)

    if any(fp != clean_fp for fp in arm_fingerprints.values()):
        raise ValueError(f"seed {seed}: frozen planner fingerprint changed across arms")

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
        "candidate_order": candidate_order.tolist(),
        "true_sq_dists": _round_matrix(true_sq_dists),
        "pred_sq_dists": {
            name: _round_matrix(pred_sq_by_arm[name])
            for name in ("clean", *EVAL_ARMS)
        },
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
    for rk in ("obs_rank", "diff_rank", "bottleneck_rank", "projected_rank"):
        v = diag.get(rk)
        if type(v) is not int or v < 0 or v > OBS_DIM:
            raise ValueError(f"seed {seed}: invalid diagnostic {rk}")
    for dk in ("learned_matched_rms", "learned_shuffled_rms"):
        v = diag.get(dk)
        if not _is_finite_number(v) or v < 0:
            raise ValueError(f"seed {seed}: invalid diagnostic {dk}")

    oe = diag.get("orthogonality_errors", {})
    if set(oe.keys()) != set(MAP_NAMES):
        raise ValueError(f"seed {seed}: incomplete orthogonality_errors")
    for name in MAP_NAMES:
        v = oe.get(name)
        if not _is_finite_number(v) or v < 0:
            raise ValueError(f"seed {seed}: invalid orthogonality error for {name}")

    ae = diag.get("alignment_errors", {})
    if set(ae.keys()) != set(EVAL_ARMS):
        raise ValueError(f"seed {seed}: incomplete alignment_errors")
    for name in EVAL_ARMS:
        entry = ae.get(name, {})
        for mk in ("rms_l2", "max_l2"):
            v = entry.get(mk)
            if not _is_finite_number(v) or v < 0:
                raise ValueError(f"seed {seed}: invalid alignment error {name}.{mk}")
        if entry["rms_l2"] > entry["max_l2"]:
            raise ValueError(f"seed {seed}: alignment rms_l2 > max_l2 for {name}")

    planner = rec.get("planner", {})
    if planner.get("trainable_param_count") != TRAINABLE_PARAM_COUNT:
        raise ValueError(f"seed {seed}: bad trainable_param_count")
    _check_fingerprint(planner.get("init_fingerprint"), f"seed {seed} init_fingerprint")
    _check_fingerprint(planner.get("final_fingerprint"), f"seed {seed} final_fingerprint")
    afp = planner.get("arm_fingerprints", {})
    expected_arms = ("clean", *EVAL_ARMS)
    if set(afp.keys()) != set(expected_arms):
        raise ValueError(f"seed {seed}: incomplete arm_fingerprints")
    for name in expected_arms:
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
    if set(pd_map.keys()) != set(expected_arms):
        raise ValueError(f"seed {seed}: incomplete pred_sq_dists")
    for name in expected_arms:
        mat = np.asarray(pd_map.get(name, []), dtype=np.float64)
        if mat.shape != (TEST_TOTAL, NUM_PLANS) or not np.all(np.isfinite(mat)) or np.any(mat < 0):
            raise ValueError(f"seed {seed}: bad pred_sq_dists[{name}]")


def summarize_seed_replay(seed_rec: dict[str, Any]) -> dict[str, Any]:
    """Compute metrics, clean agreement, paired comparisons, and per-seed gates from replay JSON."""
    _validate_seed_record(seed_rec)
    hidden = np.asarray(seed_rec["hidden_plans"], dtype=np.int32)
    cand_order = np.asarray(seed_rec["candidate_order"], dtype=np.int32)
    true_sq = np.asarray(seed_rec["true_sq_dists"], dtype=np.float64)

    choices: dict[str, np.ndarray] = {}
    ties: dict[str, int] = {}
    for name in ("clean", *EVAL_ARMS):
        sq = np.asarray(seed_rec["pred_sq_dists"][name], dtype=np.float64)
        ch, t = j183.select_plan_with_order(sq, cand_order)
        choices[name] = ch
        ties[name] = int(np.sum(t))
    oracle_ch, oracle_t = j183.select_plan_with_order(true_sq, cand_order)
    choices["oracle"] = oracle_ch
    ties["oracle"] = int(np.sum(oracle_t))

    tol_sq = ENDPOINT_TOL ** 2
    idx = np.arange(TEST_TOTAL)
    success_map: dict[str, np.ndarray] = {}
    method_stats: dict[str, Any] = {}
    clean_ch = choices["clean"]
    for name in METHODS:
        ch = choices[name]
        chosen_true_sq = true_sq[idx, ch]
        ok = chosen_true_sq <= tol_sq
        success_map[name] = ok
        top1_hidden = ch == hidden
        ranks = 1 + np.sum(true_sq < chosen_true_sq[:, None], axis=1)
        agree_cnt = int(np.sum(ch == clean_ch))
        method_stats[name] = {
            "success_count": int(np.sum(ok)),
            "total": TEST_TOTAL,
            "success_rate": float(np.mean(ok)),
            "hidden_top1_count": int(np.sum(top1_hidden)),
            "hidden_top1_rate": float(np.mean(top1_hidden)),
            "mean_true_rank": float(np.mean(ranks)),
            "ties": ties[name],
            "clean_agreement_count": agree_cnt,
            "clean_agreement_rate": float(agree_cnt / TEST_TOTAL),
        }

    c_ok = success_map["clean"]
    an_ok = success_map["aligned_nominal"]
    as_ok = success_map["aligned_shifted"]
    id_ok = success_map["identity_shifted"]
    pm_ok = success_map["permuted_shifted"]
    paired = {
        "aligned_nominal_vs_clean": {"wins": int(np.sum(an_ok & ~c_ok)), "losses": int(np.sum(~an_ok & c_ok))},
        "aligned_shifted_vs_clean": {"wins": int(np.sum(as_ok & ~c_ok)), "losses": int(np.sum(~as_ok & c_ok))},
        "aligned_shifted_vs_identity": {"wins": int(np.sum(as_ok & ~id_ok)), "losses": int(np.sum(~as_ok & id_ok))},
        "aligned_shifted_vs_permuted": {"wins": int(np.sum(as_ok & ~pm_ok)), "losses": int(np.sum(~as_ok & pm_ok))},
    }

    diag = seed_rec["diagnostics"]
    oe = diag["orthogonality_errors"]
    clean_cnt = method_stats["clean"]["success_count"]
    an_cnt = method_stats["aligned_nominal"]["success_count"]
    as_cnt = method_stats["aligned_shifted"]["success_count"]
    clean_rate = method_stats["clean"]["success_rate"]
    an_rate = method_stats["aligned_nominal"]["success_rate"]
    as_rate = method_stats["aligned_shifted"]["success_rate"]
    id_rate = method_stats["identity_shifted"]["success_rate"]
    pm_rate = method_stats["permuted_shifted"]["success_rate"]
    an_agree = method_stats["aligned_nominal"]["clean_agreement_rate"]
    as_agree = method_stats["aligned_shifted"]["clean_agreement_rate"]

    fp_final = seed_rec["planner"]["final_fingerprint"]
    frozen_ok = all(v == fp_final for v in seed_rec["planner"]["arm_fingerprints"].values())
    ortho_ok = all(oe[name] <= ORTHO_TOL for name in MAP_NAMES)

    gates = {
        "split_ok": bool(seed_rec["split_check"]["passed"]),
        "frozen_ok": bool(frozen_ok),
        "ortho_ok": bool(ortho_ok),
        "oracle_perfect": bool(method_stats["oracle"]["success_count"] == TEST_TOTAL),
        "clean_ge_90": bool(clean_rate >= MIN_SUCCESS),
        "aligned_nominal_ge_90": bool(an_rate >= MIN_SUCCESS),
        "aligned_shifted_ge_90": bool(as_rate >= MIN_SUCCESS),
        "aligned_nominal_retains_95": bool(an_cnt >= MIN_RETENTION * clean_cnt),
        "aligned_shifted_retains_95": bool(as_cnt >= MIN_RETENTION * clean_cnt),
        "aligned_nominal_agree_99": bool(an_agree >= MIN_CLEAN_AGREEMENT),
        "aligned_shifted_agree_99": bool(as_agree >= MIN_CLEAN_AGREEMENT),
        "shifted_beats_identity_30pp": bool((as_rate - id_rate) >= MIN_CONTROL_MARGIN),
        "shifted_beats_permuted_30pp": bool((as_rate - pm_rate) >= MIN_CONTROL_MARGIN),
    }
    gates["passed"] = all(gates.values())

    return {
        "seed": seed_rec["seed"],
        "diagnostics": diag,
        "methods": method_stats,
        "paired": paired,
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
        "permuted_rng_offset": PERMUTED_RNG_OFFSET,
        "ortho_tol": ORTHO_TOL,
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
        "min_retention": MIN_RETENTION,
        "min_clean_agreement": MIN_CLEAN_AGREEMENT,
        "min_control_margin": MIN_CONTROL_MARGIN,
    }


def summarize_and_gate(payload: dict[str, Any]) -> dict[str, Any]:
    """Pool across seeds and evaluate overall J190 pass gate."""
    if payload.get("experiment") != EXPERIMENT_NAME or payload.get("config") != protocol_config():
        raise ValueError("wrong or missing protocol")
    rows = payload.get("seeds", [])
    if tuple(r.get("seed") for r in rows) != tuple(SEEDS):
        raise ValueError("wrong seed coverage")

    per_seed = [summarize_seed_replay(r) for r in rows]
    final_fps = [r["planner"]["final_fingerprint"] for r in rows]
    distinct_fits = len(set(final_fps)) == len(SEEDS)

    pooled: dict[str, Any] = {}
    for name in METHODS:
        sc = sum(s["methods"][name]["success_count"] for s in per_seed)
        tot = sum(s["methods"][name]["total"] for s in per_seed)
        h1 = sum(s["methods"][name]["hidden_top1_count"] for s in per_seed)
        ag = sum(s["methods"][name]["clean_agreement_count"] for s in per_seed)
        pooled[name] = {
            "success_count": sc,
            "total": tot,
            "success_rate": sc / tot,
            "hidden_top1_count": h1,
            "hidden_top1_rate": h1 / tot,
            "mean_true_rank": float(np.mean([s["methods"][name]["mean_true_rank"] for s in per_seed])),
            "ties": sum(s["methods"][name]["ties"] for s in per_seed),
            "clean_agreement_count": ag,
            "clean_agreement_rate": ag / tot,
        }

    paired_pooled = {
        key: {
            "wins": sum(s["paired"][key]["wins"] for s in per_seed),
            "losses": sum(s["paired"][key]["losses"] for s in per_seed),
        }
        for key in (
            "aligned_nominal_vs_clean",
            "aligned_shifted_vs_clean",
            "aligned_shifted_vs_identity",
            "aligned_shifted_vs_permuted",
        )
    }

    all_seeds_passed = all(s["gates"]["passed"] for s in per_seed)
    overall_pass = bool(distinct_fits and all_seeds_passed)
    return {
        "per_seed": per_seed,
        "pooled": pooled,
        "paired_pooled": paired_pooled,
        "gates": {
            "distinct_fits_across_seeds": distinct_fits,
            "all_seeds_passed": all_seeds_passed,
        },
        "overall_pass": overall_pass,
    }


def render_markdown(payload: dict[str, Any], summary: dict[str, Any]) -> str:
    cfg = payload["config"]
    lines = [
        "# J190: Frozen Clean Planner Transfer with Orthogonal Alignment",
        "",
        f"**Overall gate:** {'PASS' if summary['overall_pass'] else 'FAIL'}",
        "",
        "## Scope & Disclosures",
        "- Paired calibration transfer test on fresh seeds `202, 203, 204` using ONE frozen clean J185 `gain` planner per seed.",
        f"- Clean planner: `state={cfg['state_dim']}`, `{TRAINABLE_PARAM_COUNT}` trainable params (predictor + `v` only), Adam `{cfg['learning_rate']}`, `{cfg['train_steps']}` updates, batch `{cfg['batch_sequences']}`.",
        "- Encoder `E`: J188 paired training-only linear invariance encoder (`obs_dim=72`, 8 iid Gaussian nuisance channels, nominal std `2.0`, shifted std `8.0`, `data_span_dim=12`, `bottleneck_dim=4`, `lift=64`).",
        "- Orthogonal row map `R = U @ Vh` fit in float64 on all `5120` view-1 encoded training frames against the corresponding clean training frames ONLY.",
        "- Negative controls: `identity` (`I_64`) and `permuted` (Procrustes on `seed*1000+19` permutation of clean training rows).",
        "- Both noisy starts AND goals are transformed by each fixed map and cast to float32 before calling the frozen planner. No clean test inputs in these arms, no test calibration, no refit.",
        "- Uses privileged paired clean training anchors. Not end-to-end observation learning or an explanation of the J188 training gap.",
        "",
        "## Per-Seed Map Orthogonality & Test Alignment Errors",
        "",
        "| Seed | Ortho (learned) | Ortho (id) | Ortho (perm) | Aligned Nom Max L2 | Aligned Sh Max L2 | Identity Sh RMS | Permuted Sh RMS |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sr in summary["per_seed"]:
        d = sr["diagnostics"]
        oe = d["orthogonality_errors"]
        ae = d["alignment_errors"]
        lines.append(
            f"| {sr['seed']} | {oe['learned']:.3e} | {oe['identity']:.3e} | {oe['permuted']:.3e} | "
            f"{ae['aligned_nominal']['max_l2']:.3e} | {ae['aligned_shifted']['max_l2']:.3e} | "
            f"{ae['identity_shifted']['rms_l2']:.4f} | {ae['permuted_shifted']['rms_l2']:.4f} |"
        )

    lines.extend([
        "",
        "## Per-Seed Planning Results",
        "",
        "| Seed | Method | Success | Agree w/ Clean | Hidden Top-1 | Mean Rank | Ties |",
        "|---:|:---|---:|---:|---:|---:|---:|",
    ])
    for sr in summary["per_seed"]:
        for name in METHODS:
            m = sr["methods"][name]
            lines.append(
                f"| {sr['seed']} | {name} | "
                f"{m['success_count']}/{m['total']} ({100*m['success_rate']:.1f}%) | "
                f"{m['clean_agreement_count']}/{m['total']} ({100*m['clean_agreement_rate']:.2f}%) | "
                f"{m['hidden_top1_count']}/{m['total']} ({100*m['hidden_top1_rate']:.1f}%) | "
                f"{m['mean_true_rank']:.3f} | {m['ties']} |"
            )

    lines.extend([
        "",
        "## Pooled Results (3 seeds, 1536 queries)",
        "",
        "| Method | Success | Agree w/ Clean | Hidden Top-1 | Mean Rank | Ties |",
        "|:---|---:|---:|---:|---:|---:|",
    ])
    for name in METHODS:
        m = summary["pooled"][name]
        lines.append(
            f"| {name} | "
            f"{m['success_count']}/{m['total']} ({100*m['success_rate']:.1f}%) | "
            f"{m['clean_agreement_count']}/{m['total']} ({100*m['clean_agreement_rate']:.2f}%) | "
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
    for key in (
        "aligned_nominal_vs_clean",
        "aligned_shifted_vs_clean",
        "aligned_shifted_vs_identity",
        "aligned_shifted_vs_permuted",
    ):
        p = summary["paired_pooled"][key]
        lines.append(f"| {key} | {p['wins']} | {p['losses']} |")

    lines.extend([
        "",
        "## Gate Summary",
        f"- Distinct fits across seeds: `{summary['gates']['distinct_fits_across_seeds']}`",
    ])
    for sr in summary["per_seed"]:
        g = sr["gates"]
        lines.append(
            f"- Seed {sr['seed']}: {'PASS' if g['passed'] else 'FAIL'} "
            f"(split={g['split_ok']}, frozen={g['frozen_ok']}, ortho={g['ortho_ok']}, "
            f"oracle={g['oracle_perfect']}, clean>=90={g['clean_ge_90']}, "
            f"nom>=90={g['aligned_nominal_ge_90']}, sh>=90={g['aligned_shifted_ge_90']}, "
            f"nom>=95%clean={g['aligned_nominal_retains_95']}, sh>=95%clean={g['aligned_shifted_retains_95']}, "
            f"nom_agree>=99={g['aligned_nominal_agree_99']}, sh_agree>=99={g['aligned_shifted_agree_99']}, "
            f"sh>=id+30pp={g['shifted_beats_identity_30pp']}, sh>=perm+30pp={g['shifted_beats_permuted_30pp']})"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="J190 frozen clean planner orthogonal transfer")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write frozen-transfer.json and frozen-transfer.md",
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
    (out_dir / "frozen-transfer.json").write_text(
        json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n"
    )
    (out_dir / "frozen-transfer.md").write_text(render_markdown(payload, summary))


if __name__ == "__main__":
    main()

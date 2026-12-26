"""J189: Can a training-only orthogonal rotation recover the clean state?

Retrospective privileged probe on the exact J188 paired-view worlds (seeds
199, 200, 201). Fits the J188 linear encoder strictly from paired training
observations, then separately fits an uncentered orthogonal Procrustes row map
on aligned training frames to test whether encoded observations are isometric
and orthogonally aligned to the clean state z.

No training, GPU, neural scoring, or test calibration.

Usage:
    JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 \\
        .venv/bin/python -m experiments.view_alignment
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from experiments import action_plans as j183
from experiments import latent_time as j171
from experiments import paired_views as j188

EXPERIMENT_NAME = "J189-view-alignment"
SEEDS = j188.SEEDS  # (199, 200, 201)
CONDITIONS = ("nominal", "shifted")
ARMS = ("learned", "identity", "permuted", "pca")
NEGATIVE_CONTROLS = ("identity", "permuted", "pca")

PERMUTED_RNG_OFFSET = 19
ORTHO_TOL = 1e-10
MAX_ALIGNED_L2_TOL = 1e-5
MAX_PAIRWISE_DISC_TOL = 2e-5
MIN_CONTROL_RMS_L2 = 0.1
SERIALIZATION_TOL = 5.00001e-9  # half a unit at eight decimals plus float roundoff
SPLIT_TOL = 5.00001e-11  # ten decimals

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = ROOT / "notes" / "results"


# --- Core linear algebra helpers ---


def fit_orthogonal_procrustes(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Fit uncentered orthogonal Procrustes row map R minimizing ||source @ R - target||_F.

    Uses float64 SVD of source.T @ target and returns R = U @ Vh.
    No centering, translation, or scaling.
    """
    src = np.asarray(source, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    if src.ndim != 2 or tgt.ndim != 2 or src.shape != tgt.shape:
        raise ValueError(f"Expected matching 2D arrays, got {src.shape} and {tgt.shape}")
    if not (np.all(np.isfinite(src)) and np.all(np.isfinite(tgt))):
        raise ValueError("Nonfinite input to fit_orthogonal_procrustes")
    cross = src.T @ tgt
    u, _, vh = np.linalg.svd(cross, full_matrices=True)
    return (u @ vh).astype(np.float64)


def orthogonality_error(mat: np.ndarray) -> float:
    """Compute max |R.T @ R - I| in float64."""
    r = np.asarray(mat, dtype=np.float64)
    if r.ndim != 2 or r.shape[0] != r.shape[1]:
        raise ValueError(f"Expected square 2D matrix, got {r.shape}")
    if not np.all(np.isfinite(r)):
        raise ValueError("Nonfinite matrix in orthogonality_error")
    eye = np.eye(r.shape[0], dtype=np.float64)
    return float(np.max(np.abs(r.T @ r - eye)))


def row_l2_stats(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    """Compute RMS L2 and maximum L2 row residuals in float64."""
    a = np.asarray(pred, dtype=np.float64)
    b = np.asarray(target, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape != b.shape:
        raise ValueError(f"Expected matching 2D arrays, got {a.shape} and {b.shape}")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("Nonfinite input to row_l2_stats")
    diff = a - b
    norms = np.linalg.norm(diff, axis=-1)
    return {
        "rms_l2": float(np.sqrt(np.mean(norms * norms))),
        "max_l2": float(np.max(norms)),
    }


def max_pairwise_distance_discrepancy(
    a: np.ndarray,
    b: np.ndarray,
    *,
    chunk_size: int = 128,
) -> float:
    """Compute max_{i,j} | ||a_i - a_j||_2 - ||b_i - b_j||_2 | without cancellation.

    Uses chunked direct difference norms in float64 rather than Gram expansion.
    """
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape != y.shape:
        raise ValueError(f"Expected matching 2D arrays, got {x.shape} and {y.shape}")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("Nonfinite input to max_pairwise_distance_discrepancy")
    n = x.shape[0]
    max_disc = 0.0
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        dx = x[start:end, None, :] - x[None, :, :]
        dy = y[start:end, None, :] - y[None, :, :]
        dist_x = np.linalg.norm(dx, axis=-1)
        dist_y = np.linalg.norm(dy, axis=-1)
        disc = float(np.max(np.abs(dist_x - dist_y)))
        if disc > max_disc:
            max_disc = disc
    return max_disc


# --- Protocol & verification helpers ---


def protocol_config() -> dict[str, Any]:
    return {
        "seeds": list(SEEDS),
        "conditions": list(CONDITIONS),
        "arms": list(ARMS),
        "negative_controls": list(NEGATIVE_CONTROLS),
        "permuted_rng_offset": PERMUTED_RNG_OFFSET,
        "state_dim": j188.STATE_DIM,
        "nuisance_dim": j188.NUISANCE_DIM,
        "obs_dim": j188.OBS_DIM,
        "bottleneck_dim": j188.BOTTLENECK_DIM,
        "data_span_dim": j188.DATA_SPAN_DIM,
        "nominal_noise_std": j188.NOMINAL_NOISE_STD,
        "shifted_noise_std": j188.SHIFTED_NOISE_STD,
        "rank_rel_tol": j188.RANK_REL_TOL,
        "horizon": j188.HORIZON,
        "num_plans": j188.NUM_PLANS,
        "train_sequences": j188.TRAIN_SEQUENCES,
        "train_frames_total": j188.TRAIN_SEQUENCES * (j188.HORIZON + 1),
        "test_total": j188.TEST_TOTAL,
        "test_rows_per_condition": 2 * j188.TEST_TOTAL,
        "ortho_tol": ORTHO_TOL,
        "max_aligned_l2_tol": MAX_ALIGNED_L2_TOL,
        "max_pairwise_disc_tol": MAX_PAIRWISE_DISC_TOL,
        "min_control_rms_l2": MIN_CONTROL_RMS_L2,
        "serialization_tol": SERIALIZATION_TOL,
        "split_tol": SPLIT_TOL,
    }


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_frozen_j188(results_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify paired-views.json and paired-views-repeat.json are identical and replay validly."""
    p1 = results_dir / "paired-views.json"
    p2 = results_dir / "paired-views-repeat.json"
    b1 = p1.read_bytes()
    b2 = p2.read_bytes()
    identical = b1 == b2
    if not identical:
        raise ValueError("paired-views.json and paired-views-repeat.json differ")
    payload = json.loads(b1.decode("utf-8"))
    summary = j188.summarize_and_gate(payload)
    check = {
        "files_byte_identical": identical,
        "sha256": _sha256_bytes(b1),
        "j188_replay_valid": True,
        "j188_overall_pass": bool(summary["overall_pass"]),
    }
    return payload, check


def _is_finite_number(val: Any) -> bool:
    return type(val) in (int, float) and bool(np.isfinite(val))


def evaluate_seed(seed: int, j188_seed_rec: dict[str, Any]) -> dict[str, Any]:
    """Reproduce J188 data for one seed and run the orthogonal alignment probe."""
    # Exact J188 RNG offsets (no batch_key / init_key / neural model calls)
    q_rng = np.random.default_rng(seed * 1000 + 1)
    train_rng = np.random.default_rng(seed * 1000 + 2)
    test_rng = np.random.default_rng(seed * 1000 + 3)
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

    q = j171.make_projection(q_rng, j188.STATE_DIM)
    mix = j188.make_mixing_matrix(mix_rng, j188.OBS_DIM)
    lift = j171.make_projection(lift_rng, j188.STATE_DIM)

    # Training data
    tr_x0 = train_rng.uniform(0.0, 2.0 * np.pi, size=j188.TRAIN_SEQUENCES)
    tr_y0 = train_rng.uniform(0.0, 2.0 * np.pi, size=j188.TRAIN_SEQUENCES)
    tr_plan_ids = np.repeat(np.arange(j188.NUM_PLANS, dtype=np.int32), j188.TRAIN_PER_PLAN)
    train_rng.shuffle(tr_plan_ids)
    tr_actions = j183.ALL_PLANS[tr_plan_ids]
    tr_xs, tr_ys = j183.rollout_angles_actions(tr_x0, tr_y0, tr_actions)
    tr_z_traj = np.stack(
        [j171.project_angles(tr_xs[:, t], tr_ys[:, t], q) for t in range(j188.HORIZON + 1)],
        axis=1,
    )

    # Test data
    te_x0 = test_rng.uniform(0.0, 2.0 * np.pi, size=j188.TEST_TOTAL)
    te_y0 = test_rng.uniform(0.0, 2.0 * np.pi, size=j188.TEST_TOTAL)
    hidden_plans = np.repeat(np.arange(j188.NUM_PLANS, dtype=np.int32), j188.TEST_PER_PLAN)
    test_rng.shuffle(hidden_plans)

    te_xs_all, te_ys_all = j183.rollout_all_plans_angles(te_x0, te_y0)
    te_z_all = np.stack(
        [j171.project_angles(te_xs_all[:, :, t], te_ys_all[:, :, t], q) for t in range(j188.HORIZON + 1)],
        axis=2,
    )
    te_z0 = te_z_all[:, 0, 0, :]
    te_z_end = te_z_all[:, :, j188.HORIZON, :]
    goals = te_z_end[np.arange(j188.TEST_TOTAL), hidden_plans, :]

    split_check = j183.check_split_disjoint(tr_z_traj, te_z_all, j188.LEAK_TOL)
    _ = np.stack([tie_rng.permutation(j188.NUM_PLANS) for _ in range(j188.TEST_TOTAL)], axis=0)

    # Paired training observations
    tr_v1_obs = j188.render_observations(tr_z_traj, mix, tr_n1_rng, j188.NOMINAL_NOISE_STD)
    tr_v2_obs = j188.render_observations(tr_z_traj, mix, tr_n2_rng, j188.NOMINAL_NOISE_STD)
    v1_flat = tr_v1_obs.reshape(-1, j188.OBS_DIM)
    v2_flat = tr_v2_obs.reshape(-1, j188.OBS_DIM)
    stacked_flat = np.concatenate([v1_flat, v2_flat], axis=0)
    diff_flat = v1_flat - v2_flat

    # Fit encoder strictly from paired training observations
    enc_proj, pca_proj = j188.fit_paired_view_encoder(v1_flat, v2_flat)

    # Encoded training view 1 (float32, exact J188 dtype)
    enc_tr_v1_flat = j188.encode_obs(v1_flat, enc_proj, lift)
    pca_tr_v1_flat = j188.encode_obs(v1_flat, pca_proj, lift)
    clean_tr_flat = tr_z_traj.reshape(-1, j188.STATE_DIM)

    # Reproduce J188 training diagnostics
    v1_enc_code = v1_flat @ enc_proj
    v2_enc_code = v2_flat @ enc_proj
    v1_pca_code = v1_flat @ pca_proj
    v2_pca_code = v2_flat @ pca_proj
    shuf_partner = partner_rng.permutation(v1_flat.shape[0])
    repro_diag = {
        "obs_rank": j188.numerical_rank(stacked_flat),
        "diff_rank": j188.numerical_rank(diff_flat),
        "bottleneck_rank": j188.numerical_rank(v1_enc_code),
        "projected_rank": j188.numerical_rank(enc_tr_v1_flat),
        "learned_matched_rms": j188.rms_distance(v1_enc_code, v2_enc_code),
        "learned_shuffled_rms": j188.rms_distance(v1_enc_code, v2_enc_code[shuf_partner]),
        "pca_matched_rms": j188.rms_distance(v1_pca_code, v2_pca_code),
        "pca_shuffled_rms": j188.rms_distance(v1_pca_code, v2_pca_code[shuf_partner]),
    }

    saved_diag = j188_seed_rec["diagnostics"]
    ranks_match = all(
        repro_diag[k] == saved_diag[k]
        for k in ("obs_rank", "diff_rank", "bottleneck_rank", "projected_rank")
    )
    max_diag_rms_err = max(
        abs(repro_diag[k] - saved_diag[k])
        for k in ("learned_matched_rms", "learned_shuffled_rms", "pca_matched_rms", "pca_shuffled_rms")
    )

    # Reproduce J188 split check and test truth distances
    saved_split = j188_seed_rec["split_check"]
    split_match = (
        bool(split_check["passed"])
        and bool(split_check["passed"]) == bool(saved_split["passed"])
        and max(
            abs(split_check[k] - saved_split[k])
            for k in ("min_train_test_linf", "min_train_start_dup_linf", "min_test_start_dup_linf")
        )
        <= SPLIT_TOL
    )
    true_sq_dists = np.sum(
        (te_z_end.astype(np.float64) - goals.astype(np.float64)[:, None, :]) ** 2,
        axis=-1,
    )
    saved_true_sq = np.asarray(j188_seed_rec["true_sq_dists"], dtype=np.float64)
    max_true_sq_err = float(np.max(np.abs(true_sq_dists - saved_true_sq)))

    data_checks = {
        "split_match": bool(split_match),
        "ranks_match": bool(ranks_match),
        "max_diag_rms_err": float(max_diag_rms_err),
        "max_true_sq_err": max_true_sq_err,
        "hidden_plans_match": list(map(int, hidden_plans)) == list(j188_seed_rec["hidden_plans"]),
        "passed": bool(
            split_match
            and ranks_match
            and max_diag_rms_err <= SERIALIZATION_TOL
            and max_true_sq_err <= SERIALIZATION_TOL
            and list(map(int, hidden_plans)) == list(j188_seed_rec["hidden_plans"])
        ),
    }

    # Test observations (nominal std 2.0 and shifted std 8.0)
    te_z0_nom_obs = j188.render_observations(te_z0, mix, te_s_nom_rng, j188.NOMINAL_NOISE_STD)
    te_g_nom_obs = j188.render_observations(goals, mix, te_g_nom_rng, j188.NOMINAL_NOISE_STD)
    te_z0_sh_obs = j188.render_observations(te_z0, mix, te_s_sh_rng, j188.SHIFTED_NOISE_STD)
    te_g_sh_obs = j188.render_observations(goals, mix, te_g_sh_rng, j188.SHIFTED_NOISE_STD)

    clean_test = np.concatenate([te_z0, goals], axis=0).astype(np.float64)  # (1024, 64)
    enc_test = {
        "nominal": np.concatenate(
            [j188.encode_obs(te_z0_nom_obs, enc_proj, lift), j188.encode_obs(te_g_nom_obs, enc_proj, lift)],
            axis=0,
        ),
        "shifted": np.concatenate(
            [j188.encode_obs(te_z0_sh_obs, enc_proj, lift), j188.encode_obs(te_g_sh_obs, enc_proj, lift)],
            axis=0,
        ),
    }
    pca_test = {
        "nominal": np.concatenate(
            [j188.encode_obs(te_z0_nom_obs, pca_proj, lift), j188.encode_obs(te_g_nom_obs, pca_proj, lift)],
            axis=0,
        ),
        "shifted": np.concatenate(
            [j188.encode_obs(te_z0_sh_obs, pca_proj, lift), j188.encode_obs(te_g_sh_obs, pca_proj, lift)],
            axis=0,
        ),
    }

    # Fit training-only orthogonal maps (no test data in fit)
    perm_idx = perm_rng.permutation(clean_tr_flat.shape[0])
    maps = {
        "learned": fit_orthogonal_procrustes(enc_tr_v1_flat, clean_tr_flat),
        "identity": np.eye(j188.STATE_DIM, dtype=np.float64),
        "permuted": fit_orthogonal_procrustes(enc_tr_v1_flat, clean_tr_flat[perm_idx]),
        "pca": fit_orthogonal_procrustes(pca_tr_v1_flat, clean_tr_flat),
    }
    ortho_errs = {arm: orthogonality_error(maps[arm]) for arm in ARMS}

    # Evaluate in float64
    metrics: dict[str, dict[str, dict[str, float]]] = {}
    pairwise_disc: dict[str, float] = {}
    for cond in CONDITIONS:
        pairwise_disc[cond] = max_pairwise_distance_discrepancy(enc_test[cond], clean_test)
        metrics[cond] = {}
        for arm in ARMS:
            src = pca_test[cond] if arm == "pca" else enc_test[cond]
            aligned = src.astype(np.float64) @ maps[arm]
            stats = row_l2_stats(aligned, clean_test)
            metrics[cond][arm] = {
                "rms_l2": stats["rms_l2"],
                "max_l2": stats["max_l2"],
                "orthogonality_error": ortho_errs[arm],
            }

    return {
        "seed": seed,
        "data_checks": data_checks,
        "ranks": {
            "obs_rank": repro_diag["obs_rank"],
            "diff_rank": repro_diag["diff_rank"],
            "bottleneck_rank": repro_diag["bottleneck_rank"],
            "projected_rank": repro_diag["projected_rank"],
            "clean_train_rank": j188.numerical_rank(clean_tr_flat),
            "pca_projected_rank": j188.numerical_rank(pca_tr_v1_flat),
            "ambient_dim": j188.STATE_DIM,
            "nullspace_dim_disclosed": j188.STATE_DIM - repro_diag["projected_rank"],
        },
        "pairwise_max_disc_before_alignment": pairwise_disc,
        "orthogonality_errors": ortho_errs,
        "conditions": metrics,
    }


def evaluate_gates(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate saved metrics payload and evaluate predeclared J189 PASS gate."""
    if payload.get("experiment") != EXPERIMENT_NAME:
        raise ValueError("wrong experiment name")
    cfg = payload.get("config")
    if cfg != protocol_config():
        raise ValueError("missing or mismatched protocol config")
    frozen = payload.get("frozen_j188_check", {})
    frozen_ok = (
        frozen.get("files_byte_identical") is True
        and frozen.get("j188_replay_valid") is True
    )
    rows = payload.get("seeds", [])
    if tuple(r.get("seed") for r in rows) != tuple(SEEDS):
        raise ValueError("incomplete or mismatched seed coverage")

    per_seed_gates: list[dict[str, Any]] = []
    for r in rows:
        dc = r.get("data_checks", {})
        flags = [dc.get(k) for k in ("split_match", "ranks_match", "hidden_plans_match")]
        errors = [dc.get(k) for k in ("max_diag_rms_err", "max_true_sq_err")]
        if not all(type(v) is bool for v in flags) or not all(
            _is_finite_number(v) and v >= 0 for v in errors
        ):
            raise ValueError("invalid reproduction measurements")
        data_ok = all(flags) and max(errors) <= SERIALIZATION_TOL
        if dc.get("passed") is not data_ok:
            raise ValueError("inconsistent reproduction verdict")

        ortho_ok = True
        learned_l2_ok = True
        pairwise_ok = True
        controls_ok = True

        pw = r.get("pairwise_max_disc_before_alignment", {})
        conds = r.get("conditions", {})
        if set(pw.keys()) != set(CONDITIONS) or set(conds.keys()) != set(CONDITIONS):
            raise ValueError(f"seed {r.get('seed')}: incomplete conditions")

        for cond in CONDITIONS:
            pw_val = pw.get(cond)
            if not _is_finite_number(pw_val) or pw_val < 0:
                raise ValueError(f"seed {r.get('seed')} {cond}: invalid pairwise discrepancy")
            if pw_val > MAX_PAIRWISE_DISC_TOL:
                pairwise_ok = False

            arms_map = conds.get(cond, {})
            if set(arms_map.keys()) != set(ARMS):
                raise ValueError(f"seed {r.get('seed')} {cond}: incomplete arms")
            for arm in ARMS:
                entry = arms_map.get(arm, {})
                for mk in ("rms_l2", "max_l2", "orthogonality_error"):
                    mv = entry.get(mk)
                    if not _is_finite_number(mv) or mv < 0:
                        raise ValueError(f"seed {r.get('seed')} {cond} {arm}: invalid {mk}")
                if entry["rms_l2"] > entry["max_l2"]:
                    raise ValueError("RMS cannot exceed the largest row error")
                if entry["orthogonality_error"] > ORTHO_TOL:
                    ortho_ok = False
                if arm == "learned" and entry["max_l2"] > MAX_ALIGNED_L2_TOL:
                    learned_l2_ok = False
                if arm in NEGATIVE_CONTROLS and entry["rms_l2"] <= MIN_CONTROL_RMS_L2:
                    controls_ok = False

        sg = {
            "seed": r["seed"],
            "data_checks_ok": data_ok,
            "ortho_ok": ortho_ok,
            "learned_l2_ok": learned_l2_ok,
            "pairwise_ok": pairwise_ok,
            "controls_ok": controls_ok,
        }
        sg["passed"] = all(sg[k] for k in ("data_checks_ok", "ortho_ok", "learned_l2_ok", "pairwise_ok", "controls_ok"))
        per_seed_gates.append(sg)

    all_passed = frozen_ok and all(sg["passed"] for sg in per_seed_gates)
    return {
        "frozen_j188_ok": frozen_ok,
        "per_seed": per_seed_gates,
        "overall_pass": bool(all_passed),
    }


def compute_aggregates(seed_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute worst-case (max) and mean summary statistics across seeds."""
    agg: dict[str, Any] = {}
    for cond in CONDITIONS:
        agg[cond] = {
            "max_pairwise_disc_before_alignment": max(
                r["pairwise_max_disc_before_alignment"][cond] for r in seed_records
            ),
            "arms": {},
        }
        for arm in ARMS:
            rms_vals = [r["conditions"][cond][arm]["rms_l2"] for r in seed_records]
            max_vals = [r["conditions"][cond][arm]["max_l2"] for r in seed_records]
            ortho_vals = [r["conditions"][cond][arm]["orthogonality_error"] for r in seed_records]
            agg[cond]["arms"][arm] = {
                "mean_rms_l2": float(np.mean(rms_vals)),
                "max_rms_l2": float(np.max(rms_vals)),
                "min_rms_l2": float(np.min(rms_vals)),
                "max_max_l2": float(np.max(max_vals)),
                "max_orthogonality_error": float(np.max(ortho_vals)),
            }
    return agg


def render_markdown(payload: dict[str, Any]) -> str:
    gates = payload["gates"]
    lines = [
        "# J189: Training-Only Orthogonal View Alignment Probe",
        "",
        f"**Overall gate:** {'PASS' if gates['overall_pass'] else 'FAIL'}",
        "",
        "## Scope & Disclosures",
        "- Retrospective privileged probe on J188 seeds `199, 200, 201` (not a deployment encoder or explanation of predictor training).",
        "- Encoder `E` and PCA control `P` are fitted strictly from paired training observations (no labels, actions, goals, `z`, `Q`, `mix`, or test data).",
        "- Orthogonal Procrustes row map `R = U @ Vh` is fitted in float64 from `encoded_training_view1.T @ clean_training_z` over all 5120 training frames (no centering, translation, scaling, or test data).",
        "- **Rank deficiency disclosed:** encoded and clean states are numerically rank `4` inside a `64`-D ambient space; `R` is therefore nonunique on the `60`-D orthogonal complement of the occupied span.",
        "- Even a PASS establishes approximate recoverability only on tested data, with no causal or trained-performance claim.",
        "",
        "## Frozen J188 Verification",
        f"- `paired-views.json` == `paired-views-repeat.json`: `{payload['frozen_j188_check']['files_byte_identical']}`",
        f"- J188 replay valid: `{payload['frozen_j188_check']['j188_replay_valid']}` (J188 overall pass: `{payload['frozen_j188_check']['j188_overall_pass']}`)",
        "",
        "## Per-Seed Data Checks & Pairwise Isometry (Before Alignment)",
        "",
        "| Seed | Data OK | Split Match | Ranks Match | Max Diag Err | Max True Sq Err | Pairwise Max Disc (Nom) | Pairwise Max Disc (Sh) |",
        "|---:|:---:|:---:|:---:|---:|---:|---:|---:|",
    ]
    for r in payload["seeds"]:
        dc = r["data_checks"]
        pw = r["pairwise_max_disc_before_alignment"]
        lines.append(
            f"| {r['seed']} | {dc['passed']} | {dc['split_match']} | {dc['ranks_match']} | "
            f"{dc['max_diag_rms_err']:.3e} | {dc['max_true_sq_err']:.3e} | "
            f"{pw['nominal']:.3e} | {pw['shifted']:.3e} |"
        )

    lines.extend([
        "",
        "## Per-Seed Alignment Results (float64, 1024 test rows per condition)",
        "",
        "| Seed | Condition | Arm | RMS L2 | Max L2 | Max |R.T@R-I| |",
        "|---:|:---|:---|---:|---:|---:|",
    ])
    for r in payload["seeds"]:
        for cond in CONDITIONS:
            for arm in ARMS:
                m = r["conditions"][cond][arm]
                lines.append(
                    f"| {r['seed']} | {cond} | {arm} | "
                    f"{m['rms_l2']:.6e} | {m['max_l2']:.6e} | {m['orthogonality_error']:.3e} |"
                )

    lines.extend(["", "## Gate Summary", ""])
    for sg in gates["per_seed"]:
        lines.append(
            f"- Seed {sg['seed']}: {'PASS' if sg['passed'] else 'FAIL'} "
            f"(data={sg['data_checks_ok']}, ortho={sg['ortho_ok']}, "
            f"learned_l2={sg['learned_l2_ok']}, pairwise={sg['pairwise_ok']}, controls={sg['controls_ok']})"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="J189 training-only orthogonal view alignment probe")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory containing paired-views*.json and receiving view-alignment.{json,md}",
    )
    args = parser.parse_args(argv)

    out_dir: Path = args.output_dir
    j188_payload, frozen_check = verify_frozen_j188(out_dir)
    j188_by_seed = {r["seed"]: r for r in j188_payload["seeds"]}

    seed_records = [evaluate_seed(seed, j188_by_seed[seed]) for seed in SEEDS]
    payload: dict[str, Any] = {
        "experiment": EXPERIMENT_NAME,
        "config": protocol_config(),
        "frozen_j188_check": frozen_check,
        "seeds": seed_records,
        "aggregates": compute_aggregates(seed_records),
    }
    payload["gates"] = evaluate_gates(payload)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "view-alignment.json").write_text(
        json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n"
    )
    (out_dir / "view-alignment.md").write_text(render_markdown(payload))


if __name__ == "__main__":
    main()

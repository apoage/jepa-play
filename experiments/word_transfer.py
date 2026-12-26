"""J192: Can learned word embeddings drive a frozen planning core?

Roadmap 04 first learned input test after J190 and J191. Fits additive 512x64
word embeddings in float64 using ridge regression on paired clean training frames
and J191 256-bin axis words, then evaluates them with a frozen clean J185 ``gain``
planner on fresh seeds (208, 209, 210).

Uses paired clean training supervision. Word-order invariance holds by
construction (additive sum of two rows). Search still enumerates all 16 supplied
action strings. No natural language or autonomous search claim.

Usage:
    XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 orch-res run gpu -- \\
        .venv/bin/python -m experiments.word_transfer \\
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
from jepa_play import core

EXPERIMENT_NAME = "J192-word-transfer"
SEEDS = (208, 209, 210)
ARM = j185.ARM_GAIN if hasattr(j185, "ARM_GAIN") else "gain"

N_BINS = j191.PRIMARY_BINS  # 256
VOCAB_SIZE = 2 * N_BINS  # 512
STATE_DIM = j171.STATE_DIM  # 64
EMBED_PARAM_COUNT = VOCAB_SIZE * STATE_DIM  # 32768
RIDGE_LAMBDA = 1e-3

HORIZON = j183.HORIZON  # 4
NUM_PLANS = j183.NUM_PLANS  # 16
ACTION_X = j183.ACTION_X  # 0.4
ACTION_Y = j183.ACTION_Y  # -0.3
ENDPOINT_TOL = j183.ENDPOINT_TOL  # 0.10
LEAK_TOL = 1e-6
TWO_PI = 2.0 * np.pi

TRAIN_SEQUENCES = 1024
TRAIN_PER_PLAN = 64
TRAIN_FRAMES_TOTAL = TRAIN_SEQUENCES * (HORIZON + 1)  # 5120
TRAIN_STEPS = 2000
BATCH_SEQUENCES = 32
LEARNING_RATE = 1e-3
TRAINABLE_PARAM_COUNT = 16832

TEST_TOTAL = j183.TEST_TOTAL  # 512
TEST_PER_PLAN = j183.TEST_PER_PLAN  # 32

METHODS = (
    "clean",
    "words",
    "words_reversed",
    "words_rolled",
    "oracle",
)
EVAL_ARMS = (
    "words",
    "words_reversed",
    "words_rolled",
)

MIN_SUCCESS = 0.90
MIN_RETENTION = 0.95
MIN_CONTROL_MARGIN = 0.30
MIN_NOVEL_COUNT = 350
MIN_NOVEL_SUCCESS = 0.90

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = ROOT / "notes" / "results"


# --- Word-embedding fitter and encoder (no numeric parsing / no lexicon centers) ---


def build_two_hot(
    descriptions: list[str],
    vocab: dict[str, int] | None = None,
) -> tuple[np.ndarray, dict[str, int]]:
    """Build a float64 two-hot design matrix strictly by exact token identity."""
    if vocab is None:
        vocab_map: dict[str, int] = {}
        for desc in descriptions:
            for tok in desc.split():
                if tok not in vocab_map:
                    vocab_map[tok] = len(vocab_map)
    else:
        vocab_map = dict(vocab)

    n_rows = len(descriptions)
    n_cols = len(vocab_map)
    x_mat = np.zeros((n_rows, n_cols), dtype=np.float64)
    for i, desc in enumerate(descriptions):
        parts = desc.split()
        if len(parts) != 2:
            raise ValueError(f"expected 2 tokens in description, got {len(parts)}: {desc!r}")
        for tok in parts:
            idx = vocab_map.get(tok)
            if idx is not None:
                x_mat[i, idx] += 1.0
    return x_mat, vocab_map


def fit_word_embeddings(
    train_descs: list[str],
    train_z: np.ndarray,
    ridge_lambda: float = RIDGE_LAMBDA,
) -> tuple[np.ndarray, dict[str, int], dict[str, Any]]:
    """Fit additive word embeddings W in float64 via ridge regression.

    Solves (X.T @ X + ridge_lambda * I) W = X.T @ Z where X is two-hot by exact
    token identity only and Z is paired clean training frames.
    """
    z = np.asarray(train_z, dtype=np.float64)
    if z.ndim != 2 or z.shape[0] != len(train_descs) or z.shape[1] != STATE_DIM:
        raise ValueError(f"incompatible train_z shape {z.shape} for {len(train_descs)} descriptions")
    if not np.all(np.isfinite(z)):
        raise ValueError("nonfinite train_z in fit_word_embeddings")

    x_mat, vocab = build_two_hot(train_descs, vocab=None)
    v_size = len(vocab)
    if v_size == 0:
        raise ValueError("empty vocabulary in fit_word_embeddings")

    lhs = x_mat.T @ x_mat + float(ridge_lambda) * np.eye(v_size, dtype=np.float64)
    rhs = x_mat.T @ z
    w_mat = np.linalg.solve(lhs, rhs)
    if not np.all(np.isfinite(w_mat)):
        raise ValueError("nonfinite embedding matrix W")

    x_rank = int(np.linalg.matrix_rank(x_mat))
    w_rank = int(np.linalg.matrix_rank(w_mat))
    w_fp = hashlib.sha256(np.ascontiguousarray(w_mat, dtype=np.float64).tobytes()).hexdigest()

    stats = {
        "train_vocab_seen": v_size,
        "expected_vocab_size": VOCAB_SIZE,
        "embed_param_count": int(v_size * STATE_DIM),
        "design_rank": x_rank,
        "embedding_rank": w_rank,
        "embedding_fingerprint": w_fp,
    }
    return w_mat, vocab, stats


def encode_descriptions(
    descriptions: list[str],
    w_mat: np.ndarray,
    vocab: dict[str, int],
) -> tuple[np.ndarray, int]:
    """Encode word strings by summing their two learned embedding rows, cast to float32.

    Returns (encoded_float32, missing_token_count). Missing words contribute zero
    and are counted so the coverage gate can reject incomplete vocabularies.
    """
    n_rows = len(descriptions)
    out = np.zeros((n_rows, STATE_DIM), dtype=np.float64)
    missing = 0
    for i, desc in enumerate(descriptions):
        parts = desc.split()
        if len(parts) != 2:
            raise ValueError(f"expected 2 tokens in description, got {len(parts)}: {desc!r}")
        for tok in parts:
            idx = vocab.get(tok)
            if idx is None:
                missing += 1
            else:
                out[i] += w_mat[idx]
    encoded = out.astype(np.float32)
    if not np.all(np.isfinite(encoded)):
        raise ValueError("nonfinite encoded word descriptions")
    return encoded, missing


def _predict_arm_sq_dists(
    model: core.Core,
    v: jnp.ndarray,
    starts_enc: np.ndarray,
    goals_enc: np.ndarray,
    label: str,
) -> np.ndarray:
    """Run frozen planner on encoded starts/goals and return squared distances."""
    pred_end = np.asarray(j185.predict_all_plans(model, v, jnp.asarray(starts_enc), ARM))
    if not np.all(np.isfinite(pred_end)):
        raise ValueError(f"{label}: nonfinite predicted endpoints")
    pred_sq = np.sum(
        (pred_end.astype(np.float64) - goals_enc.astype(np.float64)[:, None, :]) ** 2,
        axis=-1,
    )
    if not np.all(np.isfinite(pred_sq)):
        raise ValueError(f"{label}: nonfinite predicted squared distances")
    return pred_sq


def _round_matrix(mat: np.ndarray) -> list[list[float]]:
    return [[round(float(val), 8) for val in row] for row in mat]


# --- Per-seed experiment ---


def run_seed(seed: int) -> dict[str, Any]:
    """Run one frozen clean planner and additive ridge word-embedding transfer for one seed."""
    # Exact J190 RNG offsets
    q_rng = np.random.default_rng(seed * 1000 + 1)
    train_rng = np.random.default_rng(seed * 1000 + 2)
    test_rng = np.random.default_rng(seed * 1000 + 3)
    batch_key = jax.random.key(seed * 1000 + 4)
    init_key = jax.random.key(seed * 1000 + 5)
    tie_rng = np.random.default_rng(seed * 1000 + 8)

    q = j171.make_projection(q_rng, STATE_DIM)

    # Training data (exact J185 / J190 generation)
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

    # Test data (exact J185 / J190 generation)
    te_x0 = test_rng.uniform(0.0, TWO_PI, size=TEST_TOTAL)
    te_y0 = test_rng.uniform(0.0, TWO_PI, size=TEST_TOTAL)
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

    te_gx = te_xs_all[np.arange(TEST_TOTAL), hidden_plans, HORIZON]
    te_gy = te_ys_all[np.arange(TEST_TOTAL), hidden_plans, HORIZON]

    split_check = j183.check_split_disjoint(tr_z_traj, te_z_all, LEAK_TOL)
    candidate_order = np.stack(
        [tie_rng.permutation(NUM_PLANS) for _ in range(TEST_TOTAL)], axis=0
    ).astype(np.int32)

    # Render test word descriptions (forward, reversed, rolled)
    s_fwd = [j191.describe_state(float(te_x0[i]), float(te_y0[i]), N_BINS, reverse=False) for i in range(TEST_TOTAL)]
    g_fwd = [j191.describe_state(float(te_gx[i]), float(te_gy[i]), N_BINS, reverse=False) for i in range(TEST_TOTAL)]
    s_rev = [j191.describe_state(float(te_x0[i]), float(te_y0[i]), N_BINS, reverse=True) for i in range(TEST_TOTAL)]
    g_rev = [j191.describe_state(float(te_gx[i]), float(te_gy[i]), N_BINS, reverse=True) for i in range(TEST_TOTAL)]
    g_rolled = [g_fwd[(i - 1) % TEST_TOTAL] for i in range(TEST_TOTAL)]

    # Novel mask: BOTH unordered state word pairs individually absent from training
    novel_mask = [
        (frozenset(s_fwd[i].split()) not in tr_pair_set)
        and (frozenset(g_fwd[i].split()) not in tr_pair_set)
        for i in range(TEST_TOTAL)
    ]

    # Fit additive word embeddings strictly from training descriptions and clean training frames
    w_mat, vocab, emb_stats = fit_word_embeddings(tr_descs, tr_z_flat, ridge_lambda=RIDGE_LAMBDA)

    # Encode test start and goal strictly from word strings using frozen W
    enc_s_fwd, miss_s_fwd = encode_descriptions(s_fwd, w_mat, vocab)
    enc_g_fwd, miss_g_fwd = encode_descriptions(g_fwd, w_mat, vocab)
    enc_s_rev, miss_s_rev = encode_descriptions(s_rev, w_mat, vocab)
    enc_g_rev, miss_g_rev = encode_descriptions(g_rev, w_mat, vocab)
    enc_g_rolled, miss_g_rolled = encode_descriptions(g_rolled, w_mat, vocab)
    missing_test_tokens = int(miss_s_fwd + miss_g_fwd + miss_s_rev + miss_g_rev + miss_g_rolled)

    # Freeze W check after encoding
    w_fp_after = hashlib.sha256(np.ascontiguousarray(w_mat, dtype=np.float64).tobytes()).hexdigest()
    if w_fp_after != emb_stats["embedding_fingerprint"]:
        raise ValueError(f"seed {seed}: embedding matrix changed after encoding")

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
    clean_pred_sq = _predict_arm_sq_dists(clean_model, clean_v, te_z0, goals, f"seed {seed} clean")
    arm_fingerprints: dict[str, str] = {
        "clean": j183.predictor_and_action_fingerprint(clean_model, clean_v)
    }

    # Evaluate frozen planner on word-encoded arms (NO clean test inputs)
    pred_sq_by_arm: dict[str, np.ndarray] = {"clean": clean_pred_sq}
    arm_specs = (
        ("words", enc_s_fwd, enc_g_fwd),
        ("words_reversed", enc_s_rev, enc_g_rev),
        ("words_rolled", enc_s_fwd, enc_g_rolled),
    )
    for arm_name, s_enc, g_enc in arm_specs:
        pred_sq_by_arm[arm_name] = _predict_arm_sq_dists(
            clean_model, clean_v, s_enc, g_enc, f"seed {seed} {arm_name}"
        )
        arm_fingerprints[arm_name] = j183.predictor_and_action_fingerprint(clean_model, clean_v)

    if any(fp != clean_fp for fp in arm_fingerprints.values()):
        raise ValueError(f"seed {seed}: frozen planner fingerprint changed across arms")

    # Reconstruction error diagnostics (for reporting only; not used in inference)
    recon_s = np.linalg.norm(enc_s_fwd.astype(np.float64) - te_z0.astype(np.float64), axis=-1)
    recon_g = np.linalg.norm(enc_g_fwd.astype(np.float64) - goals.astype(np.float64), axis=-1)
    recon_all = np.concatenate([recon_s, recon_g], axis=0)

    diagnostics = {
        **emb_stats,
        "missing_test_tokens": missing_test_tokens,
        "all_words_covered": bool(emb_stats["train_vocab_seen"] == VOCAB_SIZE and missing_test_tokens == 0),
        "test_recon_rms_l2": round(float(np.sqrt(np.mean(recon_all ** 2))), 8),
        "test_recon_max_l2": round(float(np.max(recon_all)), 8),
        "train_unique_state_pairs": int(len(tr_pair_set)),
        "novel_count": int(sum(novel_mask)),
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
    for rk in ("design_rank", "embedding_rank"):
        v = diag.get(rk)
        if type(v) is not int or v < 0 or v > VOCAB_SIZE:
            raise ValueError(f"seed {seed}: invalid {rk}")
    _check_fingerprint(diag.get("embedding_fingerprint"), f"seed {seed} embedding_fingerprint")
    for dk in ("test_recon_rms_l2", "test_recon_max_l2"):
        v = diag.get(dk)
        if not _is_finite_number(v) or v < 0:
            raise ValueError(f"seed {seed}: invalid {dk}")
    if diag["test_recon_rms_l2"] > diag["test_recon_max_l2"]:
        raise ValueError(f"seed {seed}: test_recon_rms_l2 > test_recon_max_l2")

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
    clean_ch = choices["clean"][idxs]
    success_map: dict[str, np.ndarray] = {}
    stats: dict[str, Any] = {}
    for name in METHODS:
        ch = choices[name][idxs]
        chosen_sq = true_sq[idxs, ch]
        ok = chosen_sq <= tol_sq
        success_map[name] = ok
        h1 = int(np.sum(ch == hidden[idxs]))
        agree = int(np.sum(ch == clean_ch))
        stats[name] = {
            "success_count": int(np.sum(ok)),
            "total": n,
            "success_rate": float(np.mean(ok)) if n > 0 else 0.0,
            "hidden_top1_count": h1,
            "hidden_top1_rate": float(h1 / n) if n > 0 else 0.0,
            "ties": int(np.sum(ties[name][idxs])),
            "clean_agreement_count": agree,
            "clean_agreement_rate": float(agree / n) if n > 0 else 0.0,
        }
    c_ok = success_map["clean"]
    w_ok = success_map["words"]
    r_ok = success_map["words_rolled"]
    paired = {
        "words_vs_clean": {"wins": int(np.sum(w_ok & ~c_ok)), "losses": int(np.sum(~w_ok & c_ok))},
        "words_vs_rolled": {"wins": int(np.sum(w_ok & ~r_ok)), "losses": int(np.sum(~w_ok & r_ok))},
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
    for name in ("clean", *EVAL_ARMS):
        sq = np.asarray(seed_rec["pred_sq_dists"][name], dtype=np.float64)
        ch, t = j183.select_plan_with_order(sq, cand_order)
        choices[name] = ch
        ties[name] = t
    oracle_ch, oracle_t = j183.select_plan_with_order(true_sq, cand_order)
    choices["oracle"] = oracle_ch
    ties["oracle"] = oracle_t

    all_stats, all_paired = _subset_stats(choices, ties, true_sq, hidden, all_mask)
    novel_stats, novel_paired = _subset_stats(choices, ties, true_sq, hidden, novel_mask)

    reverse_agreements = int(np.sum(choices["words"] == choices["words_reversed"]))
    fp_final = seed_rec["planner"]["final_fingerprint"]
    frozen_ok = all(v == fp_final for v in seed_rec["planner"]["arm_fingerprints"].values())

    clean_cnt = all_stats["clean"]["success_count"]
    words_cnt = all_stats["words"]["success_count"]
    clean_rate = all_stats["clean"]["success_rate"]
    words_rate = all_stats["words"]["success_rate"]
    rolled_rate = all_stats["words_rolled"]["success_rate"]
    novel_cnt = int(np.sum(novel_mask))
    novel_words_rate = novel_stats["words"]["success_rate"]

    gates = {
        "split_ok": bool(seed_rec["split_check"]["passed"]),
        "all_words_covered": bool(seed_rec["diagnostics"]["all_words_covered"]),
        "frozen_ok": bool(frozen_ok),
        "oracle_perfect": bool(all_stats["oracle"]["success_count"] == TEST_TOTAL),
        "reverse_identical": bool(reverse_agreements == TEST_TOTAL),
        "clean_ge_90": bool(clean_rate >= MIN_SUCCESS),
        "words_ge_90": bool(words_rate >= MIN_SUCCESS),
        "words_retains_95": bool(words_cnt >= MIN_RETENTION * clean_cnt),
        "words_beats_rolled_30pp": bool((words_rate - rolled_rate) >= MIN_CONTROL_MARGIN),
        "novel_count_ge_350": bool(novel_cnt >= MIN_NOVEL_COUNT),
        "novel_words_ge_90": bool(novel_words_rate >= MIN_NOVEL_SUCCESS),
    }
    gates["passed"] = all(gates.values())

    return {
        "seed": seed_rec["seed"],
        "diagnostics": seed_rec["diagnostics"],
        "methods": all_stats,
        "novel_methods": novel_stats,
        "paired": all_paired,
        "novel_paired": novel_paired,
        "reverse_agreements": reverse_agreements,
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
        "min_control_margin": MIN_CONTROL_MARGIN,
        "min_novel_count": MIN_NOVEL_COUNT,
        "min_novel_success": MIN_NOVEL_SUCCESS,
    }


def _pool_subset(per_seed: list[dict[str, Any]], key: str) -> dict[str, Any]:
    pooled: dict[str, Any] = {}
    for name in METHODS:
        sc = sum(s[key][name]["success_count"] for s in per_seed)
        tot = sum(s[key][name]["total"] for s in per_seed)
        h1 = sum(s[key][name]["hidden_top1_count"] for s in per_seed)
        ag = sum(s[key][name]["clean_agreement_count"] for s in per_seed)
        pooled[name] = {
            "success_count": sc,
            "total": tot,
            "success_rate": sc / tot if tot > 0 else 0.0,
            "hidden_top1_count": h1,
            "hidden_top1_rate": h1 / tot if tot > 0 else 0.0,
            "ties": sum(s[key][name]["ties"] for s in per_seed),
            "clean_agreement_count": ag,
            "clean_agreement_rate": ag / tot if tot > 0 else 0.0,
        }
    return pooled


def summarize_and_gate(payload: dict[str, Any]) -> dict[str, Any]:
    """Pool across seeds and evaluate overall J192 pass gate."""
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
        key: {
            "wins": sum(s["paired"][key]["wins"] for s in per_seed),
            "losses": sum(s["paired"][key]["losses"] for s in per_seed),
        }
        for key in ("words_vs_clean", "words_vs_rolled")
    }
    novel_paired_pooled = {
        key: {
            "wins": sum(s["novel_paired"][key]["wins"] for s in per_seed),
            "losses": sum(s["novel_paired"][key]["losses"] for s in per_seed),
        }
        for key in ("words_vs_clean", "words_vs_rolled")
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
        "# J192: Learned Word Embeddings Driving a Frozen Planning Core",
        "",
        f"**Overall gate:** {'PASS' if summary['overall_pass'] else 'FAIL'}",
        "",
        "## Scope & Disclosures",
        f"- Fresh seeds `{cfg['seeds']}` with the exact J190 clean planner protocol (`state={cfg['state_dim']}`, `{TRAINABLE_PARAM_COUNT}` trainable params in predictor + `v`, Adam `{cfg['learning_rate']}`, `{cfg['train_steps']}` updates, batch `{cfg['batch_sequences']}`).",
        f"- Word interface (separate parameter count): `{cfg['vocab_size']} x {cfg['state_dim']} = {EMBED_PARAM_COUNT}` additive embedding parameters fit in float64 via ridge `(X.T X + {cfg['ridge_lambda']} I) W = X.T Z` on `5120` paired training frames.",
        "- `X` is two-hot by exact token identity only (no numeric parsing, lexicon centers, `Q`, dynamics, test data, hidden labels, or goals in the fitter). `W` is frozen after fitting.",
        "- **Paired supervision:** uses paired clean training frames to supervise the word embedding.",
        "- **Order invariance by construction:** additive sum of two learned rows is commutative, so reversed word pairs yield identical encodings.",
        "- **Supplied exhaustive search:** planning still enumerates all 16 supplied four-action strings. No natural language or autonomous search claim.",
        "",
        "## Per-Seed Embedding Diagnostics",
        "",
        "| Seed | Vocab Seen | Missing Test | Design Rank | Embed Rank | Novel Count | Recon RMS L2 | Recon Max L2 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sr in summary["per_seed"]:
        d = sr["diagnostics"]
        lines.append(
            f"| {sr['seed']} | {d['train_vocab_seen']}/{d['expected_vocab_size']} | "
            f"{d['missing_test_tokens']} | {d['design_rank']} | {d['embedding_rank']} | "
            f"{d['novel_count']}/{TEST_TOTAL} | {d['test_recon_rms_l2']:.4f} | {d['test_recon_max_l2']:.4f} |"
        )

    lines.extend([
        "",
        "## Per-Seed Planning Results (All Queries)",
        "",
        "| Seed | Method | Success | Agree w/ Clean | Hidden Top-1 | Ties |",
        "|---:|:---|---:|---:|---:|---:|",
    ])
    for sr in summary["per_seed"]:
        for name in METHODS:
            m = sr["methods"][name]
            lines.append(
                f"| {sr['seed']} | {name} | "
                f"{m['success_count']}/{m['total']} ({100*m['success_rate']:.2f}%) | "
                f"{m['clean_agreement_count']}/{m['total']} ({100*m['clean_agreement_rate']:.2f}%) | "
                f"{m['hidden_top1_count']}/{m['total']} ({100*m['hidden_top1_rate']:.2f}%) | "
                f"{m['ties']} |"
            )

    lines.extend([
        "",
        "## Per-Seed Planning Results (Novel Subset: Both State Pairs Unseen)",
        "",
        "| Seed | Method | Success | Agree w/ Clean | Hidden Top-1 | Ties |",
        "|---:|:---|---:|---:|---:|---:|",
    ])
    for sr in summary["per_seed"]:
        for name in METHODS:
            m = sr["novel_methods"][name]
            lines.append(
                f"| {sr['seed']} | {name} | "
                f"{m['success_count']}/{m['total']} ({100*m['success_rate']:.2f}%) | "
                f"{m['clean_agreement_count']}/{m['total']} ({100*m['clean_agreement_rate']:.2f}%) | "
                f"{m['hidden_top1_count']}/{m['total']} ({100*m['hidden_top1_rate']:.2f}%) | "
                f"{m['ties']} |"
            )

    lines.extend([
        "",
        "## Pooled Results",
        "",
        "| Subset | Method | Success | Agree w/ Clean | Hidden Top-1 | Ties |",
        "|:---|:---|---:|---:|---:|---:|",
    ])
    for label, pmap in (("all", summary["pooled"]), ("novel", summary["novel_pooled"])):
        for name in METHODS:
            m = pmap[name]
            lines.append(
                f"| {label} | {name} | "
                f"{m['success_count']}/{m['total']} ({100*m['success_rate']:.2f}%) | "
                f"{m['clean_agreement_count']}/{m['total']} ({100*m['clean_agreement_rate']:.2f}%) | "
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
        for key in ("words_vs_clean", "words_vs_rolled"):
            p = pmap[key]
            lines.append(f"| {label} | {key} | {p['wins']} | {p['losses']} |")

    lines.extend([
        "",
        "## Gate Summary",
        f"- Distinct fits across seeds: `{summary['gates']['distinct_fits_across_seeds']}`",
    ])
    for sr in summary["per_seed"]:
        g = sr["gates"]
        lines.append(
            f"- Seed {sr['seed']}: {'PASS' if g['passed'] else 'FAIL'} "
            f"(split={g['split_ok']}, covered={g['all_words_covered']}, frozen={g['frozen_ok']}, "
            f"oracle={g['oracle_perfect']}, rev_identical={g['reverse_identical']}, "
            f"clean>=90={g['clean_ge_90']}, words>=90={g['words_ge_90']}, "
            f"retains>=95%={g['words_retains_95']}, beat_rolled>=30pp={g['words_beats_rolled_30pp']}, "
            f"novel>=350={g['novel_count_ge_350']}, novel_words>=90={g['novel_words_ge_90']})"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="J192 learned word embeddings driving a frozen planner")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write word-transfer.json and word-transfer.md",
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
    (out_dir / "word-transfer.json").write_text(
        json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n"
    )
    (out_dir / "word-transfer.md").write_text(render_markdown(payload, summary))


if __name__ == "__main__":
    main()

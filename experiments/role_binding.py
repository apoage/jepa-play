"""J195: Can training pairs identify which role marker binds a shared value?

Roadmap 04. Extends J192 by using an identical value vocabulary ``v000..v255``
for both axes plus a nuisance filler marker ``zup``. Learns a small discrete
circular-offset binding rule (offset -1 vs +1) using training reconstruction MSE
alone, then evaluates on fresh seeds (214, 215, 216) with a withheld clause
order ``("dax", "zup", "wug")``.

Disclosures:
- Supplied token classes (markers ``dax``, ``wug``, known nuisance ``zup``,
  and shared value tokens ``v000..v255``).
- Explicit two-hypothesis local circular offset class (-1 or +1).
- Paired clean training states supervise the ridge embedding fits.
- Exhaustive search enumerates all 16 supplied action strings.
- No autonomous parsing, general syntax, or natural language claim.

Usage:
    XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 orch-res run gpu -- \\
        .venv/bin/python -m experiments.role_binding \\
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

EXPERIMENT_NAME = "J195-role-binding"
SEEDS = (214, 215, 216)
ARM = j185.ARM_GAIN if hasattr(j185, "ARM_GAIN") else "gain"

N_BINS = j191.PRIMARY_BINS  # 256
ROLE_MARKERS = ("dax", "wug")
NUISANCE_MARKER = "zup"
ALL_MARKERS = ("dax", "wug", "zup")
EXPECTED_ROLE_KEYS = len(ROLE_MARKERS) * N_BINS  # 512
CANDIDATE_OFFSETS = (-1, 1)

STATE_DIM = j171.STATE_DIM  # 64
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

PRIMARY_ORDER = ("dax", "zup", "wug")
REORDERED_ORDER = ("wug", "dax", "zup")
TRAIN_FOUR_ORDERS = (
    ("dax", "wug"),
    ("wug", "dax"),
)
TRAIN_SIX_ORDERS = (
    ("dax", "wug", "zup"),
    ("wug", "dax", "zup"),
    ("wug", "zup", "dax"),
    ("zup", "dax", "wug"),
    ("zup", "wug", "dax"),
)

EVAL_ARMS = (
    "selected_primary",
    "selected_reordered",
    "selected_redrawn",
    "opposite_primary",
    "bag_primary",
    "swapped_goal_primary",
)
CONTROL_ARMS = (
    "opposite_primary",
    "bag_primary",
    "swapped_goal_primary",
)
METHODS = (*EVAL_ARMS, "oracle")

MIN_PRIMARY_SUCCESS = 0.90
MIN_CONTROL_MARGIN = 0.20

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = ROOT / "notes" / "results"


# --- Rendering (test/data generator side only; never passed to encoder/fitter) ---


def format_value_token(bin_idx: int) -> str:
    """Format a shared value token ``vNNN``."""
    return f"v{int(bin_idx):03d}"


def render_clause(marker: str, value_tok: str, marker_first: bool) -> tuple[str, str]:
    """Render one marker/value clause in renderer direction."""
    return (marker, value_tok) if marker_first else (value_tok, marker)


def render_state_string(
    bx: int,
    by: int,
    order: tuple[str, ...],
    marker_first: bool,
    filler_bin: int | None = None,
) -> str:
    """Render a circular 4-token or 6-token state string."""
    values: dict[str, str] = {
        "dax": format_value_token(bx),
        "wug": format_value_token(by),
    }
    if NUISANCE_MARKER in order:
        if filler_bin is None:
            raise ValueError("filler_bin required when zup clause is present")
        values[NUISANCE_MARKER] = format_value_token(filler_bin)
    tokens: list[str] = []
    for marker in order:
        tok_a, tok_b = render_clause(marker, values[marker], marker_first)
        tokens.extend((tok_a, tok_b))
    return " ".join(tokens)


def swap_role_markers(desc: str) -> str:
    """Exchange role markers ``dax`` and ``wug`` in place, leaving values and ``zup`` intact."""
    out: list[str] = []
    for tok in desc.split():
        if tok == "dax":
            out.append("wug")
        elif tok == "wug":
            out.append("dax")
        else:
            out.append(tok)
    return " ".join(out)


def truth_offset_for_seed(seed: int) -> int:
    """Even seeds render marker before value (+1); odd seeds value before marker (-1)."""
    return 1 if (seed % 2 == 0) else -1


# --- Candidate binding encoders and ridge fitters (no seed / no direction / no parsing) ---


def extract_role_value_pairs(desc: str, offset: int) -> list[tuple[str, str]]:
    """Extract compound ``(marker, value)`` pairs at circular ``offset`` (-1 or +1).

    Always ignores ``zup`` and its adjacent value.
    """
    if offset not in CANDIDATE_OFFSETS:
        raise ValueError(f"unsupported offset: {offset}")
    toks = desc.split()
    n = len(toks)
    if n not in (4, 6):
        raise ValueError(f"expected 4 or 6 tokens, got {n}: {desc!r}")
    pairs: list[tuple[str, str]] = []
    for i, tok in enumerate(toks):
        if tok in ROLE_MARKERS:
            val_tok = toks[(i + offset) % n]
            pairs.append((tok, val_tok))
    return pairs


def build_role_two_hot(
    descriptions: list[str],
    offset: int,
    vocab: dict[tuple[str, str], int] | None = None,
) -> tuple[np.ndarray, dict[tuple[str, str], int]]:
    """Build a float64 two-hot design matrix of compound ``(marker, value)`` identities."""
    if vocab is None:
        vocab_map: dict[tuple[str, str], int] = {}
        for desc in descriptions:
            for pair in extract_role_value_pairs(desc, offset):
                if pair not in vocab_map:
                    vocab_map[pair] = len(vocab_map)
    else:
        vocab_map = dict(vocab)

    n_rows = len(descriptions)
    n_cols = len(vocab_map)
    x_mat = np.zeros((n_rows, n_cols), dtype=np.float64)
    for i, desc in enumerate(descriptions):
        for pair in extract_role_value_pairs(desc, offset):
            idx = vocab_map.get(pair)
            if idx is not None:
                x_mat[i, idx] += 1.0
    return x_mat, vocab_map


def build_bag_value_counts(
    descriptions: list[str],
    vocab: dict[str, int] | None = None,
) -> tuple[np.ndarray, dict[str, int]]:
    """Build a float64 bag-of-values count matrix ignoring all markers and order."""
    def _value_tokens(desc: str) -> list[str]:
        return [tok for tok in desc.split() if tok not in ALL_MARKERS]

    if vocab is None:
        vocab_map: dict[str, int] = {}
        for desc in descriptions:
            for tok in _value_tokens(desc):
                if tok not in vocab_map:
                    vocab_map[tok] = len(vocab_map)
    else:
        vocab_map = dict(vocab)

    n_rows = len(descriptions)
    n_cols = len(vocab_map)
    x_mat = np.zeros((n_rows, n_cols), dtype=np.float64)
    for i, desc in enumerate(descriptions):
        for tok in _value_tokens(desc):
            idx = vocab_map.get(tok)
            if idx is not None:
                x_mat[i, idx] += 1.0
    return x_mat, vocab_map


def _fit_ridge(
    x_mat: np.ndarray,
    train_z: np.ndarray,
    ridge_lambda: float = RIDGE_LAMBDA,
) -> tuple[np.ndarray, float, str]:
    """Solve ``(X.T @ X + ridge_lambda * I) W = X.T @ Z`` in float64 and return (W, train_mse, fp)."""
    z = np.asarray(train_z, dtype=np.float64)
    if z.ndim != 2 or z.shape[0] != x_mat.shape[0] or z.shape[1] != STATE_DIM:
        raise ValueError(f"incompatible train_z shape {z.shape} for design {x_mat.shape}")
    if not np.all(np.isfinite(z)):
        raise ValueError("nonfinite train_z in ridge fit")
    v_size = x_mat.shape[1]
    if v_size == 0:
        raise ValueError("empty vocabulary in ridge fit")
    lhs = x_mat.T @ x_mat + float(ridge_lambda) * np.eye(v_size, dtype=np.float64)
    rhs = x_mat.T @ z
    w_mat = np.linalg.solve(lhs, rhs)
    if not np.all(np.isfinite(w_mat)):
        raise ValueError("nonfinite embedding matrix W")
    pred = x_mat @ w_mat
    train_mse = float(np.mean((pred - z) ** 2))
    if not np.isfinite(train_mse):
        raise ValueError("nonfinite training MSE")
    w_fp = hashlib.sha256(np.ascontiguousarray(w_mat, dtype=np.float64).tobytes()).hexdigest()
    return w_mat, train_mse, w_fp


def fit_offset_candidates(
    train_descs: list[str],
    train_z: np.ndarray,
    ridge_lambda: float = RIDGE_LAMBDA,
) -> dict[str, Any]:
    """Fit both circular-offset candidates (-1, +1) on training rows alone.

    Selects the offset with lower training reconstruction MSE; ties choose -1.
    """
    fits: dict[int, dict[str, Any]] = {}
    for offset in CANDIDATE_OFFSETS:
        x_mat, vocab = build_role_two_hot(train_descs, offset, vocab=None)
        w_mat, train_mse, w_fp = _fit_ridge(x_mat, train_z, ridge_lambda=ridge_lambda)
        fits[offset] = {
            "offset": offset,
            "w_mat": w_mat,
            "vocab": vocab,
            "vocab_size": len(vocab),
            "embed_param_count": int(len(vocab) * STATE_DIM),
            "train_mse": train_mse,
            "embedding_fingerprint": w_fp,
        }

    # Ties choose -1
    if fits[-1]["train_mse"] <= fits[1]["train_mse"]:
        chosen_offset = -1
        opposite_offset = 1
    else:
        chosen_offset = 1
        opposite_offset = -1

    return {
        "fits": fits,
        "chosen_offset": chosen_offset,
        "opposite_offset": opposite_offset,
    }


def fit_bag_baseline(
    train_descs: list[str],
    train_z: np.ndarray,
    ridge_lambda: float = RIDGE_LAMBDA,
) -> dict[str, Any]:
    """Fit bag-of-values ridge baseline ignoring markers and order, including filler."""
    x_mat, vocab = build_bag_value_counts(train_descs, vocab=None)
    w_mat, train_mse, w_fp = _fit_ridge(x_mat, train_z, ridge_lambda=ridge_lambda)
    return {
        "w_mat": w_mat,
        "vocab": vocab,
        "vocab_size": len(vocab),
        "embed_param_count": int(len(vocab) * STATE_DIM),
        "train_mse": train_mse,
        "embedding_fingerprint": w_fp,
    }


def encode_role_descriptions(
    descriptions: list[str],
    offset: int,
    w_mat: np.ndarray,
    vocab: dict[tuple[str, str], int],
) -> tuple[np.ndarray, int]:
    """Encode strings by summing compound ``(marker, value)`` rows at ``offset``."""
    out = np.zeros((len(descriptions), STATE_DIM), dtype=np.float64)
    missing = 0
    for i, desc in enumerate(descriptions):
        for pair in extract_role_value_pairs(desc, offset):
            idx = vocab.get(pair)
            if idx is None:
                missing += 1
            else:
                out[i] += w_mat[idx]
    encoded = out.astype(np.float32)
    if not np.all(np.isfinite(encoded)):
        raise ValueError("nonfinite role-encoded descriptions")
    return encoded, missing


def encode_bag_descriptions(
    descriptions: list[str],
    w_mat: np.ndarray,
    vocab: dict[str, int],
) -> tuple[np.ndarray, int]:
    """Encode strings by summing value token rows (ignoring markers and order, including filler)."""
    out = np.zeros((len(descriptions), STATE_DIM), dtype=np.float64)
    missing = 0
    for i, desc in enumerate(descriptions):
        for tok in desc.split():
            if tok in ALL_MARKERS:
                continue
            idx = vocab.get(tok)
            if idx is None:
                missing += 1
            else:
                out[i] += w_mat[idx]
    encoded = out.astype(np.float32)
    if not np.all(np.isfinite(encoded)):
        raise ValueError("nonfinite bag-encoded descriptions")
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
    """Run one frozen clean planner and role-binding evaluation for one seed."""
    # Exact J192 / J195 RNG offsets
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

    q = j171.make_projection(q_rng, STATE_DIM)
    marker_first = seed % 2 == 0
    truth_offset = truth_offset_for_seed(seed)

    # Training data (exact J185 / J192 generation)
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

    # Render training strings: 6 tokens on even flattened rows, 4 on odd; hold out PRIMARY_ORDER
    tr_xs_flat = tr_xs.reshape(-1)
    tr_ys_flat = tr_ys.reshape(-1)
    tr_z_flat = tr_z_traj.reshape(-1, STATE_DIM)
    tr_bx = np.asarray(j191.angle_to_bin(tr_xs_flat, N_BINS), dtype=np.int64)
    tr_by = np.asarray(j191.angle_to_bin(tr_ys_flat, N_BINS), dtype=np.int64)
    tr_fillers = tr_filler_rng.integers(0, N_BINS, size=TRAIN_FRAMES_TOTAL)

    tr_descs: list[str] = []
    train_six_order_counts: dict[str, int] = {",".join(o): 0 for o in TRAIN_SIX_ORDERS}
    held_out_seen_in_train = 0
    for i in range(TRAIN_FRAMES_TOTAL):
        if i % 2 == 0:
            ord_idx = int(perm_rng.integers(0, len(TRAIN_SIX_ORDERS)))
            order = TRAIN_SIX_ORDERS[ord_idx]
            if order == PRIMARY_ORDER:
                held_out_seen_in_train += 1
            train_six_order_counts[",".join(order)] += 1
            tr_descs.append(
                render_state_string(int(tr_bx[i]), int(tr_by[i]), order, marker_first, int(tr_fillers[i]))
            )
        else:
            ord_idx = int(perm_rng.integers(0, len(TRAIN_FOUR_ORDERS)))
            order = TRAIN_FOUR_ORDERS[ord_idx]
            tr_descs.append(
                render_state_string(int(tr_bx[i]), int(tr_by[i]), order, marker_first, None)
            )

    # Test data (exact J185 / J192 generation)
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

    # Render test 6-token strings on all surfaces
    te_sx = np.asarray(j191.angle_to_bin(te_x0, N_BINS), dtype=np.int64)
    te_sy = np.asarray(j191.angle_to_bin(te_y0, N_BINS), dtype=np.int64)
    te_gxb = np.asarray(j191.angle_to_bin(te_gx, N_BINS), dtype=np.int64)
    te_gyb = np.asarray(j191.angle_to_bin(te_gy, N_BINS), dtype=np.int64)

    sf_1 = te_start_filler_rng.integers(0, N_BINS, size=TEST_TOTAL)
    gf_1 = te_goal_filler_rng.integers(0, N_BINS, size=TEST_TOTAL)
    sf_2 = te_start_redraw_rng.integers(0, N_BINS, size=TEST_TOTAL)
    gf_2 = te_goal_redraw_rng.integers(0, N_BINS, size=TEST_TOTAL)

    s_primary = [
        render_state_string(int(te_sx[i]), int(te_sy[i]), PRIMARY_ORDER, marker_first, int(sf_1[i]))
        for i in range(TEST_TOTAL)
    ]
    g_primary = [
        render_state_string(int(te_gxb[i]), int(te_gyb[i]), PRIMARY_ORDER, marker_first, int(gf_1[i]))
        for i in range(TEST_TOTAL)
    ]
    s_reordered = [
        render_state_string(int(te_sx[i]), int(te_sy[i]), REORDERED_ORDER, marker_first, int(sf_1[i]))
        for i in range(TEST_TOTAL)
    ]
    g_reordered = [
        render_state_string(int(te_gxb[i]), int(te_gyb[i]), REORDERED_ORDER, marker_first, int(gf_1[i]))
        for i in range(TEST_TOTAL)
    ]
    s_redrawn = [
        render_state_string(int(te_sx[i]), int(te_sy[i]), PRIMARY_ORDER, marker_first, int(sf_2[i]))
        for i in range(TEST_TOTAL)
    ]
    g_redrawn = [
        render_state_string(int(te_gxb[i]), int(te_gyb[i]), PRIMARY_ORDER, marker_first, int(gf_2[i]))
        for i in range(TEST_TOTAL)
    ]
    g_swapped = [swap_role_markers(d) for d in g_primary]

    # Fit candidate role-binding rules and bag baseline strictly on training data
    cand = fit_offset_candidates(tr_descs, tr_z_flat, ridge_lambda=RIDGE_LAMBDA)
    chosen_offset = int(cand["chosen_offset"])
    opposite_offset = int(cand["opposite_offset"])
    chosen_fit = cand["fits"][chosen_offset]
    opposite_fit = cand["fits"][opposite_offset]
    bag_fit = fit_bag_baseline(tr_descs, tr_z_flat, ridge_lambda=RIDGE_LAMBDA)

    # Encode all word-only arms
    enc_s_pri, m_sp = encode_role_descriptions(s_primary, chosen_offset, chosen_fit["w_mat"], chosen_fit["vocab"])
    enc_g_pri, m_gp = encode_role_descriptions(g_primary, chosen_offset, chosen_fit["w_mat"], chosen_fit["vocab"])
    enc_s_reo, m_sr = encode_role_descriptions(s_reordered, chosen_offset, chosen_fit["w_mat"], chosen_fit["vocab"])
    enc_g_reo, m_gr = encode_role_descriptions(g_reordered, chosen_offset, chosen_fit["w_mat"], chosen_fit["vocab"])
    enc_s_red, m_sd = encode_role_descriptions(s_redrawn, chosen_offset, chosen_fit["w_mat"], chosen_fit["vocab"])
    enc_g_red, m_gd = encode_role_descriptions(g_redrawn, chosen_offset, chosen_fit["w_mat"], chosen_fit["vocab"])
    enc_s_opp, m_so = encode_role_descriptions(s_primary, opposite_offset, opposite_fit["w_mat"], opposite_fit["vocab"])
    enc_g_opp, m_go = encode_role_descriptions(g_primary, opposite_offset, opposite_fit["w_mat"], opposite_fit["vocab"])
    enc_s_bag, m_sb = encode_bag_descriptions(s_primary, bag_fit["w_mat"], bag_fit["vocab"])
    enc_g_bag, m_gb = encode_bag_descriptions(g_primary, bag_fit["w_mat"], bag_fit["vocab"])
    enc_g_swp, m_gs = encode_role_descriptions(g_swapped, chosen_offset, chosen_fit["w_mat"], chosen_fit["vocab"])

    missing_selected = int(m_sp + m_gp + m_sr + m_gr + m_sd + m_gd + m_gs)
    missing_opposite = int(m_so + m_go)
    missing_bag = int(m_sb + m_gb)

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

    # Evaluate frozen planner on all word-only arms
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
        pred_sq_by_arm[arm_name] = _predict_arm_sq_dists(
            clean_model, clean_v, s_enc, g_enc, f"seed {seed} {arm_name}"
        )
        arm_fingerprints[arm_name] = j183.predictor_and_action_fingerprint(clean_model, clean_v)

    if any(fp != clean_fp for fp in arm_fingerprints.values()):
        raise ValueError(f"seed {seed}: frozen planner fingerprint changed across arms")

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
        "expected_role_keys": EXPECTED_ROLE_KEYS,
        "chosen_embed_param_count": int(chosen_fit["embed_param_count"]),
        "opposite_embed_param_count": int(opposite_fit["embed_param_count"]),
        "bag_embed_param_count": int(bag_fit["embed_param_count"]),
        "chosen_embedding_fingerprint": chosen_fit["embedding_fingerprint"],
        "opposite_embedding_fingerprint": opposite_fit["embedding_fingerprint"],
        "bag_embedding_fingerprint": bag_fit["embedding_fingerprint"],
        "missing_selected_tokens": missing_selected,
        "missing_opposite_tokens": missing_opposite,
        "missing_bag_tokens": missing_bag,
        "all_role_keys_covered": bool(chosen_fit["vocab_size"] == EXPECTED_ROLE_KEYS and missing_selected == 0),
        "held_out_order_seen_in_train": int(held_out_seen_in_train),
        "train_six_order_counts": train_six_order_counts,
    }

    return {
        "seed": seed,
        "train_sequences": TRAIN_SEQUENCES,
        "train_plan_counts": [int(np.sum(tr_plan_ids == p)) for p in range(NUM_PLANS)],
        "split_check": split_check,
        "binding": binding_diagnostics,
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
            for name in EVAL_ARMS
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
    if type(seed) is not int:
        raise ValueError(f"invalid seed: {seed!r}")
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

    b = rec.get("binding", {})
    if b.get("truth_offset") not in CANDIDATE_OFFSETS:
        raise ValueError(f"seed {seed}: bad truth_offset")
    if b.get("chosen_offset") not in CANDIDATE_OFFSETS:
        raise ValueError(f"seed {seed}: bad chosen_offset")
    if b.get("opposite_offset") != -b.get("chosen_offset"):
        raise ValueError(f"seed {seed}: inconsistent opposite_offset")
    if b.get("offset_correct") is not (b.get("chosen_offset") == b.get("truth_offset")):
        raise ValueError(f"seed {seed}: inconsistent offset_correct")
    for mk in ("train_mse_offset_minus1", "train_mse_offset_plus1", "train_mse_bag"):
        if not _is_finite_number(b.get(mk)) or b[mk] < 0:
            raise ValueError(f"seed {seed}: invalid {mk}")
    if b["truth_offset"] != truth_offset_for_seed(seed):
        raise ValueError("incorrect renderer truth")
    minus, plus = b["train_mse_offset_minus1"], b["train_mse_offset_plus1"]
    # Rounded MSE values may coincide even when the underlying values differ.
    if minus != plus and b["chosen_offset"] != (-1 if minus < plus else 1):
        raise ValueError("chosen offset contradicts training errors")
    counts = b.get("train_six_order_counts", {})
    if (set(counts) != {",".join(o) for o in TRAIN_SIX_ORDERS}
            or any(type(v) is not int or v < 0 for v in counts.values())
            or sum(counts.values()) != TRAIN_FRAMES_TOTAL // 2):
        raise ValueError("invalid training order counts")
    if b.get("expected_role_keys") != EXPECTED_ROLE_KEYS:
        raise ValueError(f"seed {seed}: bad expected_role_keys")
    cvs = b.get("chosen_vocab_size")
    if type(cvs) is not int or cvs < 0 or cvs > EXPECTED_ROLE_KEYS:
        raise ValueError(f"seed {seed}: bad chosen_vocab_size")
    mst = b.get("missing_selected_tokens")
    if type(mst) is not int or mst < 0:
        raise ValueError(f"seed {seed}: bad missing_selected_tokens")
    if b.get("all_role_keys_covered") is not (cvs == EXPECTED_ROLE_KEYS and mst == 0):
        raise ValueError(f"seed {seed}: inconsistent all_role_keys_covered")
    if b.get("chosen_embed_param_count") != cvs * STATE_DIM:
        raise ValueError(f"seed {seed}: bad chosen_embed_param_count")
    # Each control encodes two descriptions per query. The selected rule
    # encodes three pairs plus one swapped goal.
    if mst > 14 * TEST_TOTAL:
        raise ValueError("invalid missing_selected_tokens")
    for control, capacity, tokens in (("opposite", EXPECTED_ROLE_KEYS, 4), ("bag", N_BINS, 6)):
        size = b.get(f"{control}_vocab_size")
        missing = b.get(f"missing_{control}_tokens")
        params = b.get(f"{control}_embed_param_count")
        if type(size) is not int or not 1 <= size <= capacity:
            raise ValueError(f"invalid {control}_vocab_size")
        if type(missing) is not int or not 0 <= missing <= tokens * TEST_TOTAL:
            raise ValueError(f"invalid missing_{control}_tokens")
        if size == capacity and missing:
            raise ValueError(f"inconsistent missing_{control}_tokens")
        if type(params) is not int or params != size * STATE_DIM:
            raise ValueError(f"invalid {control}_embed_param_count")
    for fpk in ("chosen_embedding_fingerprint", "opposite_embedding_fingerprint", "bag_embedding_fingerprint"):
        _check_fingerprint(b.get(fpk), f"seed {seed} {fpk}")
    if b.get("held_out_order_seen_in_train") != 0:
        raise ValueError(f"seed {seed}: held-out order leaked into training")

    planner = rec.get("planner", {})
    if planner.get("trainable_param_count") != TRAINABLE_PARAM_COUNT:
        raise ValueError(f"seed {seed}: bad trainable_param_count")
    _check_fingerprint(planner.get("init_fingerprint"), f"seed {seed} init_fingerprint")
    _check_fingerprint(planner.get("final_fingerprint"), f"seed {seed} final_fingerprint")
    afp = planner.get("arm_fingerprints", {})
    if set(afp.keys()) != set(EVAL_ARMS):
        raise ValueError(f"seed {seed}: incomplete arm_fingerprints")
    for name in EVAL_ARMS:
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
    if set(pd_map.keys()) != set(EVAL_ARMS):
        raise ValueError(f"seed {seed}: incomplete pred_sq_dists")
    for name in EVAL_ARMS:
        mat = np.asarray(pd_map.get(name, []), dtype=np.float64)
        if mat.shape != (TEST_TOTAL, NUM_PLANS) or not np.all(np.isfinite(mat)) or np.any(mat < 0):
            raise ValueError(f"seed {seed}: bad pred_sq_dists[{name}]")


def _choose_with_tie_order(
    sq_dists: np.ndarray,
    candidate_order: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (chosen_plan_ids, is_tie) using supplied random tie order."""
    n = sq_dists.shape[0]
    choices = np.empty(n, dtype=np.int32)
    ties = np.zeros(n, dtype=bool)
    for i in range(n):
        order = candidate_order[i]
        vals = sq_dists[i, order]
        min_val = np.min(vals)
        is_min = vals == min_val
        ties[i] = bool(np.sum(is_min) > 1)
        choices[i] = int(order[int(np.argmax(is_min))])
    return choices, ties


def evaluate_seed_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Validate and replay a single seed record from stored distances."""
    _validate_seed_record(rec)
    true_sq = np.asarray(rec["true_sq_dists"], dtype=np.float64)
    hidden = np.asarray(rec["hidden_plans"], dtype=np.int32)
    co = np.asarray(rec["candidate_order"], dtype=np.int32)
    tol_sq = ENDPOINT_TOL ** 2

    choices: dict[str, np.ndarray] = {}
    ties: dict[str, np.ndarray] = {}
    for name in EVAL_ARMS:
        mat = np.asarray(rec["pred_sq_dists"][name], dtype=np.float64)
        choices[name], ties[name] = _choose_with_tie_order(mat, co)
    choices["oracle"], ties["oracle"] = _choose_with_tie_order(true_sq, co)

    pri_ch = choices["selected_primary"]
    success_map: dict[str, np.ndarray] = {}
    arms_summary: dict[str, Any] = {}
    for name in METHODS:
        ch = choices[name]
        ok = true_sq[np.arange(TEST_TOTAL), ch] <= tol_sq
        success_map[name] = ok
        h1 = int(np.sum(ch == hidden))
        agree = int(np.sum(ch == pri_ch))
        arms_summary[name] = {
            "success_count": int(np.sum(ok)),
            "total": TEST_TOTAL,
            "success_rate": float(np.mean(ok)),
            "hidden_top1_count": h1,
            "hidden_top1_rate": float(h1 / TEST_TOTAL),
            "ties": int(np.sum(ties[name])),
            "primary_agreement_count": agree,
            "primary_agreement_rate": float(agree / TEST_TOTAL),
        }

    pri_ok = success_map["selected_primary"]
    paired = {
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
        "oracle_perfect": bool(ora_rate == 1.0),
        "offset_matches_truth": bool(b["offset_correct"]),
        "primary_ge_90": bool(pri_rate >= MIN_PRIMARY_SUCCESS),
        "reordered_identical": bool(reo_agree == TEST_TOTAL),
        "redrawn_identical": bool(red_agree == TEST_TOTAL),
        "margins_ge_20_pts": bool(all(m >= MIN_CONTROL_MARGIN for m in margins.values())),
    }

    return {
        "seed": rec["seed"],
        "arms": arms_summary,
        "paired_vs_controls": paired,
        "margins_vs_controls": margins,
        "gates": gates,
        "passed": bool(all(gates.values())),
    }


def protocol_config() -> dict[str, Any]:
    return {
        "seeds": list(SEEDS),
        "arm": ARM,
        "n_bins": N_BINS,
        "state_dim": STATE_DIM,
        "ridge_lambda": RIDGE_LAMBDA,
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
        "trainable_param_count": TRAINABLE_PARAM_COUNT,
        "test_total": TEST_TOTAL,
        "test_per_plan": TEST_PER_PLAN,
        "primary_order": list(PRIMARY_ORDER),
        "reordered_order": list(REORDERED_ORDER),
        "min_primary_success": MIN_PRIMARY_SUCCESS,
        "min_control_margin": MIN_CONTROL_MARGIN,
    }


def evaluate_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate and replay an entire multi-seed J195 payload."""
    if payload.get("experiment") != EXPERIMENT_NAME:
        raise ValueError(f"bad experiment name: {payload.get('experiment')!r}")
    seeds_data = payload.get("seeds", [])
    if not isinstance(seeds_data, list) or len(seeds_data) == 0:
        raise ValueError("payload missing seeds list")
    seen_seeds = [r.get("seed") for r in seeds_data]
    if len(set(seen_seeds)) != len(seen_seeds):
        raise ValueError("duplicate seeds in payload")

    if seen_seeds != list(SEEDS) or payload.get("config") != protocol_config():
        raise ValueError("wrong seeds or config")
    per_seed = [evaluate_seed_record(rec) for rec in seeds_data]
    fps = [rec["planner"]["final_fingerprint"] for rec in seeds_data]
    distinct_planners = len(set(fps)) == len(fps)

    # Reject inconsistent stored summary if present
    stored_summary = payload.get("summary")
    computed_all_passed = bool(distinct_planners and all(s["passed"] for s in per_seed))
    if stored_summary is not None:
        if stored_summary.get("passed") is not computed_all_passed:
            raise ValueError("inconsistent summary.passed")
        if stored_summary.get("distinct_planners") is not distinct_planners:
            raise ValueError("inconsistent summary.distinct_planners")
        if stored_summary.get("per_seed") != per_seed:
            raise ValueError("inconsistent summary.per_seed")

    return {
        "per_seed": per_seed,
        "distinct_planners": distinct_planners,
        "passed": computed_all_passed,
    }


def _build_markdown(payload: dict[str, Any], replay: dict[str, Any]) -> str:
    lines = [
        f"# {EXPERIMENT_NAME}",
        "",
        f"Status: **{'PASS' if replay['passed'] else 'FAIL'}**",
        f"Seeds: {list(SEEDS)} | Distinct frozen planners: {replay['distinct_planners']}",
        "",
        "## Per-seed binding & planning",
        "",
        "| Seed | Truth | Chosen | MSE(-1) | MSE(+1) | MSE(bag) | Keys | Primary | Reord Agree | Redraw Agree | Opp Ctrl | Bag Ctrl | Swp Goal | Oracle | Pass |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for rec, ev in zip(payload["seeds"], replay["per_seed"]):
        b = rec["binding"]
        a = ev["arms"]
        lines.append(
            f"| {rec['seed']} | {b['truth_offset']:+d} | {b['chosen_offset']:+d} "
            f"| {b['train_mse_offset_minus1']:.6f} | {b['train_mse_offset_plus1']:.6f} | {b['train_mse_bag']:.6f} "
            f"| {b['chosen_vocab_size']}/{b['expected_role_keys']} "
            f"| {100*a['selected_primary']['success_rate']:.1f}% "
            f"| {a['selected_reordered']['primary_agreement_count']}/{TEST_TOTAL} "
            f"| {a['selected_redrawn']['primary_agreement_count']}/{TEST_TOTAL} "
            f"| {100*a['opposite_primary']['success_rate']:.1f}% "
            f"| {100*a['bag_primary']['success_rate']:.1f}% "
            f"| {100*a['swapped_goal_primary']['success_rate']:.1f}% "
            f"| {100*a['oracle']['success_rate']:.1f}% "
            f"| {'PASS' if ev['passed'] else 'FAIL'} |"
        )
    lines.extend([
        "",
        "## Disclosures",
        "- Token classes (`dax`, `wug`, nuisance `zup`, and shared `v000..v255`) are supplied.",
        "- Binding hypothesis class is restricted to two local circular offsets (`-1` vs `+1`).",
        "- Ridge fits use paired clean training states and ignore `zup`.",
        "- Planning uses exhaustive search over all 16 supplied 4-step action strings.",
        "- No autonomous parsing or general syntax claim.",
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
    replay = evaluate_payload(payload)
    payload["summary"] = {
        "distinct_planners": replay["distinct_planners"],
        "passed": replay["passed"],
        "per_seed": replay["per_seed"],
    }
    # Verify self-consistency with summary attached
    evaluate_payload(payload)

    json_path = out_dir / "role-binding.json"
    md_path = out_dir / "role-binding.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_path.write_text(_build_markdown(payload, replay), encoding="utf-8")

    print(f"{EXPERIMENT_NAME}: {'PASS' if replay['passed'] else 'FAIL'} -> {json_path}")
    for ev in replay["per_seed"]:
        a = ev["arms"]
        print(
            f"  seed={ev['seed']} pass={ev['passed']} "
            f"pri={100*a['selected_primary']['success_rate']:.1f}% "
            f"opp={100*a['opposite_primary']['success_rate']:.1f}% "
            f"bag={100*a['bag_primary']['success_rate']:.1f}% "
            f"swp={100*a['swapped_goal_primary']['success_rate']:.1f}% "
            f"ora={100*a['oracle']['success_rate']:.1f}%"
        )


if __name__ == "__main__":
    main()

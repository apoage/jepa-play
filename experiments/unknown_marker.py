"""J201: Can paired training recover which marker to ignore?

Roadmap 04. Extends J199 by removing the supplied nuisance-marker hint: all
three markers ``("dax", "wug", "zup")`` appear equally often in every 6-token
training frame, with the renderer-only ``(x, y, filler)`` assignment permuted
across fresh seeds (220, 221, 222).

The fitter enumerates all 6 candidate rules ``(dropped_marker, offset)`` with
``dropped_marker in ("dax", "wug", "zup")`` and circular ``offset in (-1, 1)``,
fits ridge (lambda=0.001) on two-hot ``(retained_marker, adjacent_token)``
features from paired clean training frames alone, and selects the lowest
training MSE (ties broken lexicographically by dropped marker, then -1).

Disclosures:
- Supplied assumption: exactly one of the three markers is irrelevant.
- Supplied token classes: sorted marker names ``("dax", "wug", "zup")`` and
  shared value tokens ``v000..v255``.
- No marker-order holdout claim: training and test draw uniformly over all 6
  marker-name permutations.
- No inference of the number of roles or general syntax claim.
- Exhaustive planning over all 16 supplied 4-step action strings.

Usage:
    XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 orch-res run gpu -- \\
        .venv/bin/python -m experiments.unknown_marker \\
        [--output-dir notes/results]
"""
from __future__ import annotations

import argparse
import itertools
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

EXPERIMENT_NAME = "J201-unknown-marker"
SEEDS = (220, 221, 222)
ARM = j195.ARM

MARKERS = ("dax", "wug", "zup")  # fixed lexicographic list
ALL_ORDERS: tuple[tuple[str, str, str], ...] = tuple(itertools.permutations(MARKERS))
CANDIDATE_OFFSETS = (-1, 1)
CANDIDATE_RULES: tuple[tuple[str, int], ...] = tuple(
    (m, off) for m in MARKERS for off in CANDIDATE_OFFSETS
)

# Renderer-only (x, y, filler) assignments by seed; never passed to fitter.
SEED_ROLE_ASSIGNMENTS: dict[int, tuple[str, str, str]] = {
    220: ("wug", "zup", "dax"),
    221: ("zup", "dax", "wug"),
    222: ("dax", "wug", "zup"),
}

AVG_START_STEP = j198.AVG_START_STEP  # 1800
AVG_END_STEP = j198.AVG_END_STEP      # 2000
AVG_COUNT = j198.AVG_COUNT            # 200

MIN_NOVEL_COUNT = 350
MIN_NOVEL_SUCCESS = 0.90

EVAL_ARMS = (
    "selected_primary",
    "selected_reordered",
    "selected_redrawn",
    "alt_drop_first",
    "alt_drop_second",
    "swapped_goal_primary",
)
ALT_DROP_ARMS = ("alt_drop_first", "alt_drop_second")
CONTROL_ARMS = ("alt_drop_first", "alt_drop_second", "swapped_goal_primary")
METHODS = (*EVAL_ARMS, "oracle")

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = ROOT / "notes" / "results"


def protocol_config() -> dict[str, Any]:
    return {
        "seeds": list(SEEDS),
        "arm": ARM,
        "markers": list(MARKERS),
        "supplied_assumption": "exactly_one_irrelevant_marker",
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
        "expected_role_keys": j195.EXPECTED_ROLE_KEYS,
        "min_primary_success": j195.MIN_PRIMARY_SUCCESS,
        "min_novel_success": MIN_NOVEL_SUCCESS,
        "min_novel_count": MIN_NOVEL_COUNT,
        "min_control_margin": j195.MIN_CONTROL_MARGIN,
        "seed_role_assignments_renderer_only": {
            str(s): list(v) for s, v in SEED_ROLE_ASSIGNMENTS.items()
        },
    }


# --- Renderer (never passed to fitter) ---


def render_six_token_state(
    bx: int,
    by: int,
    filler_bin: int,
    order: tuple[str, str, str],
    assignment: tuple[str, str, str],
    marker_first: bool,
) -> str:
    """Render a 6-token state string with given (x, y, filler) marker assignment."""
    x_marker, y_marker, filler_marker = assignment
    values = {
        x_marker: j195.format_value_token(bx),
        y_marker: j195.format_value_token(by),
        filler_marker: j195.format_value_token(filler_bin),
    }
    tokens: list[str] = []
    for marker in order:
        tok_a, tok_b = j195.render_clause(marker, values[marker], marker_first)
        tokens.extend((tok_a, tok_b))
    return " ".join(tokens)


def swap_two_markers(desc: str, marker_a: str, marker_b: str) -> str:
    """Swap only the two specified markers in place, leaving values and third marker intact."""
    out: list[str] = []
    for tok in desc.split():
        if tok == marker_a:
            out.append(marker_b)
        elif tok == marker_b:
            out.append(marker_a)
        else:
            out.append(tok)
    return " ".join(out)


def truth_offset_for_seed(seed: int) -> int:
    return 1 if (seed % 2 == 0) else -1


# --- Word-only candidate binding fitter (no seed / offsets / role hints / parsing) ---


def extract_retained_pairs(
    desc: str,
    dropped_marker: str,
    offset: int,
    marker_names: tuple[str, ...],
) -> list[tuple[str, str]]:
    """Extract ``(retained_marker, adjacent_token)`` pairs at circular ``offset``."""
    if dropped_marker not in marker_names:
        raise ValueError(f"unknown dropped_marker: {dropped_marker!r}")
    if offset not in CANDIDATE_OFFSETS:
        raise ValueError(f"unsupported offset: {offset}")
    toks = desc.split()
    n = len(toks)
    if n != 2 * len(marker_names):
        raise ValueError(f"expected {2 * len(marker_names)} tokens, got {n}: {desc!r}")
    retained = {m for m in marker_names if m != dropped_marker}
    pairs: list[tuple[str, str]] = []
    for i, tok in enumerate(toks):
        if tok in retained:
            adj_tok = toks[(i + offset) % n]
            pairs.append((tok, adj_tok))
    return pairs


def build_candidate_two_hot(
    descriptions: list[str],
    dropped_marker: str,
    offset: int,
    marker_names: tuple[str, ...],
    vocab: dict[tuple[str, str], int] | None = None,
) -> tuple[np.ndarray, dict[tuple[str, str], int]]:
    """Build float64 two-hot design matrix for ``(retained_marker, adjacent_token)``."""
    if vocab is None:
        vocab_map: dict[tuple[str, str], int] = {}
        for desc in descriptions:
            for pair in extract_retained_pairs(desc, dropped_marker, offset, marker_names):
                if pair not in vocab_map:
                    vocab_map[pair] = len(vocab_map)
    else:
        vocab_map = dict(vocab)

    n_rows = len(descriptions)
    n_cols = len(vocab_map)
    x_mat = np.zeros((n_rows, n_cols), dtype=np.float64)
    for i, desc in enumerate(descriptions):
        for pair in extract_retained_pairs(desc, dropped_marker, offset, marker_names):
            idx = vocab_map.get(pair)
            if idx is not None:
                x_mat[i, idx] += 1.0
    return x_mat, vocab_map


def encode_candidate_descriptions(
    descriptions: list[str],
    dropped_marker: str,
    offset: int,
    marker_names: tuple[str, ...],
    w_mat: np.ndarray,
    vocab: dict[tuple[str, str], int],
) -> tuple[np.ndarray, int]:
    """Encode strings with a fitted candidate rule. Returns (encoded float32, missing_tokens)."""
    missing = 0
    for desc in descriptions:
        for pair in extract_retained_pairs(desc, dropped_marker, offset, marker_names):
            if pair not in vocab:
                missing += 1
    x_mat, _ = build_candidate_two_hot(descriptions, dropped_marker, offset, marker_names, vocab=vocab)
    enc = (x_mat @ w_mat).astype(np.float32)
    return enc, missing


def fit_all_candidates(
    train_descriptions: list[str],
    train_z: np.ndarray,
    marker_names: tuple[str, ...],
    ridge_lambda: float = j195.RIDGE_LAMBDA,
) -> dict[str, Any]:
    """Fit all ``(dropped_marker, offset)`` candidates from training strings and states alone.

    Selection: lowest train MSE, ties broken lexicographically by dropped_marker then -1.
    """
    sorted_markers = tuple(sorted(marker_names))
    if len(sorted_markers) != 3:
        raise ValueError(f"expected 3 markers, got {sorted_markers!r}")

    fits: dict[tuple[str, int], dict[str, Any]] = {}
    for m in sorted_markers:
        for off in (-1, 1):
            x_mat, vocab = build_candidate_two_hot(train_descriptions, m, off, sorted_markers, vocab=None)
            w_mat, train_mse, fp = j195._fit_ridge(x_mat, train_z, ridge_lambda=ridge_lambda)
            fits[(m, off)] = {
                "dropped_marker": m,
                "offset": int(off),
                "train_mse": float(train_mse),
                "vocab": vocab,
                "vocab_size": len(vocab),
                "embed_param_count": int(len(vocab) * j195.STATE_DIM),
                "embedding_fingerprint": fp,
                "w_mat": w_mat,
            }

    best_key = min(
        fits.keys(),
        key=lambda k: (fits[k]["train_mse"], k[0], k[1]),
    )
    alt_markers = [m for m in sorted_markers if m != best_key[0]]
    alt_keys = [
        min(((m, -1), (m, 1)), key=lambda k: (fits[k]["train_mse"], k[0], k[1]))
        for m in alt_markers
    ]
    return {
        "fits": fits,
        "chosen_key": best_key,
        "alt_keys": alt_keys,
        "sorted_markers": sorted_markers,
    }


def _candidate_key_str(dropped_marker: str, offset: int) -> str:
    return f"{dropped_marker}:{offset:+d}"


def run_seed(seed: int) -> dict[str, Any]:
    """Run one fresh-seed world, word-only candidate selection, J198 tail-averaged planner, and eval."""
    assignment = SEED_ROLE_ASSIGNMENTS[seed]
    x_marker, y_marker, filler_marker = assignment
    marker_first = seed % 2 == 0
    truth_offset = truth_offset_for_seed(seed)

    # Exact J195/J199 RNG offsets: +1,+2,+3,+4,+5,+8 plus +20..+27 for permutations/fillers
    q_rng = np.random.default_rng(seed * 1000 + 1)
    train_rng = np.random.default_rng(seed * 1000 + 2)
    test_rng = np.random.default_rng(seed * 1000 + 3)
    batch_key = jax.random.key(seed * 1000 + 4)
    init_key = jax.random.key(seed * 1000 + 5)
    tie_rng = np.random.default_rng(seed * 1000 + 8)
    tr_perm_rng = np.random.default_rng(seed * 1000 + 20)
    tr_filler_rng = np.random.default_rng(seed * 1000 + 21)
    te_start_filler_rng = np.random.default_rng(seed * 1000 + 22)
    te_goal_filler_rng = np.random.default_rng(seed * 1000 + 23)
    te_start_redraw_rng = np.random.default_rng(seed * 1000 + 24)
    te_goal_redraw_rng = np.random.default_rng(seed * 1000 + 25)
    te_start_perm_rng = np.random.default_rng(seed * 1000 + 26)
    te_goal_perm_rng = np.random.default_rng(seed * 1000 + 27)

    q = j171.make_projection(q_rng, j195.STATE_DIM)

    # Training data (exact J183 dynamics)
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

    # Render all 5120 training frames as 6 tokens with uniform permutations over ALL_ORDERS
    tr_xs_flat = tr_xs.reshape(-1)
    tr_ys_flat = tr_ys.reshape(-1)
    tr_z_flat = tr_z_traj.reshape(-1, j195.STATE_DIM)
    tr_bx = np.asarray(j191.angle_to_bin(tr_xs_flat, j195.N_BINS), dtype=np.int64)
    tr_by = np.asarray(j191.angle_to_bin(tr_ys_flat, j195.N_BINS), dtype=np.int64)
    tr_fillers = tr_filler_rng.integers(0, j195.N_BINS, size=j195.TRAIN_FRAMES_TOTAL)

    tr_order_idxs = tr_perm_rng.integers(0, len(ALL_ORDERS), size=j195.TRAIN_FRAMES_TOTAL)
    tr_descs: list[str] = []
    train_order_counts: dict[str, int] = {",".join(o): 0 for o in ALL_ORDERS}
    for i in range(j195.TRAIN_FRAMES_TOTAL):
        order = ALL_ORDERS[int(tr_order_idxs[i])]
        train_order_counts[",".join(order)] += 1
        tr_descs.append(
            render_six_token_state(
                int(tr_bx[i]), int(tr_by[i]), int(tr_fillers[i]), order, assignment, marker_first
            )
        )

    # Track set of training relevant ordered (xbin, ybin) pairs for novelty mask
    tr_xy_pairs = set(zip(tr_bx.tolist(), tr_by.tolist()))

    # Test data (exact J183 dynamics)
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

    # Render test 6-token strings
    te_sx = np.asarray(j191.angle_to_bin(te_x0, j195.N_BINS), dtype=np.int64)
    te_sy = np.asarray(j191.angle_to_bin(te_y0, j195.N_BINS), dtype=np.int64)
    te_gxb = np.asarray(j191.angle_to_bin(te_gx, j195.N_BINS), dtype=np.int64)
    te_gyb = np.asarray(j191.angle_to_bin(te_gy, j195.N_BINS), dtype=np.int64)

    novel_mask = [
        bool(((int(te_sx[i]), int(te_sy[i])) not in tr_xy_pairs) and ((int(te_gxb[i]), int(te_gyb[i])) not in tr_xy_pairs))
        for i in range(j195.TEST_TOTAL)
    ]

    sf_1 = te_start_filler_rng.integers(0, j195.N_BINS, size=j195.TEST_TOTAL)
    gf_1 = te_goal_filler_rng.integers(0, j195.N_BINS, size=j195.TEST_TOTAL)
    sf_2 = te_start_redraw_rng.integers(0, j195.N_BINS, size=j195.TEST_TOTAL)
    gf_2 = te_goal_redraw_rng.integers(0, j195.N_BINS, size=j195.TEST_TOTAL)
    s_ord_idxs = te_start_perm_rng.integers(0, len(ALL_ORDERS), size=j195.TEST_TOTAL)
    g_ord_idxs = te_goal_perm_rng.integers(0, len(ALL_ORDERS), size=j195.TEST_TOTAL)

    s_primary: list[str] = []
    g_primary: list[str] = []
    s_reordered: list[str] = []
    g_reordered: list[str] = []
    s_redrawn: list[str] = []
    g_redrawn: list[str] = []
    g_swapped: list[str] = []
    for i in range(j195.TEST_TOTAL):
        s_ord = ALL_ORDERS[int(s_ord_idxs[i])]
        g_ord = ALL_ORDERS[int(g_ord_idxs[i])]
        s_pri = render_six_token_state(int(te_sx[i]), int(te_sy[i]), int(sf_1[i]), s_ord, assignment, marker_first)
        g_pri = render_six_token_state(int(te_gxb[i]), int(te_gyb[i]), int(gf_1[i]), g_ord, assignment, marker_first)
        s_primary.append(s_pri)
        g_primary.append(g_pri)
        s_reordered.append(
            render_six_token_state(int(te_sx[i]), int(te_sy[i]), int(sf_1[i]), s_ord[::-1], assignment, marker_first)
        )
        g_reordered.append(
            render_six_token_state(int(te_gxb[i]), int(te_gyb[i]), int(gf_1[i]), g_ord[::-1], assignment, marker_first)
        )
        s_redrawn.append(
            render_six_token_state(int(te_sx[i]), int(te_sy[i]), int(sf_2[i]), s_ord, assignment, marker_first)
        )
        g_redrawn.append(
            render_six_token_state(int(te_gxb[i]), int(te_gyb[i]), int(gf_2[i]), g_ord, assignment, marker_first)
        )
        g_swapped.append(swap_two_markers(g_pri, x_marker, y_marker))

    # Word-only candidate fitting (receives ONLY tr_descs, tr_z_flat, sorted MARKERS)
    cand = fit_all_candidates(tr_descs, tr_z_flat, MARKERS, ridge_lambda=j195.RIDGE_LAMBDA)
    chosen_dropped, chosen_offset = cand["chosen_key"]
    chosen_fit = cand["fits"][cand["chosen_key"]]
    alt_key_1, alt_key_2 = cand["alt_keys"]
    alt_fit_1 = cand["fits"][alt_key_1]
    alt_fit_2 = cand["fits"][alt_key_2]

    # Encode all word-only arms
    enc_s_pri, m_sp = encode_candidate_descriptions(
        s_primary, chosen_dropped, chosen_offset, MARKERS, chosen_fit["w_mat"], chosen_fit["vocab"]
    )
    enc_g_pri, m_gp = encode_candidate_descriptions(
        g_primary, chosen_dropped, chosen_offset, MARKERS, chosen_fit["w_mat"], chosen_fit["vocab"]
    )
    enc_s_reo, m_sr = encode_candidate_descriptions(
        s_reordered, chosen_dropped, chosen_offset, MARKERS, chosen_fit["w_mat"], chosen_fit["vocab"]
    )
    enc_g_reo, m_gr = encode_candidate_descriptions(
        g_reordered, chosen_dropped, chosen_offset, MARKERS, chosen_fit["w_mat"], chosen_fit["vocab"]
    )
    enc_s_red, m_sd = encode_candidate_descriptions(
        s_redrawn, chosen_dropped, chosen_offset, MARKERS, chosen_fit["w_mat"], chosen_fit["vocab"]
    )
    enc_g_red, m_gd = encode_candidate_descriptions(
        g_redrawn, chosen_dropped, chosen_offset, MARKERS, chosen_fit["w_mat"], chosen_fit["vocab"]
    )
    enc_g_swp, m_gs = encode_candidate_descriptions(
        g_swapped, chosen_dropped, chosen_offset, MARKERS, chosen_fit["w_mat"], chosen_fit["vocab"]
    )
    enc_s_alt1, m_sa1 = encode_candidate_descriptions(
        s_primary, alt_key_1[0], alt_key_1[1], MARKERS, alt_fit_1["w_mat"], alt_fit_1["vocab"]
    )
    enc_g_alt1, m_ga1 = encode_candidate_descriptions(
        g_primary, alt_key_1[0], alt_key_1[1], MARKERS, alt_fit_1["w_mat"], alt_fit_1["vocab"]
    )
    enc_s_alt2, m_sa2 = encode_candidate_descriptions(
        s_primary, alt_key_2[0], alt_key_2[1], MARKERS, alt_fit_2["w_mat"], alt_fit_2["vocab"]
    )
    enc_g_alt2, m_ga2 = encode_candidate_descriptions(
        g_primary, alt_key_2[0], alt_key_2[1], MARKERS, alt_fit_2["w_mat"], alt_fit_2["vocab"]
    )

    missing_selected = int(m_sp + m_gp + m_sr + m_gr + m_sd + m_gd + m_gs)
    missing_alt1 = int(m_sa1 + m_ga1)
    missing_alt2 = int(m_sa2 + m_ga2)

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

    # Evaluate averaged planner only, frozen fingerprint before/after
    pred_sq_by_arm: dict[str, np.ndarray] = {}
    arm_fingerprints: dict[str, str] = {}
    arm_specs = (
        ("selected_primary", enc_s_pri, enc_g_pri),
        ("selected_reordered", enc_s_reo, enc_g_reo),
        ("selected_redrawn", enc_s_red, enc_g_red),
        ("alt_drop_first", enc_s_alt1, enc_g_alt1),
        ("alt_drop_second", enc_s_alt2, enc_g_alt2),
        ("swapped_goal_primary", enc_s_pri, enc_g_swp),
    )
    for arm_name, s_enc, g_enc in arm_specs:
        pred_sq_by_arm[arm_name] = j195._predict_arm_sq_dists(
            avg_model, avg_v, s_enc, g_enc, f"seed {seed} averaged {arm_name}"
        )
        arm_fingerprints[arm_name] = j183.predictor_and_action_fingerprint(avg_model, avg_v)

    if any(fp != avg_fp for fp in arm_fingerprints.values()):
        raise ValueError(f"seed {seed}: averaged planner fingerprint drifted across arms")

    candidates_summary = {}
    for m in MARKERS:
        for off in (-1, 1):
            f = cand["fits"][(m, off)]
            candidates_summary[_candidate_key_str(m, off)] = {
                "dropped_marker": m,
                "offset": int(off),
                "train_mse": round(float(f["train_mse"]), 8),
                "vocab_size": int(f["vocab_size"]),
                "embed_param_count": int(f["embed_param_count"]),
                "embedding_fingerprint": f["embedding_fingerprint"],
            }

    binding_diagnostics = {
        "truth_x_marker": x_marker,
        "truth_y_marker": y_marker,
        "truth_dropped_marker": filler_marker,
        "truth_offset": int(truth_offset),
        "chosen_dropped_marker": chosen_dropped,
        "chosen_offset": int(chosen_offset),
        "alt_drop_first_rule": _candidate_key_str(alt_key_1[0], alt_key_1[1]),
        "alt_drop_second_rule": _candidate_key_str(alt_key_2[0], alt_key_2[1]),
        "dropped_marker_correct": bool(chosen_dropped == filler_marker),
        "offset_correct": bool(chosen_offset == truth_offset),
        "rule_correct": bool(chosen_dropped == filler_marker and chosen_offset == truth_offset),
        "candidates": candidates_summary,
        "chosen_vocab_size": int(chosen_fit["vocab_size"]),
        "alt_drop_first_vocab_size": int(alt_fit_1["vocab_size"]),
        "alt_drop_second_vocab_size": int(alt_fit_2["vocab_size"]),
        "expected_role_keys": j195.EXPECTED_ROLE_KEYS,
        "missing_selected_tokens": missing_selected,
        "missing_alt_drop_first_tokens": missing_alt1,
        "missing_alt_drop_second_tokens": missing_alt2,
        "all_role_keys_covered": bool(
            chosen_fit["vocab_size"] == j195.EXPECTED_ROLE_KEYS and missing_selected == 0
        ),
        "train_order_counts": train_order_counts,
        "train_xy_unique_pairs": len(tr_xy_pairs),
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
        "novel_mask": novel_mask,
        "candidate_order": candidate_order.tolist(),
        "true_sq_dists": j195._round_matrix(true_sq_dists),
        "pred_sq_dists": {
            name: j195._round_matrix(pred_sq_by_arm[name])
            for name in EVAL_ARMS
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
    expected_assign = SEED_ROLE_ASSIGNMENTS.get(seed)
    if expected_assign is None:
        raise ValueError(f"seed {seed}: unexpected seed")
    if (
        b.get("truth_x_marker") != expected_assign[0]
        or b.get("truth_y_marker") != expected_assign[1]
        or b.get("truth_dropped_marker") != expected_assign[2]
        or b.get("truth_offset") != truth_offset_for_seed(seed)
    ):
        raise ValueError(f"seed {seed}: incorrect renderer truth")

    cands = b.get("candidates", {})
    expected_keys = {_candidate_key_str(m, off) for m, off in CANDIDATE_RULES}
    if set(cands.keys()) != expected_keys:
        raise ValueError(f"seed {seed}: incomplete candidates dict")
    for m, off in CANDIDATE_RULES:
        ck = _candidate_key_str(m, off)
        c = cands[ck]
        if c.get("dropped_marker") != m or c.get("offset") != off:
            raise ValueError(f"seed {seed}: candidate key mismatch for {ck}")
        if not j195._is_finite_number(c.get("train_mse")) or c["train_mse"] < 0:
            raise ValueError(f"seed {seed}: invalid train_mse for {ck}")
        vs = c.get("vocab_size")
        if type(vs) is not int or not 1 <= vs <= j195.EXPECTED_ROLE_KEYS:
            raise ValueError(f"seed {seed}: invalid vocab_size for {ck}")
        if c.get("embed_param_count") != vs * j195.STATE_DIM:
            raise ValueError(f"seed {seed}: invalid embed_param_count for {ck}")
        j195._check_fingerprint(c.get("embedding_fingerprint"), f"seed {seed} candidate {ck}")

    best_m, best_off = min(
        CANDIDATE_RULES,
        key=lambda k: (cands[_candidate_key_str(k[0], k[1])]["train_mse"], k[0], k[1]),
    )
    if b.get("chosen_dropped_marker") != best_m or b.get("chosen_offset") != best_off:
        raise ValueError(f"seed {seed}: chosen rule contradicts candidate train MSEs")
    if b.get("dropped_marker_correct") is not (b["chosen_dropped_marker"] == b["truth_dropped_marker"]):
        raise ValueError(f"seed {seed}: inconsistent dropped_marker_correct")
    if b.get("offset_correct") is not (b["chosen_offset"] == b["truth_offset"]):
        raise ValueError(f"seed {seed}: inconsistent offset_correct")
    if b.get("rule_correct") is not (b["dropped_marker_correct"] and b["offset_correct"]):
        raise ValueError(f"seed {seed}: inconsistent rule_correct")

    if b.get("expected_role_keys") != j195.EXPECTED_ROLE_KEYS:
        raise ValueError("invalid expected role keys")
    if b.get("chosen_vocab_size") != cands[_candidate_key_str(best_m, best_off)]["vocab_size"]:
        raise ValueError("inconsistent selected vocabulary")
    unique = b.get("train_xy_unique_pairs")
    if type(unique) is not int or not 1 <= unique <= j195.TRAIN_FRAMES_TOTAL:
        raise ValueError("invalid training pair count")
    others = sorted(set(MARKERS) - {best_m})
    for arm, marker in zip(("alt_drop_first", "alt_drop_second"), others, strict=True):
        key = min((_candidate_key_str(marker, off) for off in (-1, 1)),
                  key=lambda k: (cands[k]["train_mse"], cands[k]["offset"]))
        size = cands[key]["vocab_size"]
        missing = b.get(f"missing_{arm}_tokens")
        if b.get(f"{arm}_rule") != key or b.get(f"{arm}_vocab_size") != size:
            raise ValueError(f"inconsistent {arm} candidate")
        if (type(missing) is not int or not 0 <= missing <= 4 * j195.TEST_TOTAL
                or (size == j195.EXPECTED_ROLE_KEYS and missing)):
            raise ValueError(f"invalid {arm} missing tokens")
    cvs = b.get("chosen_vocab_size")
    mst = b.get("missing_selected_tokens")
    if type(cvs) is not int or not 1 <= cvs <= j195.EXPECTED_ROLE_KEYS:
        raise ValueError(f"seed {seed}: bad chosen_vocab_size")
    if type(mst) is not int or mst < 0 or mst > 14 * j195.TEST_TOTAL:
        raise ValueError(f"seed {seed}: bad missing_selected_tokens")
    if b.get("all_role_keys_covered") is not (cvs == j195.EXPECTED_ROLE_KEYS and mst == 0):
        raise ValueError(f"seed {seed}: inconsistent all_role_keys_covered")

    counts = b.get("train_order_counts", {})
    if (
        set(counts) != {",".join(o) for o in ALL_ORDERS}
        or any(type(v) is not int or v < 0 for v in counts.values())
        or sum(counts.values()) != j195.TRAIN_FRAMES_TOTAL
    ):
        raise ValueError(f"seed {seed}: invalid train_order_counts")

    planner = rec.get("planner", {})
    if planner.get("trainable_param_count") != j195.TRAINABLE_PARAM_COUNT:
        raise ValueError(f"seed {seed}: bad trainable_param_count")
    if not isinstance(planner.get("avg_sample_count"), int) or isinstance(planner.get("avg_sample_count"), bool):
        raise ValueError(f"seed {seed}: bad avg_sample_count")
    for fpk in ("init_fingerprint", "final_fingerprint", "averaged_fingerprint"):
        j195._check_fingerprint(planner.get(fpk), f"seed {seed} {fpk}")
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

    nm = rec.get("novel_mask", [])
    if len(nm) != j195.TEST_TOTAL or not all(isinstance(v, bool) for v in nm):
        raise ValueError(f"seed {seed}: invalid novel_mask")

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


def evaluate_seed_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Validate and replay a single J201 seed record from stored distances."""
    _validate_seed_record(rec)
    true_sq = np.asarray(rec["true_sq_dists"], dtype=np.float64)
    hidden = np.asarray(rec["hidden_plans"], dtype=np.int32)
    novel = np.asarray(rec["novel_mask"], dtype=bool)
    novel_count = int(np.sum(novel))
    co = np.asarray(rec["candidate_order"], dtype=np.int32)
    tol_sq = j195.ENDPOINT_TOL ** 2
    rows = np.arange(j195.TEST_TOTAL)

    choices: dict[str, np.ndarray] = {}
    ties: dict[str, np.ndarray] = {}
    for name in EVAL_ARMS:
        mat = np.asarray(rec["pred_sq_dists"][name], dtype=np.float64)
        choices[name], ties[name] = j195._choose_with_tie_order(mat, co)
    choices["oracle"], ties["oracle"] = j195._choose_with_tie_order(true_sq, co)

    pri_ch = choices["selected_primary"]
    success_map: dict[str, np.ndarray] = {}
    arms_summary: dict[str, Any] = {}
    for name in METHODS:
        ch = choices[name]
        ok = true_sq[rows, ch] <= tol_sq
        success_map[name] = ok
        h1 = int(np.sum(ch == hidden))
        agree = int(np.sum(ch == pri_ch))
        novel_ok = int(np.sum(ok[novel])) if novel_count > 0 else 0
        arms_summary[name] = {
            "success_count": int(np.sum(ok)),
            "total": j195.TEST_TOTAL,
            "success_rate": float(np.mean(ok)),
            "novel_success_count": novel_ok,
            "novel_total": novel_count,
            "novel_success_rate": float(novel_ok / novel_count) if novel_count > 0 else 0.0,
            "hidden_top1_count": h1,
            "hidden_top1_rate": float(h1 / j195.TEST_TOTAL),
            "ties": int(np.sum(ties[name])),
            "primary_agreement_count": agree,
            "primary_agreement_rate": float(agree / j195.TEST_TOTAL),
        }

    pri_ok = success_map["selected_primary"]
    paired_vs_controls = {
        ctrl: {
            "wins": int(np.sum(pri_ok & ~success_map[ctrl])),
            "losses": int(np.sum(~pri_ok & success_map[ctrl])),
        }
        for ctrl in CONTROL_ARMS
    }

    b = rec["binding"]
    pri_rate = arms_summary["selected_primary"]["success_rate"]
    pri_novel_rate = arms_summary["selected_primary"]["novel_success_rate"]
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
        "rule_matches_truth": bool(b["rule_correct"]),
        "primary_ge_90": bool(pri_rate >= j195.MIN_PRIMARY_SUCCESS),
        "novel_count_ge_350": bool(novel_count >= MIN_NOVEL_COUNT),
        "novel_ge_90": bool(pri_novel_rate >= MIN_NOVEL_SUCCESS),
        "reordered_identical": bool(reo_agree == j195.TEST_TOTAL),
        "redrawn_identical": bool(red_agree == j195.TEST_TOTAL),
        "margins_ge_20_pts": bool(all(m >= j195.MIN_CONTROL_MARGIN for m in margins.values())),
    }

    return {
        "seed": rec["seed"],
        "novel_count": novel_count,
        "arms": arms_summary,
        "paired_vs_controls": paired_vs_controls,
        "margins_vs_controls": margins,
        "gates": gates,
        "passed": bool(all(gates.values())),
    }


def evaluate_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate and replay an entire multi-seed J201 payload."""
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

    all_passed = bool(distinct_planners and all(s["passed"] for s in per_seed))
    computed_summary = {
        "passed": all_passed,
        "distinct_planners": distinct_planners,
        "distinct_terminal_planners": distinct_terminal,
        "distinct_averaged_planners": distinct_averaged,
        "per_seed": per_seed,
    }

    stored_summary = payload.get("summary")
    if stored_summary is not None and stored_summary != computed_summary:
        raise ValueError("inconsistent summary")

    return computed_summary


def _build_markdown(payload: dict[str, Any], summary: dict[str, Any]) -> str:
    lines = [
        f"# {EXPERIMENT_NAME}",
        "",
        f"Overall: **{'PASS' if summary['passed'] else 'FAIL'}** | "
        f"Seeds: {list(SEEDS)} | Distinct planners: term={summary['distinct_terminal_planners']}, avg={summary['distinct_averaged_planners']}",
        "",
        "## Per-seed rule selection and evaluation",
        "",
        "| Seed | Truth (x,y,drop,off) | Chosen (drop,off) | Keys | Primary | Novel | Reord Agree | Redraw Agree | Alt1 (Margin) | Alt2 (Margin) | Swp (Margin) | Oracle | Pass |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for rec, ev in zip(payload["seeds"], summary["per_seed"]):
        b = rec["binding"]
        a = ev["arms"]
        m = ev["margins_vs_controls"]
        pri = a["selected_primary"]
        lines.append(
            f"| {rec['seed']} "
            f"| ({b['truth_x_marker']},{b['truth_y_marker']},{b['truth_dropped_marker']},{b['truth_offset']:+d}) "
            f"| ({b['chosen_dropped_marker']},{b['chosen_offset']:+d}) "
            f"| {b['chosen_vocab_size']}/{b['expected_role_keys']} "
            f"| {pri['success_count']}/{pri['total']} ({100*pri['success_rate']:.1f}%) "
            f"| {pri['novel_success_count']}/{pri['novel_total']} ({100*pri['novel_success_rate']:.1f}%) "
            f"| {a['selected_reordered']['primary_agreement_count']}/{j195.TEST_TOTAL} "
            f"| {a['selected_redrawn']['primary_agreement_count']}/{j195.TEST_TOTAL} "
            f"| {100*a['alt_drop_first']['success_rate']:.1f}% ({100*m['alt_drop_first']:+.1f}pp) "
            f"| {100*a['alt_drop_second']['success_rate']:.1f}% ({100*m['alt_drop_second']:+.1f}pp) "
            f"| {100*a['swapped_goal_primary']['success_rate']:.1f}% ({100*m['swapped_goal_primary']:+.1f}pp) "
            f"| {100*a['oracle']['success_rate']:.1f}% "
            f"| {'PASS' if ev['passed'] else 'FAIL'} |"
        )
    lines.extend([
        "",
        "## Candidate training MSEs (6 rules per seed)",
        "",
        "| Seed | dax:-1 | dax:+1 | wug:-1 | wug:+1 | zup:-1 | zup:+1 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for rec in payload["seeds"]:
        c = rec["binding"]["candidates"]
        vals = [f"{c[_candidate_key_str(m, off)]['train_mse']:.6f}" for m in MARKERS for off in (-1, 1)]
        lines.append(f"| {rec['seed']} | " + " | ".join(vals) + " |")
    lines.extend([
        "",
        "## Disclosures",
        "- Supplied assumption: exactly one of the three markers is irrelevant.",
        "- Marker names `('dax', 'wug', 'zup')` and value tokens `v000..v255` are supplied.",
        "- No marker-order holdout claim (all 6 permutations appear uniformly in train and test).",
        "- No inference of the number of roles or general syntax claim.",
        "- Exhaustive planning over all 16 supplied 4-step action strings.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=EXPERIMENT_NAME)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    seeds_data = [run_seed(s) for s in SEEDS]
    payload: dict[str, Any] = {
        "experiment": EXPERIMENT_NAME,
        "config": protocol_config(),
        "seeds": seeds_data,
    }
    summary = evaluate_payload(payload)
    payload["summary"] = summary

    # Re-validate with stored summary attached
    if evaluate_payload(payload) != summary:
        raise RuntimeError("summary self-check failed")

    json_path = out_dir / "unknown-marker.json"
    md_path = out_dir / "unknown-marker.md"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(_build_markdown(payload, summary) + "\n", encoding="utf-8")
    print(f"{EXPERIMENT_NAME}: {'PASS' if summary['passed'] else 'FAIL'} -> {json_path}")


if __name__ == "__main__":
    main()

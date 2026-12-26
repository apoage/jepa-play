"""J202: Can paired data select a marker subset without a supplied nuisance count?

Roadmap 04. Extends J201 by removing the supplied "exactly one irrelevant
marker" assumption: marker counts vary across fresh seeds (3, 4, 5 markers for
seeds 223, 224, 225) while relevant cardinality remains 2 in these worlds.

The word-only fitter holds out the last 128 of 1024 training sequences (all 5
frames) internally, enumerates every nonempty retained marker subset and both
circular offsets (-1, +1), fits float64 ridge (lambda=0.001) on the first 896
sequences using precomputed X.T @ X and X.T @ Z sliced by subset, and selects
the lowest internal validation frame MSE (ties: fewer retained markers, then
lexicographic sorted tuple, then -1). The selected rule and the all-marker
control (with its own validation-best direction) are then refit on all 5120
training frames.

Disclosures:
- Relevant cardinality remains 2 in these worlds; no arbitrary role-count or
  general language claim.
- Supplied token classes: sorted marker names per seed and shared value tokens
  ``v000..v255``.
- No marker-order holdout claim: training and test draw uniformly over all
  marker-name permutations per frame.
- Exhaustive planning over all 16 supplied 4-step action strings.

Usage:
    XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 orch-res run gpu -- \\
        .venv/bin/python -m experiments.marker_subsets \\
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

EXPERIMENT_NAME = "J202-marker-subsets"
SEEDS = (223, 224, 225)
ARM = j195.ARM

CANDIDATE_OFFSETS = (-1, 1)

# Renderer-only marker sets and (x, y) relevant assignments by seed; never passed to fitter.
SEED_SPECS: dict[int, dict[str, Any]] = {
    223: {
        "markers": ("dax", "wug", "zup"),
        "relevant_xy": ("zup", "wug"),
    },
    224: {
        "markers": ("dax", "kiv", "wug", "zup"),
        "relevant_xy": ("kiv", "dax"),
    },
    225: {
        "markers": ("dax", "kiv", "pel", "wug", "zup"),
        "relevant_xy": ("wug", "pel"),
    },
}

INTERNAL_FIT_SEQUENCES = 896
INTERNAL_VAL_SEQUENCES = 128
INTERNAL_FIT_FRAMES = INTERNAL_FIT_SEQUENCES * (j195.HORIZON + 1)  # 4480
INTERNAL_VAL_FRAMES = INTERNAL_VAL_SEQUENCES * (j195.HORIZON + 1)  # 640

AVG_START_STEP = j198.AVG_START_STEP  # 1800
AVG_END_STEP = j198.AVG_END_STEP      # 2000
AVG_COUNT = j198.AVG_COUNT            # 200

MIN_NOVEL_COUNT = 350
MIN_NOVEL_SUCCESS = 0.90

EVAL_ARMS = (
    "selected_primary",
    "selected_reordered",
    "selected_redrawn",
    "swapped_goal_primary",
    "all_markers_primary",
)
CONTROL_ARMS = ("swapped_goal_primary",)
DESCRIPTIVE_ARMS = ("all_markers_primary",)
METHODS = (*EVAL_ARMS, "oracle")

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = ROOT / "notes" / "results"


def _sorted_subsets(marker_names: tuple[str, ...]) -> tuple[tuple[str, ...], ...]:
    sorted_m = tuple(sorted(marker_names))
    subsets: list[tuple[str, ...]] = []
    for k in range(1, len(sorted_m) + 1):
        for comb in itertools.combinations(sorted_m, k):
            subsets.append(comb)
    return tuple(subsets)


def _subset_key_str(subset: tuple[str, ...], offset: int) -> str:
    return f"{'+'.join(subset)}:{offset:+d}"


def protocol_config() -> dict[str, Any]:
    return {
        "seeds": list(SEEDS),
        "arm": ARM,
        "supplied_assumption": "sorted_marker_names_and_shared_v000_v255_no_nuisance_count",
        "internal_fit_sequences": INTERNAL_FIT_SEQUENCES,
        "internal_val_sequences": INTERNAL_VAL_SEQUENCES,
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
        "seed_specs_renderer_only": {
            str(s): {
                "markers": list(spec["markers"]),
                "relevant_xy": list(spec["relevant_xy"]),
            }
            for s, spec in SEED_SPECS.items()
        },
    }


# --- Renderer (never passed to fitter) ---


def render_multi_marker_state(
    bx: int,
    by: int,
    nuisance_bins: dict[str, int],
    order: tuple[str, ...],
    relevant_xy: tuple[str, str],
    marker_first: bool,
) -> str:
    """Render a 2*M-token state string with given (x, y) and nuisance marker values."""
    x_marker, y_marker = relevant_xy
    values: dict[str, str] = {
        x_marker: j195.format_value_token(bx),
        y_marker: j195.format_value_token(by),
    }
    for m, b in nuisance_bins.items():
        values[m] = j195.format_value_token(b)
    tokens: list[str] = []
    for marker in order:
        tok_a, tok_b = j195.render_clause(marker, values[marker], marker_first)
        tokens.extend((tok_a, tok_b))
    return " ".join(tokens)


def swap_two_markers(desc: str, marker_a: str, marker_b: str) -> str:
    """Swap only the two specified markers in place, leaving values and other markers intact."""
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


# --- Word-only subset binding fitter (no seed / offsets / role hints / parsing) ---


def extract_retained_pairs(
    desc: str,
    retained_markers: tuple[str, ...],
    offset: int,
    marker_names: tuple[str, ...],
) -> list[tuple[str, str]]:
    """Extract ``(retained_marker, adjacent_token)`` pairs at circular ``offset``."""
    if offset not in CANDIDATE_OFFSETS:
        raise ValueError(f"unsupported offset: {offset}")
    toks = desc.split()
    n = len(toks)
    if n != 2 * len(marker_names):
        raise ValueError(f"expected {2 * len(marker_names)} tokens, got {n}: {desc!r}")
    retained = set(retained_markers)
    pairs: list[tuple[str, str]] = []
    for i, tok in enumerate(toks):
        if tok in retained:
            adj_tok = toks[(i + offset) % n]
            pairs.append((tok, adj_tok))
    return pairs


def build_subset_two_hot(
    descriptions: list[str],
    retained_markers: tuple[str, ...],
    offset: int,
    marker_names: tuple[str, ...],
    vocab: dict[tuple[str, str], int] | None = None,
) -> tuple[np.ndarray, dict[tuple[str, str], int]]:
    """Build float64 multi-hot design matrix for ``(retained_marker, adjacent_token)``."""
    if vocab is None:
        vocab_map: dict[tuple[str, str], int] = {}
        for desc in descriptions:
            for pair in extract_retained_pairs(desc, retained_markers, offset, marker_names):
                if pair not in vocab_map:
                    vocab_map[pair] = len(vocab_map)
    else:
        vocab_map = dict(vocab)

    n_rows = len(descriptions)
    n_cols = len(vocab_map)
    x_mat = np.zeros((n_rows, n_cols), dtype=np.float64)
    for i, desc in enumerate(descriptions):
        for pair in extract_retained_pairs(desc, retained_markers, offset, marker_names):
            idx = vocab_map.get(pair)
            if idx is not None:
                x_mat[i, idx] += 1.0
    return x_mat, vocab_map


def encode_subset_descriptions(
    descriptions: list[str],
    retained_markers: tuple[str, ...],
    offset: int,
    marker_names: tuple[str, ...],
    w_mat: np.ndarray,
    vocab: dict[tuple[str, str], int],
) -> tuple[np.ndarray, int]:
    """Encode strings with a fitted subset rule. Unknown keys contribute zeros."""
    missing = 0
    for desc in descriptions:
        for pair in extract_retained_pairs(desc, retained_markers, offset, marker_names):
            if pair not in vocab:
                missing += 1
    x_mat, _ = build_subset_two_hot(descriptions, retained_markers, offset, marker_names, vocab=vocab)
    enc = (x_mat @ w_mat).astype(np.float32)
    return enc, missing


def fit_subset_candidates(
    train_descriptions: list[str],
    train_z: np.ndarray,
    marker_names: tuple[str, ...],
    ridge_lambda: float = j195.RIDGE_LAMBDA,
    fit_frames: int = INTERNAL_FIT_FRAMES,
) -> dict[str, Any]:
    """Select (retained_subset, offset) using internal train/val split, then refit on all frames.

    Receives ONLY training strings, paired clean training frames, and sorted marker names.
    No seed, axis labels, renderer, numeric parsing, test data, or role counts.
    """
    sorted_markers = tuple(sorted(marker_names))
    n_total = len(train_descriptions)
    if train_z.shape[0] != n_total:
        raise ValueError(f"mismatched frame count: {n_total} vs {train_z.shape[0]}")
    if not (1 <= fit_frames < n_total):
        raise ValueError(f"invalid fit_frames={fit_frames} for n_total={n_total}")

    tr_descs = train_descriptions[:fit_frames]
    val_descs = train_descriptions[fit_frames:]
    z_fit = np.asarray(train_z[:fit_frames], dtype=np.float64)
    z_val = np.asarray(train_z[fit_frames:], dtype=np.float64)

    subsets = _sorted_subsets(sorted_markers)
    candidates: dict[tuple[tuple[str, ...], int], dict[str, Any]] = {}

    for off in CANDIDATE_OFFSETS:
        # Precompute full design matrix, Gram matrix, and RHS per offset on fit frames only.
        x_fit_full, vocab_full = build_subset_two_hot(
            tr_descs, sorted_markers, off, sorted_markers, vocab=None
        )
        x_val_full, _ = build_subset_two_hot(
            val_descs, sorted_markers, off, sorted_markers, vocab=vocab_full
        )
        g_full = x_fit_full.T @ x_fit_full
        b_full = x_fit_full.T @ z_fit

        marker_to_cols: dict[str, np.ndarray] = {m: np.array([], dtype=np.int64) for m in sorted_markers}
        cols_by_marker: dict[str, list[int]] = {m: [] for m in sorted_markers}
        for (m, _tok), col_idx in vocab_full.items():
            cols_by_marker[m].append(col_idx)
        for m in sorted_markers:
            marker_to_cols[m] = np.asarray(cols_by_marker[m], dtype=np.int64)

        for subset in subsets:
            idx = np.concatenate([marker_to_cols[m] for m in subset]) if subset else np.array([], dtype=np.int64)
            if idx.size == 0:
                val_mse = float(np.mean(z_val ** 2))
            else:
                g_sub = g_full[np.ix_(idx, idx)].copy()
                g_sub[np.diag_indices_from(g_sub)] += ridge_lambda
                b_sub = b_full[idx, :]
                w_sub = np.linalg.solve(g_sub, b_sub)
                val_pred = x_val_full[:, idx] @ w_sub
                val_mse = float(np.mean((val_pred - z_val) ** 2))

            candidates[(subset, off)] = {
                "subset": list(subset),
                "offset": int(off),
                "val_mse": val_mse,
                "fit_vocab_size": int(idx.size),
            }

    def _tie_key(k: tuple[tuple[str, ...], int]) -> tuple[float, int, tuple[str, ...], int]:
        subset, off = k
        return (candidates[k]["val_mse"], len(subset), subset, off)

    chosen_key = min(candidates.keys(), key=_tie_key)
    all_marker_key = min(
        ((sorted_markers, -1), (sorted_markers, 1)),
        key=_tie_key,
    )

    # Refit selected rule on all training frames
    chosen_subset, chosen_off = chosen_key
    x_all_chosen, vocab_chosen = build_subset_two_hot(
        train_descriptions, chosen_subset, chosen_off, sorted_markers, vocab=None
    )
    w_chosen, train_mse_chosen, fp_chosen = j195._fit_ridge(
        x_all_chosen, np.asarray(train_z, dtype=np.float64), ridge_lambda=ridge_lambda
    )

    # Refit all-marker control on all training frames
    all_subset, all_off = all_marker_key
    x_all_ctrl, vocab_ctrl = build_subset_two_hot(
        train_descriptions, all_subset, all_off, sorted_markers, vocab=None
    )
    w_ctrl, train_mse_ctrl, fp_ctrl = j195._fit_ridge(
        x_all_ctrl, np.asarray(train_z, dtype=np.float64), ridge_lambda=ridge_lambda
    )

    return {
        "sorted_markers": sorted_markers,
        "candidates": candidates,
        "chosen_key": chosen_key,
        "chosen_fit": {
            "subset": list(chosen_subset),
            "offset": int(chosen_off),
            "w_mat": w_chosen,
            "vocab": vocab_chosen,
            "vocab_size": len(vocab_chosen),
            "train_mse": float(train_mse_chosen),
            "embed_param_count": int(len(vocab_chosen) * j195.STATE_DIM),
            "embedding_fingerprint": fp_chosen,
        },
        "all_markers_key": all_marker_key,
        "all_markers_fit": {
            "subset": list(all_subset),
            "offset": int(all_off),
            "w_mat": w_ctrl,
            "vocab": vocab_ctrl,
            "vocab_size": len(vocab_ctrl),
            "train_mse": float(train_mse_ctrl),
            "embed_param_count": int(len(vocab_ctrl) * j195.STATE_DIM),
            "embedding_fingerprint": fp_ctrl,
        },
    }


def run_seed(seed: int) -> dict[str, Any]:
    """Run one fresh-seed world, word-only subset selection, J198 tail-averaged planner, and eval."""
    spec = SEED_SPECS[seed]
    markers: tuple[str, ...] = spec["markers"]
    relevant_xy: tuple[str, str] = spec["relevant_xy"]
    x_marker, y_marker = relevant_xy
    nuisance_markers = tuple(m for m in markers if m not in relevant_xy)
    all_orders: tuple[tuple[str, ...], ...] = tuple(itertools.permutations(markers))
    marker_first = seed % 2 == 0
    truth_offset = truth_offset_for_seed(seed)
    truth_subset = tuple(sorted(relevant_xy))

    # Exact J195/J199/J201 RNG offsets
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

    tr_xs_flat = tr_xs.reshape(-1)
    tr_ys_flat = tr_ys.reshape(-1)
    tr_z_flat = tr_z_traj.reshape(-1, j195.STATE_DIM)
    tr_bx = np.asarray(j191.angle_to_bin(tr_xs_flat, j195.N_BINS), dtype=np.int64)
    tr_by = np.asarray(j191.angle_to_bin(tr_ys_flat, j195.N_BINS), dtype=np.int64)
    tr_fillers = tr_filler_rng.integers(0, j195.N_BINS, size=(j195.TRAIN_FRAMES_TOTAL, len(nuisance_markers)))
    tr_order_idxs = tr_perm_rng.integers(0, len(all_orders), size=j195.TRAIN_FRAMES_TOTAL)

    tr_descs: list[str] = []
    for i in range(j195.TRAIN_FRAMES_TOTAL):
        order = all_orders[int(tr_order_idxs[i])]
        nb = {m: int(tr_fillers[i, j]) for j, m in enumerate(nuisance_markers)}
        tr_descs.append(
            render_multi_marker_state(int(tr_bx[i]), int(tr_by[i]), nb, order, relevant_xy, marker_first)
        )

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

    te_sx = np.asarray(j191.angle_to_bin(te_x0, j195.N_BINS), dtype=np.int64)
    te_sy = np.asarray(j191.angle_to_bin(te_y0, j195.N_BINS), dtype=np.int64)
    te_gxb = np.asarray(j191.angle_to_bin(te_gx, j195.N_BINS), dtype=np.int64)
    te_gyb = np.asarray(j191.angle_to_bin(te_gy, j195.N_BINS), dtype=np.int64)

    novel_mask = [
        bool(((int(te_sx[i]), int(te_sy[i])) not in tr_xy_pairs) and ((int(te_gxb[i]), int(te_gyb[i])) not in tr_xy_pairs))
        for i in range(j195.TEST_TOTAL)
    ]

    n_nuis = len(nuisance_markers)
    sf_1 = te_start_filler_rng.integers(0, j195.N_BINS, size=(j195.TEST_TOTAL, n_nuis))
    gf_1 = te_goal_filler_rng.integers(0, j195.N_BINS, size=(j195.TEST_TOTAL, n_nuis))
    sf_2 = te_start_redraw_rng.integers(0, j195.N_BINS, size=(j195.TEST_TOTAL, n_nuis))
    gf_2 = te_goal_redraw_rng.integers(0, j195.N_BINS, size=(j195.TEST_TOTAL, n_nuis))
    s_ord_idxs = te_start_perm_rng.integers(0, len(all_orders), size=j195.TEST_TOTAL)
    g_ord_idxs = te_goal_perm_rng.integers(0, len(all_orders), size=j195.TEST_TOTAL)

    s_primary: list[str] = []
    g_primary: list[str] = []
    s_reordered: list[str] = []
    g_reordered: list[str] = []
    s_redrawn: list[str] = []
    g_redrawn: list[str] = []
    g_swapped: list[str] = []
    for i in range(j195.TEST_TOTAL):
        s_ord = all_orders[int(s_ord_idxs[i])]
        g_ord = all_orders[int(g_ord_idxs[i])]
        snb1 = {m: int(sf_1[i, j]) for j, m in enumerate(nuisance_markers)}
        gnb1 = {m: int(gf_1[i, j]) for j, m in enumerate(nuisance_markers)}
        snb2 = {m: int(sf_2[i, j]) for j, m in enumerate(nuisance_markers)}
        gnb2 = {m: int(gf_2[i, j]) for j, m in enumerate(nuisance_markers)}

        s_pri = render_multi_marker_state(int(te_sx[i]), int(te_sy[i]), snb1, s_ord, relevant_xy, marker_first)
        g_pri = render_multi_marker_state(int(te_gxb[i]), int(te_gyb[i]), gnb1, g_ord, relevant_xy, marker_first)
        s_primary.append(s_pri)
        g_primary.append(g_pri)
        s_reordered.append(
            render_multi_marker_state(int(te_sx[i]), int(te_sy[i]), snb1, s_ord[::-1], relevant_xy, marker_first)
        )
        g_reordered.append(
            render_multi_marker_state(int(te_gxb[i]), int(te_gyb[i]), gnb1, g_ord[::-1], relevant_xy, marker_first)
        )
        s_redrawn.append(
            render_multi_marker_state(int(te_sx[i]), int(te_sy[i]), snb2, s_ord, relevant_xy, marker_first)
        )
        g_redrawn.append(
            render_multi_marker_state(int(te_gxb[i]), int(te_gyb[i]), gnb2, g_ord, relevant_xy, marker_first)
        )
        g_swapped.append(swap_two_markers(g_pri, x_marker, y_marker))

    # Word-only subset fitting (receives ONLY tr_descs, tr_z_flat, sorted markers)
    sorted_markers = tuple(sorted(markers))
    cand = fit_subset_candidates(
        tr_descs, tr_z_flat, sorted_markers, ridge_lambda=j195.RIDGE_LAMBDA, fit_frames=INTERNAL_FIT_FRAMES
    )
    chosen_subset, chosen_offset = cand["chosen_key"]
    chosen_fit = cand["chosen_fit"]
    all_subset, all_offset = cand["all_markers_key"]
    all_fit = cand["all_markers_fit"]

    # Encode all word-only arms
    enc_s_pri, m_sp = encode_subset_descriptions(
        s_primary, chosen_subset, chosen_offset, sorted_markers, chosen_fit["w_mat"], chosen_fit["vocab"]
    )
    enc_g_pri, m_gp = encode_subset_descriptions(
        g_primary, chosen_subset, chosen_offset, sorted_markers, chosen_fit["w_mat"], chosen_fit["vocab"]
    )
    enc_s_reo, m_sr = encode_subset_descriptions(
        s_reordered, chosen_subset, chosen_offset, sorted_markers, chosen_fit["w_mat"], chosen_fit["vocab"]
    )
    enc_g_reo, m_gr = encode_subset_descriptions(
        g_reordered, chosen_subset, chosen_offset, sorted_markers, chosen_fit["w_mat"], chosen_fit["vocab"]
    )
    enc_s_red, m_sd = encode_subset_descriptions(
        s_redrawn, chosen_subset, chosen_offset, sorted_markers, chosen_fit["w_mat"], chosen_fit["vocab"]
    )
    enc_g_red, m_gd = encode_subset_descriptions(
        g_redrawn, chosen_subset, chosen_offset, sorted_markers, chosen_fit["w_mat"], chosen_fit["vocab"]
    )
    enc_g_swp, m_gs = encode_subset_descriptions(
        g_swapped, chosen_subset, chosen_offset, sorted_markers, chosen_fit["w_mat"], chosen_fit["vocab"]
    )
    enc_s_all, m_sa = encode_subset_descriptions(
        s_primary, all_subset, all_offset, sorted_markers, all_fit["w_mat"], all_fit["vocab"]
    )
    enc_g_all, m_ga = encode_subset_descriptions(
        g_primary, all_subset, all_offset, sorted_markers, all_fit["w_mat"], all_fit["vocab"]
    )

    missing_selected = int(m_sp + m_gp + m_sr + m_gr + m_sd + m_gd + m_gs)
    missing_all_markers = int(m_sa + m_ga)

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

    goals_f64 = goals.astype(np.float64)
    true_sq_dists = np.sum((te_z_end.astype(np.float64) - goals_f64[:, None, :]) ** 2, axis=-1)
    if not np.all(np.isfinite(true_sq_dists)):
        raise ValueError(f"seed {seed}: nonfinite true squared distances")

    pred_sq_by_arm: dict[str, np.ndarray] = {}
    arm_fingerprints: dict[str, str] = {}
    arm_specs = (
        ("selected_primary", enc_s_pri, enc_g_pri),
        ("selected_reordered", enc_s_reo, enc_g_reo),
        ("selected_redrawn", enc_s_red, enc_g_red),
        ("swapped_goal_primary", enc_s_pri, enc_g_swp),
        ("all_markers_primary", enc_s_all, enc_g_all),
    )
    for arm_name, s_enc, g_enc in arm_specs:
        pred_sq_by_arm[arm_name] = j195._predict_arm_sq_dists(
            avg_model, avg_v, s_enc, g_enc, f"seed {seed} averaged {arm_name}"
        )
        arm_fingerprints[arm_name] = j183.predictor_and_action_fingerprint(avg_model, avg_v)

    if any(fp != avg_fp for fp in arm_fingerprints.values()):
        raise ValueError(f"seed {seed}: averaged planner fingerprint drifted across arms")

    candidates_summary = {}
    for (subset, off), c in sorted(
        cand["candidates"].items(), key=lambda kv: (len(kv[0][0]), kv[0][0], kv[0][1])
    ):
        candidates_summary[_subset_key_str(subset, off)] = {
            "subset": list(subset),
            "offset": int(off),
            "val_mse": round(float(c["val_mse"]), 8),
            "fit_vocab_size": int(c["fit_vocab_size"]),
        }

    binding_diagnostics = {
        "markers": list(sorted_markers),
        "truth_x_marker": x_marker,
        "truth_y_marker": y_marker,
        "truth_subset": list(truth_subset),
        "truth_offset": int(truth_offset),
        "chosen_subset": list(chosen_subset),
        "chosen_offset": int(chosen_offset),
        "all_markers_offset": int(all_offset),
        "subset_correct": bool(chosen_subset == truth_subset),
        "offset_correct": bool(chosen_offset == truth_offset),
        "rule_correct": bool(chosen_subset == truth_subset and chosen_offset == truth_offset),
        "candidate_count": len(candidates_summary),
        "candidates": candidates_summary,
        "chosen_vocab_size": int(chosen_fit["vocab_size"]),
        "chosen_train_mse": round(float(chosen_fit["train_mse"]), 8),
        "chosen_embedding_fingerprint": chosen_fit["embedding_fingerprint"],
        "all_markers_vocab_size": int(all_fit["vocab_size"]),
        "all_markers_train_mse": round(float(all_fit["train_mse"]), 8),
        "all_markers_embedding_fingerprint": all_fit["embedding_fingerprint"],
        "expected_role_keys": j195.EXPECTED_ROLE_KEYS,
        "missing_selected_tokens": missing_selected,
        "missing_all_markers_tokens": missing_all_markers,
        "all_role_keys_covered": bool(
            chosen_fit["vocab_size"] == j195.EXPECTED_ROLE_KEYS and missing_selected == 0
        ),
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
    spec = SEED_SPECS.get(seed)
    if spec is None:
        raise ValueError(f"unexpected seed: {seed!r}")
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
    sorted_markers = tuple(sorted(spec["markers"]))
    rel_xy = spec["relevant_xy"]
    truth_subset = tuple(sorted(rel_xy))
    if (
        tuple(b.get("markers", [])) != sorted_markers
        or b.get("truth_x_marker") != rel_xy[0]
        or b.get("truth_y_marker") != rel_xy[1]
        or tuple(b.get("truth_subset", [])) != truth_subset
        or b.get("truth_offset") != truth_offset_for_seed(seed)
    ):
        raise ValueError(f"seed {seed}: incorrect renderer truth")

    subsets = _sorted_subsets(sorted_markers)
    expected_keys = {_subset_key_str(s, off) for s in subsets for off in CANDIDATE_OFFSETS}
    cands = b.get("candidates", {})
    if b.get("candidate_count") != len(expected_keys) or set(cands.keys()) != expected_keys:
        raise ValueError(f"seed {seed}: incomplete candidates dict")
    for s in subsets:
        for off in CANDIDATE_OFFSETS:
            ck = _subset_key_str(s, off)
            c = cands[ck]
            if tuple(c.get("subset", [])) != s or c.get("offset") != off:
                raise ValueError(f"seed {seed}: candidate key mismatch for {ck}")
            if not j195._is_finite_number(c.get("val_mse")) or c["val_mse"] < 0:
                raise ValueError(f"seed {seed}: invalid val_mse for {ck}")
            fvs = c.get("fit_vocab_size")
            if type(fvs) is not int or not 1 <= fvs <= len(s) * j195.N_BINS:
                raise ValueError(f"seed {seed}: invalid fit_vocab_size for {ck}")

    best_s, best_off = min(
        ((s, off) for s in subsets for off in CANDIDATE_OFFSETS),
        key=lambda k: (cands[_subset_key_str(k[0], k[1])]["val_mse"], len(k[0]), k[0], k[1]),
    )
    if tuple(b.get("chosen_subset", [])) != best_s or b.get("chosen_offset") != best_off:
        raise ValueError(f"seed {seed}: chosen rule contradicts candidate val MSEs")
    if b.get("subset_correct") is not (tuple(b["chosen_subset"]) == truth_subset):
        raise ValueError(f"seed {seed}: inconsistent subset_correct")
    if b.get("offset_correct") is not (b["chosen_offset"] == b["truth_offset"]):
        raise ValueError(f"seed {seed}: inconsistent offset_correct")
    if b.get("rule_correct") is not (b["subset_correct"] and b["offset_correct"]):
        raise ValueError(f"seed {seed}: inconsistent rule_correct")

    best_all_off = min(
        CANDIDATE_OFFSETS,
        key=lambda off: (cands[_subset_key_str(sorted_markers, off)]["val_mse"], off),
    )
    if b.get("all_markers_offset") != best_all_off:
        raise ValueError(f"seed {seed}: inconsistent all_markers_offset")

    if b.get("expected_role_keys") != j195.EXPECTED_ROLE_KEYS:
        raise ValueError(f"seed {seed}: invalid expected_role_keys")
    j195._check_fingerprint(b.get("chosen_embedding_fingerprint"), f"seed {seed} chosen_embedding_fingerprint")
    j195._check_fingerprint(b.get("all_markers_embedding_fingerprint"), f"seed {seed} all_markers_embedding_fingerprint")

    cvs = b.get("chosen_vocab_size")
    mst = b.get("missing_selected_tokens")
    if type(cvs) is not int or not 1 <= cvs <= len(best_s) * j195.N_BINS:
        raise ValueError(f"seed {seed}: bad chosen_vocab_size")
    if type(mst) is not int or mst < 0 or mst > 7 * len(best_s) * j195.TEST_TOTAL:
        raise ValueError(f"seed {seed}: bad missing_selected_tokens")
    if b.get("all_role_keys_covered") is not (cvs == j195.EXPECTED_ROLE_KEYS and mst == 0):
        raise ValueError(f"seed {seed}: inconsistent all_role_keys_covered")

    avs = b.get("all_markers_vocab_size")
    mat = b.get("missing_all_markers_tokens")
    if type(avs) is not int or not 1 <= avs <= len(sorted_markers) * j195.N_BINS:
        raise ValueError(f"seed {seed}: bad all_markers_vocab_size")
    if type(mat) is not int or mat < 0 or mat > 2 * len(sorted_markers) * j195.TEST_TOTAL:
        raise ValueError(f"seed {seed}: bad missing_all_markers_tokens")

    for field in ("chosen_train_mse", "all_markers_train_mse"):
        if not j195._is_finite_number(b.get(field)) or b[field] < 0:
            raise ValueError(f"invalid {field}")
    for subset, direction, size, missing in (
        (best_s, best_off, cvs, mst), (sorted_markers, best_all_off, avs, mat),
    ):
        if size < cands[_subset_key_str(subset, direction)]["fit_vocab_size"]:
            raise ValueError("refit vocabulary smaller than fit vocabulary")
        if size == len(subset) * j195.N_BINS and missing:
            raise ValueError("missing tokens with complete vocabulary")

    unique = b.get("train_xy_unique_pairs")
    if type(unique) is not int or not 1 <= unique <= j195.TRAIN_FRAMES_TOTAL:
        raise ValueError(f"seed {seed}: invalid train_xy_unique_pairs")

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
    """Validate and replay a single J202 seed record from stored distances."""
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
        for ctrl in (*CONTROL_ARMS, *DESCRIPTIVE_ARMS)
    }

    b = rec["binding"]
    pri_rate = arms_summary["selected_primary"]["success_rate"]
    pri_novel_rate = arms_summary["selected_primary"]["novel_success_rate"]
    reo_agree = arms_summary["selected_reordered"]["primary_agreement_count"]
    red_agree = arms_summary["selected_redrawn"]["primary_agreement_count"]
    ora_rate = arms_summary["oracle"]["success_rate"]

    margins = {
        ctrl: float(pri_rate - arms_summary[ctrl]["success_rate"])
        for ctrl in (*CONTROL_ARMS, *DESCRIPTIVE_ARMS)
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
        "swap_margin_ge_20_pts": bool(margins["swapped_goal_primary"] >= j195.MIN_CONTROL_MARGIN),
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
    """Validate and replay an entire multi-seed J202 payload."""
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
        "## Per-seed subset selection and evaluation",
        "",
        "| Seed | M | Truth (subset,off) | Chosen (subset,off) | Cands | Keys | Primary | Novel | Reord | Redraw | Swp (Margin) | All-Markers (Margin, W/L) | Oracle | Pass |",
        "|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for rec, ev in zip(payload["seeds"], summary["per_seed"]):
        b = rec["binding"]
        a = ev["arms"]
        m = ev["margins_vs_controls"]
        pwl = ev["paired_vs_controls"]["all_markers_primary"]
        pri = a["selected_primary"]
        lines.append(
            f"| {rec['seed']} "
            f"| {len(b['markers'])} "
            f"| ({'+'.join(b['truth_subset'])},{b['truth_offset']:+d}) "
            f"| ({'+'.join(b['chosen_subset'])},{b['chosen_offset']:+d}) "
            f"| {b['candidate_count']} "
            f"| {b['chosen_vocab_size']}/{b['expected_role_keys']} "
            f"| {pri['success_count']}/{pri['total']} ({100*pri['success_rate']:.1f}%) "
            f"| {pri['novel_success_count']}/{pri['novel_total']} ({100*pri['novel_success_rate']:.1f}%) "
            f"| {a['selected_reordered']['primary_agreement_count']}/{j195.TEST_TOTAL} "
            f"| {a['selected_redrawn']['primary_agreement_count']}/{j195.TEST_TOTAL} "
            f"| {100*a['swapped_goal_primary']['success_rate']:.1f}% ({100*m['swapped_goal_primary']:+.1f}pp) "
            f"| {100*a['all_markers_primary']['success_rate']:.1f}% ({100*m['all_markers_primary']:+.1f}pp, {pwl['wins']}/{pwl['losses']}) "
            f"| {100*a['oracle']['success_rate']:.1f}% "
            f"| {'PASS' if ev['passed'] else 'FAIL'} |"
        )
    lines.extend([
        "",
        "## Top-5 candidates by internal validation MSE per seed",
        "",
        "| Seed | Rank | Candidate | Val MSE | Fit Vocab |",
        "|---:|---:|---|---:|---:|",
    ])
    for rec in payload["seeds"]:
        cands = rec["binding"]["candidates"]
        ranked = sorted(
            cands.items(),
            key=lambda kv: (kv[1]["val_mse"], len(kv[1]["subset"]), tuple(kv[1]["subset"]), kv[1]["offset"]),
        )[:5]
        for rank, (ck, c) in enumerate(ranked, start=1):
            lines.append(f"| {rec['seed']} | {rank} | {ck} | {c['val_mse']:.8f} | {c['fit_vocab_size']} |")
    lines.extend([
        "",
        "## Disclosures",
        "- Relevant cardinality remains 2 in these worlds; no arbitrary role-count or general language claim.",
        "- Marker names per seed and shared value tokens `v000..v255` are supplied; nuisance count is not supplied.",
        "- Internal validation holdout is the last 128 of 1024 training sequences (640 frames); refit uses all 5120 training frames.",
        "- All-marker comparison is descriptive only (not a pass/fail gate).",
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

    if evaluate_payload(payload) != summary:
        raise RuntimeError("summary self-check failed")

    json_path = out_dir / "marker-subsets.json"
    md_path = out_dir / "marker-subsets.md"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(_build_markdown(payload, summary) + "\n", encoding="utf-8")
    print(f"{EXPERIMENT_NAME}: {'PASS' if summary['passed'] else 'FAIL'} -> {json_path}")


if __name__ == "__main__":
    main()

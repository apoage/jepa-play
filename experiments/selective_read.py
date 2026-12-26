"""J203: Selective read — which missing value is worth a single read?

Roadmap 05 first bridge from J202. Given two explicit `'?'` blanks on the same
side (one relevant, one irrelevant), does routing by the learned J202 marker
subset request just the missing relevant value, abstain offline and when absent,
and recover the exact complete plan after a single-token restoration?

Compares against two structural controls on identical double-blank rows:
- ``first_blank``: first `'?'` in textual order (using the fitted direction).
- ``spread_blank``: largest centered embedding spread among blank markers from
  the J202 all-marker refit (mean squared L2 from the marker's row centroid
  across its vocabulary rows, using the all-marker refit's own direction;
  earliest token breaks ties).

Usage:
    XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 orch-res run gpu -- \\
        .venv/bin/python -m experiments.selective_read \\
        [--output-dir notes/results]
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np

from experiments import action_plans as j183
from experiments import latent_time as j171
from experiments import marker_subsets as j202
from experiments import role_binding as j195
from experiments import tail_average as j198
from experiments import word_resolution as j191
from jepa_play import core

EXPERIMENT_NAME = "J203-selective-read"
SEEDS = (226, 227, 228)
ARM = j195.ARM
BLANK_TOKEN = "?"

# Renderer-only marker sets and (x, y) relevant assignments by seed; never passed to fitter.
SEED_SPECS: dict[int, dict[str, Any]] = {
    226: {
        "markers": ("dax", "wug", "zup"),
        "relevant_xy": ("dax", "zup"),
    },
    227: {
        "markers": ("dax", "kiv", "wug", "zup"),
        "relevant_xy": ("wug", "kiv"),
    },
    228: {
        "markers": ("dax", "kiv", "pel", "wug", "zup"),
        "relevant_xy": ("pel", "dax"),
    },
}

INTERNAL_FIT_SEQUENCES = j202.INTERNAL_FIT_SEQUENCES  # 896
INTERNAL_VAL_SEQUENCES = j202.INTERNAL_VAL_SEQUENCES  # 128
INTERNAL_FIT_FRAMES = j202.INTERNAL_FIT_FRAMES        # 4480
INTERNAL_VAL_FRAMES = j202.INTERNAL_VAL_FRAMES        # 640

AVG_START_STEP = j198.AVG_START_STEP  # 1800
AVG_END_STEP = j198.AVG_END_STEP      # 2000
AVG_COUNT = j198.AVG_COUNT            # 200

MIN_COMPLETE_SUCCESS = 0.90
MIN_FIRST_BLANK_MARGIN = 0.20

SIDE_AXIS_CASES = (
    ("start", 0),
    ("start", 1),
    ("goal", 0),
    ("goal", 1),
)

PRED_ARMS = ("complete", "nuisance_only", "online_present")
ALL_CASES = (
    "complete",
    "nuisance_only",
    "double_blank_offline",
    "double_blank_online_present",
    "double_blank_online_absent",
)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = ROOT / "notes" / "results"


def protocol_config() -> dict[str, Any]:
    return {
        "seeds": list(SEEDS),
        "arm": ARM,
        "blank_token": BLANK_TOKEN,
        "supplied_assumption": "marker_schema_hardcoded_router_trusted_one_token_store_exhaustive_plans",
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
        "min_complete_success": MIN_COMPLETE_SUCCESS,
        "min_first_blank_margin": MIN_FIRST_BLANK_MARGIN,
        "seed_specs_renderer_only": {
            str(s): {
                "markers": list(spec["markers"]),
                "relevant_xy": list(spec["relevant_xy"]),
            }
            for s, spec in SEED_SPECS.items()
        },
    }


def mask_markers(
    desc: str,
    target_markers: tuple[str, ...],
    offset: int,
    marker_names: tuple[str, ...],
) -> tuple[str, dict[str, str]]:
    """Replace the value token adjacent to each target marker with BLANK_TOKEN.

    Returns ``(masked_desc, original_tokens_by_marker)``.
    """
    toks = desc.split()
    n = len(toks)
    if n != 2 * len(marker_names):
        raise ValueError(f"expected {2 * len(marker_names)} tokens, got {n}: {desc!r}")
    targets = set(target_markers)
    originals: dict[str, str] = {}
    for i, tok in enumerate(toks):
        if tok in targets:
            val_idx = (i + offset) % n
            originals[tok] = toks[val_idx]
            toks[val_idx] = BLANK_TOKEN
    return " ".join(toks), originals


def replace_marker_value(
    desc: str,
    marker: str,
    new_token: str,
    offset: int,
    marker_names: tuple[str, ...],
) -> str:
    """Replace only the value token adjacent to ``marker`` with ``new_token``."""
    toks = desc.split()
    n = len(toks)
    if n != 2 * len(marker_names):
        raise ValueError(f"expected {2 * len(marker_names)} tokens, got {n}: {desc!r}")
    found = False
    for i, tok in enumerate(toks):
        if tok == marker:
            toks[(i + offset) % n] = new_token
            found = True
            break
    if not found:
        raise ValueError(f"marker {marker!r} not found in {desc!r}")
    return " ".join(toks)


def _find_blanks_in_textual_order(
    start_str: str,
    goal_str: str,
    marker_names: tuple[str, ...],
    offset: int,
) -> list[tuple[str, str]]:
    """Return all ``(side, marker)`` pairs whose adjacent value token is BLANK_TOKEN.

    Receives only masked strings, marker vocabulary, and fitted direction.
    """
    if offset not in j202.CANDIDATE_OFFSETS:
        raise ValueError(f"unsupported offset: {offset}")
    marker_set = set(marker_names)
    found: list[tuple[str, str]] = []
    for side, desc in (("start", start_str), ("goal", goal_str)):
        toks = desc.split()
        n = len(toks)
        if n != 2 * len(marker_names):
            raise ValueError(f"expected {2 * len(marker_names)} tokens, got {n}: {desc!r}")
        for i, tok in enumerate(toks):
            if tok == BLANK_TOKEN:
                marker = toks[(i - offset) % n]
                if marker in marker_set:
                    found.append((side, marker))
    return found


def route_missing_slot(
    start_str: str,
    goal_str: str,
    marker_names: tuple[str, ...],
    direction_offset: int,
    selected_markers: tuple[str, ...],
) -> tuple[str, str] | None:
    """Emit ``(side, marker)`` for the first missing retained value, else ``None``."""
    selected = set(selected_markers)
    for side, marker in _find_blanks_in_textual_order(
        start_str, goal_str, marker_names, direction_offset
    ):
        if marker in selected:
            return (side, marker)
    return None


def route_first_blank(
    start_str: str,
    goal_str: str,
    marker_names: tuple[str, ...],
    direction_offset: int,
) -> tuple[str, str] | None:
    """Control: emit the first blank in textual order using the fitted direction."""
    blanks = _find_blanks_in_textual_order(start_str, goal_str, marker_names, direction_offset)
    return blanks[0] if blanks else None


def compute_marker_embedding_spread(
    w_mat: np.ndarray,
    vocab: dict[tuple[str, str], int],
    marker_names: tuple[str, ...],
) -> dict[str, float]:
    """Mean squared L2 from marker row centroid across its vocabulary rows."""
    spread: dict[str, float] = {}
    for m in marker_names:
        cols = [idx for (mk, _tok), idx in vocab.items() if mk == m]
        if not cols:
            spread[m] = 0.0
            continue
        rows = np.asarray(w_mat[cols, :], dtype=np.float64)
        centroid = rows.mean(axis=0, keepdims=True)
        spread[m] = float(np.mean(np.sum((rows - centroid) ** 2, axis=1)))
    return spread


def route_spread_blank(
    start_str: str,
    goal_str: str,
    marker_names: tuple[str, ...],
    all_markers_offset: int,
    marker_spread: dict[str, float],
) -> tuple[str, str] | None:
    """Control: blank marker with largest centered embedding spread; earliest breaks ties."""
    blanks = _find_blanks_in_textual_order(start_str, goal_str, marker_names, all_markers_offset)
    if not blanks:
        return None
    best = blanks[0]
    best_val = marker_spread.get(best[1], 0.0)
    for cand in blanks[1:]:
        val = marker_spread.get(cand[1], 0.0)
        if val > best_val:
            best = cand
            best_val = val
    return best


def run_selective_case(
    starts: list[str],
    goals: list[str],
    marker_names: tuple[str, ...],
    direction_offset: int,
    selected_markers: tuple[str, ...],
    encode_fn: Callable[[list[str]], tuple[np.ndarray, int]],
    predict_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    store_fn: Callable[[int, str, str], str | None] | None,
) -> dict[str, Any]:
    """Execute selective routing, optional row-local store lookup, and planning.

    Guarantees:
    - No store call when the router emits ``None``.
    - At most one store call per row when ``store_fn`` is provided.
    - No ``encode_fn`` or ``predict_fn`` call on abstaining rows.
    - Re-encodes restored strings from scratch.
    """
    n = len(starts)
    if len(goals) != n:
        raise ValueError(f"mismatched start/goal count: {n} vs {len(goals)}")

    requests: list[list[str] | None] = []
    read_counts: list[int] = []
    abstained: list[bool] = []
    restored_starts: list[str] = []
    restored_goals: list[str] = []
    active_indices: list[int] = []

    for i in range(n):
        s_str, g_str = starts[i], goals[i]
        req = route_missing_slot(s_str, g_str, marker_names, direction_offset, selected_markers)
        requests.append([req[0], req[1]] if req is not None else None)
        if req is None:
            read_counts.append(0)
            abstained.append(False)
            active_indices.append(i)
            restored_starts.append(s_str)
            restored_goals.append(g_str)
            continue

        if store_fn is None:
            read_counts.append(0)
            abstained.append(True)
            continue

        side, marker = req
        token = store_fn(i, side, marker)
        read_counts.append(1)
        if token is None:
            abstained.append(True)
            continue

        if side == "start":
            s_str = replace_marker_value(s_str, marker, token, direction_offset, marker_names)
        elif side == "goal":
            g_str = replace_marker_value(g_str, marker, token, direction_offset, marker_names)
        else:
            raise ValueError(f"invalid side: {side!r}")
        abstained.append(False)
        active_indices.append(i)
        restored_starts.append(s_str)
        restored_goals.append(g_str)

    preds_full: np.ndarray | None = None
    missing_tokens = 0
    if active_indices:
        enc_s, ms = encode_fn(restored_starts)
        enc_g, mg = encode_fn(restored_goals)
        missing_tokens = int(ms + mg)
        preds_active = np.asarray(predict_fn(enc_s, enc_g), dtype=np.float64)
        if len(active_indices) == n:
            preds_full = preds_active
        else:
            preds_full = np.full((n, j195.NUM_PLANS), np.nan, dtype=np.float64)
            preds_full[active_indices, :] = preds_active

    return {
        "requests": requests,
        "read_counts": read_counts,
        "abstained": abstained,
        "active_count": len(active_indices),
        "missing_tokens": missing_tokens,
        "pred_sq_dists": preds_full,
    }


def _choose_plans(scores: np.ndarray, candidate_order: np.ndarray) -> np.ndarray:
    rows = np.arange(scores.shape[0])
    return candidate_order[rows, scores[rows[:, None], candidate_order].argmin(axis=1)]


def run_seed(seed: int) -> dict[str, Any]:
    """Run one fresh-seed world, J202 subset selection, J198 tail-averaged planner, and J203 eval."""
    spec = SEED_SPECS[seed]
    markers: tuple[str, ...] = spec["markers"]
    relevant_xy: tuple[str, str] = spec["relevant_xy"]
    nuisance_markers = tuple(m for m in markers if m not in relevant_xy)
    all_orders: tuple[tuple[str, ...], ...] = tuple(itertools.permutations(markers))
    marker_first = seed % 2 == 0
    truth_offset = j202.truth_offset_for_seed(seed)
    truth_subset = tuple(sorted(relevant_xy))
    sorted_markers = tuple(sorted(markers))

    # Exact J195/J202 RNG offsets + J203 (+28, +29)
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
    te_start_perm_rng = np.random.default_rng(seed * 1000 + 26)
    te_goal_perm_rng = np.random.default_rng(seed * 1000 + 27)
    side_axis_rng = np.random.default_rng(seed * 1000 + 28)
    nuisance_choice_rng = np.random.default_rng(seed * 1000 + 29)

    q = j171.make_projection(q_rng, j195.STATE_DIM)

    # Training data (exact J183 dynamics, complete frames only)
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
    tr_z_flat = tr_z_traj.reshape(-1, j195.STATE_DIM)
    tr_bx = np.asarray(j191.angle_to_bin(tr_xs.reshape(-1), j195.N_BINS), dtype=np.int64)
    tr_by = np.asarray(j191.angle_to_bin(tr_ys.reshape(-1), j195.N_BINS), dtype=np.int64)
    tr_fillers = tr_filler_rng.integers(0, j195.N_BINS, size=(j195.TRAIN_FRAMES_TOTAL, len(nuisance_markers)))
    tr_order_idxs = tr_perm_rng.integers(0, len(all_orders), size=j195.TRAIN_FRAMES_TOTAL)

    tr_descs = [
        j202.render_multi_marker_state(
            int(tr_bx[i]),
            int(tr_by[i]),
            {m: int(tr_fillers[i, j]) for j, m in enumerate(nuisance_markers)},
            all_orders[int(tr_order_idxs[i])],
            relevant_xy,
            marker_first,
        )
        for i in range(j195.TRAIN_FRAMES_TOTAL)
    ]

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

    n_nuis = len(nuisance_markers)
    sf_1 = te_start_filler_rng.integers(0, j195.N_BINS, size=(j195.TEST_TOTAL, n_nuis))
    gf_1 = te_goal_filler_rng.integers(0, j195.N_BINS, size=(j195.TEST_TOTAL, n_nuis))
    s_ord_idxs = te_start_perm_rng.integers(0, len(all_orders), size=j195.TEST_TOTAL)
    g_ord_idxs = te_goal_perm_rng.integers(0, len(all_orders), size=j195.TEST_TOTAL)

    s_primary: list[str] = []
    g_primary: list[str] = []
    for i in range(j195.TEST_TOTAL):
        s_ord = all_orders[int(s_ord_idxs[i])]
        g_ord = all_orders[int(g_ord_idxs[i])]
        snb = {m: int(sf_1[i, j]) for j, m in enumerate(nuisance_markers)}
        gnb = {m: int(gf_1[i, j]) for j, m in enumerate(nuisance_markers)}
        s_primary.append(
            j202.render_multi_marker_state(int(te_sx[i]), int(te_sy[i]), snb, s_ord, relevant_xy, marker_first)
        )
        g_primary.append(
            j202.render_multi_marker_state(int(te_gxb[i]), int(te_gyb[i]), gnb, g_ord, relevant_xy, marker_first)
        )

    # Balanced side x relevant axis (128 each, shuffled by seed*1000+28)
    side_axis_ids = np.repeat(np.arange(len(SIDE_AXIS_CASES), dtype=np.int32), j195.TEST_TOTAL // 4)
    side_axis_rng.shuffle(side_axis_ids)
    nuisance_idxs = nuisance_choice_rng.integers(0, n_nuis, size=j195.TEST_TOTAL)

    s_nuis_only: list[str] = []
    g_nuis_only: list[str] = []
    s_double: list[str] = []
    g_double: list[str] = []
    expected_keys: list[list[str]] = []
    mask_meta: list[dict[str, Any]] = []
    store_rows: list[dict[tuple[str, str], str]] = []

    for i in range(j195.TEST_TOTAL):
        side, rel_axis = SIDE_AXIS_CASES[int(side_axis_ids[i])]
        rel_marker = relevant_xy[rel_axis]
        nuis_marker = nuisance_markers[int(nuisance_idxs[i])]
        expected_keys.append([side, rel_marker])
        mask_meta.append({
            "side": side,
            "relevant_axis": int(rel_axis),
            "relevant_marker": rel_marker,
            "nuisance_marker": nuis_marker,
        })
        if side == "start":
            s_n, _ = mask_markers(s_primary[i], (nuis_marker,), truth_offset, sorted_markers)
            g_n = g_primary[i]
            s_d, orig = mask_markers(s_primary[i], (rel_marker, nuis_marker), truth_offset, sorted_markers)
            g_d = g_primary[i]
        else:
            s_n = s_primary[i]
            g_n, _ = mask_markers(g_primary[i], (nuis_marker,), truth_offset, sorted_markers)
            s_d = s_primary[i]
            g_d, orig = mask_markers(g_primary[i], (rel_marker, nuis_marker), truth_offset, sorted_markers)
        s_nuis_only.append(s_n)
        g_nuis_only.append(g_n)
        s_double.append(s_d)
        g_double.append(g_d)
        store_rows.append({(side, m): tok for m, tok in orig.items()})

    # Word-only subset fitting (receives ONLY complete tr_descs, tr_z_flat, sorted_markers)
    cand = j202.fit_subset_candidates(
        tr_descs, tr_z_flat, sorted_markers, ridge_lambda=j195.RIDGE_LAMBDA, fit_frames=INTERNAL_FIT_FRAMES
    )
    chosen_subset, chosen_offset = cand["chosen_key"]
    chosen_fit = cand["chosen_fit"]
    all_subset, all_offset = cand["all_markers_key"]
    all_fit = cand["all_markers_fit"]

    marker_spread = compute_marker_embedding_spread(
        all_fit["w_mat"], all_fit["vocab"], sorted_markers
    )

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

    def encode_fn(descs: list[str]) -> tuple[np.ndarray, int]:
        return j202.encode_subset_descriptions(
            descs, chosen_subset, chosen_offset, sorted_markers, chosen_fit["w_mat"], chosen_fit["vocab"]
        )

    def make_predict_fn(label: str) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
        def _pred(s_enc: np.ndarray, g_enc: np.ndarray) -> np.ndarray:
            return j195._predict_arm_sq_dists(avg_model, avg_v, s_enc, g_enc, label)
        return _pred

    def present_store(row: int, side: str, marker: str) -> str | None:
        return store_rows[row].get((side, marker))

    def absent_store(_row: int, _side: str, _marker: str) -> str | None:
        return None

    case_results = {
        "complete": run_selective_case(
            s_primary, g_primary, sorted_markers, chosen_offset, chosen_subset,
            encode_fn, make_predict_fn(f"seed {seed} complete"), present_store,
        ),
        "nuisance_only": run_selective_case(
            s_nuis_only, g_nuis_only, sorted_markers, chosen_offset, chosen_subset,
            encode_fn, make_predict_fn(f"seed {seed} nuisance_only"), present_store,
        ),
        "double_blank_offline": run_selective_case(
            s_double, g_double, sorted_markers, chosen_offset, chosen_subset,
            encode_fn, make_predict_fn(f"seed {seed} double_blank_offline"), None,
        ),
        "double_blank_online_present": run_selective_case(
            s_double, g_double, sorted_markers, chosen_offset, chosen_subset,
            encode_fn, make_predict_fn(f"seed {seed} double_blank_online_present"), present_store,
        ),
        "double_blank_online_absent": run_selective_case(
            s_double, g_double, sorted_markers, chosen_offset, chosen_subset,
            encode_fn, make_predict_fn(f"seed {seed} double_blank_online_absent"), absent_store,
        ),
    }

    avg_fp_after = j183.predictor_and_action_fingerprint(avg_model, avg_v)
    if avg_fp_after != avg_fp:
        raise ValueError(f"seed {seed}: averaged planner fingerprint drifted during eval")

    # Controls on identical double-blank rows
    first_blank_requests = [
        list(r) if r is not None else None
        for r in (
            route_first_blank(s_double[i], g_double[i], sorted_markers, chosen_offset)
            for i in range(j195.TEST_TOTAL)
        )
    ]
    spread_blank_requests = [
        list(r) if r is not None else None
        for r in (
            route_spread_blank(s_double[i], g_double[i], sorted_markers, all_offset, marker_spread)
            for i in range(j195.TEST_TOTAL)
        )
    ]

    goals_f64 = goals.astype(np.float64)
    true_sq_dists = np.sum((te_z_end.astype(np.float64) - goals_f64[:, None, :]) ** 2, axis=-1)
    if not np.all(np.isfinite(true_sq_dists)):
        raise ValueError(f"seed {seed}: nonfinite true squared distances")

    # Save validation MSEs at full precision (no rounding)
    candidates_summary = {}
    for (subset, off), c in sorted(
        cand["candidates"].items(), key=lambda kv: (len(kv[0][0]), kv[0][0], kv[0][1])
    ):
        candidates_summary[j202._subset_key_str(subset, off)] = {
            "subset": list(subset),
            "offset": int(off),
            "val_mse": float(c["val_mse"]),
            "fit_vocab_size": int(c["fit_vocab_size"]),
        }

    binding_diagnostics = {
        "markers": list(sorted_markers),
        "truth_x_marker": relevant_xy[0],
        "truth_y_marker": relevant_xy[1],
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
        "chosen_train_mse": float(chosen_fit["train_mse"]),
        "chosen_embedding_fingerprint": chosen_fit["embedding_fingerprint"],
        "all_markers_vocab_size": int(all_fit["vocab_size"]),
        "all_markers_train_mse": float(all_fit["train_mse"]),
        "all_markers_embedding_fingerprint": all_fit["embedding_fingerprint"],
        "all_markers_spread": {m: float(marker_spread[m]) for m in sorted_markers},
        "expected_role_keys": j195.EXPECTED_ROLE_KEYS,
        "missing_complete_tokens": int(case_results["complete"]["missing_tokens"]),
        "missing_nuisance_only_tokens": int(case_results["nuisance_only"]["missing_tokens"]),
        "missing_online_present_tokens": int(case_results["double_blank_online_present"]["missing_tokens"]),
        "all_role_keys_covered": bool(
            chosen_fit["vocab_size"] == j195.EXPECTED_ROLE_KEYS
            and case_results["complete"]["missing_tokens"] == 0
        ),
    }

    planner_diagnostics = {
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
    }

    return {
        "seed": int(seed),
        "split_check": split_check,
        "binding": binding_diagnostics,
        "planner": planner_diagnostics,
        "hidden_plans": hidden_plans.tolist(),
        "candidate_order": candidate_order.tolist(),
        "true_sq_dists": true_sq_dists.tolist(),
        "mask_meta": mask_meta,
        "expected_keys": expected_keys,
        "cases": {
            name: {
                "requests": res["requests"],
                "read_counts": res["read_counts"],
                "abstained": res["abstained"],
                "active_count": int(res["active_count"]),
                "missing_tokens": int(res["missing_tokens"]),
            }
            for name, res in case_results.items()
        },
        "controls": {
            "first_blank_requests": first_blank_requests,
            "spread_blank_requests": spread_blank_requests,
        },
        "pred_sq_dists": {
            "complete": case_results["complete"]["pred_sq_dists"].tolist(),
            "nuisance_only": case_results["nuisance_only"]["pred_sq_dists"].tolist(),
            "online_present": case_results["double_blank_online_present"]["pred_sq_dists"].tolist(),
        },
    }


def evaluate_seed_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Validate and score a single seed record from J203."""
    seed = int(rec["seed"])
    spec = SEED_SPECS[seed]
    n = j195.TEST_TOTAL
    tol_sq = j195.ENDPOINT_TOL ** 2

    b = rec["binding"]
    expected_markers = sorted(spec["markers"])
    if b["markers"] != expected_markers:
        raise ValueError(f"seed {seed}: unexpected markers {b['markers']}")
    expected_cand_count = (2 ** len(expected_markers) - 1) * 2
    if b["candidate_count"] != expected_cand_count or len(b["candidates"]) != expected_cand_count:
        raise ValueError(f"seed {seed}: incomplete candidates dict")

    def _tie_key(k: str) -> tuple[float, int, tuple[str, ...], int]:
        c = b["candidates"][k]
        val_mse = float(c["val_mse"])
        if not np.isfinite(val_mse) or val_mse < 0.0:
            raise ValueError(f"seed {seed}: invalid val_mse for {k}")
        return (val_mse, len(c["subset"]), tuple(c["subset"]), int(c["offset"]))

    best_k = min(b["candidates"].keys(), key=_tie_key)
    best_c = b["candidates"][best_k]
    if b["chosen_subset"] != best_c["subset"] or int(b["chosen_offset"]) != int(best_c["offset"]):
        raise ValueError(f"seed {seed}: chosen rule contradicts validation minimum")

    all_keys = [
        j202._subset_key_str(tuple(expected_markers), off) for off in j202.CANDIDATE_OFFSETS
    ]
    best_all_k = min(all_keys, key=_tie_key)
    best_all_c = b["candidates"][best_all_k]
    if int(b["all_markers_offset"]) != int(best_all_c["offset"]):
        raise ValueError(f"seed {seed}: inconsistent all_markers_offset")

    for field in ("chosen_train_mse", "all_markers_train_mse"):
        val = float(b[field])
        if not np.isfinite(val) or val < 0.0:
            raise ValueError(f"seed {seed}: invalid {field}={val}")
    if int(b["chosen_vocab_size"]) != j195.EXPECTED_ROLE_KEYS:
        raise ValueError(f"seed {seed}: unexpected chosen_vocab_size={b['chosen_vocab_size']}")
    if int(b["missing_complete_tokens"]) != 0:
        raise ValueError(f"seed {seed}: missing_complete_tokens={b['missing_complete_tokens']}")

    p = rec["planner"]
    if p["averaged_fingerprint"] != p["averaged_fingerprint_after_eval"]:
        raise ValueError(f"seed {seed}: averaged planner fingerprint drifted")

    for key in ("init_fingerprint", "final_fingerprint", "averaged_fingerprint"):
        j195._check_fingerprint(p[key], key)
    if p["trainable_param_count"] != j195.TRAINABLE_PARAM_COUNT or any(
        not j195._is_finite_number(p[k]) or p[k] < 0
        for k in ("loss_first", "loss_last", "loss_min", "loss_tail_mean")
    ):
        raise ValueError("invalid planner metadata")
    split = rec["split_check"]
    minima = [split[k] for k in ("min_train_test_linf", "min_train_start_dup_linf", "min_test_start_dup_linf")]
    if (split["tolerance"] != j195.LEAK_TOL or split["train_frames"] != 5
            or split["test_frames"] != 5 or split["test_plans"] != 16
            or not all(j195._is_finite_number(x) and x >= 0 for x in minima)
            or split["passed"] is not (min(minima) >= j195.LEAK_TOL)):
        raise ValueError("invalid split measurements")
    x, y = spec["relevant_xy"]
    direction = 1 if seed % 2 == 0 else -1
    if (b["truth_x_marker"], b["truth_y_marker"], b["truth_subset"], b["truth_offset"]) != (
            x, y, sorted((x, y)), direction):
        raise ValueError("incorrect renderer truth")
    subset_ok = b["chosen_subset"] == sorted((x, y))
    offset_ok = b["chosen_offset"] == direction
    if (b["subset_correct"] is not subset_ok or b["offset_correct"] is not offset_ok
            or b["rule_correct"] is not (subset_ok and offset_ok)
            or b["expected_role_keys"] != 512 or b["all_role_keys_covered"] is not True):
        raise ValueError("inconsistent binding diagnostics")
    for subset in j202._sorted_subsets(tuple(expected_markers)):
        for off in (-1, 1):
            candidate = b["candidates"].get(j202._subset_key_str(subset, off), {})
            if (candidate.get("subset") != list(subset) or candidate.get("offset") != off
                    or not 1 <= candidate.get("fit_vocab_size", 0) <= 256 * len(subset)):
                raise ValueError("invalid candidate metadata")
    for key in ("chosen_embedding_fingerprint", "all_markers_embedding_fingerprint"):
        j195._check_fingerprint(b[key], key)
    if type(p.get("avg_sample_count")) is not int:
        raise ValueError("invalid average count")
    size = b.get("all_markers_vocab_size")
    if type(size) is not int or size != len(expected_markers) * j195.N_BINS:
        raise ValueError("invalid all-marker vocabulary")
    spreads = b["all_markers_spread"]
    if set(spreads) != set(expected_markers) or any(
            not j195._is_finite_number(v) or v < 0 for v in spreads.values()):
        raise ValueError("invalid spread")
    expected_keys = rec["expected_keys"]
    if len(expected_keys) != n:
        raise ValueError(f"seed {seed}: expected_keys len {len(expected_keys)} != {n}")

    # Verify balanced side x relevant axis
    meta = rec["mask_meta"]
    if len(meta) != n:
        raise ValueError(f"seed {seed}: mask_meta len {len(meta)} != {n}")
    bucket_counts: dict[tuple[str, int], int] = {c: 0 for c in SIDE_AXIS_CASES}
    for i, m in enumerate(meta):
        key = (m["side"], int(m["relevant_axis"]))
        if (key not in bucket_counts or m["relevant_marker"] != spec["relevant_xy"][key[1]]
                or m["nuisance_marker"] not in set(expected_markers) - {x, y}):
            raise ValueError("invalid mask metadata")
        bucket_counts[key] += 1
        if expected_keys[i] != [m["side"], m["relevant_marker"]]:
            raise ValueError(f"seed {seed}: row {i} expected_key mismatch")
    balanced = all(v == n // 4 for v in bucket_counts.values())

    # Validate cases
    cases = rec["cases"]
    if set(cases.keys()) != set(ALL_CASES):
        raise ValueError(f"seed {seed}: unexpected case keys {sorted(cases.keys())}")
    for cname in ALL_CASES:
        c = cases[cname]
        if len(c["requests"]) != n or len(c["read_counts"]) != n or len(c["abstained"]) != n:
            raise ValueError(f"seed {seed}: case {cname} length mismatch")

        if (any(type(v) is not bool for v in c["abstained"])
                or c["active_count"] != n - sum(c["abstained"])
                or any(type(v) is not int or v not in (0, 1) for v in c["read_counts"])):
            raise ValueError("invalid case activity")
        if cname in ("complete", "nuisance_only") and (
                any(c["abstained"]) or any(req is not None for req in c["requests"])):
            raise ValueError("unexpected abstention or request")
        if cname in ("complete", "nuisance_only", "double_blank_online_present"):
            label = cname.removeprefix("double_blank_")
            missing = b.get(f"missing_{label}_tokens")
            if type(missing) is not int or missing != c["missing_tokens"]:
                raise ValueError("inconsistent coverage")
        if type(c["missing_tokens"]) is not int or c["missing_tokens"] != 0:
            raise ValueError("unexpected missing encoded token")
    for key in ("first_blank_requests", "spread_blank_requests"):
        if len(rec["controls"][key]) != n:
            raise ValueError("invalid control length")
    complete_reads = sum(cases["complete"]["read_counts"])
    nuis_reads = sum(cases["nuisance_only"]["read_counts"])
    offline_reads = sum(cases["double_blank_offline"]["read_counts"])
    present_reads = cases["double_blank_online_present"]["read_counts"]
    absent_reads = cases["double_blank_online_absent"]["read_counts"]

    offline_silent = sum(1 for a in cases["double_blank_offline"]["abstained"] if not a)
    absent_silent = sum(1 for a in cases["double_blank_online_absent"]["abstained"] if not a)
    present_abstained = sum(1 for a in cases["double_blank_online_present"]["abstained"] if a)

    router_correct = sum(
        1 for i in range(n) if cases["double_blank_online_present"]["requests"][i] == expected_keys[i]
    )
    offline_correct = sum(
        1 for i in range(n) if cases["double_blank_offline"]["requests"][i] == expected_keys[i]
    )
    absent_correct = sum(
        1 for i in range(n) if cases["double_blank_online_absent"]["requests"][i] == expected_keys[i]
    )
    first_blank_correct = sum(
        1 for i in range(n) if rec["controls"]["first_blank_requests"][i] == expected_keys[i]
    )
    spread_blank_correct = sum(
        1 for i in range(n) if rec["controls"]["spread_blank_requests"][i] == expected_keys[i]
    )

    # Plan evaluation
    truth = np.asarray(rec["true_sq_dists"], dtype=np.float64)
    order = np.asarray(rec["candidate_order"], dtype=np.int32)
    rows = np.arange(n)

    hidden = np.asarray(rec["hidden_plans"])
    raw_order = np.asarray(rec["candidate_order"])
    if (hidden.shape != (n,) or hidden.dtype.kind not in "iu"
            or not np.array_equal(np.sort(hidden), np.repeat(np.arange(16), 32))
            or raw_order.dtype.kind not in "iu" or order.shape != (n, 16)
            or not np.all(np.sort(raw_order, axis=1) == np.arange(16))
            or truth.shape != (n, 16) or not np.isfinite(truth).all()
            or np.any(truth < 0) or np.any(truth[rows, hidden] != 0)
            or set(rec["pred_sq_dists"]) != set(PRED_ARMS)):
        raise ValueError("invalid simulator or candidate data")
    oracle_choices = _choose_plans(truth, order)
    oracle_ok = truth[rows, oracle_choices] <= tol_sq

    arm_choices: dict[str, np.ndarray] = {}
    arm_success: dict[str, int] = {}
    for arm in PRED_ARMS:
        scores = np.asarray(rec["pred_sq_dists"][arm], dtype=np.float64)
        if scores.shape != (n, j195.NUM_PLANS) or np.any(scores < 0) or not np.all(np.isfinite(scores)):
            raise ValueError(f"seed {seed}: invalid pred_sq_dists for {arm}")
        ch = _choose_plans(scores, order)
        ok = truth[rows, ch] <= tol_sq
        arm_choices[arm] = ch
        arm_success[arm] = int(ok.sum())

    agree_nuis = int((arm_choices["nuisance_only"] == arm_choices["complete"]).sum())
    agree_restored = int((arm_choices["online_present"] == arm_choices["complete"]).sum())

    gates = {
        "split_passed": bool(rec["split_check"]["passed"]),
        "balanced_side_axis": bool(balanced),
        "avg_sample_count_200": bool(int(p["avg_sample_count"]) == AVG_COUNT),
        "oracle_perfect": bool(oracle_ok.all()),
        "subset_and_direction_correct": bool(b["rule_correct"]),
        "selected_keys_covered": bool(b["all_role_keys_covered"]),
        "complete_success_ge_90": bool(arm_success["complete"] / n >= MIN_COMPLETE_SUCCESS),
        "all_requests_correct": bool(
            router_correct == n and offline_correct == n and absent_correct == n
        ),
        "beats_first_blank_ge_20pp": bool(
            (router_correct - first_blank_correct) / n >= MIN_FIRST_BLANK_MARGIN
        ),
        "zero_offline_absent_silent_plans": bool(offline_silent == 0 and absent_silent == 0),
        "zero_unnecessary_reads": bool(complete_reads == 0 and nuis_reads == 0 and offline_reads == 0),
        "exactly_one_online_read_per_double_blank": bool(
            all(r == 1 for r in present_reads)
            and all(r == 1 for r in absent_reads)
            and present_abstained == 0
        ),
        "exact_plan_agreement_restored_and_nuisance": bool(
            agree_restored == n and agree_nuis == n
        ),
    }

    return {
        "seed": seed,
        "bucket_counts": {f"{k[0]}_axis{k[1]}": v for k, v in bucket_counts.items()},
        "oracle_success_count": int(oracle_ok.sum()),
        "complete_success_count": arm_success["complete"],
        "complete_success_rate": float(arm_success["complete"] / n),
        "nuisance_only_agreement_count": agree_nuis,
        "online_present_agreement_count": agree_restored,
        "router_query_correct": router_correct,
        "router_query_accuracy": float(router_correct / n),
        "first_blank_query_correct": first_blank_correct,
        "first_blank_query_accuracy": float(first_blank_correct / n),
        "spread_blank_query_correct": spread_blank_correct,
        "spread_blank_query_accuracy": float(spread_blank_correct / n),
        "read_totals": {
            "complete": int(complete_reads),
            "nuisance_only": int(nuis_reads),
            "double_blank_offline": int(offline_reads),
            "double_blank_online_present": int(sum(present_reads)),
            "double_blank_online_absent": int(sum(absent_reads)),
        },
        "abstain_counts": {
            "complete": int(sum(cases["complete"]["abstained"])),
            "nuisance_only": int(sum(cases["nuisance_only"]["abstained"])),
            "double_blank_offline": int(sum(cases["double_blank_offline"]["abstained"])),
            "double_blank_online_present": int(present_abstained),
            "double_blank_online_absent": int(sum(cases["double_blank_online_absent"]["abstained"])),
        },
        "gates": gates,
        "passed": bool(all(gates.values())),
    }


def evaluate_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate and aggregate the full J203 payload; reject inconsistent summary."""
    if payload.get("experiment") != EXPERIMENT_NAME or payload.get("config") != protocol_config():
        raise ValueError("invalid experiment or protocol")
    seeds = payload.get("seeds")
    if not isinstance(seeds, list) or len(seeds) != len(SEEDS):
        raise ValueError(f"expected {len(SEEDS)} seed records")
    seed_ids = [int(r["seed"]) for r in seeds]
    if tuple(seed_ids) != SEEDS:
        raise ValueError(f"unexpected seed order: {seed_ids}")

    per_seed = [evaluate_seed_record(r) for r in seeds]
    distinct_final = len({r["planner"]["final_fingerprint"] for r in seeds}) == len(SEEDS)
    distinct_avg = len({r["planner"]["averaged_fingerprint"] for r in seeds}) == len(SEEDS)
    computed = {
        "per_seed": per_seed,
        "distinct_final_fingerprints": bool(distinct_final),
        "distinct_averaged_fingerprints": bool(distinct_avg),
        "passed": bool(distinct_final and distinct_avg and all(s["passed"] for s in per_seed)),
    }
    if "summary" in payload and payload["summary"] != computed:
        raise ValueError("inconsistent summary in payload")
    return computed


def render_markdown(payload: dict[str, Any]) -> str:
    s = payload["summary"]
    lines = [
        f"# {EXPERIMENT_NAME}",
        "",
        f"Overall: **{'PASS' if s['passed'] else 'FAIL'}**",
        "",
        "| Seed | Subset / Offset | Complete Acc | Router Acc | First-Blank Acc | Spread-Blank Acc | Restored Agree | Nuisance Agree | Reads (C/N/Off/OnP/OnA) | Gate |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for rec, rep in zip(payload["seeds"], s["per_seed"], strict=True):
        b = rec["binding"]
        rt = rep["read_totals"]
        reads_str = (
            f"{rt['complete']}/{rt['nuisance_only']}/{rt['double_blank_offline']}/"
            f"{rt['double_blank_online_present']}/{rt['double_blank_online_absent']}"
        )
        lines.append(
            f"| {rep['seed']} | `{','.join(b['chosen_subset'])}` ({b['chosen_offset']:+d}) "
            f"| {rep['complete_success_rate']:.4f} ({rep['complete_success_count']}/512) "
            f"| {rep['router_query_accuracy']:.4f} ({rep['router_query_correct']}/512) "
            f"| {rep['first_blank_query_accuracy']:.4f} ({rep['first_blank_query_correct']}/512) "
            f"| {rep['spread_blank_query_accuracy']:.4f} ({rep['spread_blank_query_correct']}/512) "
            f"| {rep['online_present_agreement_count']}/512 "
            f"| {rep['nuisance_only_agreement_count']}/512 "
            f"| {reads_str} "
            f"| {'PASS' if rep['passed'] else 'FAIL'} |"
        )
    lines.extend([
        "",
        "Disclosures: explicit `'?'` gaps, supplied marker schema, hardcoded routing policy, "
        "trusted one-token store, exhaustive 16-plan search. Structural routing only; no learned "
        "uncertainty, natural language, autonomous query learning, conflict handling, or robustness claims.",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run J203 selective read experiment.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for selective-read.{json,md}",
    )
    args = parser.parse_args()
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    seed_records = [run_seed(seed) for seed in SEEDS]
    payload: dict[str, Any] = {
        "experiment": EXPERIMENT_NAME,
        "config": protocol_config(),
        "seeds": seed_records,
    }
    payload["summary"] = evaluate_payload(payload)

    json_path = out_dir / "selective-read.json"
    md_path = out_dir / "selective-read.md"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(payload), encoding="utf-8")
    print(f"wrote {json_path} and {md_path}; passed={payload['summary']['passed']}")


if __name__ == "__main__":
    main()

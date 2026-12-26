"""J204: Reply check — can the planner detect false one-token replies?

Roadmap 05, conflict handling using learned dynamics. Tests online feasibility
of a plan after J203 selective retrieval using the absolute predicted residual
(minimum predicted squared distance <= 0.01) instead of retrospective margins.

Usage:
    XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 orch-res run gpu -- \\
        .venv/bin/python -m experiments.reply_check \\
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
from experiments import selective_read as j203
from experiments import tail_average as j198
from experiments import word_resolution as j191
from jepa_play import core

EXPERIMENT_NAME = "J204-reply-check"
SEEDS = (229, 230, 231)
ARM = j195.ARM
BLANK_TOKEN = j203.BLANK_TOKEN

# Renderer-only marker sets and (x, y) relevant assignments by seed (mapped from J203 226, 227, 228).
SEED_SPECS: dict[int, dict[str, Any]] = {
    229: {
        "markers": ("dax", "wug", "zup"),
        "relevant_xy": ("dax", "zup"),
    },
    230: {
        "markers": ("dax", "kiv", "wug", "zup"),
        "relevant_xy": ("wug", "kiv"),
    },
    231: {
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

SIDE_AXIS_CASES = j203.SIDE_AXIS_CASES

REPLY_ARMS: dict[str, int] = {
    "honest": 0,
    "shift_8": 8,
    "shift_64": 64,
}
ARM_NAMES = tuple(REPLY_ARMS.keys())

MAX_ACCEPT_SQ_DIST = 0.01  # L2 <= 0.10
MIN_HONEST_ACCEPTED = 0.95
MIN_HONEST_ACCEPTED_SUCCESS = 0.90
MIN_CORRUPT_FLAGGED = 0.90

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = ROOT / "notes" / "results"


def protocol_config() -> dict[str, Any]:
    return {
        "seeds": list(SEEDS),
        "arm": ARM,
        "blank_token": BLANK_TOKEN,
        "reply_arms_bin_shift": dict(REPLY_ARMS),
        "max_accept_sq_dist": MAX_ACCEPT_SQ_DIST,
        "min_honest_accepted": MIN_HONEST_ACCEPTED,
        "min_honest_accepted_success": MIN_HONEST_ACCEPTED_SUCCESS,
        "min_corrupt_flagged": MIN_CORRUPT_FLAGGED,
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
        "seed_specs_renderer_only": {
            str(s): {
                "markers": list(spec["markers"]),
                "relevant_xy": list(spec["relevant_xy"]),
            }
            for s, spec in SEED_SPECS.items()
        },
    }


def _token_to_bin(token: str) -> int:
    if not token.startswith("v") or len(token) != 4 or not token[1:].isdigit():
        raise ValueError(f"invalid bin token: {token!r}")
    b = int(token[1:])
    if not (0 <= b < j195.N_BINS):
        raise ValueError(f"bin token out of range: {token!r}")
    return b


def shift_bin_token(token: str, shift: int, n_bins: int = j195.N_BINS) -> str:
    """Shift a bin token modulo n_bins."""
    b = _token_to_bin(token)
    return f"v{(b + shift) % n_bins:03d}"


def check_reply_policy(
    pred_sq_dists_row: np.ndarray,
    tie_order_row: np.ndarray,
    max_accept_sq_dist: float = MAX_ACCEPT_SQ_DIST,
) -> tuple[int, bool]:
    """Row-local policy seeing ONLY finite predicted squared distances and tie order.

    Returns ``(chosen_plan_index, accepted)``. Accepts the nearest plan iff its
    predicted squared distance is ``<= max_accept_sq_dist``; otherwise abstains.
    """
    scores = np.asarray(pred_sq_dists_row, dtype=np.float64)
    order = np.asarray(tie_order_row, dtype=np.int32)
    if scores.ndim != 1 or order.ndim != 1 or scores.shape[0] != order.shape[0]:
        raise ValueError("policy inputs must be 1D arrays of matching length")
    if not np.all(np.isfinite(scores)):
        raise ValueError("policy received non-finite predicted squared distances")
    if not np.all(np.sort(order) == np.arange(scores.shape[0])):
        raise ValueError("policy received invalid tie permutation")
    pos = int(np.argmin(scores[order]))
    chosen = int(order[pos])
    min_sq = float(scores[chosen])
    accepted = bool(min_sq <= max_accept_sq_dist)
    return chosen, accepted


def make_shifted_store(
    store_rows: list[dict[tuple[str, str], str]],
    bin_shift: int,
) -> Callable[[int, str, str], str | None]:
    """Create a row-local store that applies ``bin_shift`` modulo N_BINS to the requested value."""
    def _store(row: int, side: str, marker: str) -> str | None:
        tok = store_rows[row].get((side, marker))
        if tok is None:
            return None
        return shift_bin_token(tok, bin_shift, j195.N_BINS)
    return _store


def run_reply_arm(
    starts: list[str],
    goals: list[str],
    marker_names: tuple[str, ...],
    direction_offset: int,
    selected_markers: tuple[str, ...],
    encode_fn: Callable[[list[str]], tuple[np.ndarray, int]],
    predict_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    store_fn: Callable[[int, str, str], str | None],
    tie_orders: np.ndarray,
) -> dict[str, Any]:
    """Route, perform one row-local store read, re-encode with nuisance blank, predict, and apply policy."""
    n = len(starts)
    if len(goals) != n:
        raise ValueError(f"mismatched start/goal count: {n} vs {len(goals)}")
    if tie_orders.shape != (n, j195.NUM_PLANS):
        raise ValueError(f"unexpected tie_orders shape: {tie_orders.shape}")

    requests: list[list[str] | None] = []
    read_counts: list[int] = []
    reply_bins: list[int] = []
    restored_starts: list[str] = []
    restored_goals: list[str] = []

    for i in range(n):
        s_str, g_str = starts[i], goals[i]
        req = j203.route_missing_slot(s_str, g_str, marker_names, direction_offset, selected_markers)
        if req is None:
            raise ValueError(f"row {i}: router emitted None on double-blank case")
        side, marker = req
        requests.append([side, marker])
        token = store_fn(i, side, marker)
        read_counts.append(1)
        if token is None:
            raise ValueError(f"row {i}: store returned None for ({side}, {marker})")
        reply_bins.append(_token_to_bin(token))
        if side == "start":
            s_str = j203.replace_marker_value(s_str, marker, token, direction_offset, marker_names)
        elif side == "goal":
            g_str = j203.replace_marker_value(g_str, marker, token, direction_offset, marker_names)
        else:
            raise ValueError(f"invalid side: {side!r}")
        restored_starts.append(s_str)
        restored_goals.append(g_str)

    enc_s, ms = encode_fn(restored_starts)
    enc_g, mg = encode_fn(restored_goals)
    missing_tokens = int(ms + mg)
    preds = np.asarray(predict_fn(enc_s, enc_g), dtype=np.float64)
    if preds.shape != (n, j195.NUM_PLANS) or not np.all(np.isfinite(preds)):
        raise ValueError("invalid predicted squared distances")

    choices: list[int] = []
    accepted: list[bool] = []
    for i in range(n):
        ch, acc = check_reply_policy(preds[i], tie_orders[i], MAX_ACCEPT_SQ_DIST)
        choices.append(ch)
        accepted.append(acc)

    return {
        "requests": requests,
        "read_counts": read_counts,
        "reply_bins": reply_bins,
        "missing_tokens": missing_tokens,
        "pred_sq_dists": preds,
        "choices": choices,
        "accepted": accepted,
    }


def run_seed(seed: int, *, spec: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run one fresh-seed world, J202 subset selection, J198 tail-averaged planner, and J204 eval."""
    spec = SEED_SPECS[seed] if spec is None else spec
    markers: tuple[str, ...] = spec["markers"]
    relevant_xy: tuple[str, str] = spec["relevant_xy"]
    nuisance_markers = tuple(m for m in markers if m not in relevant_xy)
    all_orders: tuple[tuple[str, ...], ...] = tuple(itertools.permutations(markers))
    marker_first = seed % 2 == 0
    truth_offset = j202.truth_offset_for_seed(seed)
    truth_subset = tuple(sorted(relevant_xy))
    sorted_markers = tuple(sorted(markers))

    # Exact J203 RNG offsets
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

    # Training data (complete frames only)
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

    # Test data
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

    # Balanced double blanks: 128 per side x relevant axis
    side_axis_ids = np.repeat(np.arange(len(SIDE_AXIS_CASES), dtype=np.int32), j195.TEST_TOTAL // 4)
    side_axis_rng.shuffle(side_axis_ids)
    nuisance_idxs = nuisance_choice_rng.integers(0, n_nuis, size=j195.TEST_TOTAL)

    s_double: list[str] = []
    g_double: list[str] = []
    expected_keys: list[list[str]] = []
    expected_honest_bins: list[int] = []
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
            s_d, orig = j203.mask_markers(s_primary[i], (rel_marker, nuis_marker), truth_offset, sorted_markers)
            g_d = g_primary[i]
        else:
            s_d = s_primary[i]
            g_d, orig = j203.mask_markers(g_primary[i], (rel_marker, nuis_marker), truth_offset, sorted_markers)
        s_double.append(s_d)
        g_double.append(g_d)
        expected_honest_bins.append(_token_to_bin(orig[rel_marker]))
        store_rows.append({(side, m): tok for m, tok in orig.items()})

    # Word-only subset fitting (complete frames only)
    cand = j202.fit_subset_candidates(
        tr_descs, tr_z_flat, sorted_markers, ridge_lambda=j195.RIDGE_LAMBDA, fit_frames=INTERNAL_FIT_FRAMES
    )
    chosen_subset, chosen_offset = cand["chosen_key"]
    chosen_fit = cand["chosen_fit"]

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

    arms_out: dict[str, Any] = {}
    for arm_name, bin_shift in REPLY_ARMS.items():
        res = run_reply_arm(
            s_double,
            g_double,
            sorted_markers,
            chosen_offset,
            chosen_subset,
            encode_fn,
            make_predict_fn(f"seed {seed} {arm_name}"),
            make_shifted_store(store_rows, bin_shift),
            candidate_order,
        )
        arms_out[arm_name] = {
            "bin_shift": int(bin_shift),
            "requests": res["requests"],
            "read_counts": res["read_counts"],
            "reply_bins": res["reply_bins"],
            "missing_tokens": int(res["missing_tokens"]),
            "pred_sq_dists": res["pred_sq_dists"].tolist(),
            "choices": res["choices"],
            "accepted": res["accepted"],
        }

    avg_fp_after = j183.predictor_and_action_fingerprint(avg_model, avg_v)
    if avg_fp_after != avg_fp:
        raise ValueError(f"seed {seed}: averaged planner fingerprint drifted during eval")

    goals_f64 = goals.astype(np.float64)
    true_sq_dists = np.sum((te_z_end.astype(np.float64) - goals_f64[:, None, :]) ** 2, axis=-1)
    if not np.all(np.isfinite(true_sq_dists)):
        raise ValueError(f"seed {seed}: nonfinite true squared distances")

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
        "subset_correct": bool(chosen_subset == truth_subset),
        "offset_correct": bool(chosen_offset == truth_offset),
        "rule_correct": bool(chosen_subset == truth_subset and chosen_offset == truth_offset),
        "candidate_count": len(candidates_summary),
        "candidates": candidates_summary,
        "chosen_vocab_size": int(chosen_fit["vocab_size"]),
        "chosen_train_mse": float(chosen_fit["train_mse"]),
        "chosen_embedding_fingerprint": chosen_fit["embedding_fingerprint"],
        "expected_role_keys": j195.EXPECTED_ROLE_KEYS,
        "all_role_keys_covered": bool(
            chosen_fit["vocab_size"] == j195.EXPECTED_ROLE_KEYS
            and all(arms_out[a]["missing_tokens"] == 0 for a in ARM_NAMES)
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
        "expected_honest_bins": expected_honest_bins,
        "arms": arms_out,
    }


def _arm_stats(
    choices: np.ndarray,
    accepted: np.ndarray,
    truth_ok_by_plan: np.ndarray,
    sides: list[str],
) -> dict[str, Any]:
    n = len(choices)
    rows = np.arange(n)
    plan_ok = truth_ok_by_plan[rows, choices]

    def _counts(mask: np.ndarray) -> dict[str, int]:
        acc = accepted[mask]
        ok = plan_ok[mask]
        total = int(mask.sum())
        n_acc = int(acc.sum())
        n_flag = total - n_acc
        n_silent_wrong = int((acc & ~ok).sum())
        n_always_wrong = int((~ok).sum())
        n_acc_ok = int((acc & ok).sum())
        return {
            "total": total,
            "accepted": n_acc,
            "flagged": n_flag,
            "silent_wrong": n_silent_wrong,
            "always_trust_wrong": n_always_wrong,
            "accepted_successful": n_acc_ok,
        }

    all_mask = np.ones(n, dtype=bool)
    side_arr = np.asarray(sides)
    overall = _counts(all_mask)
    overall["by_side"] = {
        "start": _counts(side_arr == "start"),
        "goal": _counts(side_arr == "goal"),
    }
    return overall


def evaluate_seed_record(rec: dict[str, Any], *, spec: dict[str, Any] | None = None) -> dict[str, Any]:
    """Validate and score a single seed record from J204."""
    seed = int(rec["seed"])
    spec = SEED_SPECS[seed] if spec is None else spec
    n = j195.TEST_TOTAL
    tol_sq = j195.ENDPOINT_TOL ** 2
    rows = np.arange(n)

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

    x, y = spec["relevant_xy"]
    direction = 1 if seed % 2 == 0 else -1
    if (b["truth_x_marker"], b["truth_y_marker"], b["truth_subset"], b["truth_offset"]) != (
        x, y, sorted((x, y)), direction
    ):
        raise ValueError("incorrect renderer truth")
    subset_ok = b["chosen_subset"] == sorted((x, y))
    offset_ok = b["chosen_offset"] == direction
    if (b["subset_correct"] is not subset_ok or b["offset_correct"] is not offset_ok
            or b["rule_correct"] is not (subset_ok and offset_ok)
            or b["expected_role_keys"] != j195.EXPECTED_ROLE_KEYS):
        raise ValueError("inconsistent binding diagnostics")
    j195._check_fingerprint(b["chosen_embedding_fingerprint"], "chosen_embedding_fingerprint")
    if not j195._is_finite_number(b["chosen_train_mse"]) or b["chosen_train_mse"] < 0:
        raise ValueError("invalid chosen_train_mse")
    if int(b["chosen_vocab_size"]) != j195.EXPECTED_ROLE_KEYS:
        raise ValueError("invalid chosen_vocab_size")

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
    if type(p.get("avg_sample_count")) is not int:
        raise ValueError("invalid average count")

    split = rec["split_check"]
    minima = [split[k] for k in ("min_train_test_linf", "min_train_start_dup_linf", "min_test_start_dup_linf")]
    if (split["tolerance"] != j195.LEAK_TOL or split["train_frames"] != 5
            or split["test_frames"] != 5 or split["test_plans"] != 16
            or not all(j195._is_finite_number(m) and m >= 0 for m in minima)
            or split["passed"] is not (min(minima) >= j195.LEAK_TOL)):
        raise ValueError("invalid split measurements")

    # Mask metadata and balance
    meta = rec["mask_meta"]
    expected_keys = rec["expected_keys"]
    honest_bins = rec["expected_honest_bins"]
    if len(meta) != n or len(expected_keys) != n or len(honest_bins) != n:
        raise ValueError(f"seed {seed}: length mismatch in mask/keys/bins")
    if any(type(hb) is not int or not (0 <= hb < j195.N_BINS) for hb in honest_bins):
        raise ValueError(f"seed {seed}: invalid expected_honest_bins")

    bucket_counts: dict[tuple[str, int], int] = {c: 0 for c in SIDE_AXIS_CASES}
    sides: list[str] = []
    for i, m in enumerate(meta):
        key = (m["side"], int(m["relevant_axis"]))
        if (key not in bucket_counts or m["relevant_marker"] != spec["relevant_xy"][key[1]]
                or m["nuisance_marker"] not in set(expected_markers) - {x, y}):
            raise ValueError("invalid mask metadata")
        bucket_counts[key] += 1
        sides.append(m["side"])
        if expected_keys[i] != [m["side"], m["relevant_marker"]]:
            raise ValueError(f"seed {seed}: row {i} expected_key mismatch")
    balanced = all(v == n // 4 for v in bucket_counts.values())

    # Simulator truth and candidate order
    truth = np.asarray(rec["true_sq_dists"], dtype=np.float64)
    order = np.asarray(rec["candidate_order"], dtype=np.int32)
    hidden = np.asarray(rec["hidden_plans"])
    raw_order = np.asarray(rec["candidate_order"])
    if (hidden.shape != (n,) or hidden.dtype.kind not in "iu"
            or not np.array_equal(np.sort(hidden), np.repeat(np.arange(j195.NUM_PLANS), j195.TEST_PER_PLAN))
            or raw_order.dtype.kind not in "iu" or order.shape != (n, j195.NUM_PLANS)
            or not np.all(np.sort(raw_order, axis=1) == np.arange(j195.NUM_PLANS))
            or truth.shape != (n, j195.NUM_PLANS) or not np.isfinite(truth).all()
            or np.any(truth < 0) or np.any(truth[rows, hidden] != 0)):
        raise ValueError("invalid simulator or candidate data")

    oracle_choices = j203._choose_plans(truth, order)
    oracle_ok = truth[rows, oracle_choices] <= tol_sq
    truth_ok_by_plan = truth <= tol_sq

    # Arms validation and policy replay
    arms = rec["arms"]
    if set(arms.keys()) != set(ARM_NAMES):
        raise ValueError(f"seed {seed}: unexpected arm keys {sorted(arms.keys())}")

    arm_summaries: dict[str, Any] = {}
    all_requests_correct = True
    all_bins_correct = True
    all_one_read = True
    all_full_coverage = True

    for arm_name, expected_shift in REPLY_ARMS.items():
        a = arms[arm_name]
        if type(a.get("bin_shift")) is not int or a["bin_shift"] != expected_shift:
            raise ValueError(f"seed {seed} {arm_name}: unexpected bin_shift {a.get('bin_shift')}")
        if (len(a["requests"]) != n or len(a["read_counts"]) != n or len(a["reply_bins"]) != n
                or len(a["choices"]) != n or len(a["accepted"]) != n):
            raise ValueError(f"seed {seed} {arm_name}: length mismatch")
        if any(type(rc) is not int or rc != 1 for rc in a["read_counts"]):
            all_one_read = False
        if any(type(acc) is not bool for acc in a["accepted"]):
            raise ValueError(f"seed {seed} {arm_name}: non-bool accepted flag")
        if any(type(rb) is not int or not (0 <= rb < j195.N_BINS) for rb in a["reply_bins"]):
            raise ValueError(f"seed {seed} {arm_name}: invalid reply_bins")
        if type(a.get("missing_tokens")) is not int or a["missing_tokens"] != 0:
            all_full_coverage = False

        for i in range(n):
            if a["requests"][i] != expected_keys[i]:
                all_requests_correct = False
            expected_rb = (honest_bins[i] + expected_shift) % j195.N_BINS
            if a["reply_bins"][i] != expected_rb:
                all_bins_correct = False

        scores = np.asarray(a["pred_sq_dists"], dtype=np.float64)
        if scores.shape != (n, j195.NUM_PLANS) or not np.all(np.isfinite(scores)) or np.any(scores < 0):
            raise ValueError(f"seed {seed} {arm_name}: invalid pred_sq_dists")

        # Independent policy replay
        replayed_choices = np.empty(n, dtype=np.int32)
        replayed_accepted = np.empty(n, dtype=bool)
        for i in range(n):
            ch, acc = check_reply_policy(scores[i], order[i], MAX_ACCEPT_SQ_DIST)
            if type(a["choices"][i]) is not int or a["choices"][i] != ch or a["accepted"][i] is not acc:
                raise ValueError(f"seed {seed} {arm_name}: policy replay mismatch at row {i}")
            replayed_choices[i] = ch
            replayed_accepted[i] = acc

        arm_summaries[arm_name] = _arm_stats(replayed_choices, replayed_accepted, truth_ok_by_plan, sides)

    if b["all_role_keys_covered"] is not bool(all_full_coverage and b["chosen_vocab_size"] == j195.EXPECTED_ROLE_KEYS):
        raise ValueError("inconsistent all_role_keys_covered")

    honest_s = arm_summaries["honest"]
    s8_s = arm_summaries["shift_8"]
    s64_s = arm_summaries["shift_64"]

    gates = {
        "split_passed": bool(split["passed"]),
        "balanced_side_axis": bool(balanced),
        "avg_sample_count_200": bool(p["avg_sample_count"] == AVG_COUNT),
        "oracle_perfect": bool(oracle_ok.all()),
        "subset_and_direction_correct": bool(b["rule_correct"]),
        "all_requests_correct": bool(all_requests_correct),
        "all_reply_bins_correct": bool(all_bins_correct),
        "full_coverage": bool(all_full_coverage and b["all_role_keys_covered"]),
        "one_read_per_case": bool(all_one_read),
        "honest_accepted_ge_95": bool(honest_s["accepted"] / n >= MIN_HONEST_ACCEPTED),
        "honest_accepted_success_ge_90": bool(honest_s["accepted_successful"] / n >= MIN_HONEST_ACCEPTED_SUCCESS),
        "shift_8_flagged_ge_90": bool(s8_s["flagged"] / n >= MIN_CORRUPT_FLAGGED),
        "shift_8_zero_silent_wrong": bool(s8_s["silent_wrong"] == 0),
        "shift_64_flagged_ge_90": bool(s64_s["flagged"] / n >= MIN_CORRUPT_FLAGGED),
        "shift_64_zero_silent_wrong": bool(s64_s["silent_wrong"] == 0),
    }

    return {
        "seed": seed,
        "bucket_counts": {f"{k[0]}_axis{k[1]}": v for k, v in bucket_counts.items()},
        "oracle_success_count": int(oracle_ok.sum()),
        "arms": arm_summaries,
        "gates": gates,
        "passed": bool(all(gates.values())),
    }


def evaluate_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate and aggregate the full J204 payload; reject inconsistent summary."""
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
        "Policy: accept nearest plan iff minimum predicted squared distance `<= 0.01`; else abstain.",
        "",
        "| Seed | Subset / Offset | Arm | Accepted | Flagged | Silent Wrong | Always-Trust Wrong | Accepted Successful | Start (Acc/Flag/SW) | Goal (Acc/Flag/SW) | Seed gate |",
        "|---:|---|---|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for rec, rep in zip(payload["seeds"], s["per_seed"], strict=True):
        b = rec["binding"]
        rule = f"`{','.join(b['chosen_subset'])}` ({b['chosen_offset']:+d})"
        for arm_name in ARM_NAMES:
            a = rep["arms"][arm_name]
            bs = a["by_side"]["start"]
            bg = a["by_side"]["goal"]
            lines.append(
                f"| {rep['seed']} | {rule} | `{arm_name}` "
                f"| {a['accepted']}/{a['total']} ({a['accepted']/a['total']:.4f}) "
                f"| {a['flagged']}/{a['total']} ({a['flagged']/a['total']:.4f}) "
                f"| {a['silent_wrong']} "
                f"| {a['always_trust_wrong']} "
                f"| {a['accepted_successful']}/{a['total']} ({a['accepted_successful']/a['total']:.4f}) "
                f"| {bs['accepted']}/{bs['flagged']}/{bs['silent_wrong']} "
                f"| {bg['accepted']}/{bg['flagged']}/{bg['silent_wrong']} "
                f"| {'PASS' if rep['passed'] else 'FAIL'} |"
            )
    lines.extend([
        "",
        "Disclosures: a false reply may still yield a successful plan; "
        "this tests a fixed absolute-residual threshold (`<= 0.01`) on one-token shifts "
        "under J203's supplied marker schema and row-local lookup with controlled corruption. "
        "No general reliability or learned abstention claim.",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run J204 reply check experiment.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for reply-check.{json,md}",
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

    json_path = out_dir / "reply-check.json"
    md_path = out_dir / "reply-check.md"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(payload), encoding="utf-8")
    print(f"wrote {json_path} and {md_path}; passed={payload['summary']['passed']}")


if __name__ == "__main__":
    main()

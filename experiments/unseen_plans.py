"""J186: Compositional transfer to unseen four-action strings (parity split).

Trains the J185 gain arm (`h * (1 + a * v)`) unchanged on fresh seeds
(196, 197, 198) with two sequential fits per seed from identical initialization
and batches:
  - full (control): all 16 four-action strings repeated 64x (1024 total)
  - restricted: the 8 strings with an even number of +1 actions, repeated 128x
    (1024 total), formed from the control shuffled IDs by flipping only the final
    action of each odd string and regenerating its true trajectory.

Because parity over 4 binary actions is a 4-way interaction, every single
action, every pair of positions, and every triple of positions remains exactly
balanced in the restricted training set while all 8 odd strings are absent.

Evaluates both fits on the same 512 fresh starts and all 16 candidate plans
using J185's exact squared-distance selection, greedy, shuffled, and oracle
controls. No parity filtering or slice membership is passed to any picker.

Usage:
    XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 orch-res run gpu -- \\
        .venv/bin/python -m experiments.unseen_plans [--output-dir notes/results]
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

from experiments import action_gain as j185
from experiments import action_plans as j183
from experiments import latent_time as j171
from jepa_play import core

SEEDS = (196, 197, 198)
FITS = ("full", "restricted")
METHODS = ("learned", "shuffled", "greedy", "oracle")
SLICES = ("primary_odd_unambiguous", "all_odd", "all_even", "all_queries")
ARM = "gain"

STATE_DIM = j185.STATE_DIM  # 64
HORIZON = j185.HORIZON  # 4
NUM_PLANS = j185.NUM_PLANS  # 16
ACTION_X = j185.ACTION_X  # 0.4
ACTION_Y = j185.ACTION_Y  # -0.3
ENDPOINT_TOL = j185.ENDPOINT_TOL  # 0.10
LEAK_TOL = j185.LEAK_TOL  # 1e-6

TRAIN_SEQUENCES = j185.TRAIN_SEQUENCES  # 1024
FULL_TRAIN_PER_PLAN = j185.TRAIN_PER_PLAN  # 64
RESTRICTED_TRAIN_PER_EVEN = TRAIN_SEQUENCES // (NUM_PLANS // 2)  # 128
TRAIN_STEPS = j185.TRAIN_STEPS  # 2000
BATCH_SEQUENCES = j185.BATCH_SEQUENCES  # 32
LEARNING_RATE = j185.LEARNING_RATE  # 1e-3

TEST_TOTAL = j185.TEST_TOTAL  # 512
TEST_PER_PLAN = j185.TEST_PER_PLAN  # 32

MIN_PRIMARY_CASES = 180
MIN_SUCCESS = 0.90
MIN_CONTROL_MARGIN = 0.15
MAX_DROP_VS_FULL = 0.05

# Parity masks over canonical plan IDs 0..15 in j183.ALL_PLANS.
# Even: even number of +1 actions. Odd: odd number of +1 actions.
EVEN_PLAN_MASK = (np.sum(j183.ALL_PLANS > 0, axis=1) % 2) == 0
ODD_PLAN_MASK = ~EVEN_PLAN_MASK
EVEN_PLAN_IDS = tuple(int(i) for i in np.flatnonzero(EVEN_PLAN_MASK))
ODD_PLAN_IDS = tuple(int(i) for i in np.flatnonzero(ODD_PLAN_MASK))

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = ROOT / "notes" / "results"


# --- Parity split and marginal balance checks ---


def make_restricted_plan_ids(full_plan_ids: np.ndarray) -> np.ndarray:
    """Flip the final action (LSB) of every odd-parity plan ID."""
    ids = np.asarray(full_plan_ids, dtype=np.int32).copy()
    is_odd = ODD_PLAN_MASK[ids]
    ids[is_odd] = ids[is_odd] ^ 1
    return ids


def marginal_balance_report(plan_ids: np.ndarray) -> dict[str, Any]:
    """Check exact balance of singles (k=1), pairs (k=2), and triples (k=3)."""
    actions = j183.ALL_PLANS[np.asarray(plan_ids, dtype=np.int32)]  # (N, 4)
    n = len(actions)
    bits = (actions > 0).astype(np.int32)
    report: dict[str, Any] = {}
    all_balanced = True
    for k in (1, 2, 3):
        expected = n // (2 ** k)
        subsets: dict[str, list[int]] = {}
        k_ok = True
        for cols in itertools.combinations(range(HORIZON), k):
            # Map tuple of bits at cols to integer index 0..2^k-1
            weights = np.array([2 ** (k - 1 - j) for j in range(k)], dtype=np.int32)
            idx = bits[:, list(cols)] @ weights
            counts = [int(np.sum(idx == c)) for c in range(2 ** k)]
            key = "".join(str(c) for c in cols)
            subsets[key] = counts
            if any(c != expected for c in counts):
                k_ok = False
        report[f"k{k}"] = {
            "expected_per_combo": expected,
            "balanced": k_ok,
            "counts": subsets,
        }
        all_balanced = all_balanced and k_ok
    report["all_balanced"] = all_balanced
    return report


def run_seed(seed: int) -> dict[str, Any]:
    """Run one matched pair (full vs restricted) of the J185 gain arm."""
    q_rng = np.random.default_rng(seed * 1000 + 1)
    train_rng = np.random.default_rng(seed * 1000 + 2)
    test_rng = np.random.default_rng(seed * 1000 + 3)
    batch_key = jax.random.key(seed * 1000 + 4)
    init_key = jax.random.key(seed * 1000 + 5)
    tie_rng = np.random.default_rng(seed * 1000 + 8)
    shuffle_rng = np.random.default_rng(seed * 1000 + 9)

    q = j171.make_projection(q_rng, STATE_DIM)

    # Training starts and shuffled IDs (identical to J185)
    tr_x0 = train_rng.uniform(0.0, 2.0 * np.pi, size=TRAIN_SEQUENCES)
    tr_y0 = train_rng.uniform(0.0, 2.0 * np.pi, size=TRAIN_SEQUENCES)
    full_plan_ids = np.repeat(np.arange(NUM_PLANS, dtype=np.int32), FULL_TRAIN_PER_PLAN)
    train_rng.shuffle(full_plan_ids)
    full_actions = j183.ALL_PLANS[full_plan_ids]  # (1024, 4)

    restricted_plan_ids = make_restricted_plan_ids(full_plan_ids)
    restricted_actions = j183.ALL_PLANS[restricted_plan_ids]  # (1024, 4)

    # Verify identical first three actions
    if not np.array_equal(full_actions[:, :3], restricted_actions[:, :3]):
        raise ValueError(f"seed {seed}: first three actions differ between full and restricted")
    if np.any(ODD_PLAN_MASK[restricted_plan_ids]):
        raise ValueError(f"seed {seed}: odd plan found in restricted training set")

    full_xs, full_ys = j183.rollout_angles_actions(tr_x0, tr_y0, full_actions)
    rest_xs, rest_ys = j183.rollout_angles_actions(tr_x0, tr_y0, restricted_actions)

    full_z_traj = np.stack(
        [j171.project_angles(full_xs[:, t], full_ys[:, t], q) for t in range(HORIZON + 1)],
        axis=1,
    )  # (1024, 5, 64)
    rest_z_traj = np.stack(
        [j171.project_angles(rest_xs[:, t], rest_ys[:, t], q) for t in range(HORIZON + 1)],
        axis=1,
    )  # (1024, 5, 64)

    # Verify identical first three states (t=0,1,2,3) before the final action at t=3->4
    prefix_states_equal = bool(np.array_equal(full_z_traj[:, :4, :], rest_z_traj[:, :4, :]))
    if not prefix_states_equal:
        raise ValueError(f"seed {seed}: first four states (t=0..3) differ between full and restricted")

    # Test data: 512 fresh uniform starts, all 16 hidden target plans repeated 32x shuffled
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

    split_checks = {
        "full": j183.check_split_disjoint(full_z_traj, te_z_all, LEAK_TOL),
        "restricted": j183.check_split_disjoint(rest_z_traj, te_z_all, LEAK_TOL),
    }

    candidate_order = np.stack([tie_rng.permutation(NUM_PLANS) for _ in range(TEST_TOTAL)], axis=0).astype(np.int32)
    shuffled_perm = np.stack([shuffle_rng.permutation(NUM_PLANS) for _ in range(TEST_TOTAL)], axis=0).astype(np.int32)

    cfg = core.Config(state=STATE_DIM)
    init_model = core.Core(cfg, init_key)
    init_v = jnp.zeros((2 * STATE_DIM,), dtype=jnp.float32)
    init_fp = j183.predictor_and_action_fingerprint(init_model, init_v)

    j_te_z0 = jnp.asarray(te_z0)
    j_goals = jnp.asarray(goals)
    goals_f64 = goals.astype(np.float64)
    true_sq_dists = np.sum((te_z_end.astype(np.float64) - goals_f64[:, None, :]) ** 2, axis=-1)
    if not np.all(np.isfinite(true_sq_dists)):
        raise ValueError(f"seed {seed}: nonfinite true squared distances")

    train_data = {
        "full": (full_plan_ids, full_z_traj, full_actions),
        "restricted": (restricted_plan_ids, rest_z_traj, restricted_actions),
    }

    fits_out: dict[str, Any] = {}
    for fit_name in FITS:
        plan_ids, z_traj, actions = train_data[fit_name]
        trained_model, trained_v, losses, trainable_param_count = j185._fit_arm(
            init_model,
            jnp.asarray(z_traj),
            jnp.asarray(actions),
            batch_key,
            ARM,
        )
        if not np.all(np.isfinite(losses)):
            raise ValueError(f"seed {seed} fit {fit_name}: nonfinite training loss")
        final_fp = j183.predictor_and_action_fingerprint(trained_model, trained_v)

        # Freeze all predicted endpoints before goal scoring (no Q, parity mask, target ID, or simulator)
        pred_end = np.asarray(j185.predict_all_plans(trained_model, trained_v, j_te_z0, ARM))
        if not np.all(np.isfinite(pred_end)):
            raise ValueError(f"seed {seed} fit {fit_name}: nonfinite predicted endpoints")

        greedy_choices_j, greedy_step_ties_j = j185.greedy_rollout_batch(
            trained_model, trained_v, j_te_z0, j_goals, ARM
        )
        greedy_choices = np.asarray(greedy_choices_j, dtype=np.int32)
        greedy_step_ties = np.asarray(greedy_step_ties_j, dtype=np.int32)

        pred_sq_dists = np.sum((pred_end.astype(np.float64) - goals_f64[:, None, :]) ** 2, axis=-1)
        if not np.all(np.isfinite(pred_sq_dists)):
            raise ValueError(f"seed {seed} fit {fit_name}: nonfinite predicted squared distances")

        fits_out[fit_name] = {
            "train_plan_counts": [int(np.sum(plan_ids == p)) for p in range(NUM_PLANS)],
            "marginal_balance": marginal_balance_report(plan_ids),
            "trainable_param_count": trainable_param_count,
            "init_fingerprint": init_fp,
            "final_fingerprint": final_fp,
            "losses": {
                "final_train_mse": round(float(losses[-1]), 8),
                "mean_last_50_train_mse": round(float(np.mean(losses[-50:])), 8),
                "all_losses_finite": True,
            },
            "greedy_choices": [int(p) for p in greedy_choices],
            "greedy_step_tie_counts": [int(t) for t in greedy_step_ties],
            "pred_sq_dists": [[round(float(v), 8) for v in row] for row in pred_sq_dists],
        }

    return {
        "seed": seed,
        "train_sequences": TRAIN_SEQUENCES,
        "prefix_actions_equal": True,
        "prefix_states_equal": prefix_states_equal,
        "split_checks": split_checks,
        "hidden_plans": [int(p) for p in hidden_plans],
        "candidate_order": candidate_order.tolist(),
        "shuffled_perm": shuffled_perm.tolist(),
        "true_sq_dists": [[round(float(v), 8) for v in row] for row in true_sq_dists],
        "fits": fits_out,
    }


# --- Replay, validation, slicing, and gating ---


def _check_fingerprint(fp: Any, label: str) -> None:
    if not isinstance(fp, str) or len(fp) != 64 or set(fp) - set("0123456789abcdef"):
        raise ValueError(f"invalid {label}")


def _validate_split_check(split: dict[str, Any], label: str) -> None:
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
        raise ValueError(f"inconsistent split_check for {label}")


def _validate_seed_record(rec: dict[str, Any]) -> None:
    seed = rec.get("seed")
    if rec.get("train_sequences") != TRAIN_SEQUENCES:
        raise ValueError(f"seed {seed}: bad train_sequences")
    if rec.get("prefix_actions_equal") is not True or rec.get("prefix_states_equal") is not True:
        raise ValueError(f"seed {seed}: prefix equality check failed")

    split_checks = rec.get("split_checks", {})
    if set(split_checks.keys()) != set(FITS):
        raise ValueError(f"seed {seed}: expected split_checks for {FITS}")
    for fit_name in FITS:
        _validate_split_check(split_checks[fit_name], f"seed {seed} fit {fit_name}")

    hp = rec.get("hidden_plans", [])
    if len(hp) != TEST_TOTAL or not all(type(p) is int and 0 <= p < NUM_PLANS for p in hp):
        raise ValueError(f"seed {seed}: invalid hidden_plans")
    for p in range(NUM_PLANS):
        if sum(1 for v in hp if v == p) != TEST_PER_PLAN:
            raise ValueError(f"seed {seed}: unbalanced hidden plan {p}")

    for key in ("candidate_order", "shuffled_perm"):
        ids = np.asarray(rec.get(key, []))
        if (ids.dtype.kind not in "iu" or ids.shape != (TEST_TOTAL, NUM_PLANS)
                or np.any(ids < 0) or np.any(ids >= NUM_PLANS)):
            raise ValueError(f"seed {seed}: bad {key}")
    co = np.asarray(rec["candidate_order"], dtype=np.int32)
    sp = np.asarray(rec["shuffled_perm"], dtype=np.int32)
    expected_perm = np.arange(NUM_PLANS, dtype=np.int32)
    for i in range(TEST_TOTAL):
        if not np.array_equal(np.sort(co[i]), expected_perm):
            raise ValueError(f"seed {seed}: candidate_order[{i}] is not a permutation")
        if not np.array_equal(np.sort(sp[i]), expected_perm):
            raise ValueError(f"seed {seed}: shuffled_perm[{i}] is not a permutation")

    td = np.asarray(rec.get("true_sq_dists", []), dtype=np.float64)
    if td.shape != (TEST_TOTAL, NUM_PLANS) or not np.all(np.isfinite(td)) or np.any(td < 0):
        raise ValueError(f"seed {seed}: bad true_sq_dists")
    if np.any(td[np.arange(TEST_TOTAL), hp] != 0):
        raise ValueError(f"seed {seed}: hidden plan must reach its exact goal")

    fits = rec.get("fits", {})
    if set(fits.keys()) != set(FITS):
        raise ValueError(f"seed {seed}: expected fits {FITS}, got {list(fits.keys())}")

    for fit_name in FITS:
        f = fits[fit_name]
        tpc = f.get("train_plan_counts", [])
        if len(tpc) != NUM_PLANS or not all(type(c) is int and c >= 0 for c in tpc):
            raise ValueError(f"seed {seed} fit {fit_name}: bad train_plan_counts")
        if fit_name == "full":
            if any(c != FULL_TRAIN_PER_PLAN for c in tpc):
                raise ValueError(f"seed {seed} fit full: unbalanced train plan counts")
        else:
            for pid, c in enumerate(tpc):
                expected = RESTRICTED_TRAIN_PER_EVEN if EVEN_PLAN_MASK[pid] else 0
                if c != expected:
                    raise ValueError(f"seed {seed} fit restricted: plan {pid} count {c} != {expected}")
        mb = f.get("marginal_balance", {})
        # Reconstruct each subset histogram from the validated plan counts.
        # Compare serialized fields so integers cannot stand in for flags.
        ids = np.repeat(np.arange(NUM_PLANS), tpc)
        expected_mb = marginal_balance_report(ids)
        if (not expected_mb["all_balanced"]
                or json.dumps(mb, sort_keys=True) != json.dumps(expected_mb, sort_keys=True)):
            raise ValueError(f"seed {seed} fit {fit_name}: marginal_balance check failed")
        if f.get("trainable_param_count") != 16832:
            raise ValueError(f"seed {seed} fit {fit_name}: bad trainable_param_count")
        _check_fingerprint(f.get("init_fingerprint"), f"seed {seed} fit {fit_name} init_fingerprint")
        _check_fingerprint(f.get("final_fingerprint"), f"seed {seed} fit {fit_name} final_fingerprint")
        loss = f.get("losses", {})
        if loss.get("all_losses_finite") is not True:
            raise ValueError(f"seed {seed} fit {fit_name}: nonfinite loss flag")
        for lk in ("final_train_mse", "mean_last_50_train_mse"):
            v = loss.get(lk)
            if type(v) not in (int, float) or not np.isfinite(v) or v < 0:
                raise ValueError(f"seed {seed} fit {fit_name}: invalid {lk}")
        gc = np.asarray(f.get("greedy_choices", []))
        if gc.dtype.kind not in "iu" or gc.shape != (TEST_TOTAL,) or np.any((gc < 0) | (gc >= NUM_PLANS)):
            raise ValueError(f"seed {seed} fit {fit_name}: bad greedy_choices")
        gst = np.asarray(f.get("greedy_step_tie_counts", []))
        if gst.dtype.kind not in "iu" or gst.shape != (TEST_TOTAL,) or np.any((gst < 0) | (gst > HORIZON)):
            raise ValueError(f"seed {seed} fit {fit_name}: bad greedy_step_tie_counts")
        pd = np.asarray(f.get("pred_sq_dists", []), dtype=np.float64)
        if pd.shape != (TEST_TOTAL, NUM_PLANS) or not np.all(np.isfinite(pd)) or np.any(pd < 0):
            raise ValueError(f"seed {seed} fit {fit_name}: bad pred_sq_dists")

    if fits["full"]["init_fingerprint"] != fits["restricted"]["init_fingerprint"]:
        raise ValueError(f"seed {seed}: init_fingerprint mismatch between full and restricted")


def build_slice_masks(hidden: np.ndarray, true_sq: np.ndarray, tol_sq: float) -> dict[str, np.ndarray]:
    """Define evaluation slices strictly after selection using true endpoints."""
    hidden_odd = ODD_PLAN_MASK[hidden]
    hidden_even = EVEN_PLAN_MASK[hidden]
    any_even_reaches = np.any(true_sq[:, EVEN_PLAN_MASK] <= tol_sq, axis=1)
    primary = hidden_odd & ~any_even_reaches
    return {
        "primary_odd_unambiguous": primary,
        "all_odd": hidden_odd,
        "all_even": hidden_even,
        "all_queries": np.ones(len(hidden), dtype=bool),
    }


def _compute_fit_choices(
    fit_rec: dict[str, Any],
    cand_order: np.ndarray,
    shuf_perm: np.ndarray,
    true_sq: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Run selection on all 16 candidates with no parity or slice info."""
    pred_sq = np.asarray(fit_rec["pred_sq_dists"], dtype=np.float64)
    greedy_choice = np.asarray(fit_rec["greedy_choices"], dtype=np.int32)
    greedy_step_ties = np.asarray(fit_rec["greedy_step_tie_counts"], dtype=np.int32)

    shuf_sq = np.empty_like(pred_sq)
    for i in range(TEST_TOTAL):
        shuf_sq[i] = pred_sq[i, shuf_perm[i]]

    learned_choice, learned_ties = j183.select_plan_with_order(pred_sq, cand_order)
    shuf_choice, shuf_ties = j183.select_plan_with_order(shuf_sq, cand_order)
    oracle_choice, oracle_ties = j183.select_plan_with_order(true_sq, cand_order)

    choices = {
        "learned": learned_choice,
        "shuffled": shuf_choice,
        "greedy": greedy_choice,
        "oracle": oracle_choice,
    }
    ties = {
        "learned": learned_ties.astype(np.int32),
        "shuffled": shuf_ties.astype(np.int32),
        "greedy": greedy_step_ties,
        "oracle": oracle_ties.astype(np.int32),
    }
    return choices, ties


def _score_slice(
    choices: dict[str, np.ndarray],
    ties: dict[str, np.ndarray],
    hidden: np.ndarray,
    true_sq: np.ndarray,
    mask: np.ndarray,
    tol_sq: float,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    idx = np.flatnonzero(mask)
    total = int(len(idx))
    stats: dict[str, Any] = {}
    ok_map: dict[str, np.ndarray] = {}
    for name in METHODS:
        ch = choices[name][idx]
        chosen_true_sq = true_sq[idx, ch]
        ok = chosen_true_sq <= tol_sq
        ok_map[name] = ok
        top1 = ch == hidden[idx]
        stats[name] = {
            "success_count": int(np.sum(ok)),
            "total": total,
            "success_rate": float(np.mean(ok)) if total > 0 else 0.0,
            "hidden_top1_count": int(np.sum(top1)),
            "hidden_top1_rate": float(np.mean(top1)) if total > 0 else 0.0,
            "ties": int(np.sum(ties[name][idx])),
        }
    return stats, ok_map


def summarize_seed_replay(seed_rec: dict[str, Any]) -> dict[str, Any]:
    """Compute per-slice metrics, paired comparisons, and gates from replay JSON."""
    _validate_seed_record(seed_rec)
    hidden = np.asarray(seed_rec["hidden_plans"], dtype=np.int32)
    cand_order = np.asarray(seed_rec["candidate_order"], dtype=np.int32)
    shuf_perm = np.asarray(seed_rec["shuffled_perm"], dtype=np.int32)
    true_sq = np.asarray(seed_rec["true_sq_dists"], dtype=np.float64)
    tol_sq = ENDPOINT_TOL ** 2

    # 1) Select for both fits across all 16 candidates before slicing
    fit_choices: dict[str, dict[str, np.ndarray]] = {}
    fit_ties: dict[str, dict[str, np.ndarray]] = {}
    for fit_name in FITS:
        c, t = _compute_fit_choices(seed_rec["fits"][fit_name], cand_order, shuf_perm, true_sq)
        fit_choices[fit_name] = c
        fit_ties[fit_name] = t

    # 2) Define evaluation slices after selection
    slice_masks = build_slice_masks(hidden, true_sq, tol_sq)
    slice_counts = {s: int(np.sum(m)) for s, m in slice_masks.items()}
    ambiguous_odd_count = int(slice_counts["all_odd"] - slice_counts["primary_odd_unambiguous"])

    # 3) Score each fit and slice
    fit_stats: dict[str, Any] = {fit_name: {} for fit_name in FITS}
    fit_ok: dict[str, dict[str, dict[str, np.ndarray]]] = {fit_name: {} for fit_name in FITS}
    for fit_name in FITS:
        for s_name in SLICES:
            st, okm = _score_slice(
                fit_choices[fit_name],
                fit_ties[fit_name],
                hidden,
                true_sq,
                slice_masks[s_name],
                tol_sq,
            )
            fit_stats[fit_name][s_name] = st
            fit_ok[fit_name][s_name] = okm

    # 4) Paired comparisons (restricted learned vs full learned, shuffled, greedy)
    paired: dict[str, Any] = {}
    for s_name in SLICES:
        rl = fit_ok["restricted"][s_name]["learned"]
        fl = fit_ok["full"][s_name]["learned"]
        rs = fit_ok["restricted"][s_name]["shuffled"]
        rg = fit_ok["restricted"][s_name]["greedy"]
        paired[s_name] = {
            "restricted_vs_full": {
                "wins": int(np.sum(rl & ~fl)),
                "losses": int(np.sum(~rl & fl)),
            },
            "restricted_vs_shuffled": {
                "wins": int(np.sum(rl & ~rs)),
                "losses": int(np.sum(~rl & rs)),
            },
            "restricted_vs_greedy": {
                "wins": int(np.sum(rl & ~rg)),
                "losses": int(np.sum(~rl & rg)),
            },
        }

    # 5) Gates
    f_full = seed_rec["fits"]["full"]
    f_rest = seed_rec["fits"]["restricted"]
    matched_init = bool(f_full["init_fingerprint"] == f_rest["init_fingerprint"])
    distinct_fit_full = bool(f_full["final_fingerprint"] != f_full["init_fingerprint"])
    distinct_fit_rest = bool(f_rest["final_fingerprint"] != f_rest["init_fingerprint"])
    distinct_between_fits = bool(f_full["final_fingerprint"] != f_rest["final_fingerprint"])
    split_ok = bool(
        seed_rec["split_checks"]["full"]["passed"]
        and seed_rec["split_checks"]["restricted"]["passed"]
    )
    oracle_ok = bool(
        fit_stats["full"]["all_queries"]["oracle"]["success_count"] == TEST_TOTAL
        and fit_stats["restricted"]["all_queries"]["oracle"]["success_count"] == TEST_TOTAL
    )

    p_count = slice_counts["primary_odd_unambiguous"]
    p_ge_180 = bool(p_count >= MIN_PRIMARY_CASES)
    rp = fit_stats["restricted"]["primary_odd_unambiguous"]
    fp_ = fit_stats["full"]["primary_odd_unambiguous"]
    re = fit_stats["restricted"]["all_even"]["learned"]["success_rate"]

    r_prim = rp["learned"]["success_rate"]
    r_shuf = rp["shuffled"]["success_rate"]
    r_greedy = rp["greedy"]["success_rate"]
    f_prim = fp_["learned"]["success_rate"]

    gates = {
        "split_ok": split_ok,
        "coverage_ok": True,
        "matched_init": matched_init,
        "distinct_fit_full": distinct_fit_full,
        "distinct_fit_restricted": distinct_fit_rest,
        "distinct_between_fits": distinct_between_fits,
        "oracle_perfect": oracle_ok,
        "primary_ge_180": p_ge_180,
        "restricted_primary_ge_90": bool(r_prim >= MIN_SUCCESS),
        "beats_shuffled_15pp": bool((r_prim - r_shuf) >= MIN_CONTROL_MARGIN),
        "beats_greedy_15pp": bool((r_prim - r_greedy) >= MIN_CONTROL_MARGIN),
        "within_5pp_of_full": bool((r_prim - f_prim) >= -MAX_DROP_VS_FULL),
        "restricted_even_ge_90": bool(re >= MIN_SUCCESS),
    }
    gates["passed"] = all(gates.values())

    return {
        "seed": seed_rec["seed"],
        "init_fingerprint": f_full["init_fingerprint"],
        "final_fingerprints": {
            "full": f_full["final_fingerprint"],
            "restricted": f_rest["final_fingerprint"],
        },
        "slice_counts": slice_counts,
        "ambiguous_odd_count": ambiguous_odd_count,
        "fits": fit_stats,
        "paired": paired,
        "gates": gates,
    }


def protocol_config() -> dict[str, Any]:
    return {
        "seeds": list(SEEDS),
        "fits": list(FITS),
        "arm": ARM,
        "state_dim": STATE_DIM,
        "horizon": HORIZON,
        "num_plans": NUM_PLANS,
        "even_plan_ids": list(EVEN_PLAN_IDS),
        "odd_plan_ids": list(ODD_PLAN_IDS),
        "action_x": ACTION_X,
        "action_y": ACTION_Y,
        "endpoint_tol": ENDPOINT_TOL,
        "leak_tol": LEAK_TOL,
        "train_sequences": TRAIN_SEQUENCES,
        "full_train_per_plan": FULL_TRAIN_PER_PLAN,
        "restricted_train_per_even": RESTRICTED_TRAIN_PER_EVEN,
        "train_steps": TRAIN_STEPS,
        "batch_sequences": BATCH_SEQUENCES,
        "learning_rate": LEARNING_RATE,
        "test_total": TEST_TOTAL,
        "test_per_plan": TEST_PER_PLAN,
        "min_primary_cases": MIN_PRIMARY_CASES,
        "min_success": MIN_SUCCESS,
        "min_control_margin": MIN_CONTROL_MARGIN,
        "max_drop_vs_full": MAX_DROP_VS_FULL,
    }


def summarize_and_gate(payload: dict[str, Any]) -> dict[str, Any]:
    """Pool across seeds and evaluate overall J186 pass gate."""
    if payload.get("experiment") != "J186-unseen-plans" or payload.get("config") != protocol_config():
        raise ValueError("wrong or missing protocol")
    rows = payload.get("seeds", [])
    if tuple(r.get("seed") for r in rows) != tuple(SEEDS):
        raise ValueError("wrong seed coverage")
    per_seed = [summarize_seed_replay(r) for r in rows]

    pooled_fits: dict[str, Any] = {fit_name: {} for fit_name in FITS}
    for fit_name in FITS:
        for s_name in SLICES:
            pooled_fits[fit_name][s_name] = {}
            for name in METHODS:
                sc = sum(s["fits"][fit_name][s_name][name]["success_count"] for s in per_seed)
                tot = sum(s["fits"][fit_name][s_name][name]["total"] for s in per_seed)
                h1 = sum(s["fits"][fit_name][s_name][name]["hidden_top1_count"] for s in per_seed)
                pooled_fits[fit_name][s_name][name] = {
                    "success_count": sc,
                    "total": tot,
                    "success_rate": sc / tot if tot > 0 else 0.0,
                    "hidden_top1_count": h1,
                    "hidden_top1_rate": h1 / tot if tot > 0 else 0.0,
                    "ties": sum(s["fits"][fit_name][s_name][name]["ties"] for s in per_seed),
                }

    paired_pooled: dict[str, Any] = {}
    for s_name in SLICES:
        paired_pooled[s_name] = {
            key: {
                "wins": sum(s["paired"][s_name][key]["wins"] for s in per_seed),
                "losses": sum(s["paired"][s_name][key]["losses"] for s in per_seed),
            }
            for key in ("restricted_vs_full", "restricted_vs_shuffled", "restricted_vs_greedy")
        }

    all_final_fps = [
        s["final_fingerprints"][fit_name] for s in per_seed for fit_name in FITS
    ]
    distinct_across_all = len(set(all_final_fps)) == len(all_final_fps)
    all_seeds_passed = all(s["gates"]["passed"] for s in per_seed)
    overall_pass = bool(distinct_across_all and all_seeds_passed)

    return {
        "per_seed": per_seed,
        "pooled": {
            "fits": pooled_fits,
            "paired": paired_pooled,
            "slice_counts": {
                s_name: sum(s["slice_counts"][s_name] for s in per_seed) for s_name in SLICES
            },
            "ambiguous_odd_count": sum(s["ambiguous_odd_count"] for s in per_seed),
        },
        "gates": {
            "distinct_fitted_predictors": distinct_across_all,
            "all_seeds_passed": all_seeds_passed,
        },
        "overall_pass": overall_pass,
    }


def render_markdown(payload: dict[str, Any], summary: dict[str, Any]) -> str:
    cfg = payload["config"]
    lines = [
        "# J186: Compositional Transfer to Unseen Four-Action Strings",
        "",
        f"**Overall gate:** {'PASS' if summary['overall_pass'] else 'FAIL'}",
        "",
        "## Protocol & Scope",
        f"- Fresh seeds `{cfg['seeds']}`, J185 `{cfg['arm']}` arm (`h * (1 + a*v)`) unchanged (`16832` params).",
        f"- Two sequential fits per seed from matched init & batches: `full` (all 16 strings x64) vs `restricted` (8 even-parity strings x128, formed by flipping only the final action of odd strings in the control order).",
        f"- Single actions, pairs, and triples of positions are all exactly balanced in `restricted` training; all 8 odd strings are absent from `restricted` training.",
        f"- Test: `{cfg['test_total']}` fresh starts/seed (`{cfg['test_per_plan']}`/hidden plan across all 16), endpoint tol `{cfg['endpoint_tol']}` L2. All 16 candidates stay in search with no parity mask or slice membership passed to any picker.",
        f"- Primary slice (defined after selection): hidden odd strings where no even string reaches tolerance `{cfg['endpoint_tol']}`.",
        "- All patterns on any one, two or three action positions remained balanced. Only complete four-action combinations were withheld. This tests composition of familiar actions from fresh states under supplied search. It leaves new action types, longer horizons and autonomous search open.",
        "",
        "## Pooled Results by Slice (3 seeds)",
        "",
    ]

    for s_name in SLICES:
        cnt = summary["pooled"]["slice_counts"][s_name]
        lines.extend([
            f"### Slice: `{s_name}` (n={cnt})",
            "",
            "| Fit | Method | Success | Hidden Top-1 | Ties |",
            "|:---|:---|---:|---:|---:|",
        ])
        for fit_name in FITS:
            for name in METHODS:
                m = summary["pooled"]["fits"][fit_name][s_name][name]
                lines.append(
                    f"| {fit_name} | {name} | "
                    f"{m['success_count']}/{m['total']} ({100*m['success_rate']:.1f}%) | "
                    f"{m['hidden_top1_count']}/{m['total']} ({100*m['hidden_top1_rate']:.1f}%) | "
                    f"{m['ties']} |"
                )
        lines.extend([
            "",
            "Paired (restricted learned vs):",
        ])
        for key in ("restricted_vs_full", "restricted_vs_shuffled", "restricted_vs_greedy"):
            p = summary["pooled"]["paired"][s_name][key]
            lines.append(f"- `{key}`: wins={p['wins']}, losses={p['losses']}")
        lines.append("")

    lines.extend([
        "## Per-Seed Primary Slice (`primary_odd_unambiguous`)",
        "",
        "| Seed | Primary n | Ambig Odd | Fit | Learned | Shuffled | Greedy | Oracle | Final MSE |",
        "|---:|---:|---:|:---|---:|---:|---:|---:|---:|",
    ])
    for sr, s_raw in zip(summary["per_seed"], payload["seeds"]):
        pc = sr["slice_counts"]["primary_odd_unambiguous"]
        ac = sr["ambiguous_odd_count"]
        for fit_name in FITS:
            m = sr["fits"][fit_name]["primary_odd_unambiguous"]
            fmse = s_raw["fits"][fit_name]["losses"]["final_train_mse"]
            lines.append(
                f"| {sr['seed']} | {pc} | {ac} | {fit_name} | "
                f"{m['learned']['success_count']}/{pc} ({100*m['learned']['success_rate']:.1f}%) | "
                f"{m['shuffled']['success_count']}/{pc} ({100*m['shuffled']['success_rate']:.1f}%) | "
                f"{m['greedy']['success_count']}/{pc} ({100*m['greedy']['success_rate']:.1f}%) | "
                f"{m['oracle']['success_count']}/{pc} ({100*m['oracle']['success_rate']:.1f}%) | "
                f"{fmse:.6f} |"
            )

    lines.extend([
        "",
        "## Gate Summary",
        f"- Distinct fitted predictors across all seeds/fits: `{summary['gates']['distinct_fitted_predictors']}`",
        f"- All seeds passed: `{summary['gates']['all_seeds_passed']}`",
        "",
    ])
    for sr in summary["per_seed"]:
        g = sr["gates"]
        lines.append(
            f"- Seed {sr['seed']}: {'PASS' if g['passed'] else 'FAIL'} "
            f"(split={g['split_ok']}, matched_init={g['matched_init']}, "
            f"distinct={g['distinct_fit_full'] and g['distinct_fit_restricted'] and g['distinct_between_fits']}, "
            f"oracle={g['oracle_perfect']}, primary>=180={g['primary_ge_180']}, "
            f"rest_prim>=90={g['restricted_primary_ge_90']}, >=shuf+15pp={g['beats_shuffled_15pp']}, "
            f">=greedy+15pp={g['beats_greedy_15pp']}, within_5pp_full={g['within_5pp_of_full']}, "
            f"rest_even>=90={g['restricted_even_ge_90']})"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="J186 unseen four-action plans (parity split)")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write unseen-plans.json and unseen-plans.md",
    )
    args = parser.parse_args(argv)

    seed_records = [run_seed(seed) for seed in SEEDS]
    payload: dict[str, Any] = {
        "experiment": "J186-unseen-plans",
        "config": protocol_config(),
        "seeds": seed_records,
    }
    summary = summarize_and_gate(payload)
    payload["summary"] = summary

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "unseen-plans.json"
    out_md = out_dir / "unseen-plans.md"
    out_json.write_text(json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n")
    out_md.write_text(render_markdown(payload, summary))


if __name__ == "__main__":
    main()

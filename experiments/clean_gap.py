"""J196: Does the seed 216 planning deficit persist on clean inputs?

Retrospective diagnosis of J195's only failing seed (216). Freezes the
reconstructed J195 seed 216 planner and evaluates the 2x2 matrix of start/goal
representations:
  - word_word  (primary; encoded start, encoded goal)
  - clean_word (privileged diagnostic; clean start, encoded goal)
  - word_clean (privileged diagnostic; encoded start, clean goal)
  - clean_clean (privileged diagnostic; clean start, clean goal)

The J195 reference file (``notes/results/role-binding.json``) is loaded strictly
after prediction for replay verification only.

Usage:
    XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 orch-res run gpu -- \\
        .venv/bin/python -m experiments.clean_gap \\
        [--output-dir notes/results]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from experiments import action_gain as j185
from experiments import action_plans as j183
from experiments import latent_time as j171
from experiments import role_binding as j195
from experiments import word_resolution as j191
from jepa_play import core

EXPERIMENT_NAME = "J196-clean-gap"
SEED = 216
ARM = j195.ARM
PRIMARY_ARM = "word_word"
DIAGNOSTIC_ARMS = ("clean_word", "word_clean", "clean_clean")
EVAL_ARMS = (PRIMARY_ARM, *DIAGNOSTIC_ARMS)
METHODS = (*EVAL_ARMS, "oracle")

# Persistence gate constants for seed 216
CLEAN_FAIL_THRESHOLD = 461  # clean_clean must be strictly below 461/512
MIN_MISS_OVERLAP_FRACTION = 0.80  # >= 80% of word_word misses must also miss in clean_clean

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = ROOT / "notes" / "results"
DEFAULT_REFERENCE_PATH = ROOT / "notes" / "results" / "role-binding.json"


def protocol_config() -> dict[str, Any]:
    return {
        "seed": SEED,
        "arm": ARM,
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
        "test_total": j195.TEST_TOTAL,
        "test_per_plan": j195.TEST_PER_PLAN,
        "primary_order": list(j195.PRIMARY_ORDER),
        "eval_arms": list(EVAL_ARMS),
        "clean_fail_threshold": CLEAN_FAIL_THRESHOLD,
        "min_miss_overlap_fraction": MIN_MISS_OVERLAP_FRACTION,
    }


def _reconstruct_and_predict(seed: int = SEED) -> dict[str, Any]:
    """Reconstruct J195 seed 216 exactly and evaluate the 2x2 start/goal grid."""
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
    # Consume redraw RNGs only to mirror J195 stream structure cleanly if needed
    _ = np.random.default_rng(seed * 1000 + 24)
    _ = np.random.default_rng(seed * 1000 + 25)

    q = j171.make_projection(q_rng, j195.STATE_DIM)
    marker_first = seed % 2 == 0
    truth_offset = j195.truth_offset_for_seed(seed)

    # Training data (exact J185 / J195 generation)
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
    tr_fillers = tr_filler_rng.integers(0, j195.N_BINS, size=j195.TRAIN_FRAMES_TOTAL)

    tr_descs: list[str] = []
    held_out_seen_in_train = 0
    for i in range(j195.TRAIN_FRAMES_TOTAL):
        if i % 2 == 0:
            ord_idx = int(perm_rng.integers(0, len(j195.TRAIN_SIX_ORDERS)))
            order = j195.TRAIN_SIX_ORDERS[ord_idx]
            if order == j195.PRIMARY_ORDER:
                held_out_seen_in_train += 1
            tr_descs.append(
                j195.render_state_string(
                    int(tr_bx[i]), int(tr_by[i]), order, marker_first, int(tr_fillers[i])
                )
            )
        else:
            ord_idx = int(perm_rng.integers(0, len(j195.TRAIN_FOUR_ORDERS)))
            order = j195.TRAIN_FOUR_ORDERS[ord_idx]
            tr_descs.append(
                j195.render_state_string(int(tr_bx[i]), int(tr_by[i]), order, marker_first, None)
            )

    # Test data (exact J185 / J195 generation)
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
    te_z_start = te_z_all[:, 0, 0, :]
    te_z_end = te_z_all[:, :, j195.HORIZON, :]
    goals = te_z_end[np.arange(j195.TEST_TOTAL), hidden_plans, :]

    te_gx = te_xs_all[np.arange(j195.TEST_TOTAL), hidden_plans, j195.HORIZON]
    te_gy = te_ys_all[np.arange(j195.TEST_TOTAL), hidden_plans, j195.HORIZON]

    split_check = j183.check_split_disjoint(tr_z_traj, te_z_all, j195.LEAK_TOL)
    candidate_order = np.stack(
        [tie_rng.permutation(j195.NUM_PLANS) for _ in range(j195.TEST_TOTAL)], axis=0
    ).astype(np.int32)

    # Render primary test strings
    te_sx = np.asarray(j191.angle_to_bin(te_x0, j195.N_BINS), dtype=np.int64)
    te_sy = np.asarray(j191.angle_to_bin(te_y0, j195.N_BINS), dtype=np.int64)
    te_gxb = np.asarray(j191.angle_to_bin(te_gx, j195.N_BINS), dtype=np.int64)
    te_gyb = np.asarray(j191.angle_to_bin(te_gy, j195.N_BINS), dtype=np.int64)

    sf_1 = te_start_filler_rng.integers(0, j195.N_BINS, size=j195.TEST_TOTAL)
    gf_1 = te_goal_filler_rng.integers(0, j195.N_BINS, size=j195.TEST_TOTAL)

    s_primary = [
        j195.render_state_string(
            int(te_sx[i]), int(te_sy[i]), j195.PRIMARY_ORDER, marker_first, int(sf_1[i])
        )
        for i in range(j195.TEST_TOTAL)
    ]
    g_primary = [
        j195.render_state_string(
            int(te_gxb[i]), int(te_gyb[i]), j195.PRIMARY_ORDER, marker_first, int(gf_1[i])
        )
        for i in range(j195.TEST_TOTAL)
    ]

    # Fit candidate role-binding rules strictly on training data
    cand = j195.fit_offset_candidates(tr_descs, tr_z_flat, ridge_lambda=j195.RIDGE_LAMBDA)
    chosen_offset = int(cand["chosen_offset"])
    chosen_fit = cand["fits"][chosen_offset]

    enc_s_pri, m_sp = j195.encode_role_descriptions(
        s_primary, chosen_offset, chosen_fit["w_mat"], chosen_fit["vocab"]
    )
    enc_g_pri, m_gp = j195.encode_role_descriptions(
        g_primary, chosen_offset, chosen_fit["w_mat"], chosen_fit["vocab"]
    )

    # Shared initialization and ONE clean planner fit
    cfg = core.Config(state=j195.STATE_DIM)
    init_model = core.Core(cfg, init_key)
    init_v = jnp.zeros((2 * j195.STATE_DIM,), dtype=jnp.float32)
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

    # 2x2 start x goal matrix with frozen planner
    arm_specs = (
        ("word_word", enc_s_pri, enc_g_pri),
        ("clean_word", te_z_start, enc_g_pri),
        ("word_clean", enc_s_pri, goals),
        ("clean_clean", te_z_start, goals),
    )
    pred_sq_by_arm: dict[str, np.ndarray] = {}
    arm_fingerprints: dict[str, str] = {}
    for arm_name, s_repr, g_repr in arm_specs:
        pred_sq_by_arm[arm_name] = j195._predict_arm_sq_dists(
            clean_model, clean_v, s_repr, g_repr, f"seed {seed} {arm_name}"
        )
        arm_fingerprints[arm_name] = j183.predictor_and_action_fingerprint(clean_model, clean_v)

    if any(fp != clean_fp for fp in arm_fingerprints.values()):
        raise ValueError(f"seed {seed}: frozen planner fingerprint changed across arms")

    return {
        "seed": seed,
        "train_sequences": j195.TRAIN_SEQUENCES,
        "train_plan_counts": [int(np.sum(tr_plan_ids == p)) for p in range(j195.NUM_PLANS)],
        "split_check": split_check,
        "binding": {
            "truth_offset": int(truth_offset),
            "chosen_offset": int(chosen_offset),
            "offset_correct": bool(chosen_offset == truth_offset),
            "train_mse_offset_minus1": round(float(cand["fits"][-1]["train_mse"]), 8),
            "train_mse_offset_plus1": round(float(cand["fits"][1]["train_mse"]), 8),
            "chosen_vocab_size": int(chosen_fit["vocab_size"]),
            "expected_role_keys": j195.EXPECTED_ROLE_KEYS,
            "chosen_embed_param_count": int(chosen_fit["embed_param_count"]),
            "chosen_embedding_fingerprint": chosen_fit["embedding_fingerprint"],
            "missing_primary_tokens": int(m_sp + m_gp),
            "held_out_order_seen_in_train": int(held_out_seen_in_train),
        },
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
        "true_sq_dists": j195._round_matrix(true_sq_dists),
        "pred_sq_dists": {
            name: j195._round_matrix(pred_sq_by_arm[name])
            for name in EVAL_ARMS
        },
    }


def _verify_against_reference(rec: dict[str, Any], reference_path: Path) -> dict[str, Any]:
    """Verify reconstructed seed 216 record against J195 reference after prediction."""
    ref_payload = json.loads(reference_path.read_text(encoding="utf-8"))
    ref_matches = [s for s in ref_payload.get("seeds", []) if s.get("seed") == SEED]
    if len(ref_matches) != 1:
        raise ValueError(f"reference must contain exactly one seed {SEED} record")
    ref = ref_matches[0]

    co = np.asarray(rec["candidate_order"], dtype=np.int32)
    ref_co = np.asarray(ref["candidate_order"], dtype=np.int32)
    ref_pri_sq = np.asarray(ref["pred_sq_dists"]["selected_primary"], dtype=np.float64)
    new_pri_sq = np.asarray(rec["pred_sq_dists"][PRIMARY_ARM], dtype=np.float64)

    ref_choices, _ = j195._choose_with_tie_order(ref_pri_sq, ref_co)
    new_choices, _ = j195._choose_with_tie_order(new_pri_sq, co)

    checks = {
        "final_planner_fingerprint_match": bool(
            rec["planner"]["final_fingerprint"] == ref["planner"]["final_fingerprint"]
        ),
        "chosen_embedding_fingerprint_match": bool(
            rec["binding"]["chosen_embedding_fingerprint"]
            == ref["binding"]["chosen_embedding_fingerprint"]
        ),
        "split_passed": bool(rec["split_check"]["passed"]),
        "true_sq_dists_exact": bool(rec["true_sq_dists"] == ref["true_sq_dists"]),
        "hidden_plans_exact": bool(rec["hidden_plans"] == ref["hidden_plans"]),
        "candidate_order_exact": bool(rec["candidate_order"] == ref["candidate_order"]),
        "primary_choices_exact": bool(np.array_equal(new_choices, ref_choices)),
    }
    mismatches = [k for k, v in checks.items() if not v]
    return {
        "matched": bool(len(mismatches) == 0),
        "checks": checks,
        "mismatches": mismatches,
        "reference_final_planner_fingerprint": ref["planner"]["final_fingerprint"],
        "reference_chosen_embedding_fingerprint": ref["binding"]["chosen_embedding_fingerprint"],
    }


def _validate_record(rec: dict[str, Any]) -> None:
    if rec.get("seed") != SEED:
        raise ValueError(f"bad seed: {rec.get('seed')!r}")
    if rec.get("train_sequences") != j195.TRAIN_SEQUENCES:
        raise ValueError("bad train_sequences")
    tpc = rec.get("train_plan_counts", [])
    if len(tpc) != j195.NUM_PLANS or any(c != j195.TRAIN_PER_PLAN for c in tpc):
        raise ValueError("unbalanced train_plan_counts")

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
        raise ValueError("inconsistent split_check")

    b = rec.get("binding", {})
    if b.get("truth_offset") != j195.truth_offset_for_seed(SEED):
        raise ValueError("bad truth_offset")
    if b.get("chosen_offset") not in j195.CANDIDATE_OFFSETS:
        raise ValueError("bad chosen_offset")
    if b.get("offset_correct") is not (b.get("chosen_offset") == b.get("truth_offset")):
        raise ValueError("inconsistent offset_correct")
    if b.get("expected_role_keys") != j195.EXPECTED_ROLE_KEYS:
        raise ValueError("bad expected_role_keys")
    if b.get("chosen_vocab_size") != j195.EXPECTED_ROLE_KEYS:
        raise ValueError("bad chosen_vocab_size")
    if b.get("chosen_embed_param_count") != j195.EXPECTED_ROLE_KEYS * j195.STATE_DIM:
        raise ValueError("bad chosen_embed_param_count")
    if b.get("missing_primary_tokens") != 0:
        raise ValueError("unexpected missing_primary_tokens")
    if b.get("held_out_order_seen_in_train") != 0:
        raise ValueError("held-out order leaked into training")
    j195._check_fingerprint(b.get("chosen_embedding_fingerprint"), "chosen_embedding_fingerprint")

    planner = rec.get("planner", {})
    if planner.get("trainable_param_count") != j195.TRAINABLE_PARAM_COUNT:
        raise ValueError("bad trainable_param_count")
    j195._check_fingerprint(planner.get("init_fingerprint"), "init_fingerprint")
    j195._check_fingerprint(planner.get("final_fingerprint"), "final_fingerprint")
    afp = planner.get("arm_fingerprints", {})
    if set(afp.keys()) != set(EVAL_ARMS):
        raise ValueError("incomplete arm_fingerprints")
    for name in EVAL_ARMS:
        j195._check_fingerprint(afp.get(name), f"arm_fingerprints[{name}]")
        if afp[name] != planner["final_fingerprint"]:
            raise ValueError(f"fingerprint drift in arm {name}")

    loss = planner.get("losses", {})
    if loss.get("all_losses_finite") is not True:
        raise ValueError("nonfinite loss flag")
    for lk in ("final_train_mse", "mean_last_50_train_mse"):
        if not j195._is_finite_number(loss.get(lk)) or loss[lk] < 0:
            raise ValueError(f"invalid {lk}")

    hp = rec.get("hidden_plans", [])
    if len(hp) != j195.TEST_TOTAL or not all(type(p) is int and 0 <= p < j195.NUM_PLANS for p in hp):
        raise ValueError("invalid hidden_plans")
    for p in range(j195.NUM_PLANS):
        if sum(1 for v in hp if v == p) != j195.TEST_PER_PLAN:
            raise ValueError(f"unbalanced hidden plan {p}")

    co = np.asarray(rec.get("candidate_order", []))
    if (
        co.dtype.kind not in "iu"
        or co.shape != (j195.TEST_TOTAL, j195.NUM_PLANS)
        or np.any(co < 0)
        or np.any(co >= j195.NUM_PLANS)
    ):
        raise ValueError("bad candidate_order")
    expected_perm = np.arange(j195.NUM_PLANS, dtype=np.int32)
    for i in range(j195.TEST_TOTAL):
        if not np.array_equal(np.sort(co[i]), expected_perm):
            raise ValueError(f"candidate_order[{i}] is not a permutation")

    td = np.asarray(rec.get("true_sq_dists", []), dtype=np.float64)
    if td.shape != (j195.TEST_TOTAL, j195.NUM_PLANS) or not np.all(np.isfinite(td)) or np.any(td < 0):
        raise ValueError("bad true_sq_dists")
    if np.any(td[np.arange(j195.TEST_TOTAL), hp] != 0):
        raise ValueError("hidden plan must reach its exact goal")

    pd_map = rec.get("pred_sq_dists", {})
    if set(pd_map.keys()) != set(EVAL_ARMS):
        raise ValueError("incomplete pred_sq_dists")
    for name in EVAL_ARMS:
        mat = np.asarray(pd_map.get(name, []), dtype=np.float64)
        if mat.shape != (j195.TEST_TOTAL, j195.NUM_PLANS) or not np.all(np.isfinite(mat)) or np.any(mat < 0):
            raise ValueError(f"bad pred_sq_dists[{name}]")


def evaluate_payload(payload: dict[str, Any], *, reference_path: Path | None = DEFAULT_REFERENCE_PATH) -> dict[str, Any]:
    """Validate and independently replay a J196 payload from stored distances."""
    if payload.get("experiment") != EXPERIMENT_NAME:
        raise ValueError(f"bad experiment name: {payload.get('experiment')!r}")
    if payload.get("config") != protocol_config():
        raise ValueError("wrong config")

    rec = payload.get("record")
    if not isinstance(rec, dict):
        raise ValueError("missing record")
    _validate_record(rec)

    ref_ver = payload.get("reference_verification")
    if not isinstance(ref_ver, dict):
        raise ValueError("missing reference_verification")
    checks = ref_ver.get("checks", {})
    required_checks = (
        "final_planner_fingerprint_match",
        "chosen_embedding_fingerprint_match",
        "split_passed",
        "true_sq_dists_exact",
        "hidden_plans_exact",
        "candidate_order_exact",
        "primary_choices_exact",
    )
    if set(checks.keys()) != set(required_checks) or not all(isinstance(v, bool) for v in checks.values()):
        raise ValueError("invalid reference_verification.checks")
    expected_mismatches = [k for k in required_checks if not checks[k]]
    if ref_ver.get("mismatches") != expected_mismatches:
        raise ValueError("inconsistent reference_verification.mismatches")
    matched = len(expected_mismatches) == 0
    if ref_ver.get("matched") is not matched:
        raise ValueError("inconsistent reference_verification.matched")

    if reference_path is not None and ref_ver != _verify_against_reference(rec, reference_path):
        raise ValueError("inconsistent reference_verification against J195")

    true_sq = np.asarray(rec["true_sq_dists"], dtype=np.float64)
    hidden = np.asarray(rec["hidden_plans"], dtype=np.int32)
    co = np.asarray(rec["candidate_order"], dtype=np.int32)
    tol_sq = j195.ENDPOINT_TOL ** 2
    rows = np.arange(j195.TEST_TOTAL)

    choices: dict[str, np.ndarray] = {}
    ties: dict[str, np.ndarray] = {}
    for name in EVAL_ARMS:
        mat = np.asarray(rec["pred_sq_dists"][name], dtype=np.float64)
        choices[name], ties[name] = j195._choose_with_tie_order(mat, co)
    choices["oracle"], ties["oracle"] = j195._choose_with_tie_order(true_sq, co)

    ok_map: dict[str, np.ndarray] = {
        name: (true_sq[rows, choices[name]] <= tol_sq) for name in METHODS
    }
    pri_ch = choices[PRIMARY_ARM]
    pri_ok = ok_map[PRIMARY_ARM]
    pri_miss = ~pri_ok
    pri_miss_count = int(np.sum(pri_miss))

    arms_summary: dict[str, Any] = {}
    for name in METHODS:
        ch = choices[name]
        ok = ok_map[name]
        h1 = int(np.sum(ch == hidden))
        agree = int(np.sum(ch == pri_ch))
        shared_misses = int(np.sum(pri_miss & ~ok))
        repaired = int(np.sum(pri_miss & ok))
        newly_broken = int(np.sum(pri_ok & ~ok))
        arms_summary[name] = {
            "success_count": int(np.sum(ok)),
            "total": j195.TEST_TOTAL,
            "success_rate": float(np.mean(ok)),
            "hidden_top1_count": h1,
            "hidden_top1_rate": float(h1 / j195.TEST_TOTAL),
            "ties": int(np.sum(ties[name])),
            "primary_agreement_count": agree,
            "primary_agreement_rate": float(agree / j195.TEST_TOTAL),
            "shared_misses": shared_misses,
            "repaired": repaired,
            "newly_broken": newly_broken,
        }

    # Joint-only repairs among primary misses
    repaired_clean_word = pri_miss & ok_map["clean_word"]
    repaired_word_clean = pri_miss & ok_map["word_clean"]
    repaired_clean_clean = pri_miss & ok_map["clean_clean"]
    joint_only_indices = np.where(
        repaired_clean_clean & ~repaired_clean_word & ~repaired_word_clean
    )[0]

    clean_ok_count = arms_summary["clean_clean"]["success_count"]
    clean_shared_misses = arms_summary["clean_clean"]["shared_misses"]
    miss_overlap_threshold = int(math.ceil(MIN_MISS_OVERLAP_FRACTION * pri_miss_count))
    miss_overlap_fraction = float(clean_shared_misses / pri_miss_count) if pri_miss_count > 0 else 0.0
    oracle_perfect = bool(arms_summary["oracle"]["success_count"] == j195.TEST_TOTAL)
    clean_below_461 = bool(clean_ok_count < CLEAN_FAIL_THRESHOLD)
    overlap_ge_80 = bool(pri_miss_count > 0 and clean_shared_misses >= miss_overlap_threshold)

    if not matched or not oracle_perfect:
        verdict = "INCONCLUSIVE"
        persists = False
    elif clean_below_461 and overlap_ge_80:
        verdict = "PERSISTS"
        persists = True
    else:
        verdict = "NO_PERSISTENCE"
        persists = False

    computed_summary = {
        "verdict": verdict,
        "persists": persists,
        "matched_reference": matched,
        "oracle_perfect": oracle_perfect,
        "primary_misses": pri_miss_count,
        "clean_clean_success_count": clean_ok_count,
        "clean_clean_below_461": clean_below_461,
        "clean_clean_shared_misses": clean_shared_misses,
        "miss_overlap_threshold": miss_overlap_threshold,
        "miss_overlap_fraction": miss_overlap_fraction,
        "miss_overlap_ge_80": overlap_ge_80,
        "repaired_only_by_joint_change_count": int(len(joint_only_indices)),
        "repaired_only_by_joint_change_indices": [int(i) for i in joint_only_indices],
        "arms": arms_summary,
    }

    stored_summary = payload.get("summary")
    if stored_summary is not None and stored_summary != computed_summary:
        raise ValueError("inconsistent summary")

    return computed_summary


def _build_markdown(payload: dict[str, Any], summary: dict[str, Any]) -> str:
    rec = payload["record"]
    b = rec["binding"]
    p = rec["planner"]
    ref_ver = payload["reference_verification"]

    lines = [
        f"# {EXPERIMENT_NAME}",
        "",
        f"Verdict: **{summary['verdict']}** (persists={summary['persists']})",
        f"Seed: {SEED} | Reference matched: {summary['matched_reference']} | Oracle perfect: {summary['oracle_perfect']}",
        "",
        "## Replay verification against J195",
        "",
        f"- Final planner fingerprint: `{p['final_fingerprint']}` (match={ref_ver['checks']['final_planner_fingerprint_match']})",
        f"- Chosen embedding fingerprint: `{b['chosen_embedding_fingerprint']}` (match={ref_ver['checks']['chosen_embedding_fingerprint_match']})",
        f"- Split passed: {ref_ver['checks']['split_passed']}",
        f"- Exact true distances: {ref_ver['checks']['true_sq_dists_exact']}",
        f"- Exact hidden plans: {ref_ver['checks']['hidden_plans_exact']}",
        f"- Exact candidate order: {ref_ver['checks']['candidate_order_exact']}",
        f"- Exact primary choices: {ref_ver['checks']['primary_choices_exact']}",
        "",
        "## 2x2 start/goal representation matrix",
        "",
        "| Arm | Success | Rate | Ties | Primary Agree | Shared Misses | Repaired | Newly Broken |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in METHODS:
        a = summary["arms"][name]
        lines.append(
            f"| `{name}` | {a['success_count']}/{a['total']} | {100*a['success_rate']:.2f}% "
            f"| {a['ties']} | {a['primary_agreement_count']}/{a['total']} "
            f"| {a['shared_misses']} | {a['repaired']} | {a['newly_broken']} |"
        )
    lines.extend([
        "",
        "## Persistence gate breakdown",
        "",
        f"- Primary (`word_word`) misses: {summary['primary_misses']}",
        f"- `clean_clean` success: {summary['clean_clean_success_count']}/{j195.TEST_TOTAL} (< {CLEAN_FAIL_THRESHOLD}: {summary['clean_clean_below_461']})",
        f"- `clean_clean` shared misses: {summary['clean_clean_shared_misses']}/{summary['primary_misses']} ({100*summary['miss_overlap_fraction']:.1f}%, >= {summary['miss_overlap_threshold']}: {summary['miss_overlap_ge_80']})",
        f"- Primary misses repaired **only** by joint change (`clean_clean` only): {summary['repaired_only_by_joint_change_count']}",
        f"- Indices repaired only by joint change: {summary['repaired_only_by_joint_change_indices']}",
        "",
        "## Losses",
        "",
        f"- Final train MSE: {p['losses']['final_train_mse']}",
        f"- Mean last 50 train MSE: {p['losses']['mean_last_50_train_mse']}",
        f"- Binding MSE (-1 / +1): {b['train_mse_offset_minus1']} / {b['train_mse_offset_plus1']}",
        "",
        "## Disclosures",
        "- Retrospective diagnosis of J195 seed 216 only; no fresh generalization or causal training claim.",
        "- Clean arms are privileged diagnostics.",
        "- Reference file is used only after prediction for replay verification.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=EXPERIMENT_NAME)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--reference-path", type=Path, default=DEFAULT_REFERENCE_PATH)
    args = parser.parse_args()

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Reconstruct and predict BEFORE touching reference file
    rec = _reconstruct_and_predict(SEED)

    # 2) Verify against J195 reference strictly after prediction
    ref_ver = _verify_against_reference(rec, args.reference_path)

    payload: dict[str, Any] = {
        "experiment": EXPERIMENT_NAME,
        "config": protocol_config(),
        "record": rec,
        "reference_verification": ref_ver,
    }
    summary = evaluate_payload(payload, reference_path=args.reference_path)
    payload["summary"] = summary
    # Self-check attached summary
    evaluate_payload(payload, reference_path=args.reference_path)

    json_path = out_dir / "clean-gap.json"
    md_path = out_dir / "clean-gap.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_path.write_text(_build_markdown(payload, summary), encoding="utf-8")

    print(
        f"{EXPERIMENT_NAME}: {summary['verdict']} (matched={summary['matched_reference']}, "
        f"clean_clean={summary['clean_clean_success_count']}/512, "
        f"shared_misses={summary['clean_clean_shared_misses']}/{summary['primary_misses']}) -> {json_path}"
    )
    for name in METHODS:
        a = summary["arms"][name]
        print(
            f"  {name:11s}: {a['success_count']:3d}/512 ({100*a['success_rate']:5.1f}%) "
            f"ties={a['ties']} agree={a['primary_agreement_count']:3d} "
            f"shared_miss={a['shared_misses']:2d} repaired={a['repaired']:2d} broken={a['newly_broken']:2d}"
        )


if __name__ == "__main__":
    main()

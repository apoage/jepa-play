"""J181: Are missed counterfactual branch launches mostly angular errors?

Reuses J179 exact protocol on fresh seeds (184, 185, 186) with J171 trainer
unchanged and J178/J177 training-only SVD 99.99% native float64 feedback
projection. Evaluates terminal predictions in numpy float64, decomposes
||p - y||^2 into radial, angular, and off-span residual components via Q.T,
and compares original feedback against a diagnostic unit-radius correction
(never fed back) and the perfect terminal oracle.

Usage:
    XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 orch-res run gpu -- \\
        .venv/bin/python -m experiments.angle_error [--output-dir notes/results]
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

from experiments import branch_choice as j179
from experiments import dense_roundtrip as j177
from experiments import latent_time as j171
from experiments import observed_span as j175
from experiments import stable_span as j178
from jepa_play import core

SEEDS = (184, 185, 186)
STATE_DIM = j179.STATE_DIM
HORIZON = j179.HORIZON
N_STARTS = j179.N_STARTS
N_BRANCHES = j179.N_BRANCHES
N_QUERIES = j179.N_QUERIES

ENERGY_THRESHOLD = j179.ENERGY_THRESHOLD
IDENTITY_TOL = j179.IDENTITY_TOL
RECON_TOL = 1e-9
MIN_PAIR_LEN = 1e-10
NEG_CLIP_TOL = -1e-12

MIN_MISSES = 20
MIN_ANGULAR_SHARE = 0.75
MAX_RESCUED_FRAC = 0.25

METHODS = ("feedback", "unit_radius", "oracle")

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = ROOT / "notes" / "results"


def decompose_and_correct(
    pred: np.ndarray,
    target: np.ndarray,
    q_world: np.ndarray,
) -> tuple[dict[str, np.ndarray], np.ndarray, float]:
    """Decompose ||pred - target||^2 in float64 via Q.T and return unit-radius correction.

    Returns (components_dict, pred_unit_radius, max_recon_abs_error).
    components_dict has 1D float64 arrays: 'radial', 'angular', 'off_span', 'total'.
    """
    p = np.asarray(pred, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    q = np.asarray(q_world, dtype=np.float64)

    if p.shape != y.shape or p.ndim != 2 or p.shape[1] != STATE_DIM or q.shape != (4, STATE_DIM):
        raise ValueError(f"bad shapes: pred={p.shape}, target={y.shape}, q={q.shape}")
    if not (np.all(np.isfinite(p)) and np.all(np.isfinite(y)) and np.all(np.isfinite(q))):
        raise ValueError("nonfinite input to decompose_and_correct")

    # Map both through Q.T (q is (4, 64)) to two sin/cos pairs: (N, 4)
    u_p = p @ q.T
    u_y = y @ q.T

    pair0_p, pair1_p = u_p[:, 0:2], u_p[:, 2:4]
    pair0_y, pair1_y = u_y[:, 0:2], u_y[:, 2:4]

    r0 = np.linalg.norm(pair0_p, axis=1)
    r1 = np.linalg.norm(pair1_p, axis=1)
    s0 = np.linalg.norm(pair0_y, axis=1)
    s1 = np.linalg.norm(pair1_y, axis=1)

    if (
        np.any(r0 <= MIN_PAIR_LEN)
        or np.any(r1 <= MIN_PAIR_LEN)
        or np.any(s0 <= MIN_PAIR_LEN)
        or np.any(s1 <= MIN_PAIR_LEN)
    ):
        raise ValueError(f"degenerate pair length <= {MIN_PAIR_LEN}")

    radial = (r0 - s0) ** 2 + (r1 - s1) ** 2
    dot0 = np.sum(pair0_p * pair0_y, axis=1)
    dot1 = np.sum(pair1_p * pair1_y, axis=1)
    angular = 2.0 * (r0 * s0 - dot0) + 2.0 * (r1 * s1 - dot1)

    res_p = p - u_p @ q
    res_y = y - u_y @ q
    off_span = np.sum((res_p - res_y) ** 2, axis=1)
    total = np.sum((p - y) ** 2, axis=1)

    recon_err = float(np.max(np.abs((radial + angular + off_span) - total)))
    if not math.isfinite(recon_err) or recon_err > RECON_TOL:
        raise ValueError(f"reconstruction discrepancy {recon_err} exceeds {RECON_TOL}")

    for name, arr in (("radial", radial), ("angular", angular), ("off_span", off_span), ("total", total)):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"nonfinite component {name}")
        if np.any(arr < NEG_CLIP_TOL):
            raise ValueError(f"negative component {name} below {NEG_CLIP_TOL}: min={float(np.min(arr))}")

    radial = np.clip(radial, 0.0, None)
    angular = np.clip(angular, 0.0, None)
    off_span = np.clip(off_span, 0.0, None)
    total = np.clip(total, 0.0, None)

    # Diagnostic unit-radius correction: normalize each predicted pair to unit length,
    # preserve direction and off-span residual, reconstruct using Q, no target radius.
    u_unit = np.concatenate([pair0_p / r0[:, None], pair1_p / r1[:, None]], axis=1)
    p_unit = u_unit @ q + res_p
    if not np.all(np.isfinite(p_unit)):
        raise ValueError("nonfinite unit-radius corrected predictions")

    components = {
        "radial": radial,
        "angular": angular,
        "off_span": off_span,
        "total": total,
    }
    return components, p_unit, recon_err


def run_seed(seed: int) -> dict[str, Any]:
    """Train one fresh J171 seed and run J181 angular error diagnosis."""
    fit = j171.train_seed(seed, return_fit=True)
    trained_model: core.Core = fit["model"]
    losses = fit["losses"]
    trainable_param_count = int(fit["count"])
    q_world = np.asarray(fit["basis"], dtype=np.float64)

    # Reconstruct exact 4096 training one-step pairs
    train_rng = np.random.default_rng(seed * 1000 + 2)
    tr_x0 = train_rng.uniform(0.0, 2.0 * np.pi, size=j171.TRAIN_STARTS)
    tr_y0 = train_rng.uniform(0.0, 2.0 * np.pi, size=j171.TRAIN_STARTS)
    tr_x1, tr_y1 = j171.step_angles(tr_x0, tr_y0)
    tr_z0 = j171.project_angles(tr_x0, tr_y0, q_world)
    tr_z1 = j171.project_angles(tr_x1, tr_y1, q_world)

    # Build branch dataset (J179 exact protocol)
    ds = j179.make_branch_dataset(seed, q_world)
    branch_traj = ds["branch_traj"]  # (128, 4, 17, 64)
    branch_z0 = ds["branch_z0"]  # (128, 4, 64)
    branch_terminals = ds["branch_terminals"]  # (128, 4, 64)
    start_ids = ds["start_ids"]  # (512,)
    correct_slots = ds["correct_slots"]  # (512,)

    leakage = j171.check_disjoint_leakage(
        tr_z0, tr_z1, branch_traj.reshape(-1, HORIZON + 1, STATE_DIM), j171.LEAK_TOL
    )

    basis_obs, fitted_rank, explained_energy = j175.fit_observed_span(tr_z0, ENERGY_THRESHOLD)
    dense_rand_f64 = j178.make_dense_ortho_f64(seed, STATE_DIM)

    # Predict all 512 branches once before seeing goals (frozen trajectories)
    flat_z0 = branch_z0.reshape(N_QUERIES, STATE_DIM)
    j_flat_z0 = jnp.asarray(flat_z0, dtype=jnp.float32)

    free_traj = np.asarray(jax.vmap(lambda z: trained_model.think(z, HORIZON))(j_flat_z0))
    if not np.all(np.isfinite(free_traj)):
        raise ValueError(f"seed {seed}: nonfinite free rollout predictions")

    with jax.enable_x64():
        j_dense_rand = jnp.asarray(dense_rand_f64, dtype=jnp.float64)
        j_basis_obs = jnp.asarray(basis_obs, dtype=jnp.float64)

        dense_rand_traj = np.asarray(
            j177.rollout_proj_step_f64(trained_model, j_flat_z0, j_dense_rand, HORIZON)
        )
        feedback_traj = np.asarray(
            j177.rollout_proj_step_f64(trained_model, j_flat_z0, j_basis_obs, HORIZON)
        )

    if not np.all(np.isfinite(dense_rand_traj)):
        raise ValueError(f"seed {seed}: nonfinite dense QR identity control predictions")
    if not np.all(np.isfinite(feedback_traj)):
        raise ValueError(f"seed {seed}: nonfinite feedback rollout predictions")

    dense_rand_max_delta = float(
        np.max(np.abs(dense_rand_traj.astype(np.float64) - free_traj.astype(np.float64)))
    )
    identity_passed = bool(dense_rand_max_delta <= IDENTITY_TOL)

    # Evaluation ONLY in numpy float64
    fb_flat_term = feedback_traj[:, HORIZON - 1, :].astype(np.float64)
    true_flat_term = branch_terminals.reshape(N_QUERIES, STATE_DIM).astype(np.float64)

    comps_flat, unit_flat_term, recon_max_err = decompose_and_correct(
        fb_flat_term, true_flat_term, q_world
    )

    fb_terms = fb_flat_term.reshape(N_STARTS, N_BRANCHES, STATE_DIM)
    unit_terms = unit_flat_term.reshape(N_STARTS, N_BRANCHES, STATE_DIM)
    oracle_terms = branch_terminals.astype(np.float64)

    # Per-query components for the TRUE branch of each query (start_id, correct_slot)
    flat_idx = start_ids * N_BRANCHES + correct_slots
    query_comps = {
        k: [round(float(v), 12) for v in comps_flat[k][flat_idx]]
        for k in ("radial", "angular", "off_span", "total")
    }

    goals = oracle_terms[start_ids, correct_slots, :]
    arm_terminals = {
        "feedback": fb_terms,
        "unit_radius": unit_terms,
        "oracle": oracle_terms,
    }

    sq_dists: dict[str, list[list[float]]] = {}
    for name, terms in arm_terminals.items():
        if not np.all(np.isfinite(terms)):
            raise ValueError(f"seed {seed}: nonfinite terminal predictions in arm {name}")
        cand_for_query = terms[start_ids]  # (512, 4, 64)
        d = j179.score_candidates(cand_for_query, goals)  # (512, 4)
        if not np.all(np.isfinite(d)) or np.any(d < 0.0):
            raise ValueError(f"seed {seed}: nonfinite or negative distances in arm {name}")
        sq_dists[name] = [[round(float(v), 10) for v in row] for row in d]

    fp = j175.predictor_fingerprint(trained_model)
    final_mse = float(losses[-1])
    mean_last_50 = float(jnp.mean(losses[-50:]))
    if not (np.isfinite(final_mse) and np.isfinite(mean_last_50)):
        raise ValueError(f"seed {seed}: nonfinite training loss")

    return {
        "seed": seed,
        "trainable_param_count": trainable_param_count,
        "predictor_fingerprint": fp,
        "fitted_rank": fitted_rank,
        "explained_energy": round(explained_energy, 10),
        "final_train_mse": round(final_mse, 8),
        "mean_last_50_train_mse": round(mean_last_50, 8),
        "leakage": leakage,
        "identity_check": {
            "dense_rand_max_abs_state_delta": round(dense_rand_max_delta, 10),
            "tolerance": IDENTITY_TOL,
            "passed": identity_passed,
        },
        "recon_check": {
            "max_abs_error": float(recon_max_err),
            "tolerance": RECON_TOL,
            "passed": bool(recon_max_err <= RECON_TOL),
        },
        "start_ids": [int(v) for v in start_ids],
        "correct_slots": [int(v) for v in correct_slots],
        "sq_dists": sq_dists,
        "components": query_comps,
    }


def _is_finite_number(val: Any) -> bool:
    return type(val) in (int, float) and math.isfinite(val)


def protocol_config() -> dict[str, Any]:
    return {
        "seeds": list(SEEDS),
        "state_dim": STATE_DIM,
        "train_starts": j171.TRAIN_STARTS,
        "train_steps": j171.TRAIN_STEPS,
        "batch_size": j171.BATCH_SIZE,
        "learning_rate": j171.LEARNING_RATE,
        "n_starts": N_STARTS,
        "n_branches": N_BRANCHES,
        "n_queries": N_QUERIES,
        "horizon": HORIZON,
        "leak_tol": j171.LEAK_TOL,
        "energy_threshold": ENERGY_THRESHOLD,
        "identity_tol": IDENTITY_TOL,
        "recon_tol": RECON_TOL,
        "min_pair_len": MIN_PAIR_LEN,
        "min_misses": MIN_MISSES,
        "min_angular_share": MIN_ANGULAR_SHARE,
        "max_rescued_frac": MAX_RESCUED_FRAC,
        "projection_dtype": "float64",
        "predictor_dtype": "float32",
        "eval_dtype": "float64",
        "dense_rand_qr_offset": 7,
        "branch_rng_offset": 8,
    }


def validate_payload(payload: dict[str, Any]) -> None:
    """Fail closed on missing seeds, methods, unbalanced groups, bad distances or components."""
    if not isinstance(payload, dict) or not isinstance(payload.get("seeds"), list):
        raise ValueError("payload must contain a list of seeds")
    if payload.get("experiment") != "J181-angle-error":
        raise ValueError("unexpected experiment")
    config = payload.get("config")
    expected = protocol_config()
    if (config != expected or any(type(config[k]) is not type(v) for k, v in expected.items())
            or any(type(x) is not int for x in config["seeds"])):
        raise ValueError("invalid J181 configuration")
    seeds = payload["seeds"]
    if tuple(s.get("seed") for s in seeds) != SEEDS:
        raise ValueError(f"expected seeds {SEEDS}, got {tuple(s.get('seed') for s in seeds)}")
    seen_seeds: set[int] = set()
    for s in seeds:
        seed = s.get("seed")
        if type(seed) is not int or seed in seen_seeds:
            raise ValueError(f"invalid or duplicate seed: {seed!r}")
        seen_seeds.add(seed)
        if type(s.get("trainable_param_count")) is not int or s["trainable_param_count"] != 16704:
            raise ValueError("unexpected predictor size")
        if type(s.get("fitted_rank")) is not int or not 1 <= s["fitted_rank"] <= STATE_DIM:
            raise ValueError("invalid fitted rank")
        energy = s.get("explained_energy")
        if not _is_finite_number(energy) or not ENERGY_THRESHOLD <= energy <= 1:
            raise ValueError("invalid explained energy")
        for field in ("final_train_mse", "mean_last_50_train_mse"):
            if not _is_finite_number(s.get(field)) or s[field] < 0:
                raise ValueError(f"invalid {field}")

        fp = s.get("predictor_fingerprint")
        if not isinstance(fp, str) or len(fp) != 64:
            raise ValueError(f"seed {seed}: invalid predictor_fingerprint")

        leak = s.get("leakage", {})
        minima = [
            leak.get(k)
            for k in ("min_train_test_linf", "min_test_start_dup_linf", "min_train_start_dup_linf")
        ]
        if (
            leak.get("tolerance") != j171.LEAK_TOL
            or not all(_is_finite_number(v) and v >= 0 for v in minima)
            or leak.get("passed") is not (min(minima) >= j171.LEAK_TOL)
        ):
            raise ValueError(f"seed {seed}: inconsistent leakage check")

        idc = s.get("identity_check")
        if not isinstance(idc, dict):
            raise ValueError(f"seed {seed}: missing identity_check")
        for key in ("dense_rand_max_abs_state_delta", "tolerance"):
            if not _is_finite_number(idc.get(key)) or idc[key] < 0:
                raise ValueError(f"seed {seed}: invalid identity_check.{key}")
        if type(idc.get("passed")) is not bool:
            raise ValueError(f"seed {seed}: identity_check.passed must be bool")

        rc = s.get("recon_check")
        if not isinstance(rc, dict):
            raise ValueError(f"seed {seed}: missing recon_check")
        for key in ("max_abs_error", "tolerance"):
            if not _is_finite_number(rc.get(key)) or rc[key] < 0:
                raise ValueError(f"seed {seed}: invalid recon_check.{key}")
        if type(rc.get("passed")) is not bool:
            raise ValueError(f"seed {seed}: recon_check.passed must be bool")

        for control, field, tol in ((idc, "dense_rand_max_abs_state_delta", IDENTITY_TOL),
                                    (rc, "max_abs_error", RECON_TOL)):
            if control["tolerance"] != tol or control["passed"] != (control[field] <= tol):
                raise ValueError("inconsistent control")
        start_ids = s.get("start_ids")
        correct_slots = s.get("correct_slots")
        if not isinstance(start_ids, list) or len(start_ids) != N_QUERIES:
            raise ValueError(f"seed {seed}: start_ids must have length {N_QUERIES}")
        if not isinstance(correct_slots, list) or len(correct_slots) != N_QUERIES:
            raise ValueError(f"seed {seed}: correct_slots must have length {N_QUERIES}")
        if not all(type(v) is int and 0 <= v < N_STARTS for v in start_ids):
            raise ValueError(f"seed {seed}: start_ids values must be ints in 0..{N_STARTS - 1}")
        if not all(type(v) is int and 0 <= v < N_BRANCHES for v in correct_slots):
            raise ValueError(f"seed {seed}: correct_slots values must be ints in 0..{N_BRANCHES - 1}")

        groups: dict[int, list[int]] = {i: [] for i in range(N_STARTS)}
        for sid, slot in zip(start_ids, correct_slots):
            groups[sid].append(slot)
        for sid, slots in groups.items():
            if sorted(slots) != [0, 1, 2, 3]:
                raise ValueError(f"seed {seed}: unbalanced group for start {sid}: {slots}")

        sq_dists = s.get("sq_dists")
        if not isinstance(sq_dists, dict) or set(sq_dists.keys()) != set(METHODS):
            raise ValueError(f"seed {seed}: missing or extra methods in sq_dists")
        for name in METHODS:
            mat = sq_dists[name]
            if not isinstance(mat, list) or len(mat) != N_QUERIES:
                raise ValueError(f"seed {seed}: bad sq_dists[{name}] row count")
            for row in mat:
                if (
                    not isinstance(row, list)
                    or len(row) != N_BRANCHES
                    or not all(_is_finite_number(v) and v >= 0 for v in row)
                ):
                    raise ValueError(f"seed {seed}: invalid sq_dists[{name}] row")

        comps = s.get("components")
        expected_keys = {"radial", "angular", "off_span", "total"}
        if not isinstance(comps, dict) or set(comps.keys()) != expected_keys:
            raise ValueError(f"seed {seed}: missing or extra keys in components")
        for key in expected_keys:
            arr = comps[key]
            if not isinstance(arr, list) or len(arr) != N_QUERIES:
                raise ValueError(f"seed {seed}: bad components[{key}] length")
            if not all(_is_finite_number(v) and v >= 0 for v in arr):
                raise ValueError(f"seed {seed}: invalid components[{key}] value")

        # Verify component sum matches total within RECON_TOL (allowing rounding in JSON)
        r_arr = np.asarray(comps["radial"], dtype=np.float64)
        a_arr = np.asarray(comps["angular"], dtype=np.float64)
        o_arr = np.asarray(comps["off_span"], dtype=np.float64)
        t_arr = np.asarray(comps["total"], dtype=np.float64)
        true_dist = np.asarray(s["sq_dists"]["feedback"])[np.arange(N_QUERIES), correct_slots]
        # Distances have ten decimals and component totals have twelve.
        if not np.allclose(t_arr, true_dist, rtol=0, atol=5.1e-11):
            raise ValueError("component total differs from true-slot distance")
        if float(np.max(np.abs((r_arr + a_arr + o_arr) - t_arr))) > RECON_TOL:
            raise ValueError(f"seed {seed}: components do not sum to total within {RECON_TOL}")


def _summarize_subset(comps: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, Any]:
    count = int(np.sum(mask))
    if count == 0:
        return {
            "count": 0,
            "sum_radial": 0.0,
            "sum_angular": 0.0,
            "sum_off_span": 0.0,
            "sum_total": 0.0,
            "radial_share": 0.0,
            "angular_share": 0.0,
            "off_span_share": 0.0,
        }
    sr = float(np.sum(comps["radial"][mask]))
    sa = float(np.sum(comps["angular"][mask]))
    so = float(np.sum(comps["off_span"][mask]))
    st = float(np.sum(comps["total"][mask]))
    return {
        "count": count,
        "sum_radial": sr,
        "sum_angular": sa,
        "sum_off_span": so,
        "sum_total": st,
        "radial_share": (sr / st) if st > 0 else 0.0,
        "angular_share": (sa / st) if st > 0 else 0.0,
        "off_span_share": (so / st) if st > 0 else 0.0,
    }


def summarize_seed_replay(seed_rec: dict[str, Any]) -> dict[str, Any]:
    """Compute per-seed metrics, error shares, paired rescues/regressions, and gates."""
    start_ids = np.asarray(seed_rec["start_ids"], dtype=np.int32)
    correct_slots = np.asarray(seed_rec["correct_slots"], dtype=np.int32)

    correct_by_arm: dict[str, np.ndarray] = {}
    arm_stats: dict[str, Any] = {}
    for name in METHODS:
        d = np.asarray(seed_rec["sq_dists"][name], dtype=np.float64)
        pred = j179.select_branch(d)
        ok = pred == correct_slots
        correct_by_arm[name] = ok

        all4 = sum(1 for sid in range(N_STARTS) if np.all(ok[start_ids == sid]))
        arm_stats[name] = {
            "exact": int(np.sum(ok)),
            "total": int(N_QUERIES),
            "acc": float(np.mean(ok)),
            "ties": int(np.sum(pred == -1)),
            "starts_all_four": int(all4),
            "starts_total": int(N_STARTS),
        }

    fb_ok = correct_by_arm["feedback"]
    unit_ok = correct_by_arm["unit_radius"]
    miss_mask = ~fb_ok
    hit_mask = fb_ok
    all_mask = np.ones(N_QUERIES, dtype=bool)

    rescued = int(np.sum(miss_mask & unit_ok))
    regressed = int(np.sum(hit_mask & ~unit_ok))
    n_misses = int(np.sum(miss_mask))
    rescued_frac = (rescued / n_misses) if n_misses > 0 else 0.0

    comps = {
        k: np.asarray(seed_rec["components"][k], dtype=np.float64)
        for k in ("radial", "angular", "off_span", "total")
    }
    errors = {
        "missed_true": _summarize_subset(comps, miss_mask),
        "hit_true": _summarize_subset(comps, hit_mask),
        "all": _summarize_subset(comps, all_mask),
    }

    idc = seed_rec["identity_check"]
    rc = seed_rec["recon_check"]
    min_misses_ok = n_misses >= MIN_MISSES
    ang_ok = errors["missed_true"]["angular_share"] >= MIN_ANGULAR_SHARE
    resc_ok = rescued_frac <= MAX_RESCUED_FRAC

    gates = {
        "leakage_passed": bool(seed_rec["leakage"]["passed"]),
        "identity_ok": bool(idc["dense_rand_max_abs_state_delta"] <= IDENTITY_TOL),
        "recon_ok": bool(rc["max_abs_error"] <= RECON_TOL),
        "oracle_perfect": bool(arm_stats["oracle"]["exact"] == arm_stats["oracle"]["total"]),
        "min_misses_ok": bool(min_misses_ok),
        "angular_share_ge_75": bool(ang_ok),
        "rescued_frac_le_25": bool(resc_ok),
    }
    gates["passed"] = all(gates.values())

    return {
        "seed": seed_rec["seed"],
        "fitted_rank": seed_rec["fitted_rank"],
        "explained_energy": seed_rec["explained_energy"],
        "predictor_fingerprint": seed_rec["predictor_fingerprint"],
        "methods": arm_stats,
        "errors": errors,
        "paired_unit_vs_feedback": {
            "original_misses": n_misses,
            "rescued": rescued,
            "regressed": regressed,
            "rescued_frac": rescued_frac,
        },
        "gates": gates,
    }


def summarize_and_gate(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate payload, pool across seeds, and evaluate all J181 gates."""
    validate_payload(payload)
    per_seed = [summarize_seed_replay(s) for s in payload["seeds"]]

    pooled_methods: dict[str, Any] = {}
    for name in METHODS:
        exact = sum(s["methods"][name]["exact"] for s in per_seed)
        total = sum(s["methods"][name]["total"] for s in per_seed)
        ties = sum(s["methods"][name]["ties"] for s in per_seed)
        all4 = sum(s["methods"][name]["starts_all_four"] for s in per_seed)
        starts_total = sum(s["methods"][name]["starts_total"] for s in per_seed)
        pooled_methods[name] = {
            "exact": exact,
            "total": total,
            "acc": exact / total,
            "ties": ties,
            "starts_all_four": all4,
            "starts_total": starts_total,
        }

    pooled_errors: dict[str, Any] = {}
    for subset in ("missed_true", "hit_true", "all"):
        cnt = sum(s["errors"][subset]["count"] for s in per_seed)
        sr = sum(s["errors"][subset]["sum_radial"] for s in per_seed)
        sa = sum(s["errors"][subset]["sum_angular"] for s in per_seed)
        so = sum(s["errors"][subset]["sum_off_span"] for s in per_seed)
        st = sum(s["errors"][subset]["sum_total"] for s in per_seed)
        pooled_errors[subset] = {
            "count": cnt,
            "sum_radial": sr,
            "sum_angular": sa,
            "sum_off_span": so,
            "sum_total": st,
            "radial_share": (sr / st) if st > 0 else 0.0,
            "angular_share": (sa / st) if st > 0 else 0.0,
            "off_span_share": (so / st) if st > 0 else 0.0,
        }

    total_misses = sum(s["paired_unit_vs_feedback"]["original_misses"] for s in per_seed)
    total_rescued = sum(s["paired_unit_vs_feedback"]["rescued"] for s in per_seed)
    total_regressed = sum(s["paired_unit_vs_feedback"]["regressed"] for s in per_seed)
    pooled_paired = {
        "original_misses": total_misses,
        "rescued": total_rescued,
        "regressed": total_regressed,
        "rescued_frac": (total_rescued / total_misses) if total_misses > 0 else 0.0,
    }

    fps = [s["predictor_fingerprint"] for s in per_seed]
    distinct_fits = len(set(fps)) == len(fps)
    all_seeds_ok = all(s["gates"]["passed"] for s in per_seed)
    too_few_misses = any(not s["gates"]["min_misses_ok"] for s in per_seed)
    overall_pass = bool(distinct_fits and all_seeds_ok)

    if overall_pass:
        label = "PASS"
    elif too_few_misses:
        label = "too_few_misses_inconclusive"
    else:
        label = "FAIL"

    return {
        "per_seed": per_seed,
        "pooled": {
            "methods": pooled_methods,
            "errors": pooled_errors,
            "paired_unit_vs_feedback": pooled_paired,
        },
        "gates": {
            "distinct_fits": distinct_fits,
            "all_seeds_passed": all_seeds_ok,
            "too_few_misses_inconclusive": too_few_misses,
        },
        "overall_pass": overall_pass,
        "label": label,
    }


def render_markdown(payload: dict[str, Any], summary: dict[str, Any]) -> str:
    cfg = payload["config"]
    g = summary["gates"]
    lines = [
        "# J181: Are Missed Launches Mostly Angular Errors?",
        "",
        f"**Overall gate (single run):** {summary['label']}",
        "",
        "## Protocol",
        f"- Fresh seeds `{cfg['seeds']}`, J171 trainer unchanged, J179 `make_branch_dataset` (`seed*1000+8`), `128` starts x `4` launches x `16` steps.",
        "- Evaluation strictly in numpy float64: map terminal predictions `p` and true endpoints `y` through `Q.T` to two sin/cos pairs.",
        "- Decompose `||p - y||^2 = radial + angular + off_span`; unit-radius diagnostic correction normalizes predicted pairs to unit length without target radius and is never fed back.",
        "- No causal claim or action learning claim.",
        "",
        "## Per-Seed Results",
        "",
        "| Seed | Rank | Dense QR delta | Recon err | Method | Exact | Acc | Ties | All-4 Starts |",
        "|---:|---:|---:|---:|:---|---:|---:|---:|---:|",
    ]
    for sr, s_raw in zip(summary["per_seed"], payload["seeds"]):
        idc = s_raw["identity_check"]
        rc = s_raw["recon_check"]
        for name in METHODS:
            m = sr["methods"][name]
            lines.append(
                f"| {sr['seed']} | {sr['fitted_rank']} | {idc['dense_rand_max_abs_state_delta']:.2e} | "
                f"{rc['max_abs_error']:.2e} | {name} | {m['exact']}/{m['total']} | "
                f"{100*m['acc']:.2f}% | {m['ties']} | {m['starts_all_four']}/{m['starts_total']} |"
            )

    lines.extend([
        "",
        "## Error Decomposition (TRUE branch of each query)",
        "",
        "| Seed | Subset | Count | Angular Share | Radial Share | Off-Span Share | Sum Total |",
        "|---:|:---|---:|---:|---:|---:|---:|",
    ])
    for sr in summary["per_seed"]:
        for subset in ("missed_true", "hit_true", "all"):
            e = sr["errors"][subset]
            lines.append(
                f"| {sr['seed']} | {subset} | {e['count']} | {100*e['angular_share']:.2f}% | "
                f"{100*e['radial_share']:.2f}% | {100*e['off_span_share']:.2f}% | {e['sum_total']:.6f} |"
            )
    for subset in ("missed_true", "hit_true", "all"):
        e = summary["pooled"]["errors"][subset]
        lines.append(
            f"| pooled | {subset} | {e['count']} | {100*e['angular_share']:.2f}% | "
            f"{100*e['radial_share']:.2f}% | {100*e['off_span_share']:.2f}% | {e['sum_total']:.6f} |"
        )

    lines.extend([
        "",
        "## Paired Rescues & Regressions (unit_radius vs feedback)",
        "",
        "| Seed | Original Misses | Rescued | Regressed | Rescued % |",
        "|---:|---:|---:|---:|---:|",
    ])
    for sr in summary["per_seed"]:
        p = sr["paired_unit_vs_feedback"]
        lines.append(
            f"| {sr['seed']} | {p['original_misses']} | {p['rescued']} | "
            f"{p['regressed']} | {100*p['rescued_frac']:.2f}% |"
        )
    pp = summary["pooled"]["paired_unit_vs_feedback"]
    lines.append(
        f"| pooled | {pp['original_misses']} | {pp['rescued']} | "
        f"{pp['regressed']} | {100*pp['rescued_frac']:.2f}% |"
    )

    lines.extend([
        "",
        "## Gate Summary",
        f"- Distinct fits across seeds: `{g['distinct_fits']}`",
        f"- All seeds passed: `{g['all_seeds_passed']}`",
        f"- Too few misses inconclusive: `{g['too_few_misses_inconclusive']}`",
        "",
    ])
    for sr in summary["per_seed"]:
        sg = sr["gates"]
        lines.append(
            f"- Seed {sr['seed']}: {'PASS' if sg['passed'] else 'FAIL'} "
            f"(leak={sg['leakage_passed']}, id={sg['identity_ok']}, recon={sg['recon_ok']}, "
            f"oracle={sg['oracle_perfect']}, misses>=20={sg['min_misses_ok']}, "
            f"ang>=75%={sg['angular_share_ge_75']}, rescued<=25%={sg['rescued_frac_le_25']})"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="J181 angular error diagnosis experiment")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write angle-error.json and angle-error.md",
    )
    args = parser.parse_args(argv)

    seed_records = [run_seed(seed) for seed in SEEDS]
    payload: dict[str, Any] = {
        "experiment": "J181-angle-error",
        "config": protocol_config(),
        "seeds": seed_records,
    }
    summary = summarize_and_gate(payload)
    payload["summary"] = summary

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "angle-error.json"
    out_md = out_dir / "angle-error.md"
    out_json.write_text(json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n")
    out_md.write_text(render_markdown(payload, summary))

    print(f"overall_pass={summary['overall_pass']} label={summary['label']}")
    for sr in summary["per_seed"]:
        m = sr["methods"]
        p = sr["paired_unit_vs_feedback"]
        ang = sr["errors"]["missed_true"]["angular_share"]
        print(
            f"seed={sr['seed']} fb={m['feedback']['exact']}/{m['feedback']['total']} "
            f"unit={m['unit_radius']['exact']}/{m['unit_radius']['total']} "
            f"misses={p['original_misses']} rescued={p['rescued']} regressed={p['regressed']} "
            f"missed_ang={100*ang:.2f}% pass={sr['gates']['passed']}"
        )


if __name__ == "__main__":
    main()

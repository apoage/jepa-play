"""J179: Offline counterfactual branch choice over 16-step rollouts.

Reuses J171 trainer unchanged on fresh seeds (181, 182, 183) with J178/J177
training-only SVD 99.99% native float64 feedback projection. For each of 128
independent uniform angle starts per seed, four alternative launches are formed
by adding (+0.25,0), (-0.25,0), (0,+0.25), (0,-0.25) radians and simulated for
16 steps. Candidate order and goal query order are independently shuffled per
start (512 queries, 128 grouped starts per seed).

Usage:
    XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 orch-res run gpu -- \\
        .venv/bin/python -m experiments.branch_choice [--output-dir notes/results]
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

from experiments import dense_roundtrip as j177
from experiments import latent_time as j171
from experiments import observed_span as j175
from experiments import stable_span as j178
from jepa_play import core

SEEDS = (181, 182, 183)
STATE_DIM = j171.STATE_DIM
HORIZON = 16
N_STARTS = 128
N_BRANCHES = 4
N_QUERIES = N_STARTS * N_BRANCHES  # 512
LAUNCH_DELTA = 0.25
LAUNCH_OFFSETS = (
    (LAUNCH_DELTA, 0.0),
    (-LAUNCH_DELTA, 0.0),
    (0.0, LAUNCH_DELTA),
    (0.0, -LAUNCH_DELTA),
)

ENERGY_THRESHOLD = j175.ENERGY_THRESHOLD
IDENTITY_TOL = j175.IDENTITY_TOL
MIN_ACC = 0.80
MIN_MARGIN = 0.15
MIN_FEEDBACK_GAIN_VS_SCORE = 0.02

ARMS = ("feedback", "score_only", "free", "affine_ridge", "nearest_launch")
ALL_METHODS = ARMS + ("oracle",)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = ROOT / "notes" / "results"


def select_branch(sq_dists: np.ndarray) -> np.ndarray:
    """Return 0-indexed argmin along axis=-1, or -1 for any exact tie at the minimum."""
    arr = np.asarray(sq_dists, dtype=np.float64)
    mins = np.min(arr, axis=-1, keepdims=True)
    is_min = arr == mins
    counts = np.sum(is_min, axis=-1)
    idx = np.argmax(is_min, axis=-1)
    return np.where(counts == 1, idx, -1)


def score_candidates(candidates: np.ndarray, goals: np.ndarray) -> np.ndarray:
    """Compute squared Euclidean distances from each goal to its 4 candidate vectors.

    candidates: (N, 4, D), goals: (N, D) -> returns (N, 4).
    """
    c64 = np.asarray(candidates, dtype=np.float64)
    g64 = np.asarray(goals, dtype=np.float64)
    return np.sum((c64 - g64[:, None, :]) ** 2, axis=-1)


def make_branch_dataset(seed: int, q_world: np.ndarray) -> dict[str, np.ndarray]:
    """Build 128 independent starts x 4 shuffled launches rolled out 16 steps."""
    rng = np.random.default_rng(seed * 1000 + 8)
    two_pi = 2.0 * np.pi
    base_x = rng.uniform(0.0, two_pi, size=N_STARTS)
    base_y = rng.uniform(0.0, two_pi, size=N_STARTS)

    # Create 4 alternative launches per start
    offsets = np.asarray(LAUNCH_OFFSETS, dtype=np.float64)  # (4, 2)
    x0 = np.mod(base_x[:, None] + offsets[None, :, 0], two_pi)  # (128, 4)
    y0 = np.mod(base_y[:, None] + offsets[None, :, 1], two_pi)  # (128, 4)

    # Independently shuffle candidate order per start
    for i in range(N_STARTS):
        perm = rng.permutation(N_BRANCHES)
        x0[i] = x0[i, perm]
        y0[i] = y0[i, perm]

    # Simulate 16 J171 steps from each launch
    xs, ys = j171.rollout_angles(x0.reshape(-1), y0.reshape(-1), HORIZON)
    traj = np.stack(
        [j171.project_angles(xs[:, t], ys[:, t], q_world) for t in range(HORIZON + 1)],
        axis=1,
    )  # (512, 17, 64)
    branch_traj = traj.reshape(N_STARTS, N_BRANCHES, HORIZON + 1, STATE_DIM)

    # Evaluate all 4 exact terminal states as goals per start in independently shuffled order
    start_ids = np.empty(N_QUERIES, dtype=np.int32)
    correct_slots = np.empty(N_QUERIES, dtype=np.int32)
    pos = 0
    for i in range(N_STARTS):
        goal_order = rng.permutation(N_BRANCHES)
        for slot in goal_order:
            start_ids[pos] = i
            correct_slots[pos] = int(slot)
            pos += 1

    return {
        "branch_traj": branch_traj,  # (128, 4, 17, 64)
        "branch_z0": branch_traj[:, :, 0, :],  # (128, 4, 64)
        "branch_terminals": branch_traj[:, :, HORIZON, :],  # (128, 4, 64)
        "start_ids": start_ids,  # (512,)
        "correct_slots": correct_slots,  # (512,)
    }


def run_seed(seed: int) -> dict[str, Any]:
    """Train one fresh J171 seed and evaluate all paired branch-choice arms."""
    fit = j171.train_seed(seed, return_fit=True)
    trained_model: core.Core = fit["model"]
    losses = fit["losses"]
    trainable_param_count = int(fit["count"])
    q_world = fit["basis"]

    # Reconstruct exact 4096 training one-step pairs
    train_rng = np.random.default_rng(seed * 1000 + 2)
    tr_x0 = train_rng.uniform(0.0, 2.0 * np.pi, size=j171.TRAIN_STARTS)
    tr_y0 = train_rng.uniform(0.0, 2.0 * np.pi, size=j171.TRAIN_STARTS)
    tr_x1, tr_y1 = j171.step_angles(tr_x0, tr_y0)
    tr_z0 = j171.project_angles(tr_x0, tr_y0, q_world)
    tr_z1 = j171.project_angles(tr_x1, tr_y1, q_world)

    # Build branch dataset (independent from J171 test split)
    ds = make_branch_dataset(seed, q_world)
    branch_traj = ds["branch_traj"]  # (128, 4, 17, 64)
    branch_z0 = ds["branch_z0"]  # (128, 4, 64)
    branch_terminals = ds["branch_terminals"]  # (128, 4, 64)
    start_ids = ds["start_ids"]  # (512,)
    correct_slots = ds["correct_slots"]  # (512,)

    # Split check: train (z0, z1) vs entire branch trajectories (all 512 x 17 states)
    leakage = j171.check_disjoint_leakage(
        tr_z0, tr_z1, branch_traj.reshape(-1, HORIZON + 1, STATE_DIM), j171.LEAK_TOL
    )

    # Fit training-only SVD 99.99% basis and dense native QR identity control
    basis_obs, fitted_rank, explained_energy = j175.fit_observed_span(tr_z0, ENERGY_THRESHOLD)
    dense_rand_f64 = j178.make_dense_ortho_f64(seed, STATE_DIM)

    # Predict all 512 branches once before seeing goals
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
        free_term_j = jnp.asarray(free_traj[:, HORIZON - 1, :], dtype=jnp.float32)
        score_only_term = np.asarray(j177.project_roundtrip_f64(free_term_j, j_basis_obs))

    if not np.all(np.isfinite(dense_rand_traj)):
        raise ValueError(f"seed {seed}: nonfinite dense QR identity control predictions")

    dense_rand_max_delta = float(
        np.max(np.abs(dense_rand_traj.astype(np.float64) - free_traj.astype(np.float64)))
    )
    identity_passed = bool(dense_rand_max_delta <= IDENTITY_TOL)

    # Affine ridge iterated 16 steps
    w_ridge, b_ridge = j171.fit_affine_ridge(tr_z0, tr_z1, j171.RIDGE_ALPHA)
    ridge_traj = j171.rollout_affine(flat_z0, w_ridge, b_ridge, HORIZON)

    arm_terminals = {
        "feedback": feedback_traj[:, HORIZON - 1, :].reshape(N_STARTS, N_BRANCHES, STATE_DIM),
        "score_only": score_only_term.reshape(N_STARTS, N_BRANCHES, STATE_DIM),
        "free": free_traj[:, HORIZON - 1, :].reshape(N_STARTS, N_BRANCHES, STATE_DIM),
        "affine_ridge": ridge_traj[:, HORIZON - 1, :].reshape(N_STARTS, N_BRANCHES, STATE_DIM),
        "nearest_launch": branch_z0,
        "oracle": branch_terminals,
    }

    # Build goals array (512, 64) after all predictions are complete
    goals = branch_terminals[start_ids, correct_slots, :]

    sq_dists: dict[str, list[list[float]]] = {}
    for name, terms in arm_terminals.items():
        if not np.all(np.isfinite(terms)):
            raise ValueError(f"seed {seed}: nonfinite terminal predictions in arm {name}")
        cand_for_query = terms[start_ids]  # (512, 4, 64)
        d = score_candidates(cand_for_query, goals)  # (512, 4)
        if not np.all(np.isfinite(d)) or np.any(d < 0.0):
            raise ValueError(f"seed {seed}: nonfinite or negative distances in arm {name}")
        sq_dists[name] = [[round(float(v), 8) for v in row] for row in d]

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
        "start_ids": [int(v) for v in start_ids],
        "correct_slots": [int(v) for v in correct_slots],
        "sq_dists": sq_dists,
    }


def _is_finite_number(val: Any) -> bool:
    return type(val) in (int, float) and math.isfinite(val)


def validate_payload(payload: dict[str, Any]) -> None:
    """Fail closed on missing seeds, arms, unbalanced groups, nonfinite or negative distances."""
    if not isinstance(payload, dict) or not isinstance(payload.get("seeds"), list):
        raise ValueError("payload must contain a list of seeds")
    seeds = payload["seeds"]
    if tuple(s.get("seed") for s in seeds) != SEEDS:
        raise ValueError(f"expected seeds {SEEDS}, got {tuple(s.get('seed') for s in seeds)}")
    seen_seeds: set[int] = set()
    for s in seeds:
        seed = s.get("seed")
        if type(seed) is not int or seed in seen_seeds:
            raise ValueError(f"invalid or duplicate seed: {seed!r}")
        seen_seeds.add(seed)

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

        # Verify balanced groups: each start 0..127 has slots {0, 1, 2, 3} exactly once
        groups: dict[int, list[int]] = {i: [] for i in range(N_STARTS)}
        for sid, slot in zip(start_ids, correct_slots):
            groups[sid].append(slot)
        for sid, slots in groups.items():
            if sorted(slots) != [0, 1, 2, 3]:
                raise ValueError(f"seed {seed}: unbalanced group for start {sid}: {slots}")

        sq_dists = s.get("sq_dists")
        if not isinstance(sq_dists, dict) or set(sq_dists.keys()) != set(ALL_METHODS):
            raise ValueError(f"seed {seed}: missing or extra arms in sq_dists")
        for name in ALL_METHODS:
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


def summarize_seed_replay(seed_rec: dict[str, Any]) -> dict[str, Any]:
    """Compute per-seed metrics, grouped all-4-right counts, paired W/L, and gates."""
    start_ids = np.asarray(seed_rec["start_ids"], dtype=np.int32)
    correct_slots = np.asarray(seed_rec["correct_slots"], dtype=np.int32)
    always_first_exact = int(np.sum(correct_slots == 0))

    correct_by_arm: dict[str, np.ndarray] = {}
    arm_stats: dict[str, Any] = {}
    for name in ALL_METHODS:
        d = np.asarray(seed_rec["sq_dists"][name], dtype=np.float64)
        pred = select_branch(d)
        ok = pred == correct_slots
        correct_by_arm[name] = ok

        all4 = 0
        for sid in range(N_STARTS):
            if np.all(ok[start_ids == sid]):
                all4 += 1

        arm_stats[name] = {
            "exact": int(np.sum(ok)),
            "total": int(N_QUERIES),
            "acc": float(np.mean(ok)),
            "ties": int(np.sum(pred == -1)),
            "starts_all_four": int(all4),
            "starts_total": int(N_STARTS),
        }

    paired: dict[str, Any] = {}
    for a, b in (
        ("feedback", "affine_ridge"),
        ("feedback", "nearest_launch"),
        ("feedback", "free"),
        ("feedback", "score_only"),
        ("score_only", "free"),
    ):
        ca, cb = correct_by_arm[a], correct_by_arm[b]
        paired[f"{a}_vs_{b}"] = {
            "wins": int(np.sum(ca & ~cb)),
            "losses": int(np.sum(~ca & cb)),
        }

    fb = arm_stats["feedback"]
    aff = arm_stats["affine_ridge"]
    nr = arm_stats["nearest_launch"]
    ora = arm_stats["oracle"]
    idc = seed_rec["identity_check"]

    gates = {
        "leakage_passed": bool(seed_rec["leakage"]["passed"]),
        "identity_ok": bool(idc["dense_rand_max_abs_state_delta"] <= IDENTITY_TOL),
        "oracle_perfect": bool(ora["exact"] == ora["total"]),
        "feedback_ge_80": bool(fb["acc"] >= MIN_ACC),
        "feedback_beats_affine_15pp": bool((fb["acc"] - aff["acc"]) >= MIN_MARGIN),
        "feedback_beats_nearest_15pp": bool((fb["acc"] - nr["acc"]) >= MIN_MARGIN),
    }
    gates["passed"] = all(gates.values())

    return {
        "seed": seed_rec["seed"],
        "fitted_rank": seed_rec["fitted_rank"],
        "explained_energy": seed_rec["explained_energy"],
        "predictor_fingerprint": seed_rec["predictor_fingerprint"],
        "always_first_exact": always_first_exact,
        "always_first_total": N_QUERIES,
        "methods": arm_stats,
        "paired": paired,
        "gates": gates,
    }


def summarize_and_gate(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate payload, pool across seeds, and evaluate all J179 gates."""
    validate_payload(payload)
    per_seed = [summarize_seed_replay(s) for s in payload["seeds"]]

    pooled: dict[str, Any] = {}
    for name in ALL_METHODS:
        exact = sum(s["methods"][name]["exact"] for s in per_seed)
        total = sum(s["methods"][name]["total"] for s in per_seed)
        ties = sum(s["methods"][name]["ties"] for s in per_seed)
        all4 = sum(s["methods"][name]["starts_all_four"] for s in per_seed)
        starts_total = sum(s["methods"][name]["starts_total"] for s in per_seed)
        pooled[name] = {
            "exact": exact,
            "total": total,
            "acc": exact / total,
            "ties": ties,
            "starts_all_four": all4,
            "starts_total": starts_total,
        }

    paired_pooled: dict[str, Any] = {}
    for key in (
        "feedback_vs_affine_ridge",
        "feedback_vs_nearest_launch",
        "feedback_vs_free",
        "feedback_vs_score_only",
        "score_only_vs_free",
    ):
        paired_pooled[key] = {
            "wins": sum(s["paired"][key]["wins"] for s in per_seed),
            "losses": sum(s["paired"][key]["losses"] for s in per_seed),
        }

    fps = [s["predictor_fingerprint"] for s in per_seed]
    distinct_fits = len(set(fps)) == len(fps)
    all_seeds_ok = all(s["gates"]["passed"] for s in per_seed)
    fb_vs_score_gain = pooled["feedback"]["acc"] - pooled["score_only"]["acc"]
    fb_adv_this_run = bool(fb_vs_score_gain >= MIN_FEEDBACK_GAIN_VS_SCORE)

    gates = {
        "distinct_fits": distinct_fits,
        "all_seeds_passed": all_seeds_ok,
        "feedback_gain_vs_score_only": fb_vs_score_gain,
        "feedback_gain_vs_score_only_ge_2pp": fb_adv_this_run,
    }
    overall_pass = bool(distinct_fits and all_seeds_ok)
    return {
        "per_seed": per_seed,
        "pooled": pooled,
        "paired_pooled": paired_pooled,
        "always_first_exact": sum(s["always_first_exact"] for s in per_seed),
        "always_first_total": sum(s["always_first_total"] for s in per_seed),
        "gates": gates,
        "overall_pass": overall_pass,
    }


def render_markdown(payload: dict[str, Any], summary: dict[str, Any]) -> str:
    cfg = payload["config"]
    g = summary["gates"]
    lines = [
        "# J179: Offline Counterfactual Branch Choice (16-Step Rollout)",
        "",
        f"**Overall gate (single run):** {'PASS' if summary['overall_pass'] else 'FAIL'}",
        "",
        "## Protocol & Scope",
        "- Fresh seeds `181, 182, 183`; J171 trainer unchanged (`16704` trainable predictor params, `4096` one-step pairs, batch `128`, Adam `0.001`, `2000` steps). J171 test ignored.",
        "- New `default_rng(seed*1000+8)`: `128` independent uniform angle starts, four alternative launches `(+0.25,0), (-0.25,0), (0,+0.25), (0,-0.25)` radians, independently shuffled candidate order per start.",
        "- `16` J171 steps simulated from each launch, rendered with that world's `Q`. All 4 exact terminal states queried as goals in independently shuffled order (`512` queries, `128` grouped starts per seed).",
        "- All branches predicted once before seeing goals; no `Q`, angles, branch IDs, labels, position, or goals in predictor. Scorer receives only 4 candidate vectors and 1 goal, min squared distance, exact ties wrong.",
        "- Primary arm `feedback`: J178 training-only SVD `99.99%` feedback using J177 native float64 protocol. Dense native QR identity control `<= 1e-4` max abs vs `free` across all 16 steps.",
        "- No learned action encoder, multi-action planning, teacher, retrieval, or general reasoning claim.",
        f"- Config: seeds `{cfg['seeds']}`, state `{cfg['state_dim']}`, horizon `{cfg['horizon']}`, starts `{cfg['n_starts']}`, branches `{cfg['n_branches']}`, launch delta `{cfg['launch_delta']}`.",
        "",
        "## Per-Seed Results",
        "",
        "| Seed | Rank | Energy | Dense QR delta | Arm | Exact | Acc | Ties | All-4 Starts |",
        "|---:|---:|---:|---:|:---|---:|---:|---:|---:|",
    ]
    for sr, s_raw in zip(summary["per_seed"], payload["seeds"]):
        idc = s_raw["identity_check"]
        for name in ALL_METHODS:
            m = sr["methods"][name]
            lines.append(
                f"| {sr['seed']} | {sr['fitted_rank']} | {sr['explained_energy']:.6f} | "
                f"{idc['dense_rand_max_abs_state_delta']:.2e} | {name} | "
                f"{m['exact']}/{m['total']} | {100*m['acc']:.2f}% | {m['ties']} | "
                f"{m['starts_all_four']}/{m['starts_total']} |"
            )

    lines.extend([
        "",
        f"Always-first chance (pooled): {summary['always_first_exact']}/{summary['always_first_total']} "
        f"({100*summary['always_first_exact']/summary['always_first_total']:.2f}%)",
        "",
        "## Pooled Results (3 seeds, 1536 queries, 384 starts)",
        "",
        "| Arm | Exact | Acc | Ties | All-4 Starts |",
        "|:---|---:|---:|---:|---:|",
    ])
    for name in ALL_METHODS:
        m = summary["pooled"][name]
        lines.append(
            f"| {name} | {m['exact']}/{m['total']} | {100*m['acc']:.2f}% | "
            f"{m['ties']} | {m['starts_all_four']}/{m['starts_total']} |"
        )

    lines.extend([
        "",
        "## Paired Wins / Losses (Pooled)",
        "",
        "| Comparison | Wins | Losses |",
        "|:---|---:|---:|",
    ])
    for key, p in summary["paired_pooled"].items():
        lines.append(f"| {key} | {p['wins']} | {p['losses']} |")

    lines.extend([
        "",
        "## Gate Summary",
        f"- Distinct fits across seeds: `{g['distinct_fits']}`",
        f"- All seeds passed: `{g['all_seeds_passed']}`",
        f"- Feedback vs score_only pooled gain: `{100*g['feedback_gain_vs_score_only']:+.2f}pp` "
        f"(>= +2pp this run: `{g['feedback_gain_vs_score_only_ge_2pp']}`; requires both runs passing to claim)",
        "",
    ])
    for sr in summary["per_seed"]:
        sg = sr["gates"]
        lines.append(
            f"- Seed {sr['seed']}: {'PASS' if sg['passed'] else 'FAIL'} "
            f"(rank={sr['fitted_rank']}, leak={sg['leakage_passed']}, id={sg['identity_ok']}, "
            f"oracle={sg['oracle_perfect']}, fb>=80%={sg['feedback_ge_80']}, "
            f"+15pp_affine={sg['feedback_beats_affine_15pp']}, +15pp_nearest={sg['feedback_beats_nearest_15pp']})"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="J179 offline counterfactual branch-choice experiment")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write branch-choice.json and branch-choice.md",
    )
    args = parser.parse_args(argv)

    seed_records = [run_seed(seed) for seed in SEEDS]
    payload: dict[str, Any] = {
        "experiment": "J179-branch-choice",
        "config": {
            "seeds": list(SEEDS),
            "state_dim": STATE_DIM,
            "train_starts": j171.TRAIN_STARTS,
            "train_steps": j171.TRAIN_STEPS,
            "batch_size": j171.BATCH_SIZE,
            "learning_rate": j171.LEARNING_RATE,
            "ridge_alpha": j171.RIDGE_ALPHA,
            "n_starts": N_STARTS,
            "n_branches": N_BRANCHES,
            "n_queries": N_QUERIES,
            "horizon": HORIZON,
            "launch_delta": LAUNCH_DELTA,
            "launch_offsets": [list(o) for o in LAUNCH_OFFSETS],
            "leak_tol": j171.LEAK_TOL,
            "energy_threshold": ENERGY_THRESHOLD,
            "identity_tol": IDENTITY_TOL,
            "precision": "HIGHEST",
            "projection_dtype": "float64",
            "predictor_dtype": "float32",
            "dense_rand_qr_offset": 7,
            "branch_rng_offset": 8,
            "min_acc": MIN_ACC,
            "min_margin": MIN_MARGIN,
            "min_feedback_gain_vs_score": MIN_FEEDBACK_GAIN_VS_SCORE,
        },
        "seeds": seed_records,
    }
    summary = summarize_and_gate(payload)
    payload["summary"] = summary

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "branch-choice.json"
    out_md = out_dir / "branch-choice.md"
    out_json.write_text(json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n")
    out_md.write_text(render_markdown(payload, summary))

    g = summary["gates"]
    print(f"overall_pass={summary['overall_pass']}")
    for sr, s_raw in zip(summary["per_seed"], seed_records):
        m = sr["methods"]
        idc = s_raw["identity_check"]
        print(
            f"seed={sr['seed']} rank={sr['fitted_rank']} "
            f"dense={idc['dense_rand_max_abs_state_delta']:.2e} "
            f"fb={m['feedback']['exact']}/{m['feedback']['total']} "
            f"score={m['score_only']['exact']}/{m['score_only']['total']} "
            f"free={m['free']['exact']}/{m['free']['total']} "
            f"affine={m['affine_ridge']['exact']}/{m['affine_ridge']['total']} "
            f"nearest={m['nearest_launch']['exact']}/{m['nearest_launch']['total']} "
            f"oracle={m['oracle']['exact']}/{m['oracle']['total']} "
            f"pass={sr['gates']['passed']}"
        )
    print(f"fb_vs_score_pooled={100*g['feedback_gain_vs_score_only']:+.2f}pp")


if __name__ == "__main__":
    main()

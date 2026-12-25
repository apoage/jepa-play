"""J178: Does a training-only observed-span projection stabilize learned prediction on fresh worlds?

Replicates J175 on fresh seeds (178, 179, 180) using the J177 float64 projection protocol:
  - native float64 bases from SVD/QR
  - HIGHEST precision double projection dots inside local jax.enable_x64(), cast back to float32
  - predictor kept in float32
  - two full-rank identity controls: float64 eye and dense native random QR (seed*1000+7)

Usage:
    XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 orch-res run gpu -- \\
        .venv/bin/python -m experiments.stable_span [--output-dir notes/results]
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
from jepa_play import core

SEEDS = (178, 179, 180)
ARMS = j175.ARMS
ALL_METHODS = j175.ALL_METHODS
HORIZON = j171.HORIZON
STATE_DIM = j171.STATE_DIM
TEST_PER_TIME = j171.TEST_PER_TIME
TEST_TOTAL = j171.TEST_TOTAL

ENERGY_THRESHOLD = j175.ENERGY_THRESHOLD
IDENTITY_TOL = j175.IDENTITY_TOL
MIN_ACC_EARLY = j175.MIN_ACC_EARLY
MIN_ACC_LATE = j175.MIN_ACC_LATE
MIN_GAIN_VS_FREE_LATE = j175.MIN_GAIN_VS_FREE_LATE
MIN_GAIN_VS_RAND_LATE = j175.MIN_GAIN_VS_RAND_LATE
MIN_FEEDBACK_GAIN_VS_SCORE_LATE = 0.02

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = ROOT / "notes" / "results"


def make_dense_ortho_f64(seed: int, state_dim: int = STATE_DIM) -> np.ndarray:
    """Native float64 random orthogonal matrix via QR of Gaussian(seed*1000+7)."""
    rng = np.random.default_rng(seed * 1000 + 7)
    q, _ = np.linalg.qr(rng.standard_normal((state_dim, state_dim)))
    return np.asarray(q, dtype=np.float64)


def run_seed(seed: int) -> dict[str, Any]:
    """Train one fresh J171 seed and evaluate all arms with J177 float64 projection protocol."""
    fit = j171.train_seed(seed, return_fit=True)
    trained_model: core.Core = fit["model"]
    losses = fit["losses"]
    trainable_param_count = int(fit["count"])
    q_world = fit["basis"]
    te_z0 = fit["starts"]
    te_z_future = fit["future"]
    goals = fit["goals"]
    true_times = fit["times"]
    leakage = fit["leakage"]

    # Regenerate exact 4096 training z0 observations using seed*1000+2 and world renderer
    train_rng = np.random.default_rng(seed * 1000 + 2)
    tr_x0 = train_rng.uniform(0.0, 2.0 * np.pi, size=j171.TRAIN_STARTS)
    tr_y0 = train_rng.uniform(0.0, 2.0 * np.pi, size=j171.TRAIN_STARTS)
    tr_z0 = j171.project_angles(tr_x0, tr_y0, q_world)

    # Fit observed span strictly on training z0 observations (no Q, targets, goals, test, labels)
    basis_obs, fitted_rank, explained_energy = j175.fit_observed_span(tr_z0, ENERGY_THRESHOLD)
    basis_rand = j175.make_random_subspace(seed, fitted_rank, STATE_DIM)
    eye_f64 = np.eye(STATE_DIM, dtype=np.float64)
    dense_rand_f64 = make_dense_ortho_f64(seed, STATE_DIM)

    j_te_z0 = jnp.asarray(te_z0, dtype=jnp.float32)
    free_preds = np.asarray(jax.vmap(lambda z: trained_model.think(z, HORIZON))(j_te_z0))
    if not np.all(np.isfinite(free_preds)):
        raise ValueError(f"seed {seed}: nonfinite free rollout predictions")

    with jax.enable_x64():
        j_eye = jnp.asarray(eye_f64, dtype=jnp.float64)
        j_dense_rand = jnp.asarray(dense_rand_f64, dtype=jnp.float64)
        j_basis_obs = jnp.asarray(basis_obs, dtype=jnp.float64)
        j_basis_rand = jnp.asarray(basis_rand, dtype=jnp.float64)

        eye_preds = np.asarray(j177.rollout_proj_step_f64(trained_model, j_te_z0, j_eye, HORIZON))
        dense_rand_preds = np.asarray(
            j177.rollout_proj_step_f64(trained_model, j_te_z0, j_dense_rand, HORIZON)
        )
        score_obs_preds = np.asarray(
            jax.vmap(lambda traj: j177.project_roundtrip_f64(traj, j_basis_obs))(
                jnp.asarray(free_preds, dtype=jnp.float32)
            )
        )
        proj_obs_preds = np.asarray(
            j177.rollout_proj_step_f64(trained_model, j_te_z0, j_basis_obs, HORIZON)
        )
        proj_rand_preds = np.asarray(
            j177.rollout_proj_step_f64(trained_model, j_te_z0, j_basis_rand, HORIZON)
        )

    if not (np.all(np.isfinite(eye_preds)) and np.all(np.isfinite(dense_rand_preds))):
        raise ValueError(f"seed {seed}: nonfinite full-rank control predictions")

    free_f64 = free_preds.astype(np.float64)
    eye_max_delta = float(np.max(np.abs(eye_preds.astype(np.float64) - free_f64)))
    dense_rand_max_delta = float(np.max(np.abs(dense_rand_preds.astype(np.float64) - free_f64)))
    worse_max_delta = max(eye_max_delta, dense_rand_max_delta)
    identity_passed = bool(worse_max_delta <= IDENTITY_TOL)

    arm_preds = {
        "free": free_preds,
        "score_obs": score_obs_preds,
        "proj_obs": proj_obs_preds,
        "proj_rand": proj_rand_preds,
        "oracle": te_z_future,
    }

    goals_f64 = goals.astype(np.float64)
    future_f64 = te_z_future.astype(np.float64)
    sq_dist_curves: dict[str, list[list[float]]] = {}
    step_sq_errors: dict[str, list[list[float]]] = {}
    for name, preds in arm_preds.items():
        p64 = preds.astype(np.float64)
        if not np.all(np.isfinite(p64)):
            raise ValueError(f"seed {seed}: nonfinite predictions in arm {name}")
        dists = np.sum((p64 - goals_f64[:, None, :]) ** 2, axis=-1)
        errs = np.mean((p64 - future_f64) ** 2, axis=-1)
        if not (np.all(np.isfinite(dists)) and np.all(np.isfinite(errs))):
            raise ValueError(f"seed {seed}: nonfinite curves/errors in arm {name}")
        sq_dist_curves[name] = [[round(float(v), 8) for v in row] for row in dists]
        step_sq_errors[name] = [[round(float(v), 8) for v in row] for row in errs]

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
            "eye_max_abs_state_delta": round(eye_max_delta, 10),
            "dense_rand_max_abs_state_delta": round(dense_rand_max_delta, 10),
            "max_abs_state_delta": round(worse_max_delta, 10),
            "tolerance": IDENTITY_TOL,
            "passed": identity_passed,
        },
        "true_times": [int(t) for t in true_times],
        "sq_dist_curves": sq_dist_curves,
        "step_sq_errors": step_sq_errors,
    }


def _is_finite_number(val: Any) -> bool:
    return type(val) in (int, float) and math.isfinite(val)


def validate_payload(payload: dict[str, Any]) -> None:
    """Reject missing, malformed, or nonfinite seed/arm/curve replay data."""
    if not isinstance(payload, dict) or not isinstance(payload.get("seeds"), list):
        raise ValueError("payload must contain a list of seeds")
    seeds = payload["seeds"]
    if len(seeds) != len(SEEDS):
        raise ValueError(f"expected {len(SEEDS)} seeds, got {len(seeds)}")
    if tuple(s.get("seed") for s in seeds) != SEEDS:
        raise ValueError("unexpected seed sequence")
    seen_seeds: set[int] = set()
    for s in seeds:
        seed = s.get("seed")
        if type(seed) is not int or seed in seen_seeds:
            raise ValueError(f"invalid or duplicate seed: {seed!r}")
        seen_seeds.add(seed)
        leak = s.get("leakage", {})
        minima = [leak.get(k) for k in ("min_train_test_linf", "min_test_start_dup_linf",
                                        "min_train_start_dup_linf")]
        if (leak.get("tolerance") != j171.LEAK_TOL
                or not all(_is_finite_number(v) and v >= 0 for v in minima)
                or leak.get("passed") is not (min(minima) >= j171.LEAK_TOL)):
            raise ValueError("inconsistent leakage check")

        idc = s.get("identity_check")
        if not isinstance(idc, dict):
            raise ValueError(f"seed {seed}: missing identity_check")
        for key in ("eye_max_abs_state_delta", "dense_rand_max_abs_state_delta", "max_abs_state_delta", "tolerance"):
            if not _is_finite_number(idc.get(key)) or idc[key] < 0:
                raise ValueError(f"seed {seed}: invalid identity_check.{key}")
        if type(idc.get("passed")) is not bool:
            raise ValueError(f"seed {seed}: identity_check.passed must be bool")

        tt = s.get("true_times")
        if not isinstance(tt, list) or len(tt) != TEST_TOTAL:
            raise ValueError(f"seed {seed}: true_times must have length {TEST_TOTAL}")
        if not all(type(t) is int and 1 <= t <= HORIZON for t in tt):
            raise ValueError(f"seed {seed}: true_times values must be ints in 1..{HORIZON}")

        if any(tt.count(t) != j171.TEST_PER_TIME for t in range(1, HORIZON + 1)):
            raise ValueError("unbalanced times")
        curves = s.get("sq_dist_curves")
        errs = s.get("step_sq_errors")
        if not isinstance(curves, dict) or set(curves.keys()) != set(ALL_METHODS):
            raise ValueError(f"seed {seed}: incomplete sq_dist_curves arms")
        if not isinstance(errs, dict) or set(errs.keys()) != set(ALL_METHODS):
            raise ValueError(f"seed {seed}: incomplete step_sq_errors arms")

        for name in ALL_METHODS:
            c_mat = curves[name]
            e_mat = errs[name]
            if not isinstance(c_mat, list) or len(c_mat) != TEST_TOTAL:
                raise ValueError(f"seed {seed}: bad sq_dist_curves[{name}] row count")
            if not isinstance(e_mat, list) or len(e_mat) != TEST_TOTAL:
                raise ValueError(f"seed {seed}: bad step_sq_errors[{name}] row count")
            for row in c_mat:
                if not isinstance(row, list) or len(row) != HORIZON or not all(_is_finite_number(v) and v >= 0 for v in row):
                    raise ValueError(f"seed {seed}: invalid sq_dist_curves[{name}] row")
            for row in e_mat:
                if not isinstance(row, list) or len(row) != HORIZON or not all(_is_finite_number(v) and v >= 0 for v in row):
                    raise ValueError(f"seed {seed}: invalid step_sq_errors[{name}] row")


def summarize_and_gate(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate payload, pool across seeds, and derive all J178 gates from measurements."""
    validate_payload(payload)
    per_seed = []
    for s in payload["seeds"]:
        sr = j175.summarize_seed_replay(s)
        idc = s["identity_check"]
        derived_id_ok = bool(
            max(idc["eye_max_abs_state_delta"], idc["dense_rand_max_abs_state_delta"]) <= IDENTITY_TOL
        )
        sr["gates"]["identity_ok"] = derived_id_ok
        sr["gates"]["passed"] = all(sr["gates"][k] for k in sr["gates"] if k != "passed")
        per_seed.append(sr)

    pooled_summary = j175.summarize_and_gate({"seeds": payload["seeds"]})
    pooled = pooled_summary["pooled"]
    paired_pooled = pooled_summary["paired_pooled"]

    fps = [s["predictor_fingerprint"] for s in per_seed]
    distinct_fits = len(set(fps)) == len(fps)
    all_seeds_ok = all(s["gates"]["passed"] for s in per_seed)
    free_mse_t8 = pooled["free"]["per_time_mse"][HORIZON - 1]
    proj_mse_t8 = pooled["proj_obs"]["per_time_mse"][HORIZON - 1]
    mse8_halved = bool(proj_mse_t8 <= 0.5 * free_mse_t8)
    tau_free = pooled["free"]["mean_kendall_tau_b"]
    tau_proj = pooled["proj_obs"]["mean_kendall_tau_b"]
    tau_better = bool(tau_proj > tau_free)

    fb_vs_score_late_gain = pooled["proj_obs"]["acc_5_8"] - pooled["score_obs"]["acc_5_8"]
    fb_vs_score_ge_2pp = bool(fb_vs_score_late_gain >= MIN_FEEDBACK_GAIN_VS_SCORE_LATE)

    gates = {
        "distinct_fits": distinct_fits,
        "all_seeds_passed": all_seeds_ok,
        "pooled_step8_mse_le_half_free": mse8_halved,
        "pooled_tau_b_better_than_free": tau_better,
        "proj_obs_step8_mse": proj_mse_t8,
        "free_step8_mse": free_mse_t8,
        "proj_obs_mean_tau_b": tau_proj,
        "free_mean_tau_b": tau_free,
        "feedback_late_gain_vs_score_obs": fb_vs_score_late_gain,
        "feedback_late_gain_vs_score_obs_ge_2pp": fb_vs_score_ge_2pp,
    }
    overall_pass = bool(distinct_fits and all_seeds_ok and mse8_halved and tau_better)
    return {
        "per_seed": per_seed,
        "pooled": pooled,
        "paired_pooled": paired_pooled,
        "gates": gates,
        "overall_pass": overall_pass,
    }


def render_markdown(payload: dict[str, Any], summary: dict[str, Any]) -> str:
    cfg = payload["config"]
    g = summary["gates"]
    fb_label = (
        "MET in this run (>= +2pp pooled late vs score_obs; requires both passing runs to claim)"
        if g["feedback_late_gain_vs_score_obs_ge_2pp"]
        else "NOT met in this run (insufficient evidence for feedback > score_obs)"
    )
    lines = [
        "# J178: Training-Only Observed-Span Projection (Float64 Precision Protocol)",
        "",
        f"**Overall gate (single run):** {'PASS' if summary['overall_pass'] else 'FAIL'}",
        "",
        "## Protocol & Scope",
        "- Fresh seeds `178, 179, 180`; J171 trainer unchanged (`16704` trainable predictor params, `4096` pairs, batch `128`, Adam `0.001`, `2000` steps).",
        "- Uncentered float64 SVD fitted **solely** on the 4096 training `z0` observations; keeps smallest rank accounting for `>= 99.99%` squared singular values. No rank hint, no Q, no targets, no goals, no test data.",
        "- Same frozen predictor object per seed for all arms; `z0` only at rollout; no true Q at prediction.",
        "- J177 precision protocol: native float64 bases, `HIGHEST` double projection dots inside local `jax.enable_x64()`, cast back to `float32` before feedback, predictor in `float32`.",
        "- Full-rank controls: `eye` (float64 identity) and `dense_rand` (native float64 QR of Gaussian `seed*1000+7`). Gate on worse max delta `<= 1e-4`.",
        "- Random rank-matched control uses QR of independent Gaussian `(seed*1000+6)` with feedback.",
        "- No claim of general reasoning, action planning, or layer attribution.",
        f"- Config: seeds `{cfg['seeds']}`, state `{cfg['state_dim']}`, horizon `{cfg['horizon']}`, energy threshold `{cfg['energy_threshold']}`, identity tol `{cfg['identity_tol']}`.",
        "",
        "## Per-Seed Results",
        "",
        "| Seed | Rank | Energy | Eye delta | Dense QR delta | Arm | Exact 1..4 | Exact 5..8 | Exact all | Ties | Step-8 MSE | Mean tau-b |",
        "|---:|---:|---:|---:|---:|:---|---:|---:|---:|---:|---:|---:|",
    ]
    for sr, s_raw in zip(summary["per_seed"], payload["seeds"]):
        idc = s_raw["identity_check"]
        for name in ALL_METHODS:
            m = sr["methods"][name]
            lines.append(
                f"| {sr['seed']} | {sr['fitted_rank']} | {sr['explained_energy']:.6f} | "
                f"{idc['eye_max_abs_state_delta']:.2e} | {idc['dense_rand_max_abs_state_delta']:.2e} | "
                f"{name} | "
                f"{m['exact_1_4']}/{m['total_1_4']} ({100*m['acc_1_4']:.1f}%) | "
                f"{m['exact_5_8']}/{m['total_5_8']} ({100*m['acc_5_8']:.1f}%) | "
                f"{m['exact_all']}/{m['total_all']} ({100*m['acc_all']:.1f}%) | {m['ties']} | "
                f"{m['per_time_mse'][-1]:.6f} | {m['mean_kendall_tau_b']:.4f} |"
            )

    lines.extend([
        "",
        "## Pooled Results (3 seeds, 1536 queries)",
        "",
        "| Arm | Exact 1..4 | Exact 5..8 | Exact all | Step-8 MSE | Mean tau-b |",
        "|:---|---:|---:|---:|---:|---:|",
    ])
    for name in ALL_METHODS:
        m = summary["pooled"][name]
        lines.append(
            f"| {name} | {m['exact_1_4']}/{m['total_1_4']} ({100*m['acc_1_4']:.1f}%) | "
            f"{m['exact_5_8']}/{m['total_5_8']} ({100*m['acc_5_8']:.1f}%) | "
            f"{m['exact_all']}/{m['total_all']} ({100*m['acc_all']:.1f}%) | "
            f"{m['per_time_mse'][-1]:.6f} | {m['mean_kendall_tau_b']:.4f} |"
        )

    lines.extend([
        "",
        "## Pooled Rollout MSE by Time Step",
        "",
        "| Arm | t=1 | t=2 | t=3 | t=4 | t=5 | t=6 | t=7 | t=8 |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for name in ARMS:
        vals = " | ".join(f"{v:.6f}" for v in summary["pooled"][name]["per_time_mse"])
        lines.append(f"| {name} | {vals} |")

    lines.extend([
        "",
        "## Paired Wins / Losses (Pooled)",
        "",
        "| Comparison | All (W/L) | t=1..4 (W/L) | t=5..8 (W/L) |",
        "|:---|:---:|:---:|:---:|",
    ])
    for key in ("proj_obs_vs_free", "proj_obs_vs_score_obs", "proj_obs_vs_proj_rand", "score_obs_vs_free"):
        p = summary["paired_pooled"][key]
        lines.append(
            f"| {key} | {p['all']['wins']}/{p['all']['losses']} | "
            f"{p['t_1_4']['wins']}/{p['t_1_4']['losses']} | "
            f"{p['t_5_8']['wins']}/{p['t_5_8']['losses']} |"
        )

    lines.extend([
        "",
        "## Gate Summary",
        f"- Distinct fits across seeds: `{g['distinct_fits']}`",
        f"- All seeds passed: `{g['all_seeds_passed']}`",
        f"- Pooled step-8 MSE `proj_obs <= 0.5 * free`: `{g['pooled_step8_mse_le_half_free']}` "
        f"(`{g['proj_obs_step8_mse']:.6f}` vs `{g['free_step8_mse']:.6f}`)",
        f"- Pooled mean Kendall tau-b `proj_obs > free`: `{g['pooled_tau_b_better_than_free']}` "
        f"(`{g['proj_obs_mean_tau_b']:.4f}` vs `{g['free_mean_tau_b']:.4f}`)",
        f"- Feedback vs score-only pooled late gain: `{100*g['feedback_late_gain_vs_score_obs']:+.2f}pp` ({fb_label})",
        "",
    ])
    for sr in summary["per_seed"]:
        sg = sr["gates"]
        lines.append(
            f"- Seed {sr['seed']}: {'PASS' if sg['passed'] else 'FAIL'} "
            f"(rank={sr['fitted_rank']}, cov={sg['coverage_disjoint_ok']}, oracle={sg['oracle_perfect']}, "
            f"id={sg['identity_ok']}, early>=95={sg['proj_obs_early_ge_95']}, late>=95={sg['proj_obs_late_ge_95']}, "
            f"+5pp_free={sg['proj_obs_late_gain_free_ge_5pp']}, +15pp_rand={sg['proj_obs_late_gain_rand_ge_15pp']})"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="J178 stable-span projection experiment")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write stable-span.json and stable-span.md",
    )
    args = parser.parse_args(argv)

    seed_records = [run_seed(seed) for seed in SEEDS]
    payload: dict[str, Any] = {
        "experiment": "J178-stable-span",
        "config": {
            "seeds": list(SEEDS),
            "state_dim": STATE_DIM,
            "train_starts": j171.TRAIN_STARTS,
            "train_steps": j171.TRAIN_STEPS,
            "batch_size": j171.BATCH_SIZE,
            "learning_rate": j171.LEARNING_RATE,
            "test_per_time": TEST_PER_TIME,
            "test_total": TEST_TOTAL,
            "horizon": HORIZON,
            "leak_tol": j171.LEAK_TOL,
            "energy_threshold": ENERGY_THRESHOLD,
            "identity_tol": IDENTITY_TOL,
            "precision": "HIGHEST",
            "projection_dtype": "float64",
            "predictor_dtype": "float32",
            "dense_rand_qr_offset": 7,
            "rand_subspace_qr_offset": 6,
            "min_acc_early": MIN_ACC_EARLY,
            "min_acc_late": MIN_ACC_LATE,
            "min_gain_vs_free_late": MIN_GAIN_VS_FREE_LATE,
            "min_gain_vs_rand_late": MIN_GAIN_VS_RAND_LATE,
            "min_feedback_gain_vs_score_late": MIN_FEEDBACK_GAIN_VS_SCORE_LATE,
        },
        "seeds": seed_records,
    }
    summary = summarize_and_gate(payload)
    payload["summary"] = summary

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "stable-span.json"
    out_md = out_dir / "stable-span.md"
    out_json.write_text(json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n")
    out_md.write_text(render_markdown(payload, summary))

    g = summary["gates"]
    print(f"overall_pass={summary['overall_pass']}")
    for sr, s_raw in zip(summary["per_seed"], seed_records):
        f = sr["methods"]["free"]
        po = sr["methods"]["proj_obs"]
        pr = sr["methods"]["proj_rand"]
        so = sr["methods"]["score_obs"]
        idc = s_raw["identity_check"]
        print(
            f"seed={sr['seed']} rank={sr['fitted_rank']} "
            f"eye={idc['eye_max_abs_state_delta']:.2e} dense={idc['dense_rand_max_abs_state_delta']:.2e} "
            f"free={f['exact_1_4']}/{f['exact_5_8']} "
            f"score_obs={so['exact_1_4']}/{so['exact_5_8']} "
            f"proj_obs={po['exact_1_4']}/{po['exact_5_8']} "
            f"proj_rand={pr['exact_1_4']}/{pr['exact_5_8']} "
            f"pass={sr['gates']['passed']}"
        )
    print(
        f"pooled_mse8 proj_obs={g['proj_obs_step8_mse']:.6f} free={g['free_step8_mse']:.6f} "
        f"tau_b proj_obs={g['proj_obs_mean_tau_b']:.4f} free={g['free_mean_tau_b']:.4f} "
        f"fb_vs_score_late={100*g['feedback_late_gain_vs_score_obs']:+.2f}pp"
    )


if __name__ == "__main__":
    main()

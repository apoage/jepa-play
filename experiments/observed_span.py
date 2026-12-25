"""J175: Does a training-only observed-span projection stabilize learned prediction on fresh worlds?

Reuses J171 trainer unchanged on fresh seeds (174, 175, 176), fits an uncentered float64 SVD
basis solely from the 4096 training z0 observations (>= 99.99% squared singular values),
and compares four arms on the same frozen model per seed:
  - free:      unmodified Core.think(z0, 8)
  - score_obs: free predictions projected onto fitted span at scoring only
  - proj_obs:  project each predicted state onto fitted span before reuse and scoring
  - proj_rand: project each predicted state onto a random orthonormal subspace of same rank

Usage:
    XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 orch-res run gpu -- \\
        .venv/bin/python -m experiments.observed_span [--output-dir notes/results]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from experiments import latent_time as j171
from experiments import subspace
from jepa_play import core

SEEDS = (174, 175, 176)
ARMS = ("free", "score_obs", "proj_obs", "proj_rand")
ALL_METHODS = ARMS + ("oracle",)
HORIZON = j171.HORIZON
STATE_DIM = j171.STATE_DIM
TEST_PER_TIME = j171.TEST_PER_TIME
TEST_TOTAL = j171.TEST_TOTAL

ENERGY_THRESHOLD = 0.9999
IDENTITY_TOL = 1e-4
MIN_ACC_EARLY = 0.95
MIN_ACC_LATE = 0.95
MIN_GAIN_VS_FREE_LATE = 0.05
MIN_GAIN_VS_RAND_LATE = 0.15

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = ROOT / "notes" / "results"


def fit_observed_span(z_obs: np.ndarray, energy_threshold: float = ENERGY_THRESHOLD) -> tuple[np.ndarray, int, float]:
    """Fit uncentered float64 SVD on z_obs only; keep smallest rank with >= energy_threshold variance."""
    mat = np.asarray(z_obs, dtype=np.float64)
    if mat.ndim != 2 or not np.all(np.isfinite(mat)):
        raise ValueError("z_obs must be a finite 2D array")
    _, svals, vt = np.linalg.svd(mat, full_matrices=False)
    sq = svals ** 2
    total = float(np.sum(sq))
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("z_obs has zero or nonfinite singular energy")
    cum_share = np.cumsum(sq) / total
    rank = int(np.searchsorted(cum_share, energy_threshold, side="left") + 1)
    rank = min(rank, vt.shape[0])
    basis = vt[:rank].astype(np.float64)
    explained = float(cum_share[rank - 1])
    return basis, rank, explained


def make_random_subspace(seed: int, rank: int, state_dim: int = STATE_DIM) -> np.ndarray:
    """Orthonormal-row random subspace (rank, state_dim) via QR of Gaussian(seed*1000+6)."""
    rng = np.random.default_rng(seed * 1000 + 6)
    mat = rng.standard_normal((state_dim, rank))
    q_col, _ = np.linalg.qr(mat, mode="reduced")
    return q_col.T.astype(np.float64)


def predictor_fingerprint(model: core.Core) -> str:
    """SHA-256 hex digest of the trainable predictor leaves (no weights serialized)."""
    spec = j171.make_predictor_filter_spec(model)
    trainable, _ = eqx.partition(model, spec)
    h = hashlib.sha256()
    for leaf in jax.tree.leaves(trainable):
        if eqx.is_inexact_array(leaf):
            arr = np.ascontiguousarray(np.asarray(leaf, dtype=np.float32))
            h.update(arr.tobytes())
    return h.hexdigest()


def run_seed(seed: int) -> dict[str, Any]:
    """Train one fresh J171 seed and evaluate all arms on the same frozen predictor."""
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
    basis_obs, fitted_rank, explained_energy = fit_observed_span(tr_z0, ENERGY_THRESHOLD)
    basis_rand = make_random_subspace(seed, fitted_rank, STATE_DIM)

    j_te_z0 = jnp.asarray(te_z0)
    free_preds = np.asarray(jax.vmap(lambda z: trained_model.think(z, HORIZON))(j_te_z0))

    # Identity full-rank feedback check vs free
    eye_j = jnp.eye(STATE_DIM, dtype=jnp.float32)
    id_preds = np.asarray(subspace.rollout_proj_step(trained_model, j_te_z0, eye_j, HORIZON))
    if not (np.all(np.isfinite(free_preds)) and np.all(np.isfinite(id_preds))):
        raise ValueError(f"seed {seed}: nonfinite free or identity rollout predictions")
    identity_max_delta = float(np.max(np.abs(id_preds.astype(np.float64) - free_preds.astype(np.float64))))
    identity_passed = bool(identity_max_delta <= IDENTITY_TOL)

    # Rollout arms on the same frozen predictor (z0 only; no true Q at prediction)
    score_obs_preds = subspace.project_subspace_np(free_preds.astype(np.float64), basis_obs).astype(np.float32)
    proj_obs_preds = np.asarray(
        subspace.rollout_proj_step(trained_model, j_te_z0, jnp.asarray(basis_obs, dtype=jnp.float32), HORIZON)
    )
    proj_rand_preds = np.asarray(
        subspace.rollout_proj_step(trained_model, j_te_z0, jnp.asarray(basis_rand, dtype=jnp.float32), HORIZON)
    )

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

    fp = predictor_fingerprint(trained_model)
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
            "max_abs_state_delta": round(identity_max_delta, 10),
            "tolerance": IDENTITY_TOL,
            "passed": identity_passed,
        },
        "true_times": [int(t) for t in true_times],
        "sq_dist_curves": sq_dist_curves,
        "step_sq_errors": step_sq_errors,
    }


def summarize_seed_replay(seed_rec: dict[str, Any]) -> dict[str, Any]:
    """Compute metrics, paired wins/losses, Kendall tau-b, and per-seed gates from replay JSON."""
    true_times = np.asarray(seed_rec["true_times"], dtype=np.int32)
    mask_1_4 = (true_times >= 1) & (true_times <= 4)
    mask_5_8 = (true_times >= 5) & (true_times <= 8)
    coverage_ok = bool(
        len(true_times) == TEST_TOTAL
        and all(int(np.sum(true_times == t)) == TEST_PER_TIME for t in range(1, HORIZON + 1))
        and seed_rec["leakage"]["passed"]
    )

    oracle_curves = np.asarray(seed_rec["sq_dist_curves"]["oracle"], dtype=np.float64)
    correct_by_arm: dict[str, np.ndarray] = {}
    arm_stats: dict[str, Any] = {}

    for name in ALL_METHODS:
        curves = np.asarray(seed_rec["sq_dist_curves"][name], dtype=np.float64)
        errs = np.asarray(seed_rec["step_sq_errors"][name], dtype=np.float64)
        if not (np.all(np.isfinite(curves)) and np.all(np.isfinite(errs))):
            raise ValueError(f"seed {seed_rec['seed']}: nonfinite replay data in {name}")
        pred_t = j171.select_time(curves)
        correct = pred_t == true_times
        correct_by_arm[name] = correct
        arm_stats[name] = {
            "exact_all": int(np.sum(correct)),
            "total_all": int(len(true_times)),
            "acc_all": float(np.mean(correct)),
            "exact_1_4": int(np.sum(correct[mask_1_4])),
            "total_1_4": int(np.sum(mask_1_4)),
            "acc_1_4": float(np.mean(correct[mask_1_4])),
            "exact_5_8": int(np.sum(correct[mask_5_8])),
            "total_5_8": int(np.sum(mask_5_8)),
            "acc_5_8": float(np.mean(correct[mask_5_8])),
            "ties": int(np.sum(pred_t == -1)),
            "per_time_mse": [float(np.mean(errs[:, t])) for t in range(HORIZON)],
            "exact_by_time": [int(np.sum(correct[true_times == t])) for t in range(1, HORIZON + 1)],
            "mean_kendall_tau_b": subspace.mean_kendall_tau_b(curves, oracle_curves),
        }

    paired: dict[str, Any] = {}
    for a, b in (("proj_obs", "free"), ("proj_obs", "score_obs"), ("proj_obs", "proj_rand"), ("score_obs", "free")):
        ca, cb = correct_by_arm[a], correct_by_arm[b]
        paired[f"{a}_vs_{b}"] = {
            "all": {"wins": int(np.sum(ca & ~cb)), "losses": int(np.sum(~ca & cb))},
            "t_1_4": {"wins": int(np.sum(ca[mask_1_4] & ~cb[mask_1_4])), "losses": int(np.sum(~ca[mask_1_4] & cb[mask_1_4]))},
            "t_5_8": {"wins": int(np.sum(ca[mask_5_8] & ~cb[mask_5_8])), "losses": int(np.sum(~ca[mask_5_8] & cb[mask_5_8]))},
        }

    p_obs = arm_stats["proj_obs"]
    p_free = arm_stats["free"]
    p_rand = arm_stats["proj_rand"]
    ora = arm_stats["oracle"]

    gates = {
        "coverage_disjoint_ok": coverage_ok,
        "oracle_perfect": bool(ora["exact_all"] == ora["total_all"]),
        "identity_ok": bool(seed_rec["identity_check"]["passed"]),
        "proj_obs_early_ge_95": bool(p_obs["acc_1_4"] >= MIN_ACC_EARLY),
        "proj_obs_late_ge_95": bool(p_obs["acc_5_8"] >= MIN_ACC_LATE),
        "proj_obs_late_gain_free_ge_5pp": bool((p_obs["acc_5_8"] - p_free["acc_5_8"]) >= MIN_GAIN_VS_FREE_LATE),
        "proj_obs_late_gain_rand_ge_15pp": bool((p_obs["acc_5_8"] - p_rand["acc_5_8"]) >= MIN_GAIN_VS_RAND_LATE),
    }
    gates["passed"] = all(gates.values())

    return {
        "seed": seed_rec["seed"],
        "fitted_rank": seed_rec["fitted_rank"],
        "explained_energy": seed_rec["explained_energy"],
        "predictor_fingerprint": seed_rec["predictor_fingerprint"],
        "methods": arm_stats,
        "paired": paired,
        "gates": gates,
    }


def summarize_and_gate(payload: dict[str, Any]) -> dict[str, Any]:
    """Pool across seeds and evaluate all J175 pass gates."""
    per_seed = [summarize_seed_replay(s) for s in payload["seeds"]]

    pooled: dict[str, Any] = {}
    for name in ALL_METHODS:
        exact_all = sum(s["methods"][name]["exact_all"] for s in per_seed)
        total_all = sum(s["methods"][name]["total_all"] for s in per_seed)
        exact_1_4 = sum(s["methods"][name]["exact_1_4"] for s in per_seed)
        total_1_4 = sum(s["methods"][name]["total_1_4"] for s in per_seed)
        exact_5_8 = sum(s["methods"][name]["exact_5_8"] for s in per_seed)
        total_5_8 = sum(s["methods"][name]["total_5_8"] for s in per_seed)
        pooled[name] = {
            "exact_all": exact_all,
            "total_all": total_all,
            "acc_all": exact_all / total_all,
            "exact_1_4": exact_1_4,
            "total_1_4": total_1_4,
            "acc_1_4": exact_1_4 / total_1_4,
            "exact_5_8": exact_5_8,
            "total_5_8": total_5_8,
            "acc_5_8": exact_5_8 / total_5_8,
            "per_time_mse": [float(np.mean([s["methods"][name]["per_time_mse"][t] for s in per_seed])) for t in range(HORIZON)],
            "mean_kendall_tau_b": float(np.mean([s["methods"][name]["mean_kendall_tau_b"] for s in per_seed])),
        }

    paired_pooled: dict[str, Any] = {}
    for key in ("proj_obs_vs_free", "proj_obs_vs_score_obs", "proj_obs_vs_proj_rand", "score_obs_vs_free"):
        paired_pooled[key] = {
            rng: {
                "wins": sum(s["paired"][key][rng]["wins"] for s in per_seed),
                "losses": sum(s["paired"][key][rng]["losses"] for s in per_seed),
            }
            for rng in ("all", "t_1_4", "t_5_8")
        }

    fps = [s["predictor_fingerprint"] for s in per_seed]
    distinct_fits = len(set(fps)) == len(fps)
    all_seeds_ok = all(s["gates"]["passed"] for s in per_seed)
    free_mse_t8 = pooled["free"]["per_time_mse"][HORIZON - 1]
    proj_mse_t8 = pooled["proj_obs"]["per_time_mse"][HORIZON - 1]
    mse8_halved = bool(proj_mse_t8 <= 0.5 * free_mse_t8)
    tau_free = pooled["free"]["mean_kendall_tau_b"]
    tau_proj = pooled["proj_obs"]["mean_kendall_tau_b"]
    tau_better = bool(tau_proj > tau_free)

    gates = {
        "distinct_fits": distinct_fits,
        "all_seeds_passed": all_seeds_ok,
        "pooled_step8_mse_le_half_free": mse8_halved,
        "pooled_tau_b_better_than_free": tau_better,
        "proj_obs_step8_mse": proj_mse_t8,
        "free_step8_mse": free_mse_t8,
        "proj_obs_mean_tau_b": tau_proj,
        "free_mean_tau_b": tau_free,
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
    lines = [
        "# J175: Training-Only Observed-Span Projection",
        "",
        f"**Overall gate:** {'PASS' if summary['overall_pass'] else 'FAIL'}",
        "",
        "## Protocol & Scope",
        "- Fresh seeds `174, 175, 176`; J171 trainer unchanged (`16704` trainable predictor params, `4096` pairs, batch `128`, Adam `0.001`, `2000` steps).",
        "- Uncentered float64 SVD fitted **solely** on the 4096 training `z0` observations; keeps smallest rank accounting for `>= 99.99%` squared singular values. No rank hint, no Q, no targets, no goals, no test data.",
        "- Same frozen predictor object per seed for all arms; `z0` only at rollout; no true Q at prediction.",
        "- Random control uses QR of independent Gaussian `(seed*1000+6)` with the same fitted rank.",
        "- No claim of general reasoning, action planning, or layer attribution.",
        f"- Config: seeds `{cfg['seeds']}`, state `{cfg['state_dim']}`, horizon `{cfg['horizon']}`, energy threshold `{cfg['energy_threshold']}`.",
        "",
        "## Per-Seed Results",
        "",
        "| Seed | Rank | Energy | ID delta | Arm | Exact 1..4 | Exact 5..8 | Exact all | Ties | Step-8 MSE | Mean tau-b |",
        "|---:|---:|---:|---:|:---|---:|---:|---:|---:|---:|---:|",
    ]
    for sr, s_raw in zip(summary["per_seed"], payload["seeds"]):
        for name in ALL_METHODS:
            m = sr["methods"][name]
            lines.append(
                f"| {sr['seed']} | {sr['fitted_rank']} | {sr['explained_energy']:.6f} | "
                f"{s_raw['identity_check']['max_abs_state_delta']:.2e} | {name} | "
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
    parser = argparse.ArgumentParser(description="J175 observed-span projection experiment")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write observed-span.json and observed-span.md",
    )
    args = parser.parse_args(argv)

    seed_records = [run_seed(seed) for seed in SEEDS]
    payload: dict[str, Any] = {
        "experiment": "J175-observed-span",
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
        },
        "seeds": seed_records,
    }
    summary = summarize_and_gate(payload)
    payload["summary"] = summary

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "observed-span.json"
    out_md = out_dir / "observed-span.md"
    out_json.write_text(json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n")
    out_md.write_text(render_markdown(payload, summary))

    print(f"overall_pass={summary['overall_pass']}")
    for sr in summary["per_seed"]:
        f = sr["methods"]["free"]
        po = sr["methods"]["proj_obs"]
        pr = sr["methods"]["proj_rand"]
        so = sr["methods"]["score_obs"]
        print(
            f"seed={sr['seed']} rank={sr['fitted_rank']} "
            f"free={f['exact_1_4']}/{f['exact_5_8']} "
            f"score_obs={so['exact_1_4']}/{so['exact_5_8']} "
            f"proj_obs={po['exact_1_4']}/{po['exact_5_8']} "
            f"proj_rand={pr['exact_1_4']}/{pr['exact_5_8']} "
            f"pass={sr['gates']['passed']}"
        )


if __name__ == "__main__":
    main()

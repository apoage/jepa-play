"""J174: Separate distance penalties from recurrent drift via privileged subspace projection.

Reproduces J171 training exactly for seeds 171..173, verifies parity against
notes/results/latent-time.json, and compares three arms on the same frozen weights:
  - free_64d:     unchanged Core.think(z0, 8)
  - score_4d:     same predictions projected to the 4D simulator subspace at scoring only
  - proj_4d_step: project each predicted state to the 4D subspace before reuse and scoring

Usage:
    XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 orch-res run gpu -- \\
        .venv/bin/python -m experiments.subspace
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from experiments import latent_time as j171
from jepa_play import core

SEEDS = j171.SEEDS
ARMS = ("free_64d", "score_4d", "proj_4d_step")
ALL_METHODS = ARMS + ("oracle",)
HORIZON = j171.HORIZON
STATE_DIM = j171.STATE_DIM
TEST_TOTAL = j171.TEST_TOTAL

ROOT = Path(__file__).resolve().parent.parent
J171_JSON = ROOT / "notes" / "results" / "latent-time.json"
OUT_JSON = ROOT / ".data" / "j174" / "subspace.json"
OUT_MD = ROOT / ".data" / "j174" / "subspace.md"

# Fixed J172/J174 gates
SCORE_LATE_MIN_POOLED = 734  # / 768
SCORE_LATE_MIN_S171 = 231    # / 256
OUTSIDE_SHARE_MIN = 0.50     # > 50% of step-8 MSE
ORTHO_TOL = 1e-4


def project_subspace_np(v: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Orthogonal projection P(v) = (v @ Q.T) @ Q with orthonormal-row basis Q (4, D)."""
    q32 = q.astype(np.float32) if v.dtype == np.float32 else q
    return (v @ q32.T) @ q32


def rollout_proj_step(model: core.Core, z0_batch: jax.Array, q_basis: jax.Array, horizon: int = HORIZON) -> jax.Array:
    """Roll out Core predictor, projecting each predicted state onto span(Q) before reuse."""
    def one(z0):
        def step(s, _):
            s = s + model.step_down(jax.nn.gelu(model.step_up(model.step_norm(s))))
            s = (s @ q_basis.T) @ q_basis
            return s, s
        return jax.lax.scan(step, z0, None, length=horizon)[1]
    return jax.vmap(one)(z0_batch)


def kendall_tau_b_1d(x: np.ndarray, y: np.ndarray) -> float:
    """Exact Kendall tau-b for two 1D arrays (ties handled)."""
    n = len(x)
    concordant = 0
    discordant = 0
    ties_x = 0
    ties_y = 0
    for i in range(n - 1):
        dx = x[i + 1 :] - x[i]
        dy = y[i + 1 :] - y[i]
        sx = np.sign(dx)
        sy = np.sign(dy)
        prod = sx * sy
        concordant += int(np.sum(prod > 0))
        discordant += int(np.sum(prod < 0))
        ties_x += int(np.sum(sx == 0))
        ties_y += int(np.sum(sy == 0))
    n0 = n * (n - 1) // 2
    denom_x = n0 - ties_x
    denom_y = n0 - ties_y
    if denom_x <= 0 or denom_y <= 0:
        return 0.0
    return float((concordant - discordant) / np.sqrt(float(denom_x) * float(denom_y)))


def mean_kendall_tau_b(curves: np.ndarray, oracle_curves: np.ndarray) -> float:
    """Mean per-query Kendall tau-b comparing arm distance order to oracle distance order."""
    return float(np.mean([kendall_tau_b_1d(curves[i], oracle_curves[i]) for i in range(len(curves))]))


def run_seed(seed: int, j171_seed_rec: dict[str, Any]) -> dict[str, Any]:
    """Reproduce J171 seed exactly, verify parity, then score all arms on frozen weights."""
    fit = j171.train_seed(seed, return_fit=True)
    trained_model, losses, trainable_param_count = fit["model"], fit["losses"], fit["count"]
    q, te_z0, te_z_future = fit["basis"], fit["starts"], fit["future"]
    goals, true_times, leakage = fit["goals"], fit["times"], fit["leakage"]

    # Predict from z0 only (frozen weights)
    j_te_z0 = jnp.asarray(te_z0)
    free_preds = np.asarray(jax.vmap(lambda z: trained_model.think(z, HORIZON))(j_te_z0))

    # Parity checks against J171 saved replay BEFORE scoring diagnostic arms
    j171_true = np.asarray(j171_seed_rec["true_times"], dtype=np.int32)
    j171_core_curves = np.asarray(j171_seed_rec["sq_dist_curves"]["core"], dtype=np.float64)
    j171_oracle_curves = np.asarray(j171_seed_rec["sq_dist_curves"]["oracle"], dtype=np.float64)

    free_dists_f64 = np.sum((free_preds.astype(np.float64) - goals[:, None, :].astype(np.float64)) ** 2, axis=-1)
    oracle_dists_f64 = np.sum((te_z_future.astype(np.float64) - goals[:, None, :].astype(np.float64)) ** 2, axis=-1)

    free_decisions = j171.select_time(free_dists_f64)
    j171_decisions = j171.select_time(j171_core_curves)
    oracle_decisions = j171.select_time(oracle_dists_f64)
    j171_oracle_decisions = j171.select_time(j171_oracle_curves)

    true_times_match = bool(np.array_equal(true_times, j171_true))
    param_count_match = bool(trainable_param_count == j171_seed_rec["trainable_param_count"])
    decisions_match = bool(np.array_equal(free_decisions, j171_decisions))
    oracle_match = bool(np.array_equal(oracle_decisions, j171_oracle_decisions) and np.all(oracle_decisions == true_times))
    disjoint_match = bool(leakage["passed"] and j171_seed_rec["leakage"]["passed"])
    max_curve_abs_diff = float(np.max(np.abs(free_dists_f64 - j171_core_curves)))

    parity = {
        "true_times_match": true_times_match,
        "param_count_match": param_count_match,
        "decisions_match": decisions_match,
        "oracle_match": oracle_match,
        "disjoint_match": disjoint_match,
        "max_curve_abs_diff": round(max_curve_abs_diff, 10),
        "free_exact_all": int(np.sum(free_decisions == true_times)),
        "j171_exact_all": int(np.sum(j171_decisions == j171_true)),
        "passed": bool(true_times_match and param_count_match and decisions_match and oracle_match and disjoint_match),
    }

    if not parity["passed"]:
        return {
            "seed": seed,
            "trainable_param_count": trainable_param_count,
            "leakage": leakage,
            "parity": parity,
            "true_times": [int(t) for t in true_times],
        }

    # Score all arms on the same frozen weights (z0 only; Q is privileged fixed simulator basis)
    score_preds = project_subspace_np(free_preds.astype(np.float64), q).astype(np.float32)
    q_j = jnp.asarray(q, dtype=jnp.float32)
    proj_preds = np.asarray(rollout_proj_step(trained_model, j_te_z0, q_j, HORIZON))

    # Outside-subspace component of free_64d: (I - P) v
    free_f64 = free_preds.astype(np.float64)
    free_in_f64 = project_subspace_np(free_f64, q)
    free_out_f64 = free_f64 - free_in_f64
    outside_sq_dist = np.sum(free_out_f64 ** 2, axis=-1)       # (512, 8)
    outside_mse = np.mean(free_out_f64 ** 2, axis=-1)          # (512, 8)

    # Verify orthogonal decomposition: free = in + out
    goals_f64 = goals.astype(np.float64)
    future_f64 = te_z_future.astype(np.float64)
    score_dists_f64 = np.sum((free_in_f64 - goals_f64[:, None, :]) ** 2, axis=-1)
    score_mse_f64 = np.mean((free_in_f64 - future_f64) ** 2, axis=-1)
    free_mse_f64 = np.mean((free_f64 - future_f64) ** 2, axis=-1)

    max_dist_ortho_err = float(np.max(np.abs(free_dists_f64 - (score_dists_f64 + outside_sq_dist))))
    max_mse_ortho_err = float(np.max(np.abs(free_mse_f64 - (score_mse_f64 + outside_mse))))

    arm_preds = {
        "free_64d": free_preds,
        "score_4d": score_preds,
        "proj_4d_step": proj_preds,
        "oracle": te_z_future,
    }
    sq_dist_curves: dict[str, list[list[float]]] = {}
    step_sq_errors: dict[str, list[list[float]]] = {}
    for name, preds in arm_preds.items():
        p64 = preds.astype(np.float64)
        dists = np.sum((p64 - goals_f64[:, None, :]) ** 2, axis=-1)
        errs = np.mean((p64 - future_f64) ** 2, axis=-1)
        sq_dist_curves[name] = [[round(float(v), 8) for v in row] for row in dists]
        step_sq_errors[name] = [[round(float(v), 8) for v in row] for row in errs]

    return {
        "seed": seed,
        "trainable_param_count": trainable_param_count,
        "final_train_mse": round(float(losses[-1]), 8),
        "mean_last_50_train_mse": round(float(jnp.mean(losses[-50:])), 8),
        "leakage": leakage,
        "parity": parity,
        "orthogonal_check": {
            "max_goal_dist_err": round(max_dist_ortho_err, 10),
            "max_mse_err": round(max_mse_ortho_err, 10),
            "passed": bool(max_dist_ortho_err <= ORTHO_TOL and max_mse_ortho_err <= ORTHO_TOL),
        },
        "true_times": [int(t) for t in true_times],
        "sq_dist_curves": sq_dist_curves,
        "step_sq_errors": step_sq_errors,
        "free_outside_sq_dist": [[round(float(v), 8) for v in row] for row in outside_sq_dist],
        "free_outside_mse": [[round(float(v), 8) for v in row] for row in outside_mse],
    }


def summarize_seed_replay(seed_rec: dict[str, Any]) -> dict[str, Any]:
    """Compute metrics, paired comparisons, Kendall tau-b, and decomposition checks from replay."""
    true_times = np.asarray(seed_rec["true_times"], dtype=np.int32)
    mask_1_4 = (true_times >= 1) & (true_times <= 4)
    mask_5_8 = (true_times >= 5) & (true_times <= 8)

    oracle_curves = np.asarray(seed_rec["sq_dist_curves"]["oracle"], dtype=np.float64)
    correct_by_arm: dict[str, np.ndarray] = {}
    arm_stats: dict[str, Any] = {}

    for name in ALL_METHODS:
        curves = np.asarray(seed_rec["sq_dist_curves"][name], dtype=np.float64)
        errs = np.asarray(seed_rec["step_sq_errors"][name], dtype=np.float64)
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
            "mean_kendall_tau_b": mean_kendall_tau_b(curves, oracle_curves),
        }

    out_mse = np.asarray(seed_rec["free_outside_mse"], dtype=np.float64)
    free_mse = np.asarray(seed_rec["step_sq_errors"]["free_64d"], dtype=np.float64)
    per_time_out_mse = [float(np.mean(out_mse[:, t])) for t in range(HORIZON)]
    per_time_out_share = [
        float(np.mean(out_mse[:, t]) / np.mean(free_mse[:, t])) if np.mean(free_mse[:, t]) > 0 else 0.0
        for t in range(HORIZON)
    ]

    paired: dict[str, Any] = {}
    for a, b in (("score_4d", "free_64d"), ("proj_4d_step", "free_64d"), ("proj_4d_step", "score_4d")):
        ca, cb = correct_by_arm[a], correct_by_arm[b]
        paired[f"{a}_vs_{b}"] = {
            "all": {"wins": int(np.sum(ca & ~cb)), "losses": int(np.sum(~ca & cb))},
            "t_1_4": {"wins": int(np.sum(ca[mask_1_4] & ~cb[mask_1_4])), "losses": int(np.sum(~ca[mask_1_4] & cb[mask_1_4]))},
            "t_5_8": {"wins": int(np.sum(ca[mask_5_8] & ~cb[mask_5_8])), "losses": int(np.sum(~ca[mask_5_8] & cb[mask_5_8]))},
        }

    return {
        "seed": seed_rec["seed"],
        "parity_passed": bool(seed_rec["parity"]["passed"]),
        "ortho_passed": bool(seed_rec["orthogonal_check"]["passed"]),
        "methods": arm_stats,
        "free_outside_per_time_mse": per_time_out_mse,
        "free_outside_per_time_share": per_time_out_share,
        "paired": paired,
    }


def summarize_and_gate(payload: dict[str, Any]) -> dict[str, Any]:
    """Pool across seeds and evaluate the pre-registered J172/J174 gates."""
    per_seed = [summarize_seed_replay(s) for s in payload["seeds"]]
    parity_ok = all(s["parity_passed"] for s in per_seed)
    ortho_ok = all(s["ortho_passed"] for s in per_seed)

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

    pooled_out_mse = [float(np.mean([s["free_outside_per_time_mse"][t] for s in per_seed])) for t in range(HORIZON)]
    pooled_free_mse = pooled["free_64d"]["per_time_mse"]
    pooled_out_share = [
        pooled_out_mse[t] / pooled_free_mse[t] if pooled_free_mse[t] > 0 else 0.0
        for t in range(HORIZON)
    ]

    paired_pooled: dict[str, Any] = {}
    for key in ("score_4d_vs_free_64d", "proj_4d_step_vs_free_64d", "proj_4d_step_vs_score_4d"):
        paired_pooled[key] = {
            rng: {
                "wins": sum(s["paired"][key][rng]["wins"] for s in per_seed),
                "losses": sum(s["paired"][key][rng]["losses"] for s in per_seed),
            }
            for rng in ("all", "t_1_4", "t_5_8")
        }

    s171 = next(s for s in per_seed if s["seed"] == 171)
    score_late_pooled = pooled["score_4d"]["exact_5_8"]
    score_late_s171 = s171["methods"]["score_4d"]["exact_5_8"]
    out_share_t8 = pooled_out_share[HORIZON - 1]

    scoring_effect = bool(
        parity_ok
        and score_late_pooled >= SCORE_LATE_MIN_POOLED
        and score_late_s171 >= SCORE_LATE_MIN_S171
        and out_share_t8 > OUTSIDE_SHARE_MIN
    )

    score_late_errs = pooled["score_4d"]["total_5_8"] - pooled["score_4d"]["exact_5_8"]
    proj_late_errs = pooled["proj_4d_step"]["total_5_8"] - pooled["proj_4d_step"]["exact_5_8"]
    score_mse_t8 = pooled["score_4d"]["per_time_mse"][HORIZON - 1]
    proj_mse_t8 = pooled["proj_4d_step"]["per_time_mse"][HORIZON - 1]

    feedback_effect = bool(
        parity_ok
        and proj_late_errs < score_late_errs
        and proj_late_errs <= 0.5 * score_late_errs
        and proj_mse_t8 <= 0.5 * score_mse_t8
    )

    return {
        "per_seed": per_seed,
        "pooled": pooled,
        "pooled_free_outside_per_time_mse": pooled_out_mse,
        "pooled_free_outside_per_time_share": pooled_out_share,
        "paired_pooled": paired_pooled,
        "gates": {
            "parity_passed": parity_ok,
            "ortho_passed": ortho_ok,
            "scoring_effect": scoring_effect,
            "score_late_pooled": score_late_pooled,
            "score_late_s171": score_late_s171,
            "outside_share_t8": out_share_t8,
            "feedback_effect": feedback_effect,
            "score_4d_late_errors": score_late_errs,
            "proj_4d_step_late_errors": proj_late_errs,
            "score_4d_mse_t8": score_mse_t8,
            "proj_4d_step_mse_t8": proj_mse_t8,
        },
    }


def render_markdown(payload: dict[str, Any], summary: dict[str, Any]) -> str:
    g = summary["gates"]
    lines = [
        "# J174: Separate Distance Penalties from Recurrent Drift",
        "",
        f"**Parity:** {'PASS' if g['parity_passed'] else 'FAIL'} | "
        f"**Orthogonal decomposition:** {'PASS' if g['ortho_passed'] else 'FAIL'} | "
        f"**Scoring effect:** {'YES' if g['scoring_effect'] else 'NO'} | "
        f"**Feedback effect:** {'YES' if g['feedback_effect'] else 'NO'}",
        "",
        "## Scope & Caveats",
        "- Privileged diagnostic on reused J171 synthetic worlds (seeds 171..173, fixed simulator basis `Q`).",
        "- No architecture changes, tuning, retrieval, teacher, or external memory.",
        "- No claim of general reasoning, layer attribution, or deployable method.",
        "",
        "## Reproducibility",
        "",
        "Single run only. See notes/results/subspace.md for the failed repeatability check.",
        "",
        "## Per-Seed Results",
        "",
        "| Seed | Arm | Exact 1..4 | Exact 5..8 | Exact all | Ties | Step-8 MSE | Mean tau-b |",
        "|---:|:---|---:|---:|---:|---:|---:|---:|",
    ]
    for sr in summary["per_seed"]:
        for name in ALL_METHODS:
            m = sr["methods"][name]
            lines.append(
                f"| {sr['seed']} | {name} | {m['exact_1_4']}/{m['total_1_4']} ({100*m['acc_1_4']:.1f}%) | "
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
        "## Pooled Per-Step MSE & Free Outside-Subspace Share",
        "",
        "| Metric | t=1 | t=2 | t=3 | t=4 | t=5 | t=6 | t=7 | t=8 |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for name in ARMS:
        vals = " | ".join(f"{v:.6f}" for v in summary["pooled"][name]["per_time_mse"])
        lines.append(f"| {name} | {vals} |")
    out_vals = " | ".join(f"{v:.6f}" for v in summary["pooled_free_outside_per_time_mse"])
    share_vals = " | ".join(f"{100*v:.1f}%" for v in summary["pooled_free_outside_per_time_share"])
    lines.append(f"| free_outside_mse | {out_vals} |")
    lines.append(f"| free_outside_share | {share_vals} |")

    lines.extend([
        "",
        "## Paired Wins / Losses (Pooled)",
        "",
        "| Comparison | All (W/L) | t=1..4 (W/L) | t=5..8 (W/L) |",
        "|:---|:---:|:---:|:---:|",
    ])
    for key in ("score_4d_vs_free_64d", "proj_4d_step_vs_free_64d", "proj_4d_step_vs_score_4d"):
        p = summary["paired_pooled"][key]
        lines.append(
            f"| {key} | {p['all']['wins']}/{p['all']['losses']} | "
            f"{p['t_1_4']['wins']}/{p['t_1_4']['losses']} | "
            f"{p['t_5_8']['wins']}/{p['t_5_8']['losses']} |"
        )

    lines.extend([
        "",
        "## Gate Evaluation",
        f"- Scoring effect: `{'YES' if g['scoring_effect'] else 'NO'}` "
        f"(score_4d pooled late `{g['score_late_pooled']}/768 >= 734`, "
        f"seed 171 late `{g['score_late_s171']}/256 >= 231`, "
        f"free outside share at t=8 `{100*g['outside_share_t8']:.2f}% > 50%`).",
        f"- Feedback effect: `{'YES' if g['feedback_effect'] else 'NO'}` "
        f"(score_4d late errors `{g['score_4d_late_errors']}` -> proj_4d_step `{g['proj_4d_step_late_errors']}`, "
        f"step-8 MSE `{g['score_4d_mse_t8']:.6f}` -> `{g['proj_4d_step_mse_t8']:.6f}`).",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    j171_payload = json.loads(J171_JSON.read_text())
    j171_by_seed = {s["seed"]: s for s in j171_payload["seeds"]}

    seed_records = []
    all_parity_ok = True
    for seed in SEEDS:
        rec = run_seed(seed, j171_by_seed[seed])
        seed_records.append(rec)
        if not rec["parity"]["passed"]:
            all_parity_ok = False

    payload: dict[str, Any] = {
        "experiment": "J174-subspace",
        "config": {
            "seeds": list(SEEDS),
            "state_dim": STATE_DIM,
            "train_starts": j171.TRAIN_STARTS,
            "train_steps": j171.TRAIN_STEPS,
            "batch_size": j171.BATCH_SIZE,
            "learning_rate": j171.LEARNING_RATE,
            "test_per_time": j171.TEST_PER_TIME,
            "test_total": TEST_TOTAL,
            "horizon": HORIZON,
            "leak_tol": j171.LEAK_TOL,
            "ortho_tol": ORTHO_TOL,
        },
        "parity_passed": all_parity_ok,
        "seeds": seed_records,
    }

    if not all_parity_ok:
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n")
        OUT_MD.write_text("# J174: INVALID RUN (parity failed)\n")
        print("parity_passed=False")
        for rec in seed_records:
            print(f"seed={rec['seed']} parity={rec['parity']}")
        raise SystemExit(1)

    summary = summarize_and_gate(payload)
    payload["summary"] = summary

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n")
    OUT_MD.write_text(render_markdown(payload, summary))

    g = summary["gates"]
    print(f"parity_passed={g['parity_passed']} ortho_passed={g['ortho_passed']}")
    print(f"scoring_effect={g['scoring_effect']} (late={g['score_late_pooled']}/768 s171={g['score_late_s171']}/256 out_share_t8={g['outside_share_t8']:.4f})")
    print(f"feedback_effect={g['feedback_effect']} (errs={g['score_4d_late_errors']}->{g['proj_4d_step_late_errors']} mse8={g['score_4d_mse_t8']:.6f}->{g['proj_4d_step_mse_t8']:.6f})")


if __name__ == "__main__":
    main()

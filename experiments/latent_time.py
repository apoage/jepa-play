"""J171: Train the shared Core.think residual predictor on coupled nonlinear dynamics.

Evaluates whether iterating the trained nonlinear predictor beats linear extrapolation
of its first prediction and repeated affine ridge on unseen trajectories, using exact
nearest-time goal selection.

Usage:
    XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 orch-res run gpu -- \\
        .venv/bin/python -m experiments.latent_time
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from jepa_play import core

SEEDS = (171, 172, 173)
STATE_DIM = 64
TRAIN_STARTS = 4096
TRAIN_STEPS = 2000
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
RIDGE_ALPHA = 1e-4
TEST_PER_TIME = 64
HORIZON = 8
TEST_TOTAL = TEST_PER_TIME * HORIZON  # 512
LEAK_TOL = 1e-6

# Pass gates
MIN_ACC_1_4 = 0.90
MIN_ACC_5_8 = 0.90
MIN_MARGIN_5_8 = 0.15

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "notes" / "results" / "latent-time.json"
OUT_MD = ROOT / "notes" / "results" / "latent-time.md"

METHODS = ("core", "linear_extrap", "affine_ridge", "oracle")


def step_angles(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Simultaneous nonlinear update on [0, 2*pi)^2."""
    two_pi = 2.0 * np.pi
    nx = np.mod(x + 0.65 + 0.35 * np.sin(y), two_pi)
    ny = np.mod(y + 0.45 + 0.30 * np.cos(x), two_pi)
    return nx, ny


def project_angles(x: np.ndarray, y: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Project (x, y) to z = [sin x, cos x, sin y, cos y] @ Q."""
    feats = np.stack([np.sin(x), np.cos(x), np.sin(y), np.cos(y)], axis=-1)
    return (feats @ q).astype(np.float32)


def make_projection(rng: np.random.Generator, state_dim: int = STATE_DIM) -> np.ndarray:
    """Fixed 4 x state_dim matrix with orthonormal rows via QR of Gaussian."""
    mat = rng.standard_normal((state_dim, 4))
    q_col, _ = np.linalg.qr(mat, mode="reduced")
    return q_col.T.astype(np.float64)


def rollout_angles(x0: np.ndarray, y0: np.ndarray, horizon: int = HORIZON) -> tuple[np.ndarray, np.ndarray]:
    """Return arrays of shape (N, horizon + 1) including t=0."""
    xs = [x0]
    ys = [y0]
    cx, cy = x0, y0
    for _ in range(horizon):
        cx, cy = step_angles(cx, cy)
        xs.append(cx)
        ys.append(cy)
    return np.stack(xs, axis=1), np.stack(ys, axis=1)


def select_time(sq_dists: np.ndarray) -> np.ndarray:
    """Return 1-indexed argmin along axis=-1, or -1 for any exact tie at the minimum."""
    mins = np.min(sq_dists, axis=-1, keepdims=True)
    is_min = sq_dists == mins
    counts = np.sum(is_min, axis=-1)
    idx = np.argmax(is_min, axis=-1) + 1
    return np.where(counts == 1, idx, -1)


def fit_affine_ridge(z0: np.ndarray, z1: np.ndarray, alpha: float = RIDGE_ALPHA) -> tuple[np.ndarray, np.ndarray]:
    """Fit z1 ~ z0 @ W + b with ridge penalty alpha on W (normal equations, bias unpenalized)."""
    n, d = z0.shape
    x_aug = np.concatenate([z0.astype(np.float64), np.ones((n, 1), dtype=np.float64)], axis=1)
    reg = np.eye(d + 1, dtype=np.float64) * alpha
    reg[d, d] = 0.0
    theta = np.linalg.solve(x_aug.T @ x_aug + reg, x_aug.T @ z1.astype(np.float64))
    return theta[:d].astype(np.float32), theta[d].astype(np.float32)


def rollout_affine(z0: np.ndarray, w: np.ndarray, b: np.ndarray, horizon: int = HORIZON) -> np.ndarray:
    """Return shape (N, horizon, D) for t=1..horizon."""
    preds = []
    cur = z0
    for _ in range(horizon):
        cur = cur @ w + b
        preds.append(cur)
    return np.stack(preds, axis=1)


def min_pairwise_linf(a: np.ndarray, b: np.ndarray, chunk: int = 512) -> float:
    """Minimum L_inf distance between any row of a and any row of b."""
    best = float("inf")
    for i in range(0, len(a), chunk):
        diff = np.abs(a[i : i + chunk, None, :] - b[None, :, :])
        val = float(np.min(np.max(diff, axis=-1)))
        if val < best:
            best = val
    return best


def check_disjoint_leakage(
    train_z0: np.ndarray,
    train_z1: np.ndarray,
    test_z_traj: np.ndarray,
    tol: float = LEAK_TOL,
) -> dict[str, Any]:
    """Check no overlap at tolerance tol between train (z0, z1) and test trajectories (t=0..8)."""
    train_all = np.concatenate([train_z0, train_z1], axis=0).astype(np.float64)
    test_flat = test_z_traj.reshape(-1, test_z_traj.shape[-1]).astype(np.float64)
    # Check train-test min L_inf distance
    min_train_test = min_pairwise_linf(test_flat, train_all, chunk=512)
    # Check duplicates within test starts (t=0)
    t0 = test_z_traj[:, 0, :].astype(np.float64)
    min_test_dup = float("inf")
    for i in range(len(t0)):
        if i + 1 < len(t0):
            d = np.max(np.abs(t0[i + 1 :] - t0[i]), axis=-1)
            val = float(np.min(d))
            if val < min_test_dup:
                min_test_dup = val
    # Check duplicates within train starts
    tr0 = train_z0.astype(np.float64)
    min_train_dup = float("inf")
    for i in range(0, len(tr0), 512):
        blk = tr0[i : i + 512]
        for j in range(i, len(tr0), 512):
            other = tr0[j : j + 512]
            diff = np.max(np.abs(blk[:, None, :] - other[None, :, :]), axis=-1)
            if i == j:
                np.fill_diagonal(diff, float("inf"))
            val = float(np.min(diff))
            if val < min_train_dup:
                min_train_dup = val
    passed = (min_train_test >= tol) and (min_test_dup >= tol) and (min_train_dup >= tol)
    return {
        "tolerance": tol,
        "min_train_test_linf": round(min_train_test, 10),
        "min_test_start_dup_linf": round(min_test_dup, 10),
        "min_train_start_dup_linf": round(min_train_dup, 10),
        "passed": bool(passed),
    }


def make_predictor_filter_spec(model: core.Core):
    """True only for step_norm, step_up, step_down inexact array leaves."""
    def is_trainable(x):
        return eqx.is_inexact_array(x)

    # Start with all False
    spec = jax.tree.map(lambda _: False, model)
    spec = eqx.tree_at(lambda m: m.step_norm, spec, jax.tree.map(is_trainable, model.step_norm))
    spec = eqx.tree_at(lambda m: m.step_up, spec, jax.tree.map(is_trainable, model.step_up))
    spec = eqx.tree_at(lambda m: m.step_down, spec, jax.tree.map(is_trainable, model.step_down))
    return spec


def count_array_leaves(tree) -> int:
    return int(sum(x.size for x in jax.tree.leaves(tree) if eqx.is_inexact_array(x)))


def train_seed(seed: int, *, return_fit: bool = False) -> dict[str, Any]:
    """Run one seed end-to-end: data, train Core.think, controls, test, replay payload."""
    # Separate RNG streams
    q_rng = np.random.default_rng(seed * 1000 + 1)
    train_rng = np.random.default_rng(seed * 1000 + 2)
    test_rng = np.random.default_rng(seed * 1000 + 3)
    batch_key = jax.random.key(seed * 1000 + 4)
    init_key = jax.random.key(seed * 1000 + 5)

    q = make_projection(q_rng, STATE_DIM)

    # Training data: 4096 independent starts, 1-step targets only
    tr_x0 = train_rng.uniform(0.0, 2.0 * np.pi, size=TRAIN_STARTS)
    tr_y0 = train_rng.uniform(0.0, 2.0 * np.pi, size=TRAIN_STARTS)
    tr_x1, tr_y1 = step_angles(tr_x0, tr_y0)
    tr_z0 = project_angles(tr_x0, tr_y0, q)
    tr_z1 = project_angles(tr_x1, tr_y1, q)

    # Test data: 512 fresh starts, 64 each true arrival time 1..8 shuffled
    te_x0 = test_rng.uniform(0.0, 2.0 * np.pi, size=TEST_TOTAL)
    te_y0 = test_rng.uniform(0.0, 2.0 * np.pi, size=TEST_TOTAL)
    true_times = np.repeat(np.arange(1, HORIZON + 1, dtype=np.int32), TEST_PER_TIME)
    test_rng.shuffle(true_times)

    te_xs, te_ys = rollout_angles(te_x0, te_y0, HORIZON)
    te_z_traj = np.stack([project_angles(te_xs[:, t], te_ys[:, t], q) for t in range(HORIZON + 1)], axis=1)
    te_z0 = te_z_traj[:, 0, :]
    te_z_future = te_z_traj[:, 1:, :]  # (512, 8, 64)
    goals = te_z_future[np.arange(TEST_TOTAL), true_times - 1, :]  # (512, 64)

    leakage = check_disjoint_leakage(tr_z0, tr_z1, te_z_traj, LEAK_TOL)

    # Model: only step_norm, step_up, step_down trainable
    cfg = core.Config(state=STATE_DIM)
    model = core.Core(cfg, init_key)
    filter_spec = make_predictor_filter_spec(model)
    trainable_params, frozen = eqx.partition(model, filter_spec)
    trainable_param_count = count_array_leaves(trainable_params)

    optimizer = optax.adam(LEARNING_RATE)
    opt_state = optimizer.init(trainable_params)

    j_tr_z0 = jnp.asarray(tr_z0)
    j_tr_z1 = jnp.asarray(tr_z1)

    def loss_fn(params, z0_b, z1_b):
        m = eqx.combine(params, frozen)
        pred1 = jax.vmap(lambda z: m.think(z, 1)[0])(z0_b)
        return jnp.mean((pred1 - z1_b) ** 2)

    @jax.jit
    def train_loop(params, opt_state, key):
        def body(carry, step_idx):
            p, s = carry
            k = jax.random.fold_in(key, step_idx)
            idx = jax.random.randint(k, (BATCH_SIZE,), 0, TRAIN_STARTS)
            loss, grads = jax.value_and_grad(loss_fn)(p, j_tr_z0[idx], j_tr_z1[idx])
            updates, s = optimizer.update(grads, s, p)
            p = optax.apply_updates(p, updates)
            return (p, s), loss

        (p, s), losses = jax.lax.scan(body, (params, opt_state), jnp.arange(TRAIN_STEPS))
        return p, s, losses

    trainable_params, _, losses = train_loop(trainable_params, opt_state, batch_key)
    trained_model = eqx.combine(trainable_params, frozen)

    # J174 needs the same in-memory fit before any evaluation. Never serialize weights.
    if return_fit:
        return dict(model=trained_model, losses=losses, count=trainable_param_count,
                    basis=q, starts=te_z0, future=te_z_future, goals=goals,
                    times=true_times, leakage=leakage)

    # Evaluate on test starts from z0 only (no teacher forcing, no goal)
    core_preds = np.asarray(jax.vmap(lambda z: trained_model.think(z, HORIZON))(jnp.asarray(te_z0)))  # (512, 8, 64)
    pred1 = core_preds[:, 0:1, :]
    t_grid = np.arange(1, HORIZON + 1, dtype=np.float32)[None, :, None]
    lin_preds = te_z0[:, None, :] + t_grid * (pred1 - te_z0[:, None, :])

    w_ridge, b_ridge = fit_affine_ridge(tr_z0, tr_z1, RIDGE_ALPHA)
    ridge_preds = rollout_affine(te_z0, w_ridge, b_ridge, HORIZON)

    method_preds = {
        "core": core_preds,
        "linear_extrap": lin_preds,
        "affine_ridge": ridge_preds,
        "oracle": te_z_future,
    }

    sq_dist_curves: dict[str, list[list[float]]] = {}
    step_sq_errors: dict[str, list[list[float]]] = {}
    for name, preds in method_preds.items():
        # Squared Euclidean distance to goal: shape (512, 8)
        dists = np.sum((preds - goals[:, None, :]) ** 2, axis=-1)
        # Per-step squared error vs true future z_t (mean over state dims): shape (512, 8)
        errs = np.mean((preds - te_z_future) ** 2, axis=-1)
        sq_dist_curves[name] = [[round(float(v), 8) for v in row] for row in dists]
        step_sq_errors[name] = [[round(float(v), 8) for v in row] for row in errs]

    return {
        "seed": seed,
        "trainable_param_count": trainable_param_count,
        "final_train_mse": round(float(losses[-1]), 8),
        "mean_last_50_train_mse": round(float(jnp.mean(losses[-50:])), 8),
        "leakage": leakage,
        "true_times": [int(t) for t in true_times],
        "sq_dist_curves": sq_dist_curves,
        "step_sq_errors": step_sq_errors,
    }


def summarize_seed_replay(seed_rec: dict[str, Any]) -> dict[str, Any]:
    """Independently compute predictions, metrics, counts, and paired wins/losses from replay JSON."""
    true_times = np.asarray(seed_rec["true_times"], dtype=np.int32)
    mask_1_4 = (true_times >= 1) & (true_times <= 4)
    mask_5_8 = (true_times >= 5) & (true_times <= 8)

    preds_by_method: dict[str, np.ndarray] = {}
    correct_by_method: dict[str, np.ndarray] = {}
    method_stats: dict[str, Any] = {}

    for name in METHODS:
        curves = np.asarray(seed_rec["sq_dist_curves"][name], dtype=np.float64)
        errs = np.asarray(seed_rec["step_sq_errors"][name], dtype=np.float64)
        pred_t = select_time(curves)
        correct = pred_t == true_times
        preds_by_method[name] = pred_t
        correct_by_method[name] = correct
        method_stats[name] = {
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
            "one_step_test_mse": float(np.mean(errs[:, 0])),
            "per_time_mse": [float(np.mean(errs[:, t])) for t in range(HORIZON)],
            "exact_by_time": [int(np.sum(correct[true_times == t])) for t in range(1, HORIZON + 1)],
        }

    paired: dict[str, Any] = {}
    for ctrl in ("linear_extrap", "affine_ridge"):
        c_ok = correct_by_method["core"]
        x_ok = correct_by_method[ctrl]
        paired[f"core_vs_{ctrl}"] = {
            "all": {"wins": int(np.sum(c_ok & ~x_ok)), "losses": int(np.sum(~c_ok & x_ok))},
            "t_1_4": {
                "wins": int(np.sum(c_ok[mask_1_4] & ~x_ok[mask_1_4])),
                "losses": int(np.sum(~c_ok[mask_1_4] & x_ok[mask_1_4])),
            },
            "t_5_8": {
                "wins": int(np.sum(c_ok[mask_5_8] & ~x_ok[mask_5_8])),
                "losses": int(np.sum(~c_ok[mask_5_8] & x_ok[mask_5_8])),
            },
        }

    core_s = method_stats["core"]
    lin_s = method_stats["linear_extrap"]
    rid_s = method_stats["affine_ridge"]
    ora_s = method_stats["oracle"]

    seed_gates = {
        "leakage_passed": bool(seed_rec["leakage"]["passed"]),
        "oracle_perfect": bool(ora_s["exact_all"] == ora_s["total_all"]),
        "core_1_4_ge_90": bool(core_s["acc_1_4"] >= MIN_ACC_1_4),
        "core_5_8_ge_90": bool(core_s["acc_5_8"] >= MIN_ACC_5_8),
        "core_5_8_beats_linear_15pp": bool((core_s["acc_5_8"] - lin_s["acc_5_8"]) >= MIN_MARGIN_5_8),
        "core_5_8_beats_ridge_15pp": bool((core_s["acc_5_8"] - rid_s["acc_5_8"]) >= MIN_MARGIN_5_8),
    }
    seed_gates["passed"] = all(seed_gates.values())

    return {
        "seed": seed_rec["seed"],
        "methods": method_stats,
        "paired": paired,
        "gates": seed_gates,
    }


def summarize_and_gate(payload: dict[str, Any]) -> dict[str, Any]:
    """Verify structure and compute per-seed + pooled summaries and overall PASS gate."""
    per_seed = [summarize_seed_replay(s) for s in payload["seeds"]]

    pooled: dict[str, Any] = {}
    for name in METHODS:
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
            "one_step_test_mse": float(np.mean([s["methods"][name]["one_step_test_mse"] for s in per_seed])),
            "per_time_mse": [
                float(np.mean([s["methods"][name]["per_time_mse"][t] for s in per_seed])) for t in range(HORIZON)
            ],
        }

    paired_pooled: dict[str, Any] = {}
    for key in ("core_vs_linear_extrap", "core_vs_affine_ridge"):
        paired_pooled[key] = {
            rng: {
                "wins": sum(s["paired"][key][rng]["wins"] for s in per_seed),
                "losses": sum(s["paired"][key][rng]["losses"] for s in per_seed),
            }
            for rng in ("all", "t_1_4", "t_5_8")
        }

    overall_pass = all(s["gates"]["passed"] for s in per_seed)
    return {
        "per_seed": per_seed,
        "pooled": pooled,
        "paired_pooled": paired_pooled,
        "overall_pass": bool(overall_pass),
    }


def render_markdown(payload: dict[str, Any], summary: dict[str, Any]) -> str:
    cfg = payload["config"]
    lines = [
        "# J171: Latent-Time Goal Prediction with Shared `Core.think`",
        "",
        f"**Overall gate:** {'PASS' if summary['overall_pass'] else 'FAIL'}",
        "",
        "## Protocol & Scope",
        "- Offline synthetic prerequisite for planning; no retrieval, teacher, or external memory.",
        "- Goal is constructed as exact future observation `z` at sampled arrival time `t in 1..8`; time is selected by minimizing squared distance over `t=1..8` (exact ties counted wrong).",
        "- No claim of action planning or general reasoning.",
        f"- Trainable leaves: `step_norm`, `step_up`, `step_down` only (`{payload['seeds'][0]['trainable_param_count']}` parameters); all other `Core` leaves frozen outside optimizer.",
        f"- Config: seeds `{cfg['seeds']}`, state `{cfg['state_dim']}`, train starts `{cfg['train_starts']}`, steps `{cfg['train_steps']}`, batch `{cfg['batch_size']}`, Adam LR `{cfg['learning_rate']}`, ridge alpha `{cfg['ridge_alpha']}`, test queries `{cfg['test_total']}` (`{cfg['test_per_time']}` per time `1..8`).",
        "",
        "## Per-Seed Results",
        "",
        "| Seed | Leakage | Method | 1-step MSE | Exact 1..4 | Exact 5..8 | Exact all | Ties |",
        "|---:|:---:|:---|---:|---:|---:|---:|---:|",
    ]
    for sr, s_raw in zip(summary["per_seed"], payload["seeds"]):
        leak = "PASS" if sr["gates"]["leakage_passed"] else "FAIL"
        for name in METHODS:
            m = sr["methods"][name]
            lines.append(
                f"| {sr['seed']} | {leak} | {name} | {m['one_step_test_mse']:.6f} | "
                f"{m['exact_1_4']}/{m['total_1_4']} ({100*m['acc_1_4']:.1f}%) | "
                f"{m['exact_5_8']}/{m['total_5_8']} ({100*m['acc_5_8']:.1f}%) | "
                f"{m['exact_all']}/{m['total_all']} ({100*m['acc_all']:.1f}%) | {m['ties']} |"
            )

    lines.extend([
        "",
        "## Pooled Results (3 seeds, 1536 queries)",
        "",
        "| Method | 1-step MSE | Exact 1..4 | Exact 5..8 | Exact all |",
        "|:---|---:|---:|---:|---:|",
    ])
    for name in METHODS:
        m = summary["pooled"][name]
        lines.append(
            f"| {name} | {m['one_step_test_mse']:.6f} | "
            f"{m['exact_1_4']}/{m['total_1_4']} ({100*m['acc_1_4']:.1f}%) | "
            f"{m['exact_5_8']}/{m['total_5_8']} ({100*m['acc_5_8']:.1f}%) | "
            f"{m['exact_all']}/{m['total_all']} ({100*m['acc_all']:.1f}%) |"
        )

    lines.extend([
        "",
        "## Pooled Rollout MSE by Time Step",
        "",
        "| Method | t=1 | t=2 | t=3 | t=4 | t=5 | t=6 | t=7 | t=8 |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for name in ("core", "linear_extrap", "affine_ridge"):
        vals = " | ".join(f"{v:.6f}" for v in summary["pooled"][name]["per_time_mse"])
        lines.append(f"| {name} | {vals} |")

    lines.extend([
        "",
        "## Paired Wins / Losses (Pooled)",
        "",
        "| Comparison | All (W/L) | t=1..4 (W/L) | t=5..8 (W/L) |",
        "|:---|:---:|:---:|:---:|",
    ])
    for key in ("core_vs_linear_extrap", "core_vs_affine_ridge"):
        p = summary["paired_pooled"][key]
        lines.append(
            f"| {key} | {p['all']['wins']}/{p['all']['losses']} | "
            f"{p['t_1_4']['wins']}/{p['t_1_4']['losses']} | "
            f"{p['t_5_8']['wins']}/{p['t_5_8']['losses']} |"
        )

    lines.append("")
    lines.append("## Seed Gates")
    for sr in summary["per_seed"]:
        g = sr["gates"]
        lines.append(
            f"- Seed {sr['seed']}: {'PASS' if g['passed'] else 'FAIL'} "
            f"(leak={g['leakage_passed']}, oracle={g['oracle_perfect']}, "
            f"1..4={g['core_1_4_ge_90']}, 5..8={g['core_5_8_ge_90']}, "
            f">lin+15pp={g['core_5_8_beats_linear_15pp']}, >ridge+15pp={g['core_5_8_beats_ridge_15pp']})"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    seed_records = []
    for seed in SEEDS:
        rec = train_seed(seed)
        seed_records.append(rec)

    payload: dict[str, Any] = {
        "experiment": "J171-latent-time",
        "config": {
            "seeds": list(SEEDS),
            "state_dim": STATE_DIM,
            "train_starts": TRAIN_STARTS,
            "train_steps": TRAIN_STEPS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "ridge_alpha": RIDGE_ALPHA,
            "test_per_time": TEST_PER_TIME,
            "test_total": TEST_TOTAL,
            "horizon": HORIZON,
            "leak_tol": LEAK_TOL,
        },
        "seeds": seed_records,
    }
    summary = summarize_and_gate(payload)
    payload["summary"] = summary

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n")
    OUT_MD.write_text(render_markdown(payload, summary))
    print(f"overall_pass={summary['overall_pass']}")
    for sr in summary["per_seed"]:
        c = sr["methods"]["core"]
        l = sr["methods"]["linear_extrap"]
        r = sr["methods"]["affine_ridge"]
        o = sr["methods"]["oracle"]
        print(
            f"seed={sr['seed']} core_1_4={c['exact_1_4']}/{c['total_1_4']} "
            f"core_5_8={c['exact_5_8']}/{c['total_5_8']} "
            f"lin_5_8={l['exact_5_8']}/{l['total_5_8']} "
            f"ridge_5_8={r['exact_5_8']}/{r['total_5_8']} "
            f"oracle={o['exact_all']}/{o['total_all']} "
            f"pass={sr['gates']['passed']}"
        )


if __name__ == "__main__":
    main()

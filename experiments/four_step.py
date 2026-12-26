"""J182: Does training through four predictions stabilize unaided time selection?

Compares two predictor training arms on J171's nonlinear world using identical
initialization, data (1024 independent 5-frame sequences = 4096 adjacent transitions),
and batch indices (32 sequences/step, 2000 Adam updates at lr=1e-3):
  - baseline:     predict each next latent from true previous latent (128 single steps)
  - intervention: predict all four future latents from z0 via Core.think(z0, 4)

Both arms roll out once to 12 steps from z0 only without projection, teacher,
retrieval, or goals. Primary task scores nearest squared distance to the true goal
among steps 1..8 (ties wrong). Extrapolation task scores balanced times 9..12 among
all 12 steps (descriptive only).

Usage:
    XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 orch-res run gpu -- \\
        .venv/bin/python -m experiments.four_step [--output-dir notes/results]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments import latent_time as j171
from experiments import observed_span as j175
from jepa_play import core

SEEDS = (187, 188, 189)
STATE_DIM = j171.STATE_DIM
TRAIN_SEQUENCES = 1024
TRAIN_HORIZON = 4
TRAIN_TRANSITIONS = TRAIN_SEQUENCES * TRAIN_HORIZON  # 4096
TRAIN_STEPS = j171.TRAIN_STEPS  # 2000
BATCH_SEQUENCES = 32
LEARNING_RATE = j171.LEARNING_RATE  # 1e-3

TEST_PER_TIME = j171.TEST_PER_TIME  # 64
PRIMARY_HORIZON = j171.HORIZON  # 8
TEST_TOTAL = j171.TEST_TOTAL  # 512

EXTRAP_MIN_TIME = 9
EXTRAP_MAX_TIME = 12
EXTRAP_HORIZON = EXTRAP_MAX_TIME  # 12
EXTRAP_PER_TIME = TEST_TOTAL // (EXTRAP_MAX_TIME - EXTRAP_MIN_TIME + 1)  # 128

LEAK_TOL = j171.LEAK_TOL  # 1e-6

# Pass gates
MIN_ACC_EARLY = 0.90
MIN_ACC_LATE = 0.90
MIN_LATE_GAIN = 0.05
MAX_EARLY_LOSS = 0.01
CEILING_LATE = 0.95

ARMS = ("baseline", "intervention")
ALL_METHODS = ARMS + ("oracle",)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = ROOT / "notes" / "results"


def check_split_disjoint(
    train_z_traj: np.ndarray,
    test_z_traj: np.ndarray,
    tol: float = LEAK_TOL,
) -> dict[str, Any]:
    """Verify all 5 train frames vs all 13 test frames are disjoint at tol, no dup starts."""
    train_flat = train_z_traj.reshape(-1, train_z_traj.shape[-1]).astype(np.float64)
    test_flat = test_z_traj.reshape(-1, test_z_traj.shape[-1]).astype(np.float64)
    min_train_test = j171.min_pairwise_linf(test_flat, train_flat, chunk=512)

    def _min_self_dup(arr: np.ndarray) -> float:
        x = arr.astype(np.float64)
        best = float("inf")
        for i in range(0, len(x), 512):
            blk = x[i : i + 512]
            for j in range(i, len(x), 512):
                other = x[j : j + 512]
                diff = np.max(np.abs(blk[:, None, :] - other[None, :, :]), axis=-1)
                if i == j:
                    np.fill_diagonal(diff, float("inf"))
                val = float(np.min(diff))
                if val < best:
                    best = val
        return best

    min_train_dup = _min_self_dup(train_z_traj[:, 0, :])
    min_test_dup = _min_self_dup(test_z_traj[:, 0, :])
    passed = bool(
        np.isfinite(min_train_test)
        and np.isfinite(min_train_dup)
        and np.isfinite(min_test_dup)
        and min_train_test >= tol
        and min_train_dup >= tol
        and min_test_dup >= tol
    )
    return {
        "tolerance": tol,
        "train_frames": int(train_z_traj.shape[1]),
        "test_frames": int(test_z_traj.shape[1]),
        "min_train_test_linf": round(min_train_test, 10),
        "min_train_start_dup_linf": round(min_train_dup, 10),
        "min_test_start_dup_linf": round(min_test_dup, 10),
        "passed": passed,
    }


def predict_baseline_batch(model: core.Core, z_seq: jax.Array) -> jax.Array:
    """Predict steps 1..4 from true previous states z_seq[:, 0..3].

    z_seq: (batch, 5, state_dim) -> returns (batch, 4, state_dim).
    """
    z_prev = z_seq[:, :-1, :]  # (B, 4, D)
    return jax.vmap(jax.vmap(lambda z: model.think(z, 1)[0]))(z_prev)


def predict_four_step_batch(model: core.Core, z_seq: jax.Array) -> jax.Array:
    """Predict steps 1..4 solely from z_seq[:, 0] via Core.think(z0, 4).

    z_seq: (batch, 5, state_dim) -> returns (batch, 4, state_dim).
    """
    return jax.vmap(lambda z0: model.think(z0, TRAIN_HORIZON))(z_seq[:, 0, :])


def _fit_arm(
    init_trainable,
    frozen,
    j_train_z: jax.Array,
    batch_key: jax.Array,
    arm: str,
    *,
    train_steps: int = TRAIN_STEPS,
    batch_sequences: int = BATCH_SEQUENCES,
    learning_rate: float = LEARNING_RATE,
):
    """Train one arm from init_trainable with fresh Adam on exact batch sequence indices."""
    optimizer = optax.adam(learning_rate)
    opt_state = optimizer.init(init_trainable)
    n_seq = j_train_z.shape[0]

    def loss_fn(params, z_seq_b):
        m = eqx.combine(params, frozen)
        if arm == "baseline":
            preds = predict_baseline_batch(m, z_seq_b)
        elif arm == "intervention":
            preds = predict_four_step_batch(m, z_seq_b)
        else:
            raise ValueError(f"Unknown arm: {arm}")
        targets = z_seq_b[:, 1:, :]
        return jnp.mean((preds - targets) ** 2)

    @jax.jit
    def loop(params, state, key):
        def body(carry, step_idx):
            p, s = carry
            k = jax.random.fold_in(key, step_idx)
            idx = jax.random.randint(k, (batch_sequences,), 0, n_seq)
            loss, grads = jax.value_and_grad(loss_fn)(p, j_train_z[idx])
            updates, s = optimizer.update(grads, s, p)
            p = optax.apply_updates(p, updates)
            return (p, s), loss

        (p, s), losses = jax.lax.scan(body, (params, state), jnp.arange(train_steps))
        return p, s, losses

    final_params, _, losses = loop(init_trainable, opt_state, batch_key)
    trained_model = eqx.combine(final_params, frozen)
    return trained_model, np.asarray(losses, dtype=np.float64)


def run_seed(seed: int) -> dict[str, Any]:
    """Run one seed end-to-end for both baseline and four-step intervention arms."""
    q_rng = np.random.default_rng(seed * 1000 + 1)
    train_rng = np.random.default_rng(seed * 1000 + 2)
    test_rng = np.random.default_rng(seed * 1000 + 3)
    batch_key = jax.random.key(seed * 1000 + 4)
    init_key = jax.random.key(seed * 1000 + 5)
    extrap_rng = np.random.default_rng(seed * 1000 + 9)

    q = j171.make_projection(q_rng, STATE_DIM)

    # Training data: 1024 independent uniform angle starts, steps 0..4 (4096 transitions)
    tr_x0 = train_rng.uniform(0.0, 2.0 * np.pi, size=TRAIN_SEQUENCES)
    tr_y0 = train_rng.uniform(0.0, 2.0 * np.pi, size=TRAIN_SEQUENCES)
    tr_xs, tr_ys = j171.rollout_angles(tr_x0, tr_y0, TRAIN_HORIZON)
    tr_z_traj = np.stack(
        [j171.project_angles(tr_xs[:, t], tr_ys[:, t], q) for t in range(TRAIN_HORIZON + 1)],
        axis=1,
    )  # (1024, 5, 64)

    # Test data: reproduce J171 512 starts and shuffled primary times 1..8 (64 each)
    te_x0 = test_rng.uniform(0.0, 2.0 * np.pi, size=TEST_TOTAL)
    te_y0 = test_rng.uniform(0.0, 2.0 * np.pi, size=TEST_TOTAL)
    true_times_primary = np.repeat(
        np.arange(1, PRIMARY_HORIZON + 1, dtype=np.int32), TEST_PER_TIME
    )
    test_rng.shuffle(true_times_primary)

    # Extrapolation times: balanced 9..12 (128 each), RNG seed*1000+9
    true_times_extrap = np.repeat(
        np.arange(EXTRAP_MIN_TIME, EXTRAP_MAX_TIME + 1, dtype=np.int32), EXTRAP_PER_TIME
    )
    extrap_rng.shuffle(true_times_extrap)

    te_xs, te_ys = j171.rollout_angles(te_x0, te_y0, EXTRAP_HORIZON)
    te_z_traj = np.stack(
        [j171.project_angles(te_xs[:, t], te_ys[:, t], q) for t in range(EXTRAP_HORIZON + 1)],
        axis=1,
    )  # (512, 13, 64)
    te_z0 = te_z_traj[:, 0, :]
    te_z_future = te_z_traj[:, 1:, :]  # (512, 12, 64)

    goals_primary = te_z_future[np.arange(TEST_TOTAL), true_times_primary - 1, :]
    goals_extrap = te_z_future[np.arange(TEST_TOTAL), true_times_extrap - 1, :]

    split_check = check_split_disjoint(tr_z_traj, te_z_traj, LEAK_TOL)

    # Initialize once; fit both arms sequentially from same weights
    cfg = core.Config(state=STATE_DIM)
    init_model = core.Core(cfg, init_key)
    filter_spec = j171.make_predictor_filter_spec(init_model)
    init_trainable, frozen = eqx.partition(init_model, filter_spec)
    trainable_param_count = j171.count_array_leaves(init_trainable)
    init_fp = j175.predictor_fingerprint(init_model)

    j_train_z = jnp.asarray(tr_z_traj)
    j_te_z0 = jnp.asarray(te_z0)

    arm_models: dict[str, core.Core] = {}
    arm_losses: dict[str, dict[str, Any]] = {}
    arm_fps: dict[str, str] = {}

    for arm in ARMS:
        model, losses = _fit_arm(init_trainable, frozen, j_train_z, batch_key, arm)
        if not np.all(np.isfinite(losses)):
            raise ValueError(f"seed {seed} arm {arm}: nonfinite training loss")
        arm_models[arm] = model
        arm_fps[arm] = j175.predictor_fingerprint(model)
        arm_losses[arm] = {
            "final_train_mse": round(float(losses[-1]), 8),
            "mean_last_50_train_mse": round(float(np.mean(losses[-50:])), 8),
            "all_losses_finite": True,
        }

    # Roll out once to 12 solely from z0 without projection, teacher, retrieval, or goals
    method_preds: dict[str, np.ndarray] = {"oracle": te_z_future}
    for arm in ARMS:
        preds = np.asarray(jax.vmap(lambda z: arm_models[arm].think(z, EXTRAP_HORIZON))(j_te_z0))
        if not np.all(np.isfinite(preds)):
            raise ValueError(f"seed {seed} arm {arm}: nonfinite rollout predictions")
        method_preds[arm] = preds

    goals_p_f64 = goals_primary.astype(np.float64)
    goals_e_f64 = goals_extrap.astype(np.float64)
    future_f64 = te_z_future.astype(np.float64)

    sq_dist_primary: dict[str, list[list[float]]] = {}
    sq_dist_extrap: dict[str, list[list[float]]] = {}
    per_step_mse: dict[str, list[float]] = {}
    mean_latent_norm: dict[str, list[float]] = {}

    for name in ALL_METHODS:
        p64 = method_preds[name].astype(np.float64)
        d_p = np.sum((p64[:, :PRIMARY_HORIZON, :] - goals_p_f64[:, None, :]) ** 2, axis=-1)
        d_e = np.sum((p64 - goals_e_f64[:, None, :]) ** 2, axis=-1)
        errs = np.mean((p64 - future_f64) ** 2, axis=-1)  # (512, 12)
        norms = np.linalg.norm(p64, axis=-1)  # (512, 12)
        if not (
            np.all(np.isfinite(d_p))
            and np.all(np.isfinite(d_e))
            and np.all(np.isfinite(errs))
            and np.all(np.isfinite(norms))
        ):
            raise ValueError(f"seed {seed} method {name}: nonfinite evaluation metrics")
        sq_dist_primary[name] = [[round(float(v), 8) for v in row] for row in d_p]
        sq_dist_extrap[name] = [[round(float(v), 8) for v in row] for row in d_e]
        per_step_mse[name] = [round(float(v), 8) for v in np.mean(errs, axis=0)]
        mean_latent_norm[name] = [round(float(v), 8) for v in np.mean(norms, axis=0)]

    return {
        "seed": seed,
        "trainable_param_count": trainable_param_count,
        "train_sequences": TRAIN_SEQUENCES,
        "train_transitions": TRAIN_TRANSITIONS,
        "init_fingerprint": {arm: init_fp for arm in ARMS},
        "final_fingerprint": arm_fps,
        "losses": arm_losses,
        "split_check": split_check,
        "true_times_primary": [int(t) for t in true_times_primary],
        "true_times_extrap": [int(t) for t in true_times_extrap],
        "sq_dist_primary": sq_dist_primary,
        "sq_dist_extrap": sq_dist_extrap,
        "per_step_mse": per_step_mse,
        "mean_latent_norm": mean_latent_norm,
    }


def _validate_seed_record(rec: dict[str, Any]) -> None:
    seed = rec.get("seed")
    tp = rec.get("true_times_primary", [])
    te = rec.get("true_times_extrap", [])
    if len(tp) != TEST_TOTAL or len(te) != TEST_TOTAL:
        raise ValueError(f"seed {seed}: expected {TEST_TOTAL} primary and extrap queries")
    for t in range(1, PRIMARY_HORIZON + 1):
        if sum(1 for v in tp if v == t) != TEST_PER_TIME:
            raise ValueError(f"seed {seed}: unbalanced primary time {t}")
    for t in range(EXTRAP_MIN_TIME, EXTRAP_MAX_TIME + 1):
        if sum(1 for v in te if v == t) != EXTRAP_PER_TIME:
            raise ValueError(f"seed {seed}: unbalanced extrap time {t}")
    for name in ALL_METHODS:
        dp = np.asarray(rec["sq_dist_primary"][name], dtype=np.float64)
        de = np.asarray(rec["sq_dist_extrap"][name], dtype=np.float64)
        mse = np.asarray(rec["per_step_mse"][name], dtype=np.float64)
        norm = np.asarray(rec["mean_latent_norm"][name], dtype=np.float64)
        if dp.shape != (TEST_TOTAL, PRIMARY_HORIZON):
            raise ValueError(f"seed {seed} {name}: bad sq_dist_primary shape {dp.shape}")
        if de.shape != (TEST_TOTAL, EXTRAP_HORIZON):
            raise ValueError(f"seed {seed} {name}: bad sq_dist_extrap shape {de.shape}")
        if mse.shape != (EXTRAP_HORIZON,) or norm.shape != (EXTRAP_HORIZON,):
            raise ValueError(f"seed {seed} {name}: bad per_step_mse/mean_latent_norm shape")
        if not (
            np.all(np.isfinite(dp))
            and np.all(np.isfinite(de))
            and np.all(np.isfinite(mse))
            and np.all(np.isfinite(norm))
        ):
            raise ValueError(f"seed {seed} {name}: nonfinite replay data")
    for arm in ARMS:
        if not rec["losses"][arm].get("all_losses_finite", False):
            raise ValueError(f"seed {seed} {arm}: nonfinite loss flag")


def summarize_seed_replay(seed_rec: dict[str, Any]) -> dict[str, Any]:
    """Compute metrics, paired wins/losses, and per-seed gates from replay JSON."""
    _validate_seed_record(seed_rec)
    t_p = np.asarray(seed_rec["true_times_primary"], dtype=np.int32)
    t_e = np.asarray(seed_rec["true_times_extrap"], dtype=np.int32)
    mask_early = (t_p >= 1) & (t_p <= 4)
    mask_late = (t_p >= 5) & (t_p <= 8)

    correct_primary: dict[str, np.ndarray] = {}
    correct_extrap: dict[str, np.ndarray] = {}
    method_stats: dict[str, Any] = {}

    for name in ALL_METHODS:
        dp = np.asarray(seed_rec["sq_dist_primary"][name], dtype=np.float64)
        de = np.asarray(seed_rec["sq_dist_extrap"][name], dtype=np.float64)
        pred_p = j171.select_time(dp)
        pred_e = j171.select_time(de)
        ok_p = pred_p == t_p
        ok_e = pred_e == t_e
        correct_primary[name] = ok_p
        correct_extrap[name] = ok_e
        method_stats[name] = {
            "exact_early": int(np.sum(ok_p[mask_early])),
            "total_early": int(np.sum(mask_early)),
            "acc_early": float(np.mean(ok_p[mask_early])),
            "exact_late": int(np.sum(ok_p[mask_late])),
            "total_late": int(np.sum(mask_late)),
            "acc_late": float(np.mean(ok_p[mask_late])),
            "exact_primary": int(np.sum(ok_p)),
            "total_primary": int(len(t_p)),
            "acc_primary": float(np.mean(ok_p)),
            "ties_primary": int(np.sum(pred_p == -1)),
            "exact_extrap": int(np.sum(ok_e)),
            "total_extrap": int(len(t_e)),
            "acc_extrap": float(np.mean(ok_e)),
            "ties_extrap": int(np.sum(pred_e == -1)),
            "per_step_mse": [float(v) for v in seed_rec["per_step_mse"][name]],
            "mean_latent_norm": [float(v) for v in seed_rec["mean_latent_norm"][name]],
        }

    ci_p, cb_p = correct_primary["intervention"], correct_primary["baseline"]
    ci_e, cb_e = correct_extrap["intervention"], correct_extrap["baseline"]
    paired = {
        "intervention_vs_baseline": {
            "early": {
                "wins": int(np.sum(ci_p[mask_early] & ~cb_p[mask_early])),
                "losses": int(np.sum(~ci_p[mask_early] & cb_p[mask_early])),
            },
            "late": {
                "wins": int(np.sum(ci_p[mask_late] & ~cb_p[mask_late])),
                "losses": int(np.sum(~ci_p[mask_late] & cb_p[mask_late])),
            },
            "primary_all": {
                "wins": int(np.sum(ci_p & ~cb_p)),
                "losses": int(np.sum(~ci_p & cb_p)),
            },
            "extrap": {
                "wins": int(np.sum(ci_e & ~cb_e)),
                "losses": int(np.sum(~ci_e & cb_e)),
            },
        }
    }

    init_fps = seed_rec["init_fingerprint"]
    final_fps = seed_rec["final_fingerprint"]
    matching_init = bool(init_fps["baseline"] == init_fps["intervention"])
    distinct_arms = bool(
        final_fps["baseline"] != final_fps["intervention"]
        and final_fps["baseline"] != init_fps["baseline"]
        and final_fps["intervention"] != init_fps["intervention"]
    )
    split_ok = bool(seed_rec["split_check"]["passed"])
    oracle_ok = bool(
        method_stats["oracle"]["exact_primary"] == TEST_TOTAL
        and method_stats["oracle"]["exact_extrap"] == TEST_TOTAL
    )

    int_s = method_stats["intervention"]
    base_s = method_stats["baseline"]
    gates = {
        "split_ok": split_ok,
        "coverage_ok": True,
        "oracle_perfect": oracle_ok,
        "matching_init": matching_init,
        "distinct_fitted_arms": distinct_arms,
        "intervention_early_ge_90": bool(int_s["acc_early"] >= MIN_ACC_EARLY),
        "intervention_late_ge_90": bool(int_s["acc_late"] >= MIN_ACC_LATE),
        "late_gain_ge_5pp": bool((int_s["acc_late"] - base_s["acc_late"]) >= MIN_LATE_GAIN),
        "early_loss_le_1pp": bool((base_s["acc_early"] - int_s["acc_early"]) <= MAX_EARLY_LOSS),
        "baseline_late_ceiling": bool(base_s["acc_late"] > CEILING_LATE),
    }
    gates["passed"] = all(
        gates[k]
        for k in (
            "split_ok",
            "coverage_ok",
            "oracle_perfect",
            "matching_init",
            "distinct_fitted_arms",
            "intervention_early_ge_90",
            "intervention_late_ge_90",
            "late_gain_ge_5pp",
            "early_loss_le_1pp",
        )
    )

    return {
        "seed": seed_rec["seed"],
        "init_fingerprint": init_fps,
        "final_fingerprint": final_fps,
        "methods": method_stats,
        "paired": paired,
        "gates": gates,
    }


def _validate_protocol_row(row):
    def nonnegative(v):
        return type(v) in (float, int) and np.isfinite(v) and v >= 0

    if (row["trainable_param_count"], row["train_sequences"], row["train_transitions"]) != (
        16704, TRAIN_SEQUENCES, TRAIN_TRANSITIONS
    ):
        raise ValueError("incorrect training budget")
    split = row["split_check"]
    minima = [split[k] for k in ("min_train_test_linf", "min_train_start_dup_linf",
                                  "min_test_start_dup_linf")]
    if (split["train_frames"] != 5 or split["test_frames"] != 13 or split["tolerance"] != LEAK_TOL
            or not all(map(nonnegative, minima)) or split["passed"] is not (min(minima) >= LEAK_TOL)):
        raise ValueError("inconsistent split evidence")
    for field in ("init_fingerprint", "final_fingerprint", "losses"):
        if set(row[field]) != set(ARMS):
            raise ValueError("incomplete arm set")
    for arm in ARMS:
        for field in ("init_fingerprint", "final_fingerprint"):
            fp = row[field][arm]
            if len(fp) != 64 or set(fp) - set("0123456789abcdef"):
                raise ValueError("invalid predictor fingerprint")
        loss = row["losses"][arm]
        if (loss["all_losses_finite"] is not True or not nonnegative(loss["final_train_mse"])
                or not nonnegative(loss["mean_last_50_train_mse"])):
            raise ValueError("invalid loss")
    for field in ("sq_dist_primary", "sq_dist_extrap", "mean_latent_norm", "per_step_mse"):
        if set(row[field]) != set(ALL_METHODS):
            raise ValueError("incomplete metrics")
        for values in row[field].values():
            arr = np.asarray(values)
            if arr.dtype.kind not in "iuf" or np.any(arr < 0):
                raise ValueError("invalid measurement")
    for task in ("primary", "extrap"):
        times = row["true_times_" + task]
        if not all(type(t) is int for t in times):
            raise ValueError("invalid time labels")


def protocol_config() -> dict[str, Any]:
    return {
        "seeds": list(SEEDS),
        "state_dim": STATE_DIM,
        "train_sequences": TRAIN_SEQUENCES,
        "train_horizon": TRAIN_HORIZON,
        "train_transitions": TRAIN_TRANSITIONS,
        "train_steps": TRAIN_STEPS,
        "batch_sequences": BATCH_SEQUENCES,
        "learning_rate": LEARNING_RATE,
        "test_per_time": TEST_PER_TIME,
        "test_total": TEST_TOTAL,
        "primary_horizon": PRIMARY_HORIZON,
        "extrap_min_time": EXTRAP_MIN_TIME,
        "extrap_max_time": EXTRAP_MAX_TIME,
        "extrap_per_time": EXTRAP_PER_TIME,
        "extrap_horizon": EXTRAP_HORIZON,
        "leak_tol": LEAK_TOL,
    }


def summarize_and_gate(payload: dict[str, Any]) -> dict[str, Any]:
    """Pool across seeds and evaluate overall J182 pass gate."""
    if payload.get("experiment") != "J182-four-step" or payload.get("config") != protocol_config():
        raise ValueError("wrong or missing protocol")
    rows = payload.get("seeds", [])
    if tuple(r.get("seed") for r in rows) != tuple(SEEDS):
        raise ValueError("wrong seed coverage")
    for row in rows:
        try:
            _validate_protocol_row(row)
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("incomplete protocol record") from exc
    per_seed = [summarize_seed_replay(s) for s in payload["seeds"]]

    pooled: dict[str, Any] = {}
    for name in ALL_METHODS:
        exact_early = sum(s["methods"][name]["exact_early"] for s in per_seed)
        total_early = sum(s["methods"][name]["total_early"] for s in per_seed)
        exact_late = sum(s["methods"][name]["exact_late"] for s in per_seed)
        total_late = sum(s["methods"][name]["total_late"] for s in per_seed)
        exact_primary = sum(s["methods"][name]["exact_primary"] for s in per_seed)
        total_primary = sum(s["methods"][name]["total_primary"] for s in per_seed)
        exact_extrap = sum(s["methods"][name]["exact_extrap"] for s in per_seed)
        total_extrap = sum(s["methods"][name]["total_extrap"] for s in per_seed)
        pooled[name] = {
            "exact_early": exact_early,
            "total_early": total_early,
            "acc_early": exact_early / total_early,
            "exact_late": exact_late,
            "total_late": total_late,
            "acc_late": exact_late / total_late,
            "exact_primary": exact_primary,
            "total_primary": total_primary,
            "acc_primary": exact_primary / total_primary,
            "exact_extrap": exact_extrap,
            "total_extrap": total_extrap,
            "acc_extrap": exact_extrap / total_extrap,
            "per_step_mse": [
                float(np.mean([s["methods"][name]["per_step_mse"][t] for s in per_seed]))
                for t in range(EXTRAP_HORIZON)
            ],
            "mean_latent_norm": [
                float(np.mean([s["methods"][name]["mean_latent_norm"][t] for s in per_seed]))
                for t in range(EXTRAP_HORIZON)
            ],
        }

    paired_pooled = {
        "intervention_vs_baseline": {
            rng: {
                "wins": sum(s["paired"]["intervention_vs_baseline"][rng]["wins"] for s in per_seed),
                "losses": sum(s["paired"]["intervention_vs_baseline"][rng]["losses"] for s in per_seed),
            }
            for rng in ("early", "late", "primary_all", "extrap")
        }
    }

    all_final_fps = [
        s["final_fingerprint"][arm] for s in per_seed for arm in ARMS
    ]
    distinct_across_all = len(set(all_final_fps)) == len(all_final_fps)
    all_seeds_passed = all(s["gates"]["passed"] for s in per_seed)
    any_ceiling = any(s["gates"]["baseline_late_ceiling"] for s in per_seed)
    overall_pass = bool(distinct_across_all and all_seeds_passed)

    return {
        "per_seed": per_seed,
        "pooled": pooled,
        "paired_pooled": paired_pooled,
        "gates": {
            "distinct_fitted_predictors": distinct_across_all,
            "all_seeds_passed": all_seeds_passed,
            "any_baseline_late_ceiling": any_ceiling,
        },
        "overall_pass": overall_pass,
    }


def render_markdown(payload: dict[str, Any], summary: dict[str, Any]) -> str:
    cfg = payload["config"]
    lines = [
        "# J182: Four-Step Unrolled Training vs One-Step Baseline",
        "",
        f"**Overall gate:** {'PASS' if summary['overall_pass'] else 'FAIL'}",
        "",
        "## Protocol & Scope",
        f"- Fresh seeds `{cfg['seeds']}`, J171 nonlinear world, state `{cfg['state_dim']}`, trainable predictor params `{payload['seeds'][0]['trainable_param_count']}`.",
        f"- Training: `{cfg['train_sequences']}` independent sequences of steps `0..4` (`{cfg['train_transitions']}` adjacent transitions), `{cfg['train_steps']}` Adam updates (`lr={cfg['learning_rate']}`), batch `{cfg['batch_sequences']}` sequences/step.",
        "- Both arms initialized once from same weights and trained sequentially with identical batch sequence indices.",
        "- Primary task: 512 test starts, balanced times `1..8` (64 each), nearest squared distance among steps `1..8` (ties wrong).",
        "- Extrapolation task: same starts, balanced times `9..12` (128 each, RNG `seed*1000+9`), nearest among all 12 steps (descriptive only).",
        "- No projection, teacher, retrieval, or goals at inference. No claim of planning or general reasoning.",
        "",
        "## Per-Seed Results",
        "",
        "| Seed | Split | Arm | Early (1..4) | Late (5..8) | Primary (1..8) | Extrap (9..12) | Ties (P/E) | Final MSE |",
        "|---:|:---:|:---|---:|---:|---:|---:|---:|---:|",
    ]
    for sr, s_raw in zip(summary["per_seed"], payload["seeds"]):
        split_str = "PASS" if sr["gates"]["split_ok"] else "FAIL"
        for name in ALL_METHODS:
            m = sr["methods"][name]
            fmse = f"{s_raw['losses'][name]['final_train_mse']:.6f}" if name in ARMS else "-"
            lines.append(
                f"| {sr['seed']} | {split_str} | {name} | "
                f"{m['exact_early']}/{m['total_early']} ({100*m['acc_early']:.1f}%) | "
                f"{m['exact_late']}/{m['total_late']} ({100*m['acc_late']:.1f}%) | "
                f"{m['exact_primary']}/{m['total_primary']} ({100*m['acc_primary']:.1f}%) | "
                f"{m['exact_extrap']}/{m['total_extrap']} ({100*m['acc_extrap']:.1f}%) | "
                f"{m['ties_primary']}/{m['ties_extrap']} | {fmse} |"
            )

    lines.extend([
        "",
        "## Pooled Results (3 seeds, 1536 queries)",
        "",
        "| Arm | Early (1..4) | Late (5..8) | Primary (1..8) | Extrap (9..12) |",
        "|:---|---:|---:|---:|---:|",
    ])
    for name in ALL_METHODS:
        m = summary["pooled"][name]
        lines.append(
            f"| {name} | "
            f"{m['exact_early']}/{m['total_early']} ({100*m['acc_early']:.1f}%) | "
            f"{m['exact_late']}/{m['total_late']} ({100*m['acc_late']:.1f}%) | "
            f"{m['exact_primary']}/{m['total_primary']} ({100*m['acc_primary']:.1f}%) | "
            f"{m['exact_extrap']}/{m['total_extrap']} ({100*m['acc_extrap']:.1f}%) |"
        )

    lines.extend([
        "",
        "## Paired Wins / Losses (intervention vs baseline, Pooled)",
        "",
        "| Range | Wins | Losses |",
        "|:---|---:|---:|",
    ])
    for rng in ("early", "late", "primary_all", "extrap"):
        p = summary["paired_pooled"]["intervention_vs_baseline"][rng]
        lines.append(f"| {rng} | {p['wins']} | {p['losses']} |")

    lines.extend([
        "",
        "## Pooled Per-Step MSE (t=1..12)",
        "",
        "| Arm | " + " | ".join(f"t={t}" for t in range(1, EXTRAP_HORIZON + 1)) + " |",
        "|:---|" + "---:|" * EXTRAP_HORIZON,
    ])
    for name in ARMS:
        vals = " | ".join(f"{v:.5f}" for v in summary["pooled"][name]["per_step_mse"])
        lines.append(f"| {name} | {vals} |")

    lines.extend([
        "",
        "## Pooled Mean Latent Norm (t=1..12)",
        "",
        "| Arm | " + " | ".join(f"t={t}" for t in range(1, EXTRAP_HORIZON + 1)) + " |",
        "|:---|" + "---:|" * EXTRAP_HORIZON,
    ])
    for name in ALL_METHODS:
        vals = " | ".join(f"{v:.4f}" for v in summary["pooled"][name]["mean_latent_norm"])
        lines.append(f"| {name} | {vals} |")

    lines.extend([
        "",
        "## Gate Summary",
        f"- Distinct fitted predictors across all seeds/arms: `{summary['gates']['distinct_fitted_predictors']}`",
        f"- All seeds passed: `{summary['gates']['all_seeds_passed']}`",
        f"- Any baseline late ceiling (>95%): `{summary['gates']['any_baseline_late_ceiling']}`",
        "",
    ])
    for sr in summary["per_seed"]:
        g = sr["gates"]
        lines.append(
            f"- Seed {sr['seed']}: {'PASS' if g['passed'] else 'FAIL'} "
            f"(split={g['split_ok']}, oracle={g['oracle_perfect']}, init={g['matching_init']}, "
            f"distinct={g['distinct_fitted_arms']}, early>=90={g['intervention_early_ge_90']}, "
            f"late>=90={g['intervention_late_ge_90']}, late+5pp={g['late_gain_ge_5pp']}, "
            f"early_loss<=1pp={g['early_loss_le_1pp']}, ceiling={g['baseline_late_ceiling']})"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="J182 four-step unrolled training experiment")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write four-step.json and four-step.md",
    )
    args = parser.parse_args(argv)

    seed_records = [run_seed(seed) for seed in SEEDS]
    payload: dict[str, Any] = {
        "experiment": "J182-four-step",
        "config": protocol_config(),
        "seeds": seed_records,
    }
    summary = summarize_and_gate(payload)
    payload["summary"] = summary

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "four-step.json"
    out_md = out_dir / "four-step.md"
    out_json.write_text(json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n")
    out_md.write_text(render_markdown(payload, summary))

    print(f"overall_pass={summary['overall_pass']}")
    for sr in summary["per_seed"]:
        b = sr["methods"]["baseline"]
        i = sr["methods"]["intervention"]
        print(
            f"seed={sr['seed']} "
            f"base={b['exact_early']}/{b['exact_late']} "
            f"int={i['exact_early']}/{i['exact_late']} "
            f"extrap_base={b['exact_extrap']} extrap_int={i['exact_extrap']} "
            f"ceiling={sr['gates']['baseline_late_ceiling']} "
            f"pass={sr['gates']['passed']}"
        )


if __name__ == "__main__":
    main()

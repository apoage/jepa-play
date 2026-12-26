"""J183: Choose a reachable four-action plan from one observation.

Trains a learned action-conditioned predictor (J182 four-step intervention plus
a shared learned action vector `v` added to `step_up` output before GELU) on
J171's nonlinear two-angle world extended with binary actions a in {-1, +1}.

Evaluates exhaustive search over all 16 four-action strings from z0 only against
shuffled-endpoint, one-step greedy, and exact oracle controls using a fixed
Euclidean endpoint tolerance of 0.10 in latent L2 units.

Usage:
    XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 orch-res run gpu -- \\
        .venv/bin/python -m experiments.action_plans [--output-dir notes/results]
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments import latent_time as j171
from jepa_play import core

SEEDS = (190, 191, 192)
STATE_DIM = j171.STATE_DIM  # 64
HORIZON = 4
ACTION_X = 0.4
ACTION_Y = -0.3
ENDPOINT_TOL = 0.10
LEAK_TOL = j171.LEAK_TOL  # 1e-6

# Canonical list of all 16 four-action strings in {-1, +1}^4.
# Index 0 is (-1, -1, -1, -1), index 15 is (+1, +1, +1, +1).
ALL_PLANS = np.asarray(list(itertools.product((-1.0, 1.0), repeat=HORIZON)), dtype=np.float32)
NUM_PLANS = len(ALL_PLANS)  # 16

TRAIN_SEQUENCES = 1024
TRAIN_PER_PLAN = TRAIN_SEQUENCES // NUM_PLANS  # 64
TRAIN_STEPS = 2000
BATCH_SEQUENCES = 32
LEARNING_RATE = 1e-3

TEST_TOTAL = 512
TEST_PER_PLAN = TEST_TOTAL // NUM_PLANS  # 32

MIN_SUCCESS = 0.90
MIN_MARGIN = 0.15

METHODS = ("learned", "shuffled", "greedy", "oracle")

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = ROOT / "notes" / "results"


# --- Dynamics ---


def step_angles_action(
    x: np.ndarray, y: np.ndarray, a: np.ndarray | float
) -> tuple[np.ndarray, np.ndarray]:
    """Compute J171 step_angles(x, y), then add (0.4*a, -0.3*a) mod 2*pi."""
    two_pi = 2.0 * np.pi
    nx, ny = j171.step_angles(x, y)
    nx = np.mod(nx + ACTION_X * a, two_pi)
    ny = np.mod(ny + ACTION_Y * a, two_pi)
    return nx, ny


def rollout_angles_actions(
    x0: np.ndarray, y0: np.ndarray, actions: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Roll out angles for a batch of starts and action sequences.

    x0, y0: (N,)
    actions: (N, H)
    Returns xs, ys of shape (N, H + 1) including t=0.
    """
    horizon = actions.shape[1]
    xs = [x0]
    ys = [y0]
    cx, cy = x0, y0
    for t in range(horizon):
        cx, cy = step_angles_action(cx, cy, actions[:, t])
        xs.append(cx)
        ys.append(cy)
    return np.stack(xs, axis=1), np.stack(ys, axis=1)


def rollout_all_plans_angles(
    x0: np.ndarray, y0: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Roll out all 16 four-action plans for each start.

    x0, y0: (N,)
    Returns xs, ys of shape (N, 16, 5).
    """
    n = len(x0)
    xs = np.empty((n, NUM_PLANS, HORIZON + 1), dtype=np.float64)
    ys = np.empty((n, NUM_PLANS, HORIZON + 1), dtype=np.float64)
    for p in range(NUM_PLANS):
        acts = np.broadcast_to(ALL_PLANS[p][None, :], (n, HORIZON))
        px, py = rollout_angles_actions(x0, y0, acts)
        xs[:, p, :] = px
        ys[:, p, :] = py
    return xs, ys


# --- Action-conditioned predictor ---


def action_step(
    model: core.Core, action_vec: jax.Array, state: jax.Array, action: jax.Array
) -> jax.Array:
    """Single action-conditioned residual step: add a*v to step_up output before GELU."""
    h = model.step_up(model.step_norm(state)) + action * action_vec
    return state + model.step_down(jax.nn.gelu(h))


def predict_action_rollout(
    model: core.Core, action_vec: jax.Array, z0: jax.Array, actions: jax.Array
) -> jax.Array:
    """Roll out `actions` (H,) from `z0` (D,) only. Returns (H, D)."""
    def body(s, a):
        ns = action_step(model, action_vec, s, a)
        return ns, ns

    _, states = jax.lax.scan(body, z0, actions)
    return states


def predict_action_batch(
    model: core.Core, action_vec: jax.Array, z0_batch: jax.Array, actions_batch: jax.Array
) -> jax.Array:
    """Predict steps 1..H from z0_batch (B, D) and actions_batch (B, H). Returns (B, H, D)."""
    return jax.vmap(lambda z0, acts: predict_action_rollout(model, action_vec, z0, acts))(
        z0_batch, actions_batch
    )


def predict_all_plans(
    model: core.Core, action_vec: jax.Array, z0_batch: jax.Array
) -> jax.Array:
    """Predict terminal states for all 16 plans from z0_batch (N, D). Returns (N, 16, D)."""
    plans = jnp.asarray(ALL_PLANS)

    def one_start(z0):
        return jax.vmap(lambda acts: predict_action_rollout(model, action_vec, z0, acts)[-1])(plans)

    return jax.vmap(one_start)(z0_batch)


def greedy_rollout_batch(
    model: core.Core, action_vec: jax.Array, z0_batch: jax.Array, goal_batch: jax.Array
) -> jax.Array:
    """One-step greedy planner using predicted state only, fixed -1 tie break.

    Returns chosen plan IDs of shape (N,) in 0..15.
    """
    neg_one = jnp.float32(-1.0)
    pos_one = jnp.float32(1.0)
    bits = jnp.asarray([8, 4, 2, 1], dtype=jnp.int32)

    def one_start(z0, goal):
        def body(s, _):
            s_neg = action_step(model, action_vec, s, neg_one)
            s_pos = action_step(model, action_vec, s, pos_one)
            d_neg = jnp.sum((s_neg - goal) ** 2)
            d_pos = jnp.sum((s_pos - goal) ** 2)
            # Fixed -1 tie break: choose +1 only if strictly nearer
            choose_pos = d_pos < d_neg
            ns = jnp.where(choose_pos, s_pos, s_neg)
            bit = jnp.where(choose_pos, 1, 0)
            return ns, bit

        _, chosen_bits = jax.lax.scan(body, z0, None, length=HORIZON)
        return jnp.sum(chosen_bits * bits)

    return jax.vmap(one_start)(z0_batch, goal_batch)


def predictor_and_action_fingerprint(model: core.Core, action_vec: jax.Array) -> str:
    """SHA-256 fingerprint of trainable predictor leaves + action_vec."""
    h = hashlib.sha256()
    for leaf in jax.tree.leaves((model.step_norm, model.step_up, model.step_down, action_vec)):
        if eqx.is_inexact_array(leaf):
            arr = np.ascontiguousarray(np.asarray(leaf, dtype=np.float32))
            h.update(arr.tobytes())
    return h.hexdigest()


# --- Split check ---


def min_pairwise_linf_prefilter(
    a: np.ndarray, b: np.ndarray, tol: float = LEAK_TOL, chunk: int = 512, pre_dims: int = 4
) -> float:
    """Minimum L_inf distance between rows of a and b, using a coordinate prefilter."""
    a64 = np.ascontiguousarray(a, dtype=np.float64)
    b64 = np.ascontiguousarray(b, dtype=np.float64)
    # Only a full-coordinate distance is a valid upper bound. The split
    # tolerance must never cap the search for the actual minimum.
    best = float(np.min(np.max(np.abs(b64 - a64[0]), axis=1)))
    order = np.argsort(b64[:, 0])
    rows = b64[order]
    for start in range(0, len(a64), chunk):
        block = a64[start:start + chunk]
        left = np.searchsorted(rows[:, 0], block[:, 0] - best)
        right = np.searchsorted(rows[:, 0], block[:, 0] + best, side="right")
        for x, lo, hi in zip(block, left, right):
            if hi <= lo:
                continue
            candidates = rows[lo:hi]
            keep = np.max(np.abs(candidates[:, :pre_dims] - x[:pre_dims]), axis=1) < best
            if keep.any():
                best = min(best, float(np.min(np.max(np.abs(candidates[keep] - x), axis=1))))
    return best


def _min_self_dup_linf(arr: np.ndarray, chunk: int = 512) -> float:
    x = np.ascontiguousarray(arr, dtype=np.float64)
    best = float("inf")
    for i in range(0, len(x), chunk):
        blk = x[i : i + chunk]
        for j in range(i, len(x), chunk):
            other = x[j : j + chunk]
            diff = np.max(np.abs(blk[:, None, :] - other[None, :, :]), axis=-1)
            if i == j:
                np.fill_diagonal(diff, float("inf"))
            val = float(np.min(diff))
            if val < best:
                best = val
    return best


def check_split_disjoint(
    train_z_traj: np.ndarray,
    test_z_all: np.ndarray,
    tol: float = LEAK_TOL,
) -> dict[str, Any]:
    """Check all 5 train frames vs every test candidate trajectory frame at tol."""
    train_flat = train_z_traj.reshape(-1, train_z_traj.shape[-1])
    test_flat = test_z_all.reshape(-1, test_z_all.shape[-1])
    min_train_test = min_pairwise_linf_prefilter(test_flat, train_flat, tol=tol, chunk=512)
    min_train_dup = _min_self_dup_linf(train_z_traj[:, 0, :])
    min_test_dup = _min_self_dup_linf(test_z_all[:, 0, 0, :])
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
        "test_plans": int(test_z_all.shape[1]),
        "test_frames": int(test_z_all.shape[2]),
        "min_train_test_linf": round(min_train_test, 10),
        "min_train_start_dup_linf": round(min_train_dup, 10),
        "min_test_start_dup_linf": round(min_test_dup, 10),
        "passed": passed,
    }


# --- Selection helper ---


def select_plan_with_order(sq_dists: np.ndarray, candidate_order: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Select argmin plan ID using per-start candidate order to break exact ties.

    sq_dists: (N, 16)
    candidate_order: (N, 16) permutation of 0..15 per query
    Returns (chosen_plan_ids (N,), is_tie (N,) bool).
    """
    n = len(sq_dists)
    chosen = np.empty(n, dtype=np.int32)
    is_tie = np.empty(n, dtype=bool)
    for i in range(n):
        row = sq_dists[i]
        m = np.min(row)
        is_tie[i] = int(np.sum(row == m)) > 1
        for pid in candidate_order[i]:
            if row[pid] == m:
                chosen[i] = pid
                break
    return chosen, is_tie


# --- Training ---


def _fit_model(
    init_model: core.Core,
    j_train_z: jax.Array,
    j_train_actions: jax.Array,
    batch_key: jax.Array,
    *,
    train_steps: int = TRAIN_STEPS,
    batch_sequences: int = BATCH_SEQUENCES,
    learning_rate: float = LEARNING_RATE,
) -> tuple[core.Core, jax.Array, np.ndarray, int]:
    """Train predictor + zero-initialized shared action vector v."""
    filter_spec = j171.make_predictor_filter_spec(init_model)
    init_pred_params, frozen = eqx.partition(init_model, filter_spec)
    init_action_vec = jnp.zeros((2 * STATE_DIM,), dtype=jnp.float32)
    init_trainable = (init_pred_params, init_action_vec)
    trainable_param_count = j171.count_array_leaves(init_trainable)

    optimizer = optax.adam(learning_rate)
    opt_state = optimizer.init(init_trainable)
    n_seq = j_train_z.shape[0]

    def loss_fn(params, z_seq_b, acts_b):
        pred_p, v = params
        m = eqx.combine(pred_p, frozen)
        preds = predict_action_batch(m, v, z_seq_b[:, 0, :], acts_b)
        targets = z_seq_b[:, 1:, :]
        return jnp.mean((preds - targets) ** 2)

    @jax.jit
    def loop(params, state, key):
        def body(carry, step_idx):
            p, s = carry
            k = jax.random.fold_in(key, step_idx)
            idx = jax.random.randint(k, (batch_sequences,), 0, n_seq)
            loss, grads = jax.value_and_grad(loss_fn)(p, j_train_z[idx], j_train_actions[idx])
            updates, s = optimizer.update(grads, s, p)
            p = optax.apply_updates(p, updates)
            return (p, s), loss

        (p, s), losses = jax.lax.scan(body, (params, state), jnp.arange(train_steps))
        return p, s, losses

    (final_pred_params, final_v), _, losses = loop(init_trainable, opt_state, batch_key)
    trained_model = eqx.combine(final_pred_params, frozen)
    return trained_model, final_v, np.asarray(losses, dtype=np.float64), trainable_param_count


def run_seed(seed: int) -> dict[str, Any]:
    """Run one seed end-to-end."""
    q_rng = np.random.default_rng(seed * 1000 + 1)
    train_rng = np.random.default_rng(seed * 1000 + 2)
    test_rng = np.random.default_rng(seed * 1000 + 3)
    batch_key = jax.random.key(seed * 1000 + 4)
    init_key = jax.random.key(seed * 1000 + 5)
    tie_rng = np.random.default_rng(seed * 1000 + 8)
    shuffle_rng = np.random.default_rng(seed * 1000 + 9)

    q = j171.make_projection(q_rng, STATE_DIM)

    # Training data: 1024 independent starts, all 16 plans repeated 64x shuffled independently
    tr_x0 = train_rng.uniform(0.0, 2.0 * np.pi, size=TRAIN_SEQUENCES)
    tr_y0 = train_rng.uniform(0.0, 2.0 * np.pi, size=TRAIN_SEQUENCES)
    tr_plan_ids = np.repeat(np.arange(NUM_PLANS, dtype=np.int32), TRAIN_PER_PLAN)
    train_rng.shuffle(tr_plan_ids)
    tr_actions = ALL_PLANS[tr_plan_ids]  # (1024, 4)

    tr_xs, tr_ys = rollout_angles_actions(tr_x0, tr_y0, tr_actions)
    tr_z_traj = np.stack(
        [j171.project_angles(tr_xs[:, t], tr_ys[:, t], q) for t in range(HORIZON + 1)],
        axis=1,
    )  # (1024, 5, 64)

    # Test data: 512 uniform starts, all 16 hidden target plans repeated 32x shuffled independently
    te_x0 = test_rng.uniform(0.0, 2.0 * np.pi, size=TEST_TOTAL)
    te_y0 = test_rng.uniform(0.0, 2.0 * np.pi, size=TEST_TOTAL)
    hidden_plans = np.repeat(np.arange(NUM_PLANS, dtype=np.int32), TEST_PER_PLAN)
    test_rng.shuffle(hidden_plans)

    te_xs_all, te_ys_all = rollout_all_plans_angles(te_x0, te_y0)  # (512, 16, 5)
    te_z_all = np.stack(
        [j171.project_angles(te_xs_all[:, :, t], te_ys_all[:, :, t], q) for t in range(HORIZON + 1)],
        axis=2,
    )  # (512, 16, 5, 64)
    te_z0 = te_z_all[:, 0, 0, :]  # (512, 64)
    te_z_end = te_z_all[:, :, HORIZON, :]  # (512, 16, 64)
    goals = te_z_end[np.arange(TEST_TOTAL), hidden_plans, :]  # (512, 64)

    split_check = check_split_disjoint(tr_z_traj, te_z_all, LEAK_TOL)

    # Per-start tie-breaking candidate order (+8 RNG) and shuffled control perm (+9 RNG)
    candidate_order = np.stack([tie_rng.permutation(NUM_PLANS) for _ in range(TEST_TOTAL)], axis=0).astype(np.int32)
    shuffled_perm = np.stack([shuffle_rng.permutation(NUM_PLANS) for _ in range(TEST_TOTAL)], axis=0).astype(np.int32)

    # Train model from init_key
    cfg = core.Config(state=STATE_DIM)
    init_model = core.Core(cfg, init_key)
    init_v = jnp.zeros((2 * STATE_DIM,), dtype=jnp.float32)
    init_fp = predictor_and_action_fingerprint(init_model, init_v)

    j_train_z = jnp.asarray(tr_z_traj)
    j_train_actions = jnp.asarray(tr_actions)
    trained_model, trained_v, losses, trainable_param_count = _fit_model(
        init_model, j_train_z, j_train_actions, batch_key
    )
    if not np.all(np.isfinite(losses)):
        raise ValueError(f"seed {seed}: nonfinite training loss")
    final_fp = predictor_and_action_fingerprint(trained_model, trained_v)

    # Inference: predict all 16 endpoints from z0 and action strings only
    j_te_z0 = jnp.asarray(te_z0)
    j_goals = jnp.asarray(goals)
    pred_end = np.asarray(predict_all_plans(trained_model, trained_v, j_te_z0))  # (512, 16, 64)
    if not np.all(np.isfinite(pred_end)):
        raise ValueError(f"seed {seed}: nonfinite predicted endpoints")

    # One-step greedy planner using predicted state only
    greedy_choices = np.asarray(greedy_rollout_batch(trained_model, trained_v, j_te_z0, j_goals), dtype=np.int32)

    # Squared distances to goal
    goals_f64 = goals.astype(np.float64)
    pred_sq_dists = np.sum((pred_end.astype(np.float64) - goals_f64[:, None, :]) ** 2, axis=-1)
    true_sq_dists = np.sum((te_z_end.astype(np.float64) - goals_f64[:, None, :]) ** 2, axis=-1)
    if not (np.all(np.isfinite(pred_sq_dists)) and np.all(np.isfinite(true_sq_dists))):
        raise ValueError(f"seed {seed}: nonfinite squared distances")

    return {
        "seed": seed,
        "trainable_param_count": trainable_param_count,
        "train_sequences": TRAIN_SEQUENCES,
        "train_plan_counts": [int(np.sum(tr_plan_ids == p)) for p in range(NUM_PLANS)],
        "init_fingerprint": init_fp,
        "final_fingerprint": final_fp,
        "losses": {
            "final_train_mse": round(float(losses[-1]), 8),
            "mean_last_50_train_mse": round(float(np.mean(losses[-50:])), 8),
            "all_losses_finite": True,
        },
        "split_check": split_check,
        "hidden_plans": [int(p) for p in hidden_plans],
        "candidate_order": candidate_order.tolist(),
        "shuffled_perm": shuffled_perm.tolist(),
        "greedy_choices": [int(p) for p in greedy_choices],
        "pred_sq_dists": [[round(float(v), 8) for v in row] for row in pred_sq_dists],
        "true_sq_dists": [[round(float(v), 8) for v in row] for row in true_sq_dists],
    }


# --- Replay, validation, and gating ---


def _validate_seed_record(rec: dict[str, Any]) -> None:
    seed = rec.get("seed")
    if rec.get("train_sequences") != TRAIN_SEQUENCES:
        raise ValueError(f"seed {seed}: bad train_sequences")
    if rec.get("trainable_param_count") != 16832:
        raise ValueError(f"seed {seed}: bad trainable_param_count")
    tpc = rec.get("train_plan_counts", [])
    if len(tpc) != NUM_PLANS or any(c != TRAIN_PER_PLAN for c in tpc):
        raise ValueError(f"seed {seed}: unbalanced train plan counts")
    for field in ("init_fingerprint", "final_fingerprint"):
        fp = rec.get(field, "")
        if len(fp) != 64 or set(fp) - set("0123456789abcdef"):
            raise ValueError(f"seed {seed}: invalid {field}")
    loss = rec.get("losses", {})
    if loss.get("all_losses_finite") is not True:
        raise ValueError(f"seed {seed}: nonfinite loss flag")
    for lk in ("final_train_mse", "mean_last_50_train_mse"):
        v = loss.get(lk)
        if type(v) not in (int, float) or not np.isfinite(v) or v < 0:
            raise ValueError(f"seed {seed}: invalid {lk}")
    split = rec.get("split_check", {})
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
        raise ValueError(f"seed {seed}: inconsistent split_check")

    hp = rec.get("hidden_plans", [])
    if len(hp) != TEST_TOTAL or not all(type(p) is int and 0 <= p < NUM_PLANS for p in hp):
        raise ValueError(f"seed {seed}: invalid hidden_plans")
    for p in range(NUM_PLANS):
        if sum(1 for v in hp if v == p) != TEST_PER_PLAN:
            raise ValueError(f"seed {seed}: unbalanced hidden plan {p}")

    for key in ("candidate_order", "shuffled_perm", "greedy_choices"):
        ids = np.asarray(rec.get(key, []))
        if ids.dtype.kind not in "iu" or np.any(ids < 0) or np.any(ids >= NUM_PLANS):
            raise ValueError(f"invalid plan indices in {key}")
    co = np.asarray(rec.get("candidate_order", []), dtype=np.int32)
    sp = np.asarray(rec.get("shuffled_perm", []), dtype=np.int32)
    gc = np.asarray(rec.get("greedy_choices", []), dtype=np.int32)
    if co.shape != (TEST_TOTAL, NUM_PLANS) or sp.shape != (TEST_TOTAL, NUM_PLANS):
        raise ValueError(f"seed {seed}: bad candidate_order or shuffled_perm shape")
    if gc.shape != (TEST_TOTAL,) or np.any((gc < 0) | (gc >= NUM_PLANS)):
        raise ValueError(f"seed {seed}: bad greedy_choices")
    expected_perm = np.arange(NUM_PLANS, dtype=np.int32)
    for i in range(TEST_TOTAL):
        if not np.array_equal(np.sort(co[i]), expected_perm):
            raise ValueError(f"seed {seed}: candidate_order[{i}] is not a permutation")
        if not np.array_equal(np.sort(sp[i]), expected_perm):
            raise ValueError(f"seed {seed}: shuffled_perm[{i}] is not a permutation")

    pd = np.asarray(rec.get("pred_sq_dists", []), dtype=np.float64)
    td = np.asarray(rec.get("true_sq_dists", []), dtype=np.float64)
    if pd.shape != (TEST_TOTAL, NUM_PLANS) or td.shape != (TEST_TOTAL, NUM_PLANS):
        raise ValueError(f"seed {seed}: bad distance matrix shape")
    if not (np.all(np.isfinite(pd)) and np.all(np.isfinite(td))):
        raise ValueError(f"seed {seed}: nonfinite distances")
    if np.any(td[np.arange(TEST_TOTAL), hp] != 0):
        raise ValueError("hidden plan must reach its exact goal")
    if np.any(pd < 0) or np.any(td < 0):
        raise ValueError(f"seed {seed}: negative distances")


def summarize_seed_replay(seed_rec: dict[str, Any]) -> dict[str, Any]:
    """Compute metrics, paired wins/losses, and per-seed gates from replay JSON."""
    _validate_seed_record(seed_rec)
    hidden = np.asarray(seed_rec["hidden_plans"], dtype=np.int32)
    cand_order = np.asarray(seed_rec["candidate_order"], dtype=np.int32)
    shuf_perm = np.asarray(seed_rec["shuffled_perm"], dtype=np.int32)
    greedy_choice = np.asarray(seed_rec["greedy_choices"], dtype=np.int32)
    pred_sq = np.asarray(seed_rec["pred_sq_dists"], dtype=np.float64)
    true_sq = np.asarray(seed_rec["true_sq_dists"], dtype=np.float64)

    tol_sq = ENDPOINT_TOL ** 2
    idx = np.arange(TEST_TOTAL)

    # Shuffled control: predicted endpoint distance reassigned to plan labels by shuf_perm
    shuf_sq = np.empty_like(pred_sq)
    for i in range(TEST_TOTAL):
        shuf_sq[i] = pred_sq[i, shuf_perm[i]]

    learned_choice, learned_ties = select_plan_with_order(pred_sq, cand_order)
    shuf_choice, shuf_ties = select_plan_with_order(shuf_sq, cand_order)
    oracle_choice, oracle_ties = select_plan_with_order(true_sq, cand_order)
    choices = {
        "learned": learned_choice,
        "shuffled": shuf_choice,
        "greedy": greedy_choice,
        "oracle": oracle_choice,
    }
    ties = {
        "learned": int(np.sum(learned_ties)),
        "shuffled": int(np.sum(shuf_ties)),
        "greedy": None,  # Intermediate greedy distances are not stored.
        "oracle": int(np.sum(oracle_ties)),
    }

    eq_counts = np.sum(true_sq <= tol_sq, axis=1)
    success_map: dict[str, np.ndarray] = {}
    method_stats: dict[str, Any] = {}

    for name in METHODS:
        ch = choices[name]
        chosen_true_sq = true_sq[idx, ch]
        ok = chosen_true_sq <= tol_sq
        success_map[name] = ok
        top1_hidden = ch == hidden
        ranks = 1 + np.sum(true_sq < chosen_true_sq[:, None], axis=1)
        method_stats[name] = {
            "success_count": int(np.sum(ok)),
            "total": TEST_TOTAL,
            "success_rate": float(np.mean(ok)),
            "hidden_top1_count": int(np.sum(top1_hidden)),
            "hidden_top1_rate": float(np.mean(top1_hidden)),
            "mean_true_rank": float(np.mean(ranks)),
            "ties": ties[name],
        }

    cl = success_map["learned"]
    cs = success_map["shuffled"]
    cg = success_map["greedy"]
    paired = {
        "learned_vs_shuffled": {
            "wins": int(np.sum(cl & ~cs)),
            "losses": int(np.sum(~cl & cs)),
        },
        "learned_vs_greedy": {
            "wins": int(np.sum(cl & ~cg)),
            "losses": int(np.sum(~cl & cg)),
        },
    }

    learned_s = method_stats["learned"]
    shuf_s = method_stats["shuffled"]
    greedy_s = method_stats["greedy"]
    oracle_s = method_stats["oracle"]

    distinct_fit = bool(seed_rec["final_fingerprint"] != seed_rec["init_fingerprint"])
    split_ok = bool(seed_rec["split_check"]["passed"])
    oracle_ok = bool(oracle_s["success_count"] == TEST_TOTAL)

    gates = {
        "split_ok": split_ok,
        "coverage_ok": True,
        "distinct_fit": distinct_fit,
        "oracle_perfect": oracle_ok,
        "learned_ge_90": bool(learned_s["success_rate"] >= MIN_SUCCESS),
        "beats_shuffled_15pp": bool((learned_s["success_rate"] - shuf_s["success_rate"]) >= MIN_MARGIN),
        "beats_greedy_15pp": bool((learned_s["success_rate"] - greedy_s["success_rate"]) >= MIN_MARGIN),
    }
    gates["passed"] = all(gates.values())

    return {
        "seed": seed_rec["seed"],
        "init_fingerprint": seed_rec["init_fingerprint"],
        "final_fingerprint": seed_rec["final_fingerprint"],
        "equiv_plan_mean": float(np.mean(eq_counts)),
        "equiv_plan_max": int(np.max(eq_counts)),
        "equiv_plan_multi_count": int(np.sum(eq_counts > 1)),
        "methods": method_stats,
        "paired": paired,
        "gates": gates,
    }


def protocol_config() -> dict[str, Any]:
    return {
        "seeds": list(SEEDS),
        "state_dim": STATE_DIM,
        "horizon": HORIZON,
        "num_plans": NUM_PLANS,
        "action_x": ACTION_X,
        "action_y": ACTION_Y,
        "endpoint_tol": ENDPOINT_TOL,
        "leak_tol": LEAK_TOL,
        "train_sequences": TRAIN_SEQUENCES,
        "train_per_plan": TRAIN_PER_PLAN,
        "train_steps": TRAIN_STEPS,
        "batch_sequences": BATCH_SEQUENCES,
        "learning_rate": LEARNING_RATE,
        "test_total": TEST_TOTAL,
        "test_per_plan": TEST_PER_PLAN,
    }


def summarize_and_gate(payload: dict[str, Any]) -> dict[str, Any]:
    """Pool across seeds and evaluate overall J183 pass gate."""
    if payload.get("experiment") != "J183-action-plans" or payload.get("config") != protocol_config():
        raise ValueError("wrong or missing protocol")
    rows = payload.get("seeds", [])
    if tuple(r.get("seed") for r in rows) != tuple(SEEDS):
        raise ValueError("wrong seed coverage")
    per_seed = [summarize_seed_replay(r) for r in rows]

    pooled: dict[str, Any] = {}
    for name in METHODS:
        sc = sum(s["methods"][name]["success_count"] for s in per_seed)
        tot = sum(s["methods"][name]["total"] for s in per_seed)
        h1 = sum(s["methods"][name]["hidden_top1_count"] for s in per_seed)
        pooled[name] = {
            "success_count": sc,
            "total": tot,
            "success_rate": sc / tot,
            "hidden_top1_count": h1,
            "hidden_top1_rate": h1 / tot,
            "mean_true_rank": float(np.mean([s["methods"][name]["mean_true_rank"] for s in per_seed])),
            "ties": None if name == "greedy" else sum(s["methods"][name]["ties"] for s in per_seed),
        }

    paired_pooled = {
        key: {
            "wins": sum(s["paired"][key]["wins"] for s in per_seed),
            "losses": sum(s["paired"][key]["losses"] for s in per_seed),
        }
        for key in ("learned_vs_shuffled", "learned_vs_greedy")
    }

    final_fps = [s["final_fingerprint"] for s in per_seed]
    distinct_across_all = len(set(final_fps)) == len(final_fps)
    all_seeds_passed = all(s["gates"]["passed"] for s in per_seed)
    overall_pass = bool(distinct_across_all and all_seeds_passed)

    return {
        "per_seed": per_seed,
        "pooled": pooled,
        "paired_pooled": paired_pooled,
        "gates": {
            "distinct_fitted_predictors": distinct_across_all,
            "all_seeds_passed": all_seeds_passed,
        },
        "overall_pass": overall_pass,
    }


def render_markdown(payload: dict[str, Any], summary: dict[str, Any]) -> str:
    cfg = payload["config"]
    lines = [
        "# J183: Four-Action Plan Selection from One Observation",
        "",
        f"**Overall gate:** {'PASS' if summary['overall_pass'] else 'FAIL'}",
        "",
        "## Protocol & Scope",
        f"- Fresh seeds `{cfg['seeds']}`, J171 nonlinear world + action `a in {{-1, +1}}` (`dx={cfg['action_x']}*a`, `dy={cfg['action_y']}*a` mod `2pi`).",
        f"- State `{cfg['state_dim']}`, trainable predictor + shared action vector `v` (`{payload['seeds'][0]['trainable_param_count']}` params).",
        f"- Training: `{cfg['train_sequences']}` independent starts (`{cfg['train_per_plan']}` per plan), `{cfg['train_steps']}` Adam updates (`lr={cfg['learning_rate']}`), batch `{cfg['batch_sequences']}` sequences/step, MSE over 4 steps from `z0` only.",
        f"- Test: `{cfg['test_total']}` starts (`{cfg['test_per_plan']}` per hidden plan), fixed endpoint tolerance `{cfg['endpoint_tol']}` L2. Exhaustive search is supplied; no claim of autonomous search or general reasoning.",
        "",
        "## Per-Seed Results",
        "",
        "| Seed | Split | Method | Success | Hidden Top-1 | Mean Rank | Ties | Final MSE |",
        "|---:|:---:|:---|---:|---:|---:|---:|---:|",
    ]
    for sr, s_raw in zip(summary["per_seed"], payload["seeds"]):
        split_str = "PASS" if sr["gates"]["split_ok"] else "FAIL"
        for name in METHODS:
            m = sr["methods"][name]
            fmse = f"{s_raw['losses']['final_train_mse']:.6f}" if name == "learned" else "-"
            lines.append(
                f"| {sr['seed']} | {split_str} | {name} | "
                f"{m['success_count']}/{m['total']} ({100*m['success_rate']:.1f}%) | "
                f"{m['hidden_top1_count']}/{m['total']} ({100*m['hidden_top1_rate']:.1f}%) | "
                f"{m['mean_true_rank']:.3f} | {m['ties'] if m['ties'] is not None else 'n/a'} | {fmse} |"
            )

    lines.extend([
        "",
        "## Pooled Results (3 seeds, 1536 queries)",
        "",
        "| Method | Success | Hidden Top-1 | Mean Rank | Ties |",
        "|:---|---:|---:|---:|---:|",
    ])
    for name in METHODS:
        m = summary["pooled"][name]
        lines.append(
            f"| {name} | "
            f"{m['success_count']}/{m['total']} ({100*m['success_rate']:.1f}%) | "
            f"{m['hidden_top1_count']}/{m['total']} ({100*m['hidden_top1_rate']:.1f}%) | "
            f"{m['mean_true_rank']:.3f} | {m['ties'] if m['ties'] is not None else 'n/a'} |"
        )

    lines.extend([
        "",
        "## Paired Wins / Losses (Pooled)",
        "",
        "| Comparison | Wins | Losses |",
        "|:---|---:|---:|",
    ])
    for key in ("learned_vs_shuffled", "learned_vs_greedy"):
        p = summary["paired_pooled"][key]
        lines.append(f"| {key} | {p['wins']} | {p['losses']} |")

    lines.extend(["", "## Equivalent Plans (L2 <= 0.10)", ""])
    for sr in summary["per_seed"]:
        lines.append(
            f"- Seed {sr['seed']}: mean `{sr['equiv_plan_mean']:.3f}`, "
            f"max `{sr['equiv_plan_max']}`, queries with >1 `{sr['equiv_plan_multi_count']}/{TEST_TOTAL}`"
        )

    lines.extend([
        "",
        "## Gate Summary",
        f"- Distinct fitted predictors across all seeds: `{summary['gates']['distinct_fitted_predictors']}`",
        f"- All seeds passed: `{summary['gates']['all_seeds_passed']}`",
        "",
    ])
    for sr in summary["per_seed"]:
        g = sr["gates"]
        lines.append(
            f"- Seed {sr['seed']}: {'PASS' if g['passed'] else 'FAIL'} "
            f"(split={g['split_ok']}, distinct={g['distinct_fit']}, oracle={g['oracle_perfect']}, "
            f"learned>=90={g['learned_ge_90']}, >shuf+15pp={g['beats_shuffled_15pp']}, "
            f">greedy+15pp={g['beats_greedy_15pp']})"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="J183 four-action plan selection experiment")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write action-plans.json and action-plans.md",
    )
    args = parser.parse_args(argv)

    seed_records = [run_seed(seed) for seed in SEEDS]
    payload: dict[str, Any] = {
        "experiment": "J183-action-plans",
        "config": protocol_config(),
        "seeds": seed_records,
    }
    summary = summarize_and_gate(payload)
    payload["summary"] = summary

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "action-plans.json"
    out_md = out_dir / "action-plans.md"
    out_json.write_text(json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n")
    out_md.write_text(render_markdown(payload, summary))

    print(f"overall_pass={summary['overall_pass']}")
    for sr in summary["per_seed"]:
        l = sr["methods"]["learned"]
        s = sr["methods"]["shuffled"]
        g = sr["methods"]["greedy"]
        o = sr["methods"]["oracle"]
        print(
            f"seed={sr['seed']} "
            f"learned={l['success_count']}/{l['total']} "
            f"shuffled={s['success_count']}/{s['total']} "
            f"greedy={g['success_count']}/{g['total']} "
            f"oracle={o['success_count']}/{o['total']} "
            f"pass={sr['gates']['passed']}"
        )


if __name__ == "__main__":
    main()

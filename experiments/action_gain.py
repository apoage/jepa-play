"""J185: Multiplicative action conditioning vs additive baseline (J183).

Tests a single model change on J183's four-action planning task:
  - additive baseline: h + a * v  (exact J183 pre-GELU conditioning)
  - gain intervention: h * (1 + a * v)

Both arms share the same initialization, training data, batch order, optimizer
settings, held-out test queries, candidate tie-break order, and shuffled perm.
Uses fresh seeds (193, 194, 195).

Usage:
    XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 orch-res run gpu -- \\
        .venv/bin/python -m experiments.action_gain [--output-dir notes/results]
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

from experiments import action_plans as j183
from experiments import latent_time as j171
from jepa_play import core

SEEDS = (193, 194, 195)
ARMS = ("additive", "gain")
METHODS = ("learned", "shuffled", "greedy", "oracle")

STATE_DIM = j183.STATE_DIM  # 64
HORIZON = j183.HORIZON  # 4
NUM_PLANS = j183.NUM_PLANS  # 16
ACTION_X = j183.ACTION_X  # 0.4
ACTION_Y = j183.ACTION_Y  # -0.3
ENDPOINT_TOL = j183.ENDPOINT_TOL  # 0.10
LEAK_TOL = j183.LEAK_TOL  # 1e-6

TRAIN_SEQUENCES = j183.TRAIN_SEQUENCES  # 1024
TRAIN_PER_PLAN = j183.TRAIN_PER_PLAN  # 64
TRAIN_STEPS = j183.TRAIN_STEPS  # 2000
BATCH_SEQUENCES = j183.BATCH_SEQUENCES  # 32
LEARNING_RATE = j183.LEARNING_RATE  # 1e-3

TEST_TOTAL = j183.TEST_TOTAL  # 512
TEST_PER_PLAN = j183.TEST_PER_PLAN  # 32

MIN_SUCCESS = 0.90
MIN_CONTROL_MARGIN = 0.15
MIN_BASELINE_MARGIN = 0.03

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = ROOT / "notes" / "results"


# --- Action-conditioned predictor ---


def action_step(
    model: core.Core,
    action_vec: jax.Array,
    state: jax.Array,
    action: jax.Array,
    arm: str,
) -> jax.Array:
    """Single action-conditioned residual step for 'additive' or 'gain' arm."""
    h = model.step_up(model.step_norm(state))
    if arm == "additive":
        h = h + action * action_vec
    elif arm == "gain":
        h = h * (1.0 + action * action_vec)
    else:
        raise ValueError(f"unknown arm: {arm!r}")
    return state + model.step_down(jax.nn.gelu(h))


def predict_action_rollout(
    model: core.Core,
    action_vec: jax.Array,
    z0: jax.Array,
    actions: jax.Array,
    arm: str,
) -> jax.Array:
    """Roll out `actions` (H,) from `z0` (D,) only. Returns (H, D)."""
    def body(s, a):
        ns = action_step(model, action_vec, s, a, arm)
        return ns, ns

    _, states = jax.lax.scan(body, z0, actions)
    return states


def predict_action_batch(
    model: core.Core,
    action_vec: jax.Array,
    z0_batch: jax.Array,
    actions_batch: jax.Array,
    arm: str,
) -> jax.Array:
    """Predict steps 1..H from z0_batch (B, D) and actions_batch (B, H). Returns (B, H, D)."""
    return jax.vmap(lambda z0, acts: predict_action_rollout(model, action_vec, z0, acts, arm))(
        z0_batch, actions_batch
    )


def predict_all_plans(
    model: core.Core,
    action_vec: jax.Array,
    z0_batch: jax.Array,
    arm: str,
) -> jax.Array:
    """Predict terminal states for all 16 plans from z0_batch (N, D). Returns (N, 16, D)."""
    plans = jnp.asarray(j183.ALL_PLANS)

    def one_start(z0):
        return jax.vmap(lambda acts: predict_action_rollout(model, action_vec, z0, acts, arm)[-1])(plans)

    return jax.vmap(one_start)(z0_batch)


def greedy_rollout_batch(
    model: core.Core,
    action_vec: jax.Array,
    z0_batch: jax.Array,
    goal_batch: jax.Array,
    arm: str,
) -> tuple[jax.Array, jax.Array]:
    """One-step greedy planner using predicted state only, fixed -1 tie break.

    Returns (chosen_plan_ids (N,), step_tie_counts (N,)).
    """
    neg_one = jnp.float32(-1.0)
    pos_one = jnp.float32(1.0)
    bits = jnp.asarray([8, 4, 2, 1], dtype=jnp.int32)

    def one_start(z0, goal):
        def body(s, _):
            s_neg = action_step(model, action_vec, s, neg_one, arm)
            s_pos = action_step(model, action_vec, s, pos_one, arm)
            d_neg = jnp.sum((s_neg - goal) ** 2)
            d_pos = jnp.sum((s_pos - goal) ** 2)
            is_tie = d_pos == d_neg
            # Fixed -1 tie break: choose +1 only if strictly nearer
            choose_pos = d_pos < d_neg
            ns = jnp.where(choose_pos, s_pos, s_neg)
            bit = jnp.where(choose_pos, 1, 0)
            return ns, (bit, is_tie)

        _, (chosen_bits, step_ties) = jax.lax.scan(body, z0, None, length=HORIZON)
        return jnp.sum(chosen_bits * bits), jnp.sum(step_ties.astype(jnp.int32))

    return jax.vmap(one_start)(z0_batch, goal_batch)


# --- Training ---


def _fit_arm(
    init_model: core.Core,
    j_train_z: jax.Array,
    j_train_actions: jax.Array,
    batch_key: jax.Array,
    arm: str,
    *,
    train_steps: int = TRAIN_STEPS,
    batch_sequences: int = BATCH_SEQUENCES,
    learning_rate: float = LEARNING_RATE,
) -> tuple[core.Core, jax.Array, np.ndarray, int]:
    """Train predictor + zero-initialized shared action vector v for one arm."""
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
        preds = predict_action_batch(m, v, z_seq_b[:, 0, :], acts_b, arm)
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
    """Run one matched pair (additive vs gain) for a single seed."""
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
    tr_actions = j183.ALL_PLANS[tr_plan_ids]  # (1024, 4)

    tr_xs, tr_ys = j183.rollout_angles_actions(tr_x0, tr_y0, tr_actions)
    tr_z_traj = np.stack(
        [j171.project_angles(tr_xs[:, t], tr_ys[:, t], q) for t in range(HORIZON + 1)],
        axis=1,
    )  # (1024, 5, 64)

    # Test data: 512 uniform starts, all 16 hidden target plans repeated 32x shuffled independently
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

    split_check = j183.check_split_disjoint(tr_z_traj, te_z_all, LEAK_TOL)

    # Per-start tie-breaking candidate order (+8 RNG) and shuffled control perm (+9 RNG)
    candidate_order = np.stack([tie_rng.permutation(NUM_PLANS) for _ in range(TEST_TOTAL)], axis=0).astype(np.int32)
    shuffled_perm = np.stack([shuffle_rng.permutation(NUM_PLANS) for _ in range(TEST_TOTAL)], axis=0).astype(np.int32)

    # Shared initialization
    cfg = core.Config(state=STATE_DIM)
    init_model = core.Core(cfg, init_key)
    init_v = jnp.zeros((2 * STATE_DIM,), dtype=jnp.float32)
    init_fp = j183.predictor_and_action_fingerprint(init_model, init_v)

    j_train_z = jnp.asarray(tr_z_traj)
    j_train_actions = jnp.asarray(tr_actions)
    j_te_z0 = jnp.asarray(te_z0)
    j_goals = jnp.asarray(goals)
    goals_f64 = goals.astype(np.float64)
    true_sq_dists = np.sum((te_z_end.astype(np.float64) - goals_f64[:, None, :]) ** 2, axis=-1)
    if not np.all(np.isfinite(true_sq_dists)):
        raise ValueError(f"seed {seed}: nonfinite true squared distances")

    arms_out: dict[str, Any] = {}
    for arm in ARMS:
        trained_model, trained_v, losses, trainable_param_count = _fit_arm(
            init_model, j_train_z, j_train_actions, batch_key, arm
        )
        if not np.all(np.isfinite(losses)):
            raise ValueError(f"seed {seed} arm {arm}: nonfinite training loss")
        final_fp = j183.predictor_and_action_fingerprint(trained_model, trained_v)

        pred_end = np.asarray(predict_all_plans(trained_model, trained_v, j_te_z0, arm))
        if not np.all(np.isfinite(pred_end)):
            raise ValueError(f"seed {seed} arm {arm}: nonfinite predicted endpoints")

        greedy_choices_j, greedy_step_ties_j = greedy_rollout_batch(
            trained_model, trained_v, j_te_z0, j_goals, arm
        )
        greedy_choices = np.asarray(greedy_choices_j, dtype=np.int32)
        greedy_step_ties = np.asarray(greedy_step_ties_j, dtype=np.int32)

        pred_sq_dists = np.sum((pred_end.astype(np.float64) - goals_f64[:, None, :]) ** 2, axis=-1)
        if not np.all(np.isfinite(pred_sq_dists)):
            raise ValueError(f"seed {seed} arm {arm}: nonfinite predicted squared distances")

        arms_out[arm] = {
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
        "train_plan_counts": [int(np.sum(tr_plan_ids == p)) for p in range(NUM_PLANS)],
        "split_check": split_check,
        "hidden_plans": [int(p) for p in hidden_plans],
        "candidate_order": candidate_order.tolist(),
        "shuffled_perm": shuffled_perm.tolist(),
        "true_sq_dists": [[round(float(v), 8) for v in row] for row in true_sq_dists],
        "arms": arms_out,
    }


# --- Replay, validation, and gating ---


def _check_fingerprint(fp: Any, label: str) -> None:
    if not isinstance(fp, str) or len(fp) != 64 or set(fp) - set("0123456789abcdef"):
        raise ValueError(f"invalid {label}")


def _validate_seed_record(rec: dict[str, Any]) -> None:
    seed = rec.get("seed")
    if rec.get("train_sequences") != TRAIN_SEQUENCES:
        raise ValueError(f"seed {seed}: bad train_sequences")
    tpc = rec.get("train_plan_counts", [])
    if len(tpc) != NUM_PLANS or any(c != TRAIN_PER_PLAN for c in tpc):
        raise ValueError(f"seed {seed}: unbalanced train plan counts")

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

    arms = rec.get("arms", {})
    if set(arms.keys()) != set(ARMS):
        raise ValueError(f"seed {seed}: expected arms {ARMS}, got {list(arms.keys())}")

    for arm in ARMS:
        a = arms[arm]
        if a.get("trainable_param_count") != 16832:
            raise ValueError(f"seed {seed} arm {arm}: bad trainable_param_count")
        _check_fingerprint(a.get("init_fingerprint"), f"seed {seed} arm {arm} init_fingerprint")
        _check_fingerprint(a.get("final_fingerprint"), f"seed {seed} arm {arm} final_fingerprint")
        loss = a.get("losses", {})
        if loss.get("all_losses_finite") is not True:
            raise ValueError(f"seed {seed} arm {arm}: nonfinite loss flag")
        for lk in ("final_train_mse", "mean_last_50_train_mse"):
            v = loss.get(lk)
            if type(v) not in (int, float) or not np.isfinite(v) or v < 0:
                raise ValueError(f"seed {seed} arm {arm}: invalid {lk}")
        gc = np.asarray(a.get("greedy_choices", []))
        if gc.dtype.kind not in "iu" or gc.shape != (TEST_TOTAL,) or np.any((gc < 0) | (gc >= NUM_PLANS)):
            raise ValueError(f"seed {seed} arm {arm}: bad greedy_choices")
        gst = np.asarray(a.get("greedy_step_tie_counts", []))
        if gst.dtype.kind not in "iu" or gst.shape != (TEST_TOTAL,) or np.any((gst < 0) | (gst > HORIZON)):
            raise ValueError(f"seed {seed} arm {arm}: bad greedy_step_tie_counts")
        pd = np.asarray(a.get("pred_sq_dists", []), dtype=np.float64)
        if pd.shape != (TEST_TOTAL, NUM_PLANS) or not np.all(np.isfinite(pd)) or np.any(pd < 0):
            raise ValueError(f"seed {seed} arm {arm}: bad pred_sq_dists")

    if arms["additive"]["init_fingerprint"] != arms["gain"]["init_fingerprint"]:
        raise ValueError(f"seed {seed}: init_fingerprint mismatch between additive and gain")


def _score_arm(
    arm_rec: dict[str, Any],
    hidden: np.ndarray,
    cand_order: np.ndarray,
    shuf_perm: np.ndarray,
    true_sq: np.ndarray,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    greedy_choice = np.asarray(arm_rec["greedy_choices"], dtype=np.int32)
    greedy_step_ties = np.asarray(arm_rec["greedy_step_tie_counts"], dtype=np.int32)
    pred_sq = np.asarray(arm_rec["pred_sq_dists"], dtype=np.float64)

    tol_sq = ENDPOINT_TOL ** 2
    idx = np.arange(TEST_TOTAL)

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
        "learned": int(np.sum(learned_ties)),
        "shuffled": int(np.sum(shuf_ties)),
        "greedy": int(np.sum(greedy_step_ties)),
        "oracle": int(np.sum(oracle_ties)),
    }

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
    return method_stats, success_map


def summarize_seed_replay(seed_rec: dict[str, Any]) -> dict[str, Any]:
    """Compute metrics, paired comparisons, and per-seed gates from replay JSON."""
    _validate_seed_record(seed_rec)
    hidden = np.asarray(seed_rec["hidden_plans"], dtype=np.int32)
    cand_order = np.asarray(seed_rec["candidate_order"], dtype=np.int32)
    shuf_perm = np.asarray(seed_rec["shuffled_perm"], dtype=np.int32)
    true_sq = np.asarray(seed_rec["true_sq_dists"], dtype=np.float64)

    tol_sq = ENDPOINT_TOL ** 2
    eq_counts = np.sum(true_sq <= tol_sq, axis=1)

    arm_stats: dict[str, Any] = {}
    arm_success: dict[str, dict[str, np.ndarray]] = {}
    for arm in ARMS:
        ms, sm = _score_arm(seed_rec["arms"][arm], hidden, cand_order, shuf_perm, true_sq)
        arm_stats[arm] = {
            "init_fingerprint": seed_rec["arms"][arm]["init_fingerprint"],
            "final_fingerprint": seed_rec["arms"][arm]["final_fingerprint"],
            "methods": ms,
        }
        arm_success[arm] = sm

    gl = arm_success["gain"]["learned"]
    gs = arm_success["gain"]["shuffled"]
    gg = arm_success["gain"]["greedy"]
    al = arm_success["additive"]["learned"]
    paired = {
        "gain_vs_additive": {
            "wins": int(np.sum(gl & ~al)),
            "losses": int(np.sum(~gl & al)),
        },
        "gain_vs_shuffled": {
            "wins": int(np.sum(gl & ~gs)),
            "losses": int(np.sum(~gl & gs)),
        },
        "gain_vs_greedy": {
            "wins": int(np.sum(gl & ~gg)),
            "losses": int(np.sum(~gl & gg)),
        },
    }

    matched_init = bool(
        arm_stats["additive"]["init_fingerprint"] == arm_stats["gain"]["init_fingerprint"]
    )
    distinct_fit_add = bool(
        arm_stats["additive"]["final_fingerprint"] != arm_stats["additive"]["init_fingerprint"]
    )
    distinct_fit_gain = bool(
        arm_stats["gain"]["final_fingerprint"] != arm_stats["gain"]["init_fingerprint"]
    )
    distinct_between_arms = bool(
        arm_stats["additive"]["final_fingerprint"] != arm_stats["gain"]["final_fingerprint"]
    )
    split_ok = bool(seed_rec["split_check"]["passed"])
    oracle_ok = bool(
        arm_stats["additive"]["methods"]["oracle"]["success_count"] == TEST_TOTAL
        and arm_stats["gain"]["methods"]["oracle"]["success_count"] == TEST_TOTAL
    )

    g_rate = arm_stats["gain"]["methods"]["learned"]["success_rate"]
    gs_rate = arm_stats["gain"]["methods"]["shuffled"]["success_rate"]
    gg_rate = arm_stats["gain"]["methods"]["greedy"]["success_rate"]
    a_rate = arm_stats["additive"]["methods"]["learned"]["success_rate"]

    gain_ge_90 = bool(g_rate >= MIN_SUCCESS)
    beats_shuf_15pp = bool((g_rate - gs_rate) >= MIN_CONTROL_MARGIN)
    beats_greedy_15pp = bool((g_rate - gg_rate) >= MIN_CONTROL_MARGIN)
    beats_additive_3pp = bool((g_rate - a_rate) >= MIN_BASELINE_MARGIN)
    roadmap03_passed = bool(
        split_ok and oracle_ok and matched_init and distinct_fit_gain
        and gain_ge_90 and beats_shuf_15pp and beats_greedy_15pp
    )

    gates = {
        "split_ok": split_ok,
        "coverage_ok": True,
        "matched_init": matched_init,
        "distinct_fit_additive": distinct_fit_add,
        "distinct_fit_gain": distinct_fit_gain,
        "distinct_between_arms": distinct_between_arms,
        "oracle_perfect": oracle_ok,
        "gain_ge_90": gain_ge_90,
        "beats_shuffled_15pp": beats_shuf_15pp,
        "beats_greedy_15pp": beats_greedy_15pp,
        "beats_additive_3pp": beats_additive_3pp,
        "roadmap03_passed": roadmap03_passed,
    }
    gates["passed"] = all(gates[k] for k in (
        "split_ok", "coverage_ok", "matched_init", "distinct_fit_additive",
        "distinct_fit_gain", "distinct_between_arms", "oracle_perfect",
        "gain_ge_90", "beats_shuffled_15pp", "beats_greedy_15pp", "beats_additive_3pp",
    ))

    return {
        "seed": seed_rec["seed"],
        "equiv_plan_mean": float(np.mean(eq_counts)),
        "equiv_plan_max": int(np.max(eq_counts)),
        "equiv_plan_multi_count": int(np.sum(eq_counts > 1)),
        "arms": arm_stats,
        "paired": paired,
        "gates": gates,
    }


def protocol_config() -> dict[str, Any]:
    return {
        "seeds": list(SEEDS),
        "arms": list(ARMS),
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
    """Pool across seeds and evaluate overall J185 pass gate."""
    if payload.get("experiment") != "J185-action-gain" or payload.get("config") != protocol_config():
        raise ValueError("wrong or missing protocol")
    rows = payload.get("seeds", [])
    if tuple(r.get("seed") for r in rows) != tuple(SEEDS):
        raise ValueError("wrong seed coverage")
    per_seed = [summarize_seed_replay(r) for r in rows]

    pooled: dict[str, Any] = {}
    for arm in ARMS:
        pooled[arm] = {}
        for name in METHODS:
            sc = sum(s["arms"][arm]["methods"][name]["success_count"] for s in per_seed)
            tot = sum(s["arms"][arm]["methods"][name]["total"] for s in per_seed)
            h1 = sum(s["arms"][arm]["methods"][name]["hidden_top1_count"] for s in per_seed)
            pooled[arm][name] = {
                "success_count": sc,
                "total": tot,
                "success_rate": sc / tot,
                "hidden_top1_count": h1,
                "hidden_top1_rate": h1 / tot,
                "mean_true_rank": float(np.mean([s["arms"][arm]["methods"][name]["mean_true_rank"] for s in per_seed])),
                "ties": sum(s["arms"][arm]["methods"][name]["ties"] for s in per_seed),
            }

    paired_pooled = {
        key: {
            "wins": sum(s["paired"][key]["wins"] for s in per_seed),
            "losses": sum(s["paired"][key]["losses"] for s in per_seed),
        }
        for key in ("gain_vs_additive", "gain_vs_shuffled", "gain_vs_greedy")
    }

    all_final_fps = [
        s["arms"][arm]["final_fingerprint"] for s in per_seed for arm in ARMS
    ]
    distinct_across_all = len(set(all_final_fps)) == len(all_final_fps)
    all_seeds_passed = all(s["gates"]["passed"] for s in per_seed)
    all_roadmap03 = all(s["gates"]["roadmap03_passed"] for s in per_seed)
    overall_pass = bool(distinct_across_all and all_seeds_passed)

    return {
        "per_seed": per_seed,
        "pooled": pooled,
        "paired_pooled": paired_pooled,
        "gates": {
            "distinct_fitted_predictors": distinct_across_all,
            "all_seeds_passed": all_seeds_passed,
            "roadmap03_passed": all_roadmap03,
        },
        "overall_pass": overall_pass,
    }


def render_markdown(payload: dict[str, Any], summary: dict[str, Any]) -> str:
    cfg = payload["config"]
    lines = [
        "# J185: Multiplicative Action Conditioning (`h * (1 + a*v)`) vs Additive (`h + a*v`)",
        "",
        f"**Overall gate:** {'PASS' if summary['overall_pass'] else 'FAIL'}",
        f"**Roadmap 03 threshold (gain arm >=90%, >=greedy+15pp, >=shuffled+15pp):** {'PASS' if summary['gates']['roadmap03_passed'] else 'FAIL'}",
        "",
        "## Protocol & Scope",
        f"- Fresh seeds `{cfg['seeds']}`, J171 nonlinear world + action `a in {{-1, +1}}` (`dx={cfg['action_x']}*a`, `dy={cfg['action_y']}*a` mod `2pi`).",
        f"- State `{cfg['state_dim']}`, matched init per seed, trainable predictor + zero-init shared 128-vector `v` (`16832` params each).",
        f"- Arms: `additive` (`h + a*v`) vs `gain` (`h * (1 + a*v)`) pre-GELU.",
        f"- Training: `{cfg['train_sequences']}` starts (`{cfg['train_per_plan']}`/plan), `{cfg['train_steps']}` Adam updates (`lr={cfg['learning_rate']}`), batch `{cfg['batch_sequences']}` sequences/step, 4-step MSE from `z0` only.",
        f"- Test: `{cfg['test_total']}` starts (`{cfg['test_per_plan']}`/plan), endpoint tol `{cfg['endpoint_tol']}` L2. Supplied search on familiar strings with new starts; no claim of autonomous search or general reasoning.",
        "",
        "## Per-Seed Results",
        "",
        "| Seed | Arm | Method | Success | Hidden Top-1 | Mean Rank | Ties | Final MSE |",
        "|---:|:---|:---|---:|---:|---:|---:|---:|",
    ]
    for sr, s_raw in zip(summary["per_seed"], payload["seeds"]):
        for arm in ARMS:
            for name in METHODS:
                m = sr["arms"][arm]["methods"][name]
                fmse = f"{s_raw['arms'][arm]['losses']['final_train_mse']:.6f}" if name == "learned" else "-"
                lines.append(
                    f"| {sr['seed']} | {arm} | {name} | "
                    f"{m['success_count']}/{m['total']} ({100*m['success_rate']:.1f}%) | "
                    f"{m['hidden_top1_count']}/{m['total']} ({100*m['hidden_top1_rate']:.1f}%) | "
                    f"{m['mean_true_rank']:.3f} | {m['ties']} | {fmse} |"
                )

    lines.extend([
        "",
        "## Pooled Results (3 seeds, 1536 queries)",
        "",
        "| Arm | Method | Success | Hidden Top-1 | Mean Rank | Ties |",
        "|:---|:---|---:|---:|---:|---:|",
    ])
    for arm in ARMS:
        for name in METHODS:
            m = summary["pooled"][arm][name]
            lines.append(
                f"| {arm} | {name} | "
                f"{m['success_count']}/{m['total']} ({100*m['success_rate']:.1f}%) | "
                f"{m['hidden_top1_count']}/{m['total']} ({100*m['hidden_top1_rate']:.1f}%) | "
                f"{m['mean_true_rank']:.3f} | {m['ties']} |"
            )

    lines.extend([
        "",
        "## Paired Wins / Losses (Pooled)",
        "",
        "| Comparison | Wins | Losses |",
        "|:---|---:|---:|",
    ])
    for key in ("gain_vs_additive", "gain_vs_shuffled", "gain_vs_greedy"):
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
        f"- Distinct fitted predictors across all seeds/arms: `{summary['gates']['distinct_fitted_predictors']}`",
        f"- All seeds passed: `{summary['gates']['all_seeds_passed']}`",
        f"- Roadmap 03 passed (gain arm): `{summary['gates']['roadmap03_passed']}`",
        "",
    ])
    for sr in summary["per_seed"]:
        g = sr["gates"]
        lines.append(
            f"- Seed {sr['seed']}: {'PASS' if g['passed'] else 'FAIL'} "
            f"(split={g['split_ok']}, matched_init={g['matched_init']}, "
            f"distinct={g['distinct_fit_additive'] and g['distinct_fit_gain'] and g['distinct_between_arms']}, "
            f"oracle={g['oracle_perfect']}, gain>=90={g['gain_ge_90']}, "
            f">=shuf+15pp={g['beats_shuffled_15pp']}, >=greedy+15pp={g['beats_greedy_15pp']}, "
            f">=add+3pp={g['beats_additive_3pp']}, roadmap03={g['roadmap03_passed']})"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="J185 multiplicative vs additive action conditioning")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write action-gain.json and action-gain.md",
    )
    args = parser.parse_args(argv)

    seed_records = [run_seed(seed) for seed in SEEDS]
    payload: dict[str, Any] = {
        "experiment": "J185-action-gain",
        "config": protocol_config(),
        "seeds": seed_records,
    }
    summary = summarize_and_gate(payload)
    payload["summary"] = summary

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "action-gain.json"
    out_md = out_dir / "action-gain.md"
    out_json.write_text(json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n")
    out_md.write_text(render_markdown(payload, summary))


if __name__ == "__main__":
    main()

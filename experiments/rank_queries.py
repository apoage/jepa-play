"""J219: Rank queries — directly rank possible questions with the same small network.

Roadmap 05, rung 5. Tests a pairwise ranking objective with root oversampling
using the exact same 8->32 tanh->1 linear (321 param) scorer capacity and
initialization as J217, trained ONLY on J204 reply-check.json (seeds 229..231).
Evaluated frozen on J213 fresh-stops.json (seeds 232..234) using J217's
saved query-scorer.json for matched MSE, entropy, greedy, and exact DP controls.

Usage:
    XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 \\
        orch-res run gpu -- .venv/bin/python -m experiments.rank_queries \\
        [--output-dir notes/results]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from experiments import coordinate_queries as j216
from experiments import fresh_stops as j213
from experiments import plan_groups as j215
from experiments import query_scorer as j217

EXPERIMENT_NAME = "J219-rank-queries"
TRAIN_INPUT_FILE = j217.TRAIN_INPUT_FILE
EVAL_INPUT_FILE = j217.EVAL_INPUT_FILE
J217_CONTROLS_FILE = "query-scorer.json"
TRAIN_SEEDS = j217.TRAIN_SEEDS  # (229, 230, 231)
EVAL_SEEDS = j217.EVAL_SEEDS  # (232, 233, 234)

GROUP_SIZE = j217.GROUP_SIZE  # 8
NUM_GROUPS = j217.NUM_GROUPS  # 64
TOTAL_CASES = j217.TOTAL_CASES  # 512
RNG_OFFSET = j217.RNG_OFFSET  # 41
NUM_QUESTIONS = j217.NUM_QUESTIONS  # 32
SUCCESS_SQ_THRESHOLD = j217.SUCCESS_SQ_THRESHOLD  # 0.01

FEATURE_DIM = j217.FEATURE_DIM  # 8
HIDDEN_DIM = j217.HIDDEN_DIM  # 32
MODEL_SEED = j217.MODEL_SEED  # 217
LEARNING_RATE = j217.LEARNING_RATE  # 0.003
BATCH_SIZE = j217.BATCH_SIZE  # 128
ROOT_BATCH_SIZE = 64
DEEPER_BATCH_SIZE = 64
NUM_UPDATES = j217.NUM_UPDATES  # 2000

MIN_SUCCESS_RATE = 0.98
MIN_SAVING_VS_GREEDY = 0.10
MIN_SAVING_VS_J217 = 0.07
MAX_GAP_VS_OPTIMAL = 0.05
MAX_GAP_VS_ENTROPY = 0.02

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_DIR = ROOT / "notes" / "results"


def protocol_config() -> dict[str, Any]:
    """Return the canonical J219 protocol configuration."""
    return {
        "experiment": EXPERIMENT_NAME,
        "train_input": TRAIN_INPUT_FILE,
        "train_seeds": list(TRAIN_SEEDS),
        "eval_input": EVAL_INPUT_FILE,
        "eval_seeds": list(EVAL_SEEDS),
        "j217_controls_input": J217_CONTROLS_FILE,
        "group_size": GROUP_SIZE,
        "num_groups": NUM_GROUPS,
        "rng_formula": "default_rng(seed * 1000 + 41).permutation(512).reshape(64, 8)",
        "coordinate_schema": ["start_x", "start_y", "goal_x", "goal_y"],
        "bits_per_field": j216.BITS_PER_FIELD,
        "num_questions": NUM_QUESTIONS,
        "feature_dim": FEATURE_DIM,
        "feature_def": "histogram of plan multiplicities for k=1..8 divided by 8 per child",
        "label_def": "sum of both child optimal total additional reads (exact DP on train only)",
        "pair_def": "for each reachable mixed node with differing labels, pair each min-label q with every strictly worse legal q; no tie pairs; ordered by (seed, group, mask, q)",
        "model": {
            "arch": "MLP 8 -> 32 tanh -> 1 linear",
            "param_count": 321,
            "dtype": "float32",
            "init": "glorot_uniform, zero bias (identical J217 seed 217)",
            "seed": MODEL_SEED,
            "child_activation": "0 if pure else softplus(linear_output)",
        },
        "training": {
            "optimizer": "adam",
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "root_batch_size": ROOT_BATCH_SIZE,
            "deeper_batch_size": DEEPER_BATCH_SIZE,
            "with_replacement": True,
            "num_updates": NUM_UPDATES,
            "loss": "mean softplus(score_better - score_worse) over pairs",
            "checkpoint": "final only (no weights saved)",
        },
        "inference": {
            "scorer": "sum child scores (0 if pure else softplus(linear)); tie smallest q",
            "lookahead": "none",
        },
        "gates": {
            "all_resolved": True,
            "exact_plan_agreement": True,
            "min_success_rate": MIN_SUCCESS_RATE,
            "min_saving_vs_greedy": MIN_SAVING_VS_GREEDY,
            "min_saving_vs_j217": MIN_SAVING_VS_J217,
            "max_gap_vs_optimal": MAX_GAP_VS_OPTIMAL,
            "competitive_max_gap_vs_entropy": MAX_GAP_VS_ENTROPY,
        },
    }


def _softplus_scalar(x: float) -> float:
    if x > 20.0:
        return float(x)
    if x < -20.0:
        return float(math.exp(x))
    return float(math.log1p(math.exp(x)))


def _mask_plans(mask: int, plans: Sequence[int], n: int) -> list[int]:
    return [plans[i] for i in range(n) if (mask >> i) & 1]


def collect_group_ranking_pairs(
    observations: Sequence[Sequence[int]],
    plan_ids: Sequence[int],
) -> tuple[dict[str, list[Any]], dict[str, list[Any]], int]:
    """Run memoized exact DP on one group and emit root vs deeper ranking pairs.

    For each reachable mixed node (including root) and each legal q, label is
    memo[m0] + memo[m1]. For each node with differing labels, pairs every
    minimum-label q with every strictly worse legal q (no tie pairs).
    Ordered by (mask, q_better, q_worse).
    """
    obs_tuples, plans = j216._validate_builder_inputs(observations, plan_ids)
    n = len(obs_tuples)
    q_ones = [0] * NUM_QUESTIONS
    for q in range(NUM_QUESTIONS):
        m = 0
        for i in range(n):
            if j216.read_bit(obs_tuples[i], q) == 1:
                m |= 1 << i
        q_ones[q] = m

    memo: dict[int, int] = {}
    reachable_mixed: set[int] = set()

    def solve(mask: int) -> int:
        if mask in memo:
            return memo[mask]
        sub_plans = _mask_plans(mask, plans, n)
        if len(set(sub_plans)) == 1:
            memo[mask] = 0
            return 0
        reachable_mixed.add(mask)
        count = len(sub_plans)
        best_cost: int | None = None
        for q in range(NUM_QUESTIONS):
            m1 = mask & q_ones[q]
            m0 = mask ^ m1
            if m0 == 0 or m1 == 0:
                continue
            c0 = solve(m0)
            c1 = solve(m1)
            cost = c0 + c1 + count
            if best_cost is None or cost < best_cost:
                best_cost = cost
        res = 0 if best_cost is None else best_cost
        memo[mask] = res
        return res

    full_mask = (1 << n) - 1
    root_cost = solve(full_mask)

    def _empty_bucket() -> dict[str, list[Any]]:
        return {
            "b_h0": [],
            "b_h1": [],
            "b_p0": [],
            "b_p1": [],
            "w_h0": [],
            "w_h1": [],
            "w_p0": [],
            "w_p1": [],
        }

    root_pairs = _empty_bucket()
    deeper_pairs = _empty_bucket()

    for mask in sorted(reachable_mixed):
        legal: list[tuple[int, int, int, int]] = []
        for q in range(NUM_QUESTIONS):
            m1 = mask & q_ones[q]
            m0 = mask ^ m1
            if m0 == 0 or m1 == 0:
                continue
            label = memo[m0] + memo[m1]
            legal.append((q, m0, m1, label))

        if len(legal) < 2:
            continue
        labels = [item[3] for item in legal]
        min_label = min(labels)
        if all(lbl == min_label for lbl in labels):
            continue

        # Precompute child histograms and purity flags for this node
        node_info: dict[int, tuple[np.ndarray, bool, np.ndarray, bool]] = {}
        for q, m0, m1, _lbl in legal:
            p0_plans = _mask_plans(m0, plans, n)
            p1_plans = _mask_plans(m1, plans, n)
            p0_pure = len(set(p0_plans)) == 1
            p1_pure = len(set(p1_plans)) == 1
            h0 = (
                np.zeros(FEATURE_DIM, dtype=np.float32)
                if p0_pure
                else j217.plan_multiplicity_histogram(p0_plans)
            )
            h1 = (
                np.zeros(FEATURE_DIM, dtype=np.float32)
                if p1_pure
                else j217.plan_multiplicity_histogram(p1_plans)
            )
            node_info[q] = (h0, p0_pure, h1, p1_pure)

        bucket = root_pairs if mask == full_mask else deeper_pairs
        best_qs = [q for q, _m0, _m1, lbl in legal if lbl == min_label]
        worse_qs = [q for q, _m0, _m1, lbl in legal if lbl > min_label]

        for qb in best_qs:
            bh0, bp0, bh1, bp1 = node_info[qb]
            for qw in worse_qs:
                wh0, wp0, wh1, wp1 = node_info[qw]
                bucket["b_h0"].append(bh0)
                bucket["b_h1"].append(bh1)
                bucket["b_p0"].append(bp0)
                bucket["b_p1"].append(bp1)
                bucket["w_h0"].append(wh0)
                bucket["w_h1"].append(wh1)
                bucket["w_p0"].append(wp0)
                bucket["w_p1"].append(wp1)

    return root_pairs, deeper_pairs, root_cost


def _bucket_to_arrays(bucket: dict[str, list[Any]]) -> dict[str, np.ndarray]:
    n = len(bucket["b_h0"])
    if n == 0:
        return {
            "b_h0": np.zeros((0, FEATURE_DIM), dtype=np.float32),
            "b_h1": np.zeros((0, FEATURE_DIM), dtype=np.float32),
            "b_p0": np.zeros((0,), dtype=bool),
            "b_p1": np.zeros((0,), dtype=bool),
            "w_h0": np.zeros((0, FEATURE_DIM), dtype=np.float32),
            "w_h1": np.zeros((0, FEATURE_DIM), dtype=np.float32),
            "w_p0": np.zeros((0,), dtype=bool),
            "w_p1": np.zeros((0,), dtype=bool),
        }
    return {
        "b_h0": np.stack(bucket["b_h0"], axis=0).astype(np.float32),
        "b_h1": np.stack(bucket["b_h1"], axis=0).astype(np.float32),
        "b_p0": np.asarray(bucket["b_p0"], dtype=bool),
        "b_p1": np.asarray(bucket["b_p1"], dtype=bool),
        "w_h0": np.stack(bucket["w_h0"], axis=0).astype(np.float32),
        "w_h1": np.stack(bucket["w_h1"], axis=0).astype(np.float32),
        "w_p0": np.asarray(bucket["w_p0"], dtype=bool),
        "w_p1": np.asarray(bucket["w_p1"], dtype=bool),
    }


def build_training_dataset(
    results_dir: Path,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Build ranking pair dataset from J204 reply-check.json seeds 229..231 ONLY."""
    train_path = results_dir / TRAIN_INPUT_FILE
    raw = train_path.read_bytes()
    train_sha = hashlib.sha256(raw).hexdigest()
    payload = json.loads(raw.decode("utf-8"))

    by_seed = {int(rec["seed"]): rec for rec in payload["seeds"]}
    if sorted(by_seed.keys()) != list(TRAIN_SEEDS):
        raise ValueError(f"expected train seeds {TRAIN_SEEDS}, got {sorted(by_seed.keys())}")

    keys = ("b_h0", "b_h1", "b_p0", "b_p1", "w_h0", "w_h1", "w_p0", "w_p1")
    all_root: dict[str, list[Any]] = {k: [] for k in keys}
    all_deeper: dict[str, list[Any]] = {k: [] for k in keys}
    per_seed_root: dict[str, int] = {}
    per_seed_deeper: dict[str, int] = {}
    groups_checked = 0

    for seed in TRAIN_SEEDS:
        rec = by_seed[seed]
        obs_bins = j216.reconstruct_clean_bins(seed, rec)
        pred_sq = np.asarray(rec["arms"]["honest"]["pred_sq_dists"], dtype=np.float64)
        groups = (
            np.random.default_rng(seed * 1000 + RNG_OFFSET)
            .permutation(TOTAL_CASES)
            .reshape(NUM_GROUPS, GROUP_SIZE)
        )
        s_root = 0
        s_deeper = 0
        for g_idx in range(NUM_GROUPS):
            g_rows = groups[g_idx]
            g_obs = [tuple(int(b) for b in obs_bins[r]) for r in g_rows]
            g_plans = j215.nearest_plans(pred_sq[g_rows])
            r_pairs, d_pairs, root_cost = collect_group_ranking_pairs(g_obs, g_plans)
            ref_tree = j216.build_optimal_tree(g_obs, g_plans)
            ref_cost = j217._tree_total_reads(ref_tree)
            if root_cost != ref_cost:
                raise AssertionError(
                    f"DP root cost mismatch on seed {seed} group {g_idx}: {root_cost} != {ref_cost}"
                )
            for k in keys:
                all_root[k].extend(r_pairs[k])
                all_deeper[k].extend(d_pairs[k])
            s_root += len(r_pairs["b_h0"])
            s_deeper += len(d_pairs["b_h0"])
            groups_checked += 1
        per_seed_root[str(seed)] = s_root
        per_seed_deeper[str(seed)] = s_deeper

    root_arrs = _bucket_to_arrays(all_root)
    deeper_arrs = _bucket_to_arrays(all_deeper)
    n_root = int(root_arrs["b_h0"].shape[0])
    n_deeper = int(deeper_arrs["b_h0"].shape[0])
    meta = {
        "train_input_sha256": train_sha,
        "train_seeds": list(TRAIN_SEEDS),
        "groups_checked": groups_checked,
        "root_costs_matched_j216": True,
        "num_root_pairs": n_root,
        "num_deeper_pairs": n_deeper,
        "num_total_pairs": n_root + n_deeper,
        "per_seed_root_pairs": per_seed_root,
        "per_seed_deeper_pairs": per_seed_deeper,
    }
    return root_arrs, deeper_arrs, meta


def init_and_train_jax(
    root_pairs: dict[str, np.ndarray],
    deeper_pairs: dict[str, np.ndarray],
    seed: int = MODEL_SEED,
    learning_rate: float = LEARNING_RATE,
    root_batch_size: int = ROOT_BATCH_SIZE,
    deeper_batch_size: int = DEEPER_BATCH_SIZE,
    num_updates: int = NUM_UPDATES,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Fit ONE JAX MLP (8->32 tanh->1 linear, 321 params) with pairwise softplus ranking loss."""
    import jax
    import jax.numpy as jnp
    import optax

    key = jax.random.PRNGKey(seed)
    k1, k2, k_loop = jax.random.split(key, 3)

    glorot = jax.nn.initializers.glorot_uniform()
    params = {
        "w1": glorot(k1, (FEATURE_DIM, HIDDEN_DIM), jnp.float32),
        "b1": jnp.zeros((HIDDEN_DIM,), dtype=jnp.float32),
        "w2": glorot(k2, (HIDDEN_DIM, 1), jnp.float32),
        "b2": jnp.zeros((1,), dtype=jnp.float32),
    }
    n_params = sum(int(p.size) for p in params.values())
    if n_params != 321:
        raise AssertionError(f"expected 321 parameters, got {n_params}")

    def child_score(p: dict[str, jax.Array], h: jax.Array, is_pure: jax.Array) -> jax.Array:
        hid = jnp.tanh(h @ p["w1"] + p["b1"])
        raw = (hid @ p["w2"] + p["b2"]).squeeze(-1)
        return jnp.where(is_pure, 0.0, jax.nn.softplus(raw))

    def pair_loss(
        p: dict[str, jax.Array],
        b_h0: jax.Array,
        b_h1: jax.Array,
        b_p0: jax.Array,
        b_p1: jax.Array,
        w_h0: jax.Array,
        w_h1: jax.Array,
        w_p0: jax.Array,
        w_p1: jax.Array,
    ) -> jax.Array:
        s_better = child_score(p, b_h0, b_p0) + child_score(p, b_h1, b_p1)
        s_worse = child_score(p, w_h0, w_p0) + child_score(p, w_h1, w_p1)
        return jnp.mean(jax.nn.softplus(s_better - s_worse))

    optimizer = optax.adam(learning_rate)
    opt_state = optimizer.init(params)

    r_j = {k: jnp.asarray(v) for k, v in root_pairs.items()}
    d_j = {k: jnp.asarray(v) for k, v in deeper_pairs.items()}
    n_root = int(root_pairs["b_h0"].shape[0])
    n_deeper = int(deeper_pairs["b_h0"].shape[0])

    @jax.jit
    def step(
        p: dict[str, jax.Array],
        state: Any,
        r_idx: jax.Array,
        d_idx: jax.Array,
    ) -> tuple[dict[str, jax.Array], Any, jax.Array]:
        def loss_fn(params_in: dict[str, jax.Array]) -> jax.Array:
            bh0 = jnp.concatenate([r_j["b_h0"][r_idx], d_j["b_h0"][d_idx]], axis=0)
            bh1 = jnp.concatenate([r_j["b_h1"][r_idx], d_j["b_h1"][d_idx]], axis=0)
            bp0 = jnp.concatenate([r_j["b_p0"][r_idx], d_j["b_p0"][d_idx]], axis=0)
            bp1 = jnp.concatenate([r_j["b_p1"][r_idx], d_j["b_p1"][d_idx]], axis=0)
            wh0 = jnp.concatenate([r_j["w_h0"][r_idx], d_j["w_h0"][d_idx]], axis=0)
            wh1 = jnp.concatenate([r_j["w_h1"][r_idx], d_j["w_h1"][d_idx]], axis=0)
            wp0 = jnp.concatenate([r_j["w_p0"][r_idx], d_j["w_p0"][d_idx]], axis=0)
            wp1 = jnp.concatenate([r_j["w_p1"][r_idx], d_j["w_p1"][d_idx]], axis=0)
            return pair_loss(params_in, bh0, bh1, bp0, bp1, wh0, wh1, wp0, wp1)

        loss, grads = jax.value_and_grad(loss_fn)(p)
        updates, new_state = optimizer.update(grads, state, p)
        new_p = optax.apply_updates(p, updates)
        return new_p, new_state, loss

    def full_loss(p: dict[str, jax.Array], bucket: dict[str, jax.Array]) -> float:
        return float(
            pair_loss(
                p,
                bucket["b_h0"],
                bucket["b_h1"],
                bucket["b_p0"],
                bucket["b_p1"],
                bucket["w_h0"],
                bucket["w_h1"],
                bucket["w_p0"],
                bucket["w_p1"],
            )
        )

    init_fp = j217.param_fingerprint(
        {k: np.asarray(v, dtype=np.float32) for k, v in params.items()}
    )
    init_root_loss = full_loss(params, r_j)
    init_deeper_loss = full_loss(params, d_j)

    batch_losses: list[float] = []
    for _ in range(num_updates):
        k_loop, kr, kd = jax.random.split(k_loop, 3)
        r_idx = jax.random.randint(kr, (root_batch_size,), 0, n_root)
        d_idx = jax.random.randint(kd, (deeper_batch_size,), 0, n_deeper)
        params, opt_state, loss = step(params, opt_state, r_idx, d_idx)
        batch_losses.append(float(loss))

    final_root_loss = full_loss(params, r_j)
    final_deeper_loss = full_loss(params, d_j)
    params_np = {k: np.asarray(v, dtype=np.float32).copy() for k, v in params.items()}
    frozen_fp = j217.param_fingerprint(params_np)

    train_log = {
        "param_count": n_params,
        "initial_root_loss": init_root_loss,
        "final_root_loss": final_root_loss,
        "initial_deeper_loss": init_deeper_loss,
        "final_deeper_loss": final_deeper_loss,
        "first_batch_loss": batch_losses[0],
        "last_batch_loss": batch_losses[-1],
        "min_batch_loss": float(min(batch_losses)),
        "init_fingerprint": init_fp,
        "frozen_fingerprint_before_eval": frozen_fp,
    }
    return params_np, train_log


def make_numpy_scorer(params: dict[str, np.ndarray]) -> Callable[[np.ndarray], float]:
    """Create a pure-NumPy inference scorer: softplus(linear output) for impure children."""
    w1 = np.asarray(params["w1"], dtype=np.float32)
    b1 = np.asarray(params["b1"], dtype=np.float32)
    w2 = np.asarray(params["w2"], dtype=np.float32)
    b2 = np.asarray(params["b2"], dtype=np.float32)

    def score(hist: np.ndarray) -> float:
        x = np.asarray(hist, dtype=np.float32)
        h = np.tanh(x @ w1 + b1)
        raw = float((h @ w2 + b2).item())
        return _softplus_scalar(raw)

    return score


def build_scored_tree(
    observations: Sequence[Sequence[int]],
    plan_ids: Sequence[int],
    score_fn: Callable[[np.ndarray], float],
    record_decisions: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Build query tree using ONLY the learned child scorer (no DP / lookahead).

    Records full-precision candidate scores.
    """
    obs_tuples, plans = j216._validate_builder_inputs(observations, plan_ids)
    n = len(obs_tuples)
    q_ones = [0] * NUM_QUESTIONS
    for q in range(NUM_QUESTIONS):
        m = 0
        for i in range(n):
            if j216.read_bit(obs_tuples[i], q) == 1:
                m |= 1 << i
        q_ones[q] = m

    decisions: list[dict[str, Any]] = []

    def child_cost(sub_plans: Sequence[int]) -> float:
        if len(set(sub_plans)) == 1:
            return 0.0
        hist = j217.plan_multiplicity_histogram(sub_plans)
        return max(0.0, float(score_fn(hist)))

    def solve(mask: int) -> dict[str, Any]:
        indices = j216._mask_to_indices(mask, n)
        sub_plans = [plans[i] for i in indices]
        unique_plans = sorted(set(sub_plans))
        if len(unique_plans) == 1:
            return {"plan": unique_plans[0], "indices": indices}

        best_score: float | None = None
        best_q: int | None = None
        best_split: tuple[int, int] | None = None
        candidates: list[list[Any]] = []

        for q in range(NUM_QUESTIONS):
            m1 = mask & q_ones[q]
            m0 = mask ^ m1
            if m0 == 0 or m1 == 0:
                continue
            p0 = _mask_plans(m0, plans, n)
            p1 = _mask_plans(m1, plans, n)
            s = child_cost(p0) + child_cost(p1)
            if record_decisions:
                candidates.append([q, float(s)])
            if best_score is None or s < best_score:
                best_score = s
                best_q = q
                best_split = (m0, m1)

        if best_q is None or best_split is None:
            return {"unresolved": True, "plans": unique_plans, "indices": indices}

        if record_decisions:
            decisions.append({
                "indices": indices,
                "chosen_q": best_q,
                "candidates": candidates,
            })

        m0, m1 = best_split
        return {
            "q": best_q,
            "indices": indices,
            "0": solve(m0),
            "1": solve(m1),
        }

    return solve((1 << n) - 1), decisions


def _depth_distribution(reads: Sequence[int]) -> dict[str, int]:
    from collections import Counter
    counts = Counter(int(r) for r in reads)
    return {str(k): counts[k] for k in sorted(counts)}


def evaluate_on_j213(
    results_dir: Path,
    params: dict[str, np.ndarray],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate frozen ranker on J213 fresh-stops.json (seeds 232..234) using J217 controls."""
    eval_path = results_dir / EVAL_INPUT_FILE
    eval_raw = eval_path.read_bytes()
    eval_sha = hashlib.sha256(eval_raw).hexdigest()
    eval_payload = json.loads(eval_raw.decode("utf-8"))
    j213.evaluate_payload(eval_payload)

    j217_path = results_dir / J217_CONTROLS_FILE
    j217_raw = j217_path.read_bytes()
    j217_sha = hashlib.sha256(j217_raw).hexdigest()
    j217_payload = json.loads(j217_raw.decode("utf-8"))
    j217_by_seed = {int(s["seed"]): s for s in j217_payload["seeds"]}

    score_fn = make_numpy_scorer(params)
    seed_results: list[dict[str, Any]] = []

    for rec in eval_payload["seed_records"]:
        seed = int(rec["seed"])
        if seed not in EVAL_SEEDS:
            continue
        obs_bins = j216.reconstruct_clean_bins(seed, rec)
        pred_sq = np.asarray(rec["arms"]["honest"]["pred_sq_dists"], dtype=np.float64)
        true_sq = np.asarray(rec["true_sq_dists"], dtype=np.float64)
        j217_seed = j217_by_seed[seed]

        groups = (
            np.random.default_rng(seed * 1000 + RNG_OFFSET)
            .permutation(TOTAL_CASES)
            .reshape(NUM_GROUPS, GROUP_SIZE)
        )

        arm_names = ("ranker", "j217_mse", "entropy", "greedy", "optimal")
        reads_by_arm: dict[str, list[int]] = {name: [] for name in arm_names}
        resolved_by_arm: dict[str, int] = {name: 0 for name in arm_names}
        exact_by_arm: dict[str, int] = {name: 0 for name in arm_names}
        success_by_arm: dict[str, int] = {name: 0 for name in arm_names}
        all_paths_valid = True
        root_changed_vs_j217 = 0
        group_records: list[dict[str, Any]] = []

        for g_idx in range(NUM_GROUPS):
            g_rows = groups[g_idx]
            g_obs = [tuple(int(b) for b in obs_bins[r]) for r in g_rows]
            g_plans = j215.nearest_plans(pred_sq[g_rows])
            g_true = true_sq[g_rows]

            j217_group = j217_seed["groups"][g_idx]
            if j217_group["nearest"] != g_plans:
                raise AssertionError(
                    f"J217 control group mismatch on seed {seed} group {g_idx}"
                )

            ranker_tree, decisions = build_scored_tree(
                g_obs, g_plans, score_fn, record_decisions=True
            )

            # Compare root decision vs J217 MSE scorer
            j217_root_q = next(
                (d["chosen_q"] for d in j217_group["decisions"] if d["indices"] == list(range(GROUP_SIZE))),
                None,
            )
            ranker_root_q = ranker_tree.get("q")
            if j217_root_q is not None and ranker_root_q != j217_root_q:
                root_changed_vs_j217 += 1

            cases: list[dict[str, Any]] = []
            for local_pos in range(GROUP_SIZE):
                target_obs = g_obs[local_pos]
                oracle = j216.make_bit_oracle(target_obs)
                j217_case = j217_group["cases"][local_pos]
                case_out: dict[str, Any] = {
                    "pos": local_pos,
                    "nearest": g_plans[local_pos],
                }

                # Ranker arm
                emitted, resolved, transcript = j216.execute_coordinate_tree(ranker_tree, oracle)
                if not j216.verify_coordinate_transcript(
                    ranker_tree, target_obs, emitted, resolved, transcript
                ):
                    all_paths_valid = False
                reads = len(transcript)
                reads_by_arm["ranker"].append(reads)
                if resolved:
                    resolved_by_arm["ranker"] += 1
                if resolved and emitted == g_plans[local_pos]:
                    exact_by_arm["ranker"] += 1
                ok = int(
                    resolved
                    and emitted is not None
                    and g_true[local_pos, emitted] <= SUCCESS_SQ_THRESHOLD
                )
                success_by_arm["ranker"] += ok
                case_out["ranker_plan"] = emitted
                case_out["ranker_resolved"] = resolved
                case_out["ranker_reads"] = reads
                case_out["ranker_ok"] = ok
                case_out["ranker_transcript"] = transcript

                # Saved J217 MSE and entropy controls
                for arm_name, prefix in (("j217_mse", "scorer"), ("entropy", "entropy")):
                    c_plan = j217_case[f"{prefix}_plan"]
                    c_res = bool(j217_case[f"{prefix}_resolved"])
                    c_reads = int(j217_case[f"{prefix}_reads"])
                    c_ok = int(j217_case[f"{prefix}_ok"])
                    reads_by_arm[arm_name].append(c_reads)
                    if c_res:
                        resolved_by_arm[arm_name] += 1
                    if c_res and c_plan == g_plans[local_pos]:
                        exact_by_arm[arm_name] += 1
                    success_by_arm[arm_name] += c_ok
                    case_out[f"{arm_name}_reads"] = c_reads
                    case_out[f"{arm_name}_ok"] = c_ok

                # Saved greedy and optimal controls from J217
                for arm_name in ("greedy", "optimal"):
                    c_reads = int(j217_case[f"{arm_name}_reads"])
                    c_ok = int(j217_case[f"{arm_name}_ok"])
                    reads_by_arm[arm_name].append(c_reads)
                    resolved_by_arm[arm_name] += 1
                    exact_by_arm[arm_name] += 1
                    success_by_arm[arm_name] += c_ok
                    case_out[f"{arm_name}_reads"] = c_reads
                    case_out[f"{arm_name}_ok"] = c_ok

                cases.append(case_out)

            group_records.append({
                "g": g_idx,
                "nearest": g_plans,
                "decisions": decisions,
                "cases": cases,
            })

        mean_reads = {name: float(np.mean(reads_by_arm[name])) for name in arm_names}
        total_reads = {name: int(sum(reads_by_arm[name])) for name in arm_names}
        max_depth = {name: int(max(reads_by_arm[name])) for name in arm_names}
        over_three = {name: int(sum(r > 3 for r in reads_by_arm[name])) for name in arm_names}
        success_rates = {name: success_by_arm[name] / TOTAL_CASES for name in arm_names}

        saving_vs_greedy = mean_reads["greedy"] - mean_reads["ranker"]
        saving_vs_j217 = mean_reads["j217_mse"] - mean_reads["ranker"]
        gap_vs_optimal = mean_reads["ranker"] - mean_reads["optimal"]
        gap_vs_entropy = mean_reads["ranker"] - mean_reads["entropy"]

        gates = {
            "all_ranker_resolved": bool(resolved_by_arm["ranker"] == TOTAL_CASES),
            "exact_plan_agreement": bool(exact_by_arm["ranker"] == TOTAL_CASES),
            "success_ge_98": bool(success_rates["ranker"] >= MIN_SUCCESS_RATE),
            "beats_greedy_010": bool(saving_vs_greedy >= MIN_SAVING_VS_GREEDY),
            "beats_j217_007": bool(saving_vs_j217 >= MIN_SAVING_VS_J217),
            "within_optimal_005": bool(gap_vs_optimal <= MAX_GAP_VS_OPTIMAL),
            "all_paths_valid": bool(all_paths_valid),
        }
        gates["pass"] = bool(all(gates.values()))
        gates["competitive_within_entropy_002"] = bool(
            gates["pass"] and gap_vs_entropy <= MAX_GAP_VS_ENTROPY
        )

        seed_results.append({
            "seed": seed,
            "total_cases": TOTAL_CASES,
            "root_decisions_changed_vs_j217": root_changed_vs_j217,
            "resolved_counts": resolved_by_arm,
            "exact_match_counts": exact_by_arm,
            "success_counts": success_by_arm,
            "success_rates": success_rates,
            "total_reads": total_reads,
            "mean_reads": mean_reads,
            "max_depth": max_depth,
            "over_three": over_three,
            "read_distribution": {
                name: _depth_distribution(reads_by_arm[name]) for name in arm_names
            },
            "saving_vs_greedy": saving_vs_greedy,
            "saving_vs_j217": saving_vs_j217,
            "gap_vs_optimal": gap_vs_optimal,
            "gap_vs_entropy": gap_vs_entropy,
            "gates": gates,
            "groups": group_records,
        })

    hashes = {
        "eval_input_sha256": eval_sha,
        "j217_controls_sha256": j217_sha,
    }
    return hashes, seed_results


def render_markdown(payload: dict[str, Any]) -> str:
    tr = payload["training"]
    lines = [
        f"# {EXPERIMENT_NAME}",
        "",
        "Pairwise ranking objective with root oversampling (64 root + 64 deeper pairs/batch) "
        "on the same 8 -> 32 tanh -> 1 linear (321 param) scorer capacity as J217.",
        "",
        f"- Overall PASS (all eval seeds): **{'PASS' if payload['overall_pass'] else 'FAIL'}**",
        f"- Competitive test (also <=0.02 above entropy each seed): "
        f"**{'PASS' if payload['competitive_pass'] else 'FAIL'}**",
        f"- Frozen fingerprint matched before/after eval: **{payload['frozen_verified']}**",
        f"- Train pairs: **{tr['num_total_pairs']}** "
        f"({tr['num_root_pairs']} root, {tr['num_deeper_pairs']} deeper), seeds {tr['train_seeds']}",
        f"- Loss (root): {tr['initial_root_loss']:.6f} -> {tr['final_root_loss']:.6f} | "
        f"(deeper): {tr['initial_deeper_loss']:.6f} -> {tr['final_deeper_loss']:.6f}",
        "",
        "| Seed | Root Chg | Exact ID | Success | Ranker Q | J217 Q | Entropy Q | Greedy Q | DP Q | "
        "Save G | Save J217 | Gap DP | Gap E | PASS | Comp |",
        "|-----:|---------:|---------:|---------|---------:|-------:|----------:|---------:|-----:|"
        "-------:|----------:|-------:|------:|:----:|:----:|",
    ]
    for r in payload["seeds"]:
        m = r["mean_reads"]
        sr = r["success_rates"]["ranker"]
        sc = r["success_counts"]["ranker"]
        g = r["gates"]
        lines.append(
            f"| {r['seed']} | {r['root_decisions_changed_vs_j217']}/64 | "
            f"{r['exact_match_counts']['ranker']}/512 | "
            f"{sr*100:.2f}% ({sc}) | "
            f"{m['ranker']:.3f} | {m['j217_mse']:.3f} | {m['entropy']:.3f} | "
            f"{m['greedy']:.3f} | {m['optimal']:.3f} | "
            f"{r['saving_vs_greedy']:+.3f} | {r['saving_vs_j217']:+.3f} | "
            f"{r['gap_vs_optimal']:+.3f} | {r['gap_vs_entropy']:+.3f} | "
            f"{'PASS' if g['pass'] else 'FAIL'} | "
            f"{'PASS' if g['competitive_within_entropy_002'] else 'FAIL'} |"
        )
    lines.extend([
        "",
        "## Scope & Limitations",
        "",
        "- Trained only on J204 `reply-check.json` seeds 229..231; evaluated frozen on "
        "J213 `fresh-stops.json` seeds 232..234.",
        "- Known test worlds used for motivation; no claim of prospective generalization or timing.",
        "- No DP or lookahead during inference. Pure child fixed to 0; impure child `softplus(linear)`.",
        "- No weights saved. Do not claim equivalence.",
        "",
    ])
    return "\n".join(lines)


def run(output_dir: Path, results_dir: Path | None = None) -> dict[str, Any]:
    src_dir = DEFAULT_RESULTS_DIR if results_dir is None else Path(results_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    root_pairs, deeper_pairs, data_meta = build_training_dataset(src_dir)
    params, train_log = init_and_train_jax(root_pairs, deeper_pairs)
    before_fp = train_log["frozen_fingerprint_before_eval"]

    eval_hashes, seed_results = evaluate_on_j213(src_dir, params)
    after_fp = j217.param_fingerprint(params)
    frozen_verified = before_fp == after_fp

    overall_pass = bool(frozen_verified and all(r["gates"]["pass"] for r in seed_results))
    competitive_pass = bool(
        frozen_verified and all(r["gates"]["competitive_within_entropy_002"] for r in seed_results)
    )

    payload = {
        "experiment": EXPERIMENT_NAME,
        "config": protocol_config(),
        "hashes": {
            "train_input_sha256": data_meta["train_input_sha256"],
            **eval_hashes,
        },
        "training": {
            **data_meta,
            **train_log,
            "frozen_fingerprint_after_eval": after_fp,
        },
        "frozen_verified": frozen_verified,
        "seeds": seed_results,
        "overall_pass": overall_pass,
        "competitive_pass": competitive_pass,
    }

    (out_dir / "rank-queries.json").write_text(
        json.dumps(payload, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    (out_dir / "rank-queries.md").write_text(
        render_markdown(payload),
        encoding="utf-8",
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="J219 pairwise query ranking")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = parser.parse_args()
    payload = run(args.output_dir)
    tr = payload["training"]
    print(
        f"{EXPERIMENT_NAME}: overall_pass={payload['overall_pass']} "
        f"competitive_pass={payload['competitive_pass']} "
        f"pairs={tr['num_total_pairs']} (root={tr['num_root_pairs']}, deeper={tr['num_deeper_pairs']}) "
        f"root_loss={tr['initial_root_loss']:.4f}->{tr['final_root_loss']:.4f}"
    )


if __name__ == "__main__":
    main()

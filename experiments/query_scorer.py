"""J217: Query scorer — can a tiny learned scorer replace query-tree search?

Roadmap 05, rung 5. Distills J216 optimal query cost into a small JAX MLP
(8 -> 32 tanh -> 1 linear, 321 parameters) on frozen earlier worlds
(J204 reply-check.json, seeds 229..231). Tests cross-world transfer on
J213 fresh-stops.json (seeds 232..234) without DP during inference.

Usage:
    XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 \\
        orch-res run gpu -- .venv/bin/python -m experiments.query_scorer \\
        [--output-dir notes/results]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from experiments import coordinate_queries as j216
from experiments import fresh_stops as j213
from experiments import plan_groups as j215

EXPERIMENT_NAME = "J217-query-scorer"
TRAIN_INPUT_FILE = "reply-check.json"
EVAL_INPUT_FILE = "fresh-stops.json"
CONTROLS_INPUT_FILE = "coordinate-queries.json"
TRAIN_SEEDS = (229, 230, 231)
EVAL_SEEDS = (232, 233, 234)

GROUP_SIZE = j216.GROUP_SIZE  # 8
NUM_GROUPS = j216.NUM_GROUPS  # 64
TOTAL_CASES = j216.TOTAL_CASES  # 512
RNG_OFFSET = j216.RNG_OFFSET  # 41
NUM_QUESTIONS = j216.NUM_QUESTIONS  # 32
SUCCESS_SQ_THRESHOLD = j216.SUCCESS_SQ_THRESHOLD  # 0.01

FEATURE_DIM = GROUP_SIZE  # 8
HIDDEN_DIM = 32
TARGET_SCALE = 24.0
MODEL_SEED = 217
LEARNING_RATE = 0.003
BATCH_SIZE = 128
NUM_UPDATES = 2000

MIN_SUCCESS_RATE = 0.98
MIN_SAVING_VS_GREEDY = 0.10
MAX_GAP_VS_OPTIMAL = 0.10
MIN_SAVING_VS_ENTROPY = 0.03

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_DIR = ROOT / "notes" / "results"


def protocol_config() -> dict[str, Any]:
    """Return the canonical J217 protocol configuration."""
    return {
        "experiment": EXPERIMENT_NAME,
        "train_input": TRAIN_INPUT_FILE,
        "train_seeds": list(TRAIN_SEEDS),
        "eval_input": EVAL_INPUT_FILE,
        "eval_seeds": list(EVAL_SEEDS),
        "controls_input": CONTROLS_INPUT_FILE,
        "group_size": GROUP_SIZE,
        "num_groups": NUM_GROUPS,
        "rng_formula": "default_rng(seed * 1000 + 41).permutation(512).reshape(64, 8)",
        "coordinate_schema": ["start_x", "start_y", "goal_x", "goal_y"],
        "bits_per_field": j216.BITS_PER_FIELD,
        "num_questions": NUM_QUESTIONS,
        "feature_dim": FEATURE_DIM,
        "feature_def": "histogram of plan multiplicities for k=1..8 divided by 8",
        "target_def": "minimum total additional reads within child / 24 (0 for pure child)",
        "model": {
            "arch": "MLP 8 -> 32 tanh -> 1 linear",
            "param_count": 321,
            "dtype": "float32",
            "init": "glorot_uniform, zero bias",
            "seed": MODEL_SEED,
        },
        "training": {
            "optimizer": "adam",
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "with_replacement": True,
            "num_updates": NUM_UPDATES,
            "loss": "mse",
            "checkpoint": "final only (no weights saved)",
        },
        "inference": {
            "scorer": "sum predicted child costs (pure=0, clamp others >=0); tie smallest q",
            "entropy": "min sum over children (n*log2(n) - sum_k c_k*log2(c_k)), rounded 10 dec; tie smallest q",
            "lookahead": "none",
        },
        "gates": {
            "all_resolved": True,
            "exact_plan_agreement": True,
            "min_success_rate": MIN_SUCCESS_RATE,
            "min_saving_vs_greedy": MIN_SAVING_VS_GREEDY,
            "max_gap_vs_optimal": MAX_GAP_VS_OPTIMAL,
            "stronger_min_saving_vs_entropy": MIN_SAVING_VS_ENTROPY,
        },
    }


def plan_multiplicity_histogram(plan_ids: Sequence[int]) -> np.ndarray:
    """Return 8-dim float32 histogram of plan multiplicities for k=1..8, divided by 8."""
    counts = Counter(int(p) for p in plan_ids)
    hist = np.zeros(FEATURE_DIM, dtype=np.float32)
    for c in counts.values():
        if 1 <= c <= FEATURE_DIM:
            hist[c - 1] += 1.0
        else:
            raise ValueError(f"plan multiplicity out of range 1..{FEATURE_DIM}: {c}")
    hist /= float(FEATURE_DIM)
    return hist


def conditional_entropy_term(plan_ids: Sequence[int]) -> float:
    """Compute n*log2(n) - sum_k c_k*log2(c_k) over plan IDs, with 0*log2(0)=0."""
    n = len(plan_ids)
    if n <= 1:
        return 0.0
    counts = Counter(int(p) for p in plan_ids)
    term = n * math.log2(n)
    for c in counts.values():
        if c > 0:
            term -= c * math.log2(c)
    return term


def entropy_split_score(plans0: Sequence[int], plans1: Sequence[int]) -> float:
    """Total conditional entropy term for a split, rounded to 10 decimals."""
    total = conditional_entropy_term(plans0) + conditional_entropy_term(plans1)
    return round(float(total), 10)


def _tree_total_reads(node: dict[str, Any]) -> int:
    if "q" not in node:
        return 0
    return (
        len(node["indices"])
        + _tree_total_reads(node["0"])
        + _tree_total_reads(node["1"])
    )


def _mask_plans(mask: int, plans: Sequence[int], n: int) -> list[int]:
    return [plans[i] for i in range(n) if (mask >> i) & 1]


def collect_group_dp_examples(
    observations: Sequence[Sequence[int]],
    plan_ids: Sequence[int],
) -> tuple[list[np.ndarray], list[float], int]:
    """Run memoized exact J216 DP on one group and emit child-subset examples.

    Emits one example per nonempty proper child subset reachable during
    exhaustive DP from root (unique per group). Returns (features, targets, root_cost).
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
    reachable_children: set[int] = set()

    def solve(mask: int) -> int:
        if mask in memo:
            return memo[mask]
        sub_plans = _mask_plans(mask, plans, n)
        if len(set(sub_plans)) == 1:
            memo[mask] = 0
            return 0
        count = len(sub_plans)
        best_cost: int | None = None
        for q in range(NUM_QUESTIONS):
            m1 = mask & q_ones[q]
            m0 = mask ^ m1
            if m0 == 0 or m1 == 0:
                continue
            reachable_children.add(m0)
            reachable_children.add(m1)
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
    reachable_children.discard(full_mask)

    features: list[np.ndarray] = []
    targets: list[float] = []
    for mask in sorted(reachable_children):
        sub_plans = _mask_plans(mask, plans, n)
        features.append(plan_multiplicity_histogram(sub_plans))
        targets.append(float(memo[mask]) / TARGET_SCALE)

    return features, targets, root_cost


def build_training_dataset(
    results_dir: Path,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Build training dataset from J204 reply-check.json seeds 229..231 ONLY."""
    train_path = results_dir / TRAIN_INPUT_FILE
    raw = train_path.read_bytes()
    train_sha = hashlib.sha256(raw).hexdigest()
    payload = json.loads(raw.decode("utf-8"))

    by_seed = {int(rec["seed"]): rec for rec in payload["seeds"]}
    if sorted(by_seed.keys()) != list(TRAIN_SEEDS):
        raise ValueError(f"expected train seeds {TRAIN_SEEDS}, got {sorted(by_seed.keys())}")

    all_features: list[np.ndarray] = []
    all_targets: list[float] = []
    per_seed_counts: dict[str, int] = {}
    pure_count = 0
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
        seed_examples = 0
        for g_idx in range(NUM_GROUPS):
            g_rows = groups[g_idx]
            g_obs = [tuple(int(b) for b in obs_bins[r]) for r in g_rows]
            g_plans = j215.nearest_plans(pred_sq[g_rows])
            feats, targs, root_cost = collect_group_dp_examples(g_obs, g_plans)
            ref_tree = j216.build_optimal_tree(g_obs, g_plans)
            ref_cost = _tree_total_reads(ref_tree)
            if root_cost != ref_cost:
                raise AssertionError(
                    f"DP root cost mismatch on seed {seed} group {g_idx}: {root_cost} != {ref_cost}"
                )
            all_features.extend(feats)
            all_targets.extend(targs)
            seed_examples += len(feats)
            pure_count += sum(1 for t in targs if t == 0.0)
            groups_checked += 1
        per_seed_counts[str(seed)] = seed_examples

    x = np.stack(all_features, axis=0).astype(np.float32)
    y = np.asarray(all_targets, dtype=np.float32)
    meta = {
        "train_input_sha256": train_sha,
        "train_seeds": list(TRAIN_SEEDS),
        "groups_checked": groups_checked,
        "root_costs_matched_j216": True,
        "num_examples": int(x.shape[0]),
        "num_pure_examples": int(pure_count),
        "per_seed_examples": per_seed_counts,
        "target_min": float(y.min()),
        "target_max": float(y.max()),
        "target_mean": float(y.mean()),
    }
    return x, y, meta


def param_fingerprint(params: dict[str, Any]) -> str:
    """Compute SHA-256 fingerprint of float32 model parameters."""
    h = hashlib.sha256()
    for name in ("w1", "b1", "w2", "b2"):
        arr = np.asarray(params[name], dtype=np.float32)
        h.update(name.encode("ascii"))
        h.update(arr.tobytes())
    return h.hexdigest()


def count_params(params: dict[str, Any]) -> int:
    return int(sum(np.asarray(v).size for v in params.values()))


def init_and_train_jax(
    x_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = MODEL_SEED,
    learning_rate: float = LEARNING_RATE,
    batch_size: int = BATCH_SIZE,
    num_updates: int = NUM_UPDATES,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Fit ONE JAX MLP (8->32 tanh->1 linear, 321 params) with Adam MSE."""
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

    def forward(p: dict[str, jax.Array], x: jax.Array) -> jax.Array:
        h = jnp.tanh(x @ p["w1"] + p["b1"])
        return (h @ p["w2"] + p["b2"]).squeeze(-1)

    def loss_fn(p: dict[str, jax.Array], xb: jax.Array, yb: jax.Array) -> jax.Array:
        pred = forward(p, xb)
        return jnp.mean((pred - yb) ** 2)

    optimizer = optax.adam(learning_rate)
    opt_state = optimizer.init(params)

    x_j = jnp.asarray(x_train, dtype=jnp.float32)
    y_j = jnp.asarray(y_train, dtype=jnp.float32)
    n_train = int(x_train.shape[0])

    @jax.jit
    def step(
        p: dict[str, jax.Array],
        state: Any,
        idx: jax.Array,
    ) -> tuple[dict[str, jax.Array], Any, jax.Array]:
        xb = x_j[idx]
        yb = y_j[idx]
        loss, grads = jax.value_and_grad(loss_fn)(p, xb, yb)
        updates, new_state = optimizer.update(grads, state, p)
        new_p = optax.apply_updates(p, updates)
        return new_p, new_state, loss

    initial_mse = float(loss_fn(params, x_j, y_j))
    init_fp = param_fingerprint({k: np.asarray(v, dtype=np.float32) for k, v in params.items()})

    batch_losses: list[float] = []
    for _ in range(num_updates):
        k_loop, k_batch = jax.random.split(k_loop)
        idx = jax.random.randint(k_batch, (batch_size,), 0, n_train)
        params, opt_state, loss = step(params, opt_state, idx)
        batch_losses.append(float(loss))

    final_mse = float(loss_fn(params, x_j, y_j))
    params_np = {k: np.asarray(v, dtype=np.float32).copy() for k, v in params.items()}
    frozen_fp = param_fingerprint(params_np)

    train_log = {
        "param_count": n_params,
        "initial_full_mse": initial_mse,
        "final_full_mse": final_mse,
        "first_batch_loss": batch_losses[0],
        "last_batch_loss": batch_losses[-1],
        "min_batch_loss": float(min(batch_losses)),
        "init_fingerprint": init_fp,
        "frozen_fingerprint_before_eval": frozen_fp,
    }
    return params_np, train_log


def make_numpy_scorer(params: dict[str, np.ndarray]) -> Callable[[np.ndarray], float]:
    """Create a pure-NumPy inference scorer from frozen float32 parameters."""
    w1 = np.asarray(params["w1"], dtype=np.float32)
    b1 = np.asarray(params["b1"], dtype=np.float32)
    w2 = np.asarray(params["w2"], dtype=np.float32)
    b2 = np.asarray(params["b2"], dtype=np.float32)

    def score(hist: np.ndarray) -> float:
        x = np.asarray(hist, dtype=np.float32)
        h = np.tanh(x @ w1 + b1)
        out = float((h @ w2 + b2).item())
        return max(0.0, out)

    return score


def build_scored_tree(
    observations: Sequence[Sequence[int]],
    plan_ids: Sequence[int],
    score_fn: Callable[[np.ndarray], float],
    record_decisions: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Build query tree using ONLY the learned child scorer (no DP / lookahead)."""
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
        hist = plan_multiplicity_histogram(sub_plans)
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
                candidates.append([q, round(s, 8)])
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


def build_entropy_tree(
    observations: Sequence[Sequence[int]],
    plan_ids: Sequence[int],
) -> dict[str, Any]:
    """Control: conditional entropy split (rounded 10 decimals, ties smallest q)."""
    obs_tuples, plans = j216._validate_builder_inputs(observations, plan_ids)
    n = len(obs_tuples)
    q_ones = [0] * NUM_QUESTIONS
    for q in range(NUM_QUESTIONS):
        m = 0
        for i in range(n):
            if j216.read_bit(obs_tuples[i], q) == 1:
                m |= 1 << i
        q_ones[q] = m

    def solve(mask: int) -> dict[str, Any]:
        indices = j216._mask_to_indices(mask, n)
        unique_plans = sorted({plans[i] for i in indices})
        if len(unique_plans) == 1:
            return {"plan": unique_plans[0], "indices": indices}

        best_score: float | None = None
        best_q: int | None = None
        best_split: tuple[int, int] | None = None

        for q in range(NUM_QUESTIONS):
            m1 = mask & q_ones[q]
            m0 = mask ^ m1
            if m0 == 0 or m1 == 0:
                continue
            p0 = _mask_plans(m0, plans, n)
            p1 = _mask_plans(m1, plans, n)
            s = entropy_split_score(p0, p1)
            if best_score is None or s < best_score:
                best_score = s
                best_q = q
                best_split = (m0, m1)

        if best_q is None or best_split is None:
            return {"unresolved": True, "plans": unique_plans, "indices": indices}

        m0, m1 = best_split
        return {
            "q": best_q,
            "indices": indices,
            "0": solve(m0),
            "1": solve(m1),
        }

    return solve((1 << n) - 1)


def _depth_distribution(reads: Sequence[int]) -> dict[str, int]:
    counts = Counter(int(r) for r in reads)
    return {str(k): counts[k] for k in sorted(counts)}


def evaluate_on_j213(
    results_dir: Path,
    params: dict[str, np.ndarray],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate frozen scorer on J213 fresh-stops.json (seeds 232..234)."""
    eval_path = results_dir / EVAL_INPUT_FILE
    eval_raw = eval_path.read_bytes()
    eval_sha = hashlib.sha256(eval_raw).hexdigest()
    eval_payload = json.loads(eval_raw.decode("utf-8"))
    j213.evaluate_payload(eval_payload)

    controls_path = results_dir / CONTROLS_INPUT_FILE
    controls_raw = controls_path.read_bytes()
    controls_sha = hashlib.sha256(controls_raw).hexdigest()
    controls_payload = json.loads(controls_raw.decode("utf-8"))
    controls_by_seed = {
        int(s["seed"]): s for s in controls_payload["inputs"]["fresh_stops"]["seeds"]
    }

    score_fn = make_numpy_scorer(params)
    seed_results: list[dict[str, Any]] = []

    for rec in eval_payload["seed_records"]:
        seed = int(rec["seed"])
        if seed not in EVAL_SEEDS:
            continue
        obs_bins = j216.reconstruct_clean_bins(seed, rec)
        pred_sq = np.asarray(rec["arms"]["honest"]["pred_sq_dists"], dtype=np.float64)
        true_sq = np.asarray(rec["true_sq_dists"], dtype=np.float64)
        ctrl_seed = controls_by_seed[seed]

        groups = (
            np.random.default_rng(seed * 1000 + RNG_OFFSET)
            .permutation(TOTAL_CASES)
            .reshape(NUM_GROUPS, GROUP_SIZE)
        )

        arm_names = ("scorer", "entropy", "greedy", "optimal")
        reads_by_arm: dict[str, list[int]] = {name: [] for name in arm_names}
        resolved_by_arm: dict[str, int] = {name: 0 for name in arm_names}
        exact_by_arm: dict[str, int] = {name: 0 for name in arm_names}
        success_by_arm: dict[str, int] = {name: 0 for name in arm_names}
        all_paths_valid = True
        group_records: list[dict[str, Any]] = []

        for g_idx in range(NUM_GROUPS):
            g_rows = groups[g_idx]
            g_obs = [tuple(int(b) for b in obs_bins[r]) for r in g_rows]
            g_plans = j215.nearest_plans(pred_sq[g_rows])
            g_true = true_sq[g_rows]

            ctrl_group = ctrl_seed["groups"][g_idx]
            if ctrl_group["nearest"] != g_plans:
                raise AssertionError(
                    f"J216 control group mismatch on seed {seed} group {g_idx}"
                )

            scorer_tree, decisions = build_scored_tree(
                g_obs, g_plans, score_fn, record_decisions=True
            )
            entropy_tree = build_entropy_tree(g_obs, g_plans)

            cases: list[dict[str, Any]] = []
            for local_pos in range(GROUP_SIZE):
                target_obs = g_obs[local_pos]
                oracle = j216.make_bit_oracle(target_obs)
                ctrl_case = ctrl_group["cases"][local_pos]
                case_out: dict[str, Any] = {
                    "pos": local_pos,
                    "nearest": g_plans[local_pos],
                }

                for name, tree in (("scorer", scorer_tree), ("entropy", entropy_tree)):
                    emitted, resolved, transcript = j216.execute_coordinate_tree(tree, oracle)
                    if not j216.verify_coordinate_transcript(
                        tree, target_obs, emitted, resolved, transcript
                    ):
                        all_paths_valid = False
                    reads = len(transcript)
                    reads_by_arm[name].append(reads)
                    if resolved:
                        resolved_by_arm[name] += 1
                    if resolved and emitted == g_plans[local_pos]:
                        exact_by_arm[name] += 1
                    ok = int(
                        resolved
                        and emitted is not None
                        and g_true[local_pos, emitted] <= SUCCESS_SQ_THRESHOLD
                    )
                    success_by_arm[name] += ok
                    case_out[f"{name}_plan"] = emitted
                    case_out[f"{name}_resolved"] = resolved
                    case_out[f"{name}_reads"] = reads
                    case_out[f"{name}_ok"] = ok
                    case_out[f"{name}_transcript"] = transcript

                # Saved J216 controls: greedy and optimal (called "primary" in J216)
                for name, prefix in (("greedy", "greedy"), ("optimal", "primary")):
                    emitted = ctrl_case[f"{prefix}_plan"]
                    resolved = bool(ctrl_case[f"{prefix}_resolved"])
                    reads = int(ctrl_case[f"{prefix}_reads"])
                    ok = int(ctrl_case[f"{prefix}_ok"])
                    reads_by_arm[name].append(reads)
                    if resolved:
                        resolved_by_arm[name] += 1
                    if resolved and emitted == g_plans[local_pos]:
                        exact_by_arm[name] += 1
                    success_by_arm[name] += ok
                    case_out[f"{name}_reads"] = reads
                    case_out[f"{name}_ok"] = ok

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

        saving_vs_greedy = mean_reads["greedy"] - mean_reads["scorer"]
        gap_vs_optimal = mean_reads["scorer"] - mean_reads["optimal"]
        saving_vs_entropy = mean_reads["entropy"] - mean_reads["scorer"]

        gates = {
            "all_scorer_resolved": bool(resolved_by_arm["scorer"] == TOTAL_CASES),
            "exact_plan_agreement": bool(exact_by_arm["scorer"] == TOTAL_CASES),
            "success_ge_98": bool(success_rates["scorer"] >= MIN_SUCCESS_RATE),
            "beats_greedy_010": bool(saving_vs_greedy >= MIN_SAVING_VS_GREEDY),
            "within_optimal_010": bool(gap_vs_optimal <= MAX_GAP_VS_OPTIMAL),
            "all_paths_valid": bool(all_paths_valid),
        }
        gates["pass"] = bool(all(gates.values()))
        gates["stronger_beats_entropy_003"] = bool(
            gates["pass"] and saving_vs_entropy >= MIN_SAVING_VS_ENTROPY
        )

        seed_results.append({
            "seed": seed,
            "total_cases": TOTAL_CASES,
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
            "gap_vs_optimal": gap_vs_optimal,
            "saving_vs_entropy": saving_vs_entropy,
            "gates": gates,
            "groups": group_records,
        })

    hashes = {
        "eval_input_sha256": eval_sha,
        "controls_input_sha256": controls_sha,
    }
    return hashes, seed_results


def render_markdown(payload: dict[str, Any]) -> str:
    tr = payload["training"]
    lines = [
        f"# {EXPERIMENT_NAME}",
        "",
        "Can a tiny JAX MLP (8 -> 32 tanh -> 1 linear, 321 parameters) distilled from "
        "J216 optimal DP costs replace query-tree search across unseen worlds?",
        "",
        f"- Overall PASS (all eval seeds): **{'PASS' if payload['overall_pass'] else 'FAIL'}**",
        f"- Stronger gate (also >=0.03 below entropy each seed): "
        f"**{'PASS' if payload['stronger_pass'] else 'FAIL'}**",
        f"- Frozen fingerprint matched before/after eval: **{payload['frozen_verified']}**",
        f"- Train examples: **{tr['num_examples']}** "
        f"({tr['num_pure_examples']} pure), seeds {tr['train_seeds']}, "
        f"MSE {tr['initial_full_mse']:.6f} -> {tr['final_full_mse']:.6f}",
        "",
        "| Seed | Resolved | Exact ID | Success | Scorer Q | Entropy Q | Greedy Q | DP Q | "
        "Save vs G | Gap vs DP | Save vs E | MaxD (S/E/G/O) | PASS | Stronger |",
        "|-----:|---------:|---------:|---------|---------:|----------:|---------:|-----:|"
        "----------:|----------:|----------:|---------------:|:----:|:--------:|",
    ]
    for r in payload["seeds"]:
        m = r["mean_reads"]
        sr = r["success_rates"]["scorer"]
        sc = r["success_counts"]["scorer"]
        g = r["gates"]
        md = r["max_depth"]
        lines.append(
            f"| {r['seed']} | {r['resolved_counts']['scorer']}/512 | "
            f"{r['exact_match_counts']['scorer']}/512 | "
            f"{sr*100:.2f}% ({sc}) | "
            f"{m['scorer']:.3f} | {m['entropy']:.3f} | {m['greedy']:.3f} | {m['optimal']:.3f} | "
            f"{r['saving_vs_greedy']:+.3f} | {r['gap_vs_optimal']:+.3f} | "
            f"{r['saving_vs_entropy']:+.3f} | "
            f"{md['scorer']}/{md['entropy']}/{md['greedy']}/{md['optimal']} | "
            f"{'PASS' if g['pass'] else 'FAIL'} | "
            f"{'PASS' if g['stronger_beats_entropy_003'] else 'FAIL'} |"
        )
    lines.extend([
        "",
        "## Scope & Limitations",
        "",
        "- Trained only on J204 `reply-check.json` seeds 229..231; evaluated frozen on "
        "J213 `fresh-stops.json` seeds 232..234.",
        "- No DP or lookahead during inference. Pure child fixed to cost 0; "
        "predicted child costs clamped >= 0.",
        "- No weights saved. No timing claims.",
        "",
    ])
    return "\n".join(lines)


def run(output_dir: Path, results_dir: Path | None = None) -> dict[str, Any]:
    src_dir = DEFAULT_RESULTS_DIR if results_dir is None else Path(results_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    x_train, y_train, data_meta = build_training_dataset(src_dir)
    params, train_log = init_and_train_jax(x_train, y_train)
    before_fp = train_log["frozen_fingerprint_before_eval"]

    eval_hashes, seed_results = evaluate_on_j213(src_dir, params)
    after_fp = param_fingerprint(params)
    frozen_verified = before_fp == after_fp

    overall_pass = bool(frozen_verified and all(r["gates"]["pass"] for r in seed_results))
    stronger_pass = bool(
        frozen_verified and all(r["gates"]["stronger_beats_entropy_003"] for r in seed_results)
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
        "stronger_pass": stronger_pass,
    }

    (out_dir / "query-scorer.json").write_text(
        json.dumps(payload, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    (out_dir / "query-scorer.md").write_text(
        render_markdown(payload),
        encoding="utf-8",
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="J217 query scorer distillation")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = parser.parse_args()
    payload = run(args.output_dir)
    tr = payload["training"]
    print(
        f"{EXPERIMENT_NAME}: overall_pass={payload['overall_pass']} "
        f"stronger_pass={payload['stronger_pass']} frozen={payload['frozen_verified']}"
    )
    print(
        f"  train: examples={tr['num_examples']} pure={tr['num_pure_examples']} "
        f"params={tr['param_count']} mse={tr['initial_full_mse']:.6f}->{tr['final_full_mse']:.6f}"
    )
    for r in payload["seeds"]:
        m = r["mean_reads"]
        print(
            f"  seed {r['seed']}: scorer={m['scorer']:.3f} entropy={m['entropy']:.3f} "
            f"greedy={m['greedy']:.3f} dp={m['optimal']:.3f} "
            f"saveG={r['saving_vs_greedy']:+.3f} gapDP={r['gap_vs_optimal']:+.3f} "
            f"saveE={r['saving_vs_entropy']:+.3f} "
            f"ok={r['success_counts']['scorer']}/512 "
            f"pass={r['gates']['pass']} stronger={r['gates']['stronger_beats_entropy_003']}"
        )


if __name__ == "__main__":
    main()

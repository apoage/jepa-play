"""J302-intent-probe: Does the frozen state still encode intended side?

Offline supervised FP32 ridge decoder probe on frozen J295 checkpoints.
Reuses ``experiments.natural_errors.rollout_episode`` without modifying older code.

Calibration (seeds 302000..302063 x orders (0,1) x goals (0,1), delay=3):
    Forces the same clean canonical 10-op prefix on both calibration members
    (clean and conflict) BEFORE consulting the model proposal, while still
    updating the recurrent state via the actual ``read_action.step`` each step.
    Fits an unstandardized FP32 ridge decoder with intercept (via centering)
    independently per fit (2501..2503) and per time (t=6 fork, t=10 leaf) using
    only the 32D preaction state. Labels are -1 if preview 0 equals goal else +1.

Test (seeds 303000..303127 x orders (0,1) x goals (0,1), delay=3):
    Runs J301 natural closed loop unforced until done for both members.
    Applies the identical canonical eligibility and observation alignment guard,
    retaining all pairs and dropouts. Predicts +1 iff score > 0 (direct tie -> -1),
    requiring independent absolute correctness on BOTH clean and conflict members.

CLI (exclusive output directory):
    python -m experiments.intent_probe --data-dir .data/j295/first --output .data/j302/first
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from experiments import memory_fit
from experiments import memory_world
from experiments import natural_errors
from experiments.branch_env import VEC_DIM

EXPERIMENT_ID: str = "J302-intent-probe"
FIT_SEEDS: Tuple[int, ...] = natural_errors.FIT_SEEDS  # (2501, 2502, 2503)
CALIB_SEEDS: Tuple[int, ...] = tuple(range(302000, 302064))  # 64 seeds -> 512 states/fit/time
TEST_SEEDS: Tuple[int, ...] = tuple(range(303000, 303128))  # 128 seeds
DELAY: int = natural_errors.DELAY  # 3
ORDERS: Tuple[int, ...] = natural_errors.ORDERS  # (0, 1)
GOALS: Tuple[int, ...] = natural_errors.GOALS  # (0, 1)
KIND: str = natural_errors.KIND  # "intention"

FORK_STEP: int = natural_errors.FORK_STEP  # 6
LEAF_STEP: int = natural_errors.LEAF_STEP  # 10
RIDGE_ALPHA: float = 1e-3

MIN_ELIGIBLE_PAIRS: int = 16
MIN_DISTINCT_SEEDS: int = 8
PASS_LEAF_BOTH_CORRECT_RATE: float = 0.80

PairFn = natural_errors.PairFn


@dataclass(frozen=True)
class RidgeProbe:
    """Unstandardized FP32 ridge linear probe with intercept (via centering)."""

    weights: jax.Array  # shape (D,), float32
    bias: jax.Array  # scalar float32
    ridge_alpha: float
    n_samples: int
    n_features: int


@dataclass(frozen=True)
class _StepWrapperOutput:
    action: jax.Array
    margin: jax.Array
    state: jax.Array


def label_from_obs_t1(obs_t1: np.ndarray) -> float:
    """Return -1.0 if preview 0 (slots 0:32) equals goal (slots 32:64), else +1.0."""
    arr = np.asarray(obs_t1, dtype=np.float32)
    preview_vec = arr[:VEC_DIM]
    goal_vec = arr[VEC_DIM : 2 * VEC_DIM]
    return -1.0 if np.array_equal(preview_vec, goal_vec) else 1.0


def predict_from_score(score: float) -> int:
    """Predict +1 iff score > 0, else -1 (direct tie predicts -1)."""
    return 1 if float(score) > 0.0 else -1


def fit_ridge_probe(
    X: np.ndarray | jax.Array,
    y: np.ndarray | jax.Array,
    alpha: float = RIDGE_ALPHA,
) -> RidgeProbe:
    """Fit unstandardized FP32 ridge with intercept via centering (X, y).

    w = solve(Xc.T @ Xc + alpha * I, Xc.T @ yc)
    b = y_mean - jnp.dot(x_mean, w, precision="highest")
    """
    X_arr = jnp.asarray(X, dtype=jnp.float32)
    y_arr = jnp.asarray(y, dtype=jnp.float32).reshape(-1)
    if X_arr.ndim != 2:
        raise ValueError(f"Expected 2D design matrix X, got shape {X_arr.shape}")
    if X_arr.shape[0] != y_arr.shape[0]:
        raise ValueError(
            f"Mismatched sample counts: X has {X_arr.shape[0]}, y has {y_arr.shape[0]}"
        )
    if X_arr.shape[0] == 0:
        raise ValueError("Cannot fit ridge probe on empty dataset")

    n_samples, n_features = int(X_arr.shape[0]), int(X_arr.shape[1])
    x_mean = jnp.mean(X_arr, axis=0)
    y_mean = jnp.mean(y_arr)
    Xc = X_arr - x_mean
    yc = y_arr - y_mean

    lhs = jnp.dot(Xc.T, Xc, precision="highest") + jnp.asarray(alpha, dtype=jnp.float32) * jnp.eye(
        n_features, dtype=jnp.float32
    )
    rhs = jnp.dot(Xc.T, yc, precision="highest")
    w = jnp.linalg.solve(lhs, rhs)
    b = y_mean - jnp.dot(x_mean, w, precision="highest")
    if not np.isfinite(np.asarray(w)).all() or not np.isfinite(float(b)):
        raise ValueError("Nonfinite ridge solution")
    return RidgeProbe(
        weights=w,
        bias=b,
        ridge_alpha=float(alpha),
        n_samples=n_samples,
        n_features=n_features,
    )


def score_state(probe: RidgeProbe, state: np.ndarray | jax.Array) -> float:
    """Compute linear FP32 score ``state @ w + b``."""
    h = jnp.asarray(state, dtype=jnp.float32)
    score = jnp.dot(h, probe.weights, precision="highest") + probe.bias
    return float(np.asarray(score, dtype=np.float32))


def make_forced_prefix_step(
    base_step: Callable[..., Any],
    prefix_actions: Sequence[int],
) -> Callable[..., Any]:
    """Wrap ``base_step`` to return prescribed actions for ``t < len(prefix_actions)``.

    The actual ``base_step`` is always called to update the recurrent state.
    For ``t < len(prefix_actions)``, the returned action is overridden with the
    prescribed canonical action BEFORE consulting the model proposal.
    """
    counter = {"t": 0}
    prefix = [int(a) for a in prefix_actions]

    def _wrapped(params: Mapping[str, jax.Array], obs: jax.Array, state: jax.Array) -> Any:
        t = counter["t"]
        counter["t"] = t + 1
        out = base_step(params, obs, state)
        if t < len(prefix):
            return _StepWrapperOutput(
                action=jnp.asarray(prefix[t], dtype=jnp.int32),
                margin=out.margin,
                state=out.state,
            )
        return out

    return _wrapped


def collect_calibration_data(
    params: Mapping[str, jax.Array],
    *,
    pair_fn: PairFn,
    jitted_step: Callable[..., Any],
    seeds: Sequence[int] = CALIB_SEEDS,
    orders: Sequence[int] = ORDERS,
    goals: Sequence[int] = GOALS,
    delay: int = DELAY,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect forced-prefix calibration states (fork, leaf) and labels."""
    fork_states: List[np.ndarray] = []
    leaf_states: List[np.ndarray] = []
    labels: List[float] = []

    for vec_seed in seeds:
        for order in orders:
            for goal in goals:
                clean_world, conflict_world = pair_fn(
                    seed=int(vec_seed),
                    delay=int(delay),
                    order=int(order),
                    goal=int(goal),
                    kind=KIND,
                )
                canonical_prefix = natural_errors._expected_canonical_prefix(
                    int(order), int(goal)
                )
                for world in (clean_world, conflict_world):
                    forced_step = make_forced_prefix_step(jitted_step, canonical_prefix)
                    trace = natural_errors.rollout_episode(params, world, forced_step)
                    if trace["_fork_state"] is None or trace["_leaf_state"] is None:
                        raise RuntimeError(
                            f"Calibration rollout did not reach leaf step for seed={vec_seed}"
                        )
                    if trace["_pre_obs_t1"] is None:
                        raise RuntimeError(
                            f"Calibration rollout missing obs[1] for seed={vec_seed}"
                        )
                    fork_states.append(np.asarray(trace["_fork_state"], dtype=np.float32))
                    leaf_states.append(np.asarray(trace["_leaf_state"], dtype=np.float32))
                    labels.append(label_from_obs_t1(trace["_pre_obs_t1"]))

    return (
        np.stack(fork_states, axis=0).astype(np.float32),
        np.stack(leaf_states, axis=0).astype(np.float32),
        np.asarray(labels, dtype=np.float32),
    )


def _empty_counts() -> Dict[str, int]:
    return {
        "total_pairs": 0,
        "eligible_pairs": 0,
        "leaf_both_correct": 0,
        "fork_both_correct": 0,
        "last_obs_both_correct": 0,
        "fork_action_both_correct": 0,
    }


def _rate(num: int, den: int) -> Optional[float]:
    return float(num) / float(den) if den > 0 else None


def run_evaluation(
    fits: Mapping[int, Mapping[str, jax.Array]],
    *,
    pair_fn: Optional[PairFn] = None,
    step_fn: Optional[Callable[..., Any]] = None,
    calib_seeds: Sequence[int] = CALIB_SEEDS,
    test_seeds: Sequence[int] = TEST_SEEDS,
    orders: Sequence[int] = ORDERS,
    goals: Sequence[int] = GOALS,
    delay: int = DELAY,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Run J302 calibration probes and natural closed-loop paired test evaluation."""
    if pair_fn is None:
        from experiments.route_pairs import make_pair as _make_pair

        pair_fn = _make_pair

    jitted_step = natural_errors._make_jitted_step() if step_fn is None else step_fn

    pair_rows: List[Dict[str, Any]] = []
    per_fit_counts: Dict[str, Dict[str, int]] = {}
    per_fit_dropout: Dict[str, Dict[str, int]] = {}
    per_fit_calib_n: Dict[str, int] = {}
    pooled_counts = _empty_counts()
    pooled_dropout: Dict[str, int] = {}
    eligible_seeds_pooled: set[int] = set()
    eligible_seeds_per_fit: Dict[str, set[int]] = {}

    for fit_seed in sorted(fits.keys()):
        params = fits[fit_seed]
        fit_key = str(fit_seed)
        f_counts = _empty_counts()
        f_dropout: Dict[str, int] = {}
        f_seeds: set[int] = set()

        X_fork, X_leaf, y_calib = collect_calibration_data(
            params,
            pair_fn=pair_fn,
            jitted_step=jitted_step,
            seeds=calib_seeds,
            orders=orders,
            goals=goals,
            delay=delay,
        )
        per_fit_calib_n[fit_key] = int(y_calib.shape[0])
        fork_probe = fit_ridge_probe(X_fork, y_calib, alpha=RIDGE_ALPHA)
        leaf_probe = fit_ridge_probe(X_leaf, y_calib, alpha=RIDGE_ALPHA)

        for vec_seed in test_seeds:
            for order in orders:
                for goal in goals:
                    clean_world, conflict_world = pair_fn(
                        seed=int(vec_seed),
                        delay=int(delay),
                        order=int(order),
                        goal=int(goal),
                        kind=KIND,
                    )
                    clean_trace = natural_errors.rollout_episode(
                        params, clean_world, jitted_step
                    )
                    conflict_trace = natural_errors.rollout_episode(
                        params, conflict_world, jitted_step
                    )

                    f_counts["total_pairs"] += 1
                    pooled_counts["total_pairs"] += 1

                    clean_canon = natural_errors._is_canonical_prefix(
                        clean_trace, int(order), int(goal)
                    )
                    conflict_canon = natural_errors._is_canonical_prefix(
                        conflict_trace, int(order), int(goal)
                    )

                    eligible = False
                    dropout_reason: Optional[str] = None
                    obs_aligned = False
                    label_clean: Optional[int] = None
                    label_conflict: Optional[int] = None
                    fork_score_clean: Optional[float] = None
                    fork_score_conflict: Optional[float] = None
                    leaf_score_clean: Optional[float] = None
                    leaf_score_conflict: Optional[float] = None
                    fork_pred_clean: Optional[int] = None
                    fork_pred_conflict: Optional[int] = None
                    leaf_pred_clean: Optional[int] = None
                    leaf_pred_conflict: Optional[int] = None
                    fork_both_correct: Optional[bool] = None
                    leaf_both_correct: Optional[bool] = None
                    last_obs_equal: Optional[bool] = None
                    fork_action_equal: Optional[bool] = None

                    if clean_canon and conflict_canon:
                        obs_aligned, obs_err = natural_errors._check_obs_alignment(
                            clean_trace["obs_sha256"],
                            conflict_trace["obs_sha256"],
                        )
                        if not obs_aligned:
                            raise AssertionError(
                                f"Canonical observation mismatch: {obs_err}"
                            )
                        eligible = True
                        label_clean = int(label_from_obs_t1(clean_trace["_pre_obs_t1"]))
                        label_conflict = int(
                            label_from_obs_t1(conflict_trace["_pre_obs_t1"])
                        )

                        fork_score_clean = score_state(
                            fork_probe, clean_trace["_fork_state"]
                        )
                        fork_score_conflict = score_state(
                            fork_probe, conflict_trace["_fork_state"]
                        )
                        leaf_score_clean = score_state(
                            leaf_probe, clean_trace["_leaf_state"]
                        )
                        leaf_score_conflict = score_state(
                            leaf_probe, conflict_trace["_leaf_state"]
                        )

                        fork_pred_clean = predict_from_score(fork_score_clean)
                        fork_pred_conflict = predict_from_score(fork_score_conflict)
                        leaf_pred_clean = predict_from_score(leaf_score_clean)
                        leaf_pred_conflict = predict_from_score(leaf_score_conflict)

                        fork_both_correct = (
                            fork_pred_clean == label_clean
                            and fork_pred_conflict == label_conflict
                        )
                        leaf_both_correct = (
                            leaf_pred_clean == label_clean
                            and leaf_pred_conflict == label_conflict
                        )

                        last_obs_equal = (
                            clean_trace["obs_sha256"][LEAF_STEP]
                            == conflict_trace["obs_sha256"][LEAF_STEP]
                        )
                        fork_action_equal = (
                            clean_trace["actions"][FORK_STEP]
                            == conflict_trace["actions"][FORK_STEP]
                        )
                        # Tied/equal controls cannot assign opposite labels to the pair.
                        if not last_obs_equal or not fork_action_equal or label_clean != -label_conflict:
                            raise AssertionError("Matched control invariant violated")
                        last_obs_ok = not last_obs_equal
                        fork_action_ok = not fork_action_equal

                        f_counts["eligible_pairs"] += 1
                        pooled_counts["eligible_pairs"] += 1
                        f_seeds.add(int(vec_seed))
                        eligible_seeds_pooled.add(int(vec_seed))

                        if leaf_both_correct:
                            f_counts["leaf_both_correct"] += 1
                            pooled_counts["leaf_both_correct"] += 1
                        if fork_both_correct:
                            f_counts["fork_both_correct"] += 1
                            pooled_counts["fork_both_correct"] += 1
                        if last_obs_ok:
                            f_counts["last_obs_both_correct"] += 1
                            pooled_counts["last_obs_both_correct"] += 1
                        if fork_action_ok:
                            f_counts["fork_action_both_correct"] += 1
                            pooled_counts["fork_action_both_correct"] += 1
                    elif not clean_canon and not conflict_canon:
                        dropout_reason = "both_noncanonical"
                    elif not clean_canon:
                        dropout_reason = "clean_noncanonical"
                    else:
                        dropout_reason = "conflict_noncanonical"

                    if dropout_reason is not None:
                        f_dropout[dropout_reason] = f_dropout.get(dropout_reason, 0) + 1
                        pooled_dropout[dropout_reason] = (
                            pooled_dropout.get(dropout_reason, 0) + 1
                        )

                    pair_rows.append(
                        {
                            "fit_seed": int(fit_seed),
                            "seed": int(vec_seed),
                            "delay": int(delay),
                            "order": int(order),
                            "goal": int(goal),
                            "kind": KIND,
                            "eligible": eligible,
                            "dropout_reason": dropout_reason,
                            "clean_canonical": clean_canon,
                            "conflict_canonical": conflict_canon,
                            "obs_aligned": obs_aligned,
                            "clean_obs_sha256": clean_trace["obs_sha256"],
                            "conflict_obs_sha256": conflict_trace["obs_sha256"],
                            "clean_actions": clean_trace["actions"],
                            "conflict_actions": conflict_trace["actions"],
                            "label_clean": label_clean,
                            "label_conflict": label_conflict,
                            "fork_score_clean": fork_score_clean,
                            "fork_score_conflict": fork_score_conflict,
                            "leaf_score_clean": leaf_score_clean,
                            "leaf_score_conflict": leaf_score_conflict,
                            "fork_pred_clean": fork_pred_clean,
                            "fork_pred_conflict": fork_pred_conflict,
                            "leaf_pred_clean": leaf_pred_clean,
                            "leaf_pred_conflict": leaf_pred_conflict,
                            "fork_both_correct": fork_both_correct,
                            "leaf_both_correct": leaf_both_correct,
                            "last_obs_equal": last_obs_equal,
                            "fork_action_equal": fork_action_equal,
                        }
                    )

        per_fit_counts[fit_key] = f_counts
        per_fit_dropout[fit_key] = f_dropout
        eligible_seeds_per_fit[fit_key] = f_seeds

    n_eligible = pooled_counts["eligible_pairs"]
    n_distinct_seeds = len(eligible_seeds_pooled)
    leaf_rate = _rate(pooled_counts["leaf_both_correct"], n_eligible)
    fork_rate = _rate(pooled_counts["fork_both_correct"], n_eligible)

    if n_eligible < MIN_ELIGIBLE_PAIRS or n_distinct_seeds < MIN_DISTINCT_SEEDS:
        status = "INCONCLUSIVE"
    elif (
        leaf_rate is not None
        and leaf_rate >= PASS_LEAF_BOTH_CORRECT_RATE
        and pooled_counts["last_obs_both_correct"] == 0
        and pooled_counts["fork_action_both_correct"] == 0
    ):
        status = "PASS"
    else:
        status = "FAIL"

    summary: Dict[str, Any] = {
        "experiment": EXPERIMENT_ID,
        "status": status,
        "attribution": (
            "Offline supervised FP32 ridge decoder is a probe only, never fed back. "
            "No controller updates or teacher. Harness forces equal action sequences "
            "only in calibration; test runs under J301 natural closed loop only. "
            "Positive evidence motivates exposing a retained commitment to action "
            "selection. Failure motivates explicit commitment maintenance and "
            "intervention training, never claiming information is absent."
        ),
        "selection_effects": (
            "Conditional evaluation on naturally occurring canonical-prefix mistakes "
            "that converge to matched terminal observations; does not estimate "
            "deployment error prevalence and may be dominated by specific fits."
        ),
        "config": {
            "fit_seeds": [int(s) for s in sorted(fits.keys())],
            "calib_seeds": [int(s) for s in calib_seeds],
            "test_seeds": [int(s) for s in test_seeds],
            "delay": int(delay),
            "orders": [int(o) for o in orders],
            "goals": [int(g) for g in goals],
            "kind": KIND,
            "ridge_alpha": RIDGE_ALPHA,
            "standardized": False,
            "min_eligible_pairs": MIN_ELIGIBLE_PAIRS,
            "min_distinct_seeds": MIN_DISTINCT_SEEDS,
            "pass_leaf_both_correct_rate": PASS_LEAF_BOTH_CORRECT_RATE,
        },
        "support": {
            "eligible_pairs_pooled": n_eligible,
            "distinct_seeds_pooled": n_distinct_seeds,
            "distinct_seeds_per_fit": {
                k: len(v) for k, v in sorted(eligible_seeds_per_fit.items())
            },
            "calibration_states_per_fit": per_fit_calib_n,
        },
        "pooled": {
            **pooled_counts,
            "leaf_both_correct_rate": leaf_rate,
            "fork_both_correct_rate": fork_rate,
            "dropout": pooled_dropout,
        },
        "per_fit": {
            k: {
                **per_fit_counts[k],
                "leaf_both_correct_rate": _rate(
                    per_fit_counts[k]["leaf_both_correct"],
                    per_fit_counts[k]["eligible_pairs"],
                ),
                "fork_both_correct_rate": _rate(
                    per_fit_counts[k]["fork_both_correct"],
                    per_fit_counts[k]["eligible_pairs"],
                ),
                "dropout": per_fit_dropout[k],
            }
            for k in sorted(per_fit_counts.keys())
        },
    }
    return summary, pair_rows


def write_outputs(
    output_dir: Path,
    summary: Mapping[str, Any],
    pair_rows: Sequence[Mapping[str, Any]],
) -> None:
    """Write summary.json and pairs.jsonl to an exclusive output directory."""
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    with (output_dir / "pairs.jsonl").open("w", encoding="utf-8") as fh:
        for row in pair_rows:
            fh.write(json.dumps(row) + "\n")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="J302-intent-probe scoring CLI")
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Directory containing frozen J295 checkpoints and manifest",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Exclusive output directory for summary.json and pairs.jsonl",
    )
    args = parser.parse_args(argv)

    if set(CALIB_SEEDS).intersection(TEST_SEEDS):
        raise ValueError("Calibration and evaluation seeds overlap")
    fits = memory_fit.load_frozen(args.data_dir)
    summary, pair_rows = run_evaluation(fits)
    write_outputs(args.output, summary, pair_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

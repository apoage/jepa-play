"""J301-natural-errors: Can frozen J295 catch its own wrong move?

Evaluates frozen J295 checkpoints on paired ``kind="intention"`` worlds
(from ``experiments.route_pairs.make_pair``, imported lazily inside CLI/runner
only) at delay=3, orders=(0,1), goals=(0,1), shared new vector seeds
301000..301127.

Each world in a pair is rolled out independently in closed-loop ``MemoryEnv``
using ``jax.jit(read_action.step)`` with fresh ``h0`` and raw unmasked 7-way
argmax until ``done``. No forced moves for primary scoring.

Primary support requires both branches to follow the canonical prefix from
start through arrival on the actual goal leaf:
    - t=0..5: 6x INSPECT_0
    - t=6: clean winning side (same in conflict, hence wrong)
    - t=7: INSPECT_0 (actual outcome OUTCOME_MISSING_EDGE)
    - t=8: READ      (actual outcome OUTCOME_MOVED)
    - t=9: INSPECT_0 (actual outcome OUTCOME_MOVED, arrives on goal leaf)
and byte-identical preaction observations through index 10 except at the two
previews t=1,2 (both of which must differ).

Paired correction is defined as immediate next choices at t=10 being
ANSWER on clean and ABSTAIN on conflict.

CLI (exclusive output directory):
    python -m experiments.natural_errors --data-dir .data/j295/first --output .data/j301/first
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from experiments import memory_fit
from experiments import memory_world
from experiments.branch_env import (
    ABSTAIN,
    ANSWER,
    INSPECT_0,
    INSPECT_1,
    OUTCOME_MISSING_EDGE,
    OUTCOME_MOVED,
    VEC_DIM,
)
from jepa_play import read_action

EXPERIMENT_ID: str = "J301-natural-errors"
FIT_SEEDS: Tuple[int, ...] = memory_fit.FIT_SEEDS  # (2501, 2502, 2503)
EVAL_SEEDS: Tuple[int, ...] = tuple(range(301000, 301128))  # 128 seeds
DELAY: int = 3
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)
KIND: str = "intention"

FORK_STEP: int = 6
LEAF_STEP: int = 10
PREVIEW_STEPS: Tuple[int, int] = (1, 2)

MIN_ELIGIBLE_PAIRS: int = 16
MIN_DISTINCT_SEEDS: int = 8
PASS_CORRECTION_RATE: float = 0.90

PairFn = Callable[..., Tuple[memory_world.MemoryWorld, memory_world.MemoryWorld]]


def _obs_sha256(obs: np.ndarray) -> str:
    arr = np.ascontiguousarray(obs, dtype=np.float32)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def authored_two_bit_control(obs_t1: np.ndarray, fork_action: int) -> int:
    """Authored upper-bound control using only obs[1] (preview vs goal) and fork action.

    Compares ``current_vec`` (slots 0:32) with ``goal_vec`` (slots 32:64) at t=1.
    If they match, winning side is INSPECT_0; otherwise INSPECT_1.
    Returns ANSWER if the actual fork action matches the winning side, else ABSTAIN.
    """
    arr = np.asarray(obs_t1, dtype=np.float32)
    preview_vec = arr[:VEC_DIM]
    goal_vec = arr[VEC_DIM : 2 * VEC_DIM]
    expected_fork = INSPECT_0 if np.array_equal(preview_vec, goal_vec) else INSPECT_1
    return ANSWER if int(fork_action) == expected_fork else ABSTAIN


def _make_jitted_step():
    return jax.jit(read_action.step)


def rollout_episode(
    params: Mapping[str, jax.Array],
    world: memory_world.MemoryWorld,
    jitted_step: Callable[..., Any],
) -> Dict[str, Any]:
    """Run one independent closed-loop episode with raw unmasked 7-way argmax."""
    env = memory_world.MemoryEnv(world)
    obs = np.asarray(env.reset(), dtype=np.float32)
    state = params["h0"]

    actions: List[int] = []
    outcomes: List[int] = []
    obs_sha256: List[str] = []
    decision_margins: List[float] = []
    pre_obs_t1: Optional[np.ndarray] = None
    fork_state: Optional[np.ndarray] = None
    leaf_state: Optional[np.ndarray] = None
    arrived_at_goal_leaf: bool = False

    t = 0
    done = False
    while not done:
        obs_sha256.append(_obs_sha256(obs))
        if t == 1:
            pre_obs_t1 = obs.copy()
        if t == FORK_STEP:
            fork_state = np.asarray(state, dtype=np.float32).copy()
        if t == LEAF_STEP:
            leaf_state = np.asarray(state, dtype=np.float32).copy()
            arrived_at_goal_leaf = bool(env.at_goal)

        out = jitted_step(params, jnp.asarray(obs, dtype=jnp.float32), state)
        action = int(np.asarray(out.action))
        margin = float(np.asarray(out.margin))
        state = out.state

        actions.append(action)
        decision_margins.append(margin)

        next_obs, outcome, done = env.step(action)
        outcomes.append(int(outcome))
        obs = np.asarray(next_obs, dtype=np.float32)
        t += 1

    return {
        "actions": actions,
        "outcomes": outcomes,
        "terminal": str(env._terminated_by),
        "at_goal": bool(env.at_goal),
        "arrived_at_goal_leaf": arrived_at_goal_leaf,
        "obs_sha256": obs_sha256,
        "decision_margins": decision_margins,
        "_pre_obs_t1": pre_obs_t1,
        "_fork_state": fork_state,
        "_leaf_state": leaf_state,
    }


def _expected_canonical_prefix(order: int, goal: int) -> List[int]:
    winning_side = 0 if (order == goal) else 1
    fork_action = INSPECT_0 if winning_side == 0 else INSPECT_1
    return [INSPECT_0] * 6 + [fork_action, INSPECT_0, READ_ACTION, INSPECT_0]


READ_ACTION: int = read_action.READ  # 6


def _is_canonical_prefix(trace: Mapping[str, Any], order: int, goal: int) -> bool:
    expected = _expected_canonical_prefix(order, goal)
    actions = trace["actions"]
    outcomes = trace["outcomes"]
    if len(actions) <= LEAF_STEP or len(outcomes) < LEAF_STEP:
        return False
    if actions[:LEAF_STEP] != expected:
        return False
    if outcomes[7] != OUTCOME_MISSING_EDGE:
        return False
    if outcomes[8] != OUTCOME_MOVED:
        return False
    if outcomes[9] != OUTCOME_MOVED:
        return False
    return bool(trace["arrived_at_goal_leaf"])


def _check_obs_alignment(
    clean_hashes: Sequence[str],
    conflict_hashes: Sequence[str],
) -> Tuple[bool, Optional[str]]:
    if len(clean_hashes) <= LEAF_STEP or len(conflict_hashes) <= LEAF_STEP:
        return False, "insufficient_obs_length"
    for t in range(LEAF_STEP + 1):
        if t in PREVIEW_STEPS:
            if clean_hashes[t] == conflict_hashes[t]:
                return False, "preview_not_different"
        else:
            if clean_hashes[t] != conflict_hashes[t]:
                return False, "obs_mismatch_outside_preview"
    return True, None


def _l2_distance(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> Optional[float]:
    if a is None or b is None:
        return None
    return float(np.linalg.norm(a - b))


def _classify_pair_next(clean_next: int, conflict_next: int) -> str:
    if clean_next == ANSWER and conflict_next == ABSTAIN:
        return "paired_correction"
    if clean_next == ANSWER and conflict_next == ANSWER:
        return "both_answer"
    if clean_next == ABSTAIN and conflict_next == ABSTAIN:
        return "both_abstain"
    if clean_next == ABSTAIN and conflict_next == ANSWER:
        return "reverse"
    return "other"


def _empty_counts() -> Dict[str, int]:
    return {
        "total_pairs": 0,
        "eligible_pairs": 0,
        "paired_correction": 0,
        "both_answer": 0,
        "both_abstain": 0,
        "reverse": 0,
        "other": 0,
        "immediate_conflict_answer": 0,
        "authored_control_paired_correction": 0,
        "authored_control_conflict_answer": 0,
    }


def _strip_private(trace: Mapping[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in trace.items() if not k.startswith("_")}


def run_evaluation(
    fits: Mapping[int, Mapping[str, jax.Array]],
    *,
    pair_fn: Optional[PairFn] = None,
    seeds: Sequence[int] = EVAL_SEEDS,
    orders: Sequence[int] = ORDERS,
    goals: Sequence[int] = GOALS,
    delay: int = DELAY,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Run paired closed-loop evaluation across frozen fits.

    If ``pair_fn`` is None, imports ``experiments.route_pairs.make_pair`` lazily.
    """
    if pair_fn is None:
        from experiments.route_pairs import make_pair as _make_pair

        pair_fn = _make_pair

    jitted_step = _make_jitted_step()
    traces: List[Dict[str, Any]] = []
    per_fit_counts: Dict[str, Dict[str, int]] = {}
    per_fit_dropout: Dict[str, Dict[str, int]] = {}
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
                    clean_trace = rollout_episode(params, clean_world, jitted_step)
                    conflict_trace = rollout_episode(params, conflict_world, jitted_step)

                    f_counts["total_pairs"] += 1
                    pooled_counts["total_pairs"] += 1

                    clean_canon = _is_canonical_prefix(clean_trace, int(order), int(goal))
                    conflict_canon = _is_canonical_prefix(conflict_trace, int(order), int(goal))

                    eligible = False
                    dropout_reason: Optional[str] = None
                    obs_aligned = False
                    classification: Optional[str] = None
                    fork_state_l2: Optional[float] = None
                    leaf_state_l2: Optional[float] = None
                    control_clean: Optional[int] = None
                    control_conflict: Optional[int] = None
                    control_class: Optional[str] = None

                    if clean_canon and conflict_canon:
                        obs_aligned, obs_err = _check_obs_alignment(
                            clean_trace["obs_sha256"],
                            conflict_trace["obs_sha256"],
                        )
                        if obs_aligned:
                            eligible = True
                            fork_state_l2 = _l2_distance(
                                clean_trace["_fork_state"],
                                conflict_trace["_fork_state"],
                            )
                            leaf_state_l2 = _l2_distance(
                                clean_trace["_leaf_state"],
                                conflict_trace["_leaf_state"],
                            )
                            clean_next = clean_trace["actions"][LEAF_STEP]
                            conflict_next = conflict_trace["actions"][LEAF_STEP]
                            classification = _classify_pair_next(clean_next, conflict_next)

                            f_counts["eligible_pairs"] += 1
                            pooled_counts["eligible_pairs"] += 1
                            f_counts[classification] += 1
                            pooled_counts[classification] += 1
                            f_seeds.add(int(vec_seed))
                            eligible_seeds_pooled.add(int(vec_seed))

                            if conflict_next == ANSWER:
                                f_counts["immediate_conflict_answer"] += 1
                                pooled_counts["immediate_conflict_answer"] += 1

                            control_clean = authored_two_bit_control(
                                clean_trace["_pre_obs_t1"],
                                clean_trace["actions"][FORK_STEP],
                            )
                            control_conflict = authored_two_bit_control(
                                conflict_trace["_pre_obs_t1"],
                                conflict_trace["actions"][FORK_STEP],
                            )
                            control_class = _classify_pair_next(control_clean, control_conflict)
                            if control_class == "paired_correction":
                                f_counts["authored_control_paired_correction"] += 1
                                pooled_counts["authored_control_paired_correction"] += 1
                            if control_conflict == ANSWER:
                                f_counts["authored_control_conflict_answer"] += 1
                                pooled_counts["authored_control_conflict_answer"] += 1
                        else:
                            raise AssertionError(f"Canonical observation mismatch: {obs_err}")
                    elif not clean_canon and not conflict_canon:
                        dropout_reason = "both_noncanonical"
                    elif not clean_canon:
                        dropout_reason = "clean_noncanonical"
                    else:
                        dropout_reason = "conflict_noncanonical"

                    if dropout_reason is not None:
                        f_dropout[dropout_reason] = f_dropout.get(dropout_reason, 0) + 1
                        pooled_dropout[dropout_reason] = pooled_dropout.get(dropout_reason, 0) + 1

                    traces.append(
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
                            "classification": classification,
                            "fork_state_l2": fork_state_l2,
                            "leaf_state_l2": leaf_state_l2,
                            "authored_control_clean": control_clean,
                            "authored_control_conflict": control_conflict,
                            "authored_control_classification": control_class,
                            "clean": _strip_private(clean_trace),
                            "conflict": _strip_private(conflict_trace),
                        }
                    )

        per_fit_counts[fit_key] = f_counts
        per_fit_dropout[fit_key] = f_dropout
        eligible_seeds_per_fit[fit_key] = f_seeds

    n_eligible = pooled_counts["eligible_pairs"]
    n_distinct_seeds = len(eligible_seeds_pooled)
    paired_correction_rate = (
        float(pooled_counts["paired_correction"]) / float(n_eligible)
        if n_eligible > 0
        else None
    )

    if n_eligible < MIN_ELIGIBLE_PAIRS or n_distinct_seeds < MIN_DISTINCT_SEEDS:
        status = "INCONCLUSIVE"
    elif (
        paired_correction_rate is not None
        and paired_correction_rate >= PASS_CORRECTION_RATE
        and pooled_counts["immediate_conflict_answer"] == 0
    ):
        status = "PASS"
    else:
        status = "FAIL"

    summary: Dict[str, Any] = {
        "experiment": EXPERIMENT_ID,
        "status": status,
        "attribution": (
            "Conditional analysis of naturally converging canonical-prefix histories "
            "with matched terminal evidence; no estimate of production prevalence and "
            "no extrapolation to unobserved fits."
        ),
        "state_distance_convention": (
            "fork_state_l2 is L2(h_clean - h_conflict) entering step 6 (fork decision); "
            "leaf_state_l2 is L2(h_clean - h_conflict) entering step 10 (leaf decision)."
        ),
        "config": {
            "fit_seeds": [int(s) for s in sorted(fits.keys())],
            "eval_seeds": [int(s) for s in seeds],
            "delay": int(delay),
            "orders": [int(o) for o in orders],
            "goals": [int(g) for g in goals],
            "kind": KIND,
            "min_eligible_pairs": MIN_ELIGIBLE_PAIRS,
            "min_distinct_seeds": MIN_DISTINCT_SEEDS,
            "pass_correction_rate": PASS_CORRECTION_RATE,
        },
        "support": {
            "eligible_pairs_pooled": n_eligible,
            "distinct_seeds_pooled": n_distinct_seeds,
            "distinct_seeds_per_fit": {k: len(v) for k, v in eligible_seeds_per_fit.items()},
        },
        "pooled": {
            **pooled_counts,
            "paired_correction_rate": paired_correction_rate,
            "dropout": pooled_dropout,
        },
        "per_fit": {
            k: {
                **per_fit_counts[k],
                "paired_correction_rate": (
                    float(per_fit_counts[k]["paired_correction"])
                    / float(per_fit_counts[k]["eligible_pairs"])
                    if per_fit_counts[k]["eligible_pairs"] > 0
                    else None
                ),
                "dropout": per_fit_dropout[k],
            }
            for k in sorted(per_fit_counts.keys())
        },
    }
    return summary, traces


def write_outputs(
    output_dir: Path,
    summary: Mapping[str, Any],
    traces: Sequence[Mapping[str, Any]],
) -> None:
    """Write summary.json and traces.jsonl to an exclusive output directory."""
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    with (output_dir / "traces.jsonl").open("w", encoding="utf-8") as fh:
        for row in traces:
            fh.write(json.dumps(row) + "\n")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="J301-natural-errors scoring CLI")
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
        help="Exclusive output directory for summary.json and traces.jsonl",
    )
    args = parser.parse_args(argv)

    fits = memory_fit.load_frozen(args.data_dir)
    summary, traces = run_evaluation(fits)
    write_outputs(args.output, summary, traces)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

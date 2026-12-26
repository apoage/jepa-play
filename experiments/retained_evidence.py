"""J282-retained-evidence: Is the choice signal gone or miscalibrated?

Post-hoc diagnostic evaluator for frozen J280 joint route models on matched
long (delay-3, budget 8) and short (last neutral node removed, budget 7) tagged
preview quartets. No training, no trial selection, no forced transitions.

At the first reached fork (recognized by ``e0`` / ``FORK_VEC``), measures:
    m = logit(INSPECT_0) - logit(INSPECT_1)

Compares:
    - Fixed zero threshold (``m > 0.0`` -> branch 0, else branch 1)
    - Single frozen calibration midpoint per fit (midpoint between means of
      eligible long ``m`` by true required branch, computed on calibration only
      before test generation)
    - Paired ranking diagnostic (oracle only, never deployable) on eligible
      long pairs with >= 1 wrong choice:
      ``m(first-correct-world) > m(second-correct-world)`` (exact ties fail).

CLI:
    JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \\
        .venv/bin/python -m experiments.retained_evidence \\
        --data-dir .data/j280/first \\
        --output-dir .data/j282/eval
"""

from __future__ import annotations

import argparse
import dataclasses
import gzip
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from experiments import branch_clock as j260
from experiments import branch_env as j257
from experiments import preview_worlds as j279
from experiments import route_eval as j281
from jepa_play import recurrent as j272

EXPERIMENT_ID: str = "J282-retained-evidence"
CALIBRATION_SEED: int = 3101
CALIBRATION_QUARTETS: int = 32
TEST_SEED: int = 3102
TEST_QUARTETS: int = 128
LONG_DELAY: int = 3
SHORT_DELAY: int = 2
LONG_BUDGET: int = 8
SHORT_BUDGET: int = 7

MIN_FAILED_ELIGIBLE_PAIRS: int = 10
READOUT_ORDER_RATE: float = 0.90
READOUT_NET_FIX_RATE: float = 0.50
READOUT_MAX_SHORT_DROP_PP: float = 0.02
RECURRENCE_MAX_ORDER_RATE: float = 0.60

_step = jax.jit(j272.step)


def _hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hash_packed_obs(obs_vec: np.ndarray) -> str:
    arr = np.ascontiguousarray(obs_vec, dtype=np.float32)
    return _hash_bytes(arr.tobytes())


def hash_obs_seq(obs_vecs: Sequence[np.ndarray]) -> str:
    h = hashlib.sha256()
    for v in obs_vecs:
        arr = np.ascontiguousarray(v, dtype=np.float32)
        h.update(arr.tobytes())
    return h.hexdigest()


def is_fork_vec(vec: np.ndarray, atol: float = 1e-6) -> bool:
    return bool(np.allclose(vec, j279.FORK_VEC, atol=atol, rtol=0.0))


def shorten_delay3_world(world: j257.BranchWorld) -> j257.BranchWorld:
    """Create matched shorter version of a delay-3 (tagged or untagged) world.

    Removes ONLY the last neutral node (node 4) by redirecting node 3 edge 0
    to fork node 5. Keeps landmark (node 5, e0), leaf IDs (6, 7), first two
    distractors (nodes 2, 3), vectors, and goals identical.
    """
    node_vecs = dict(world.node_vecs)
    edges = dict(world.edges)

    if 4 not in node_vecs or 5 not in node_vecs or 3 not in node_vecs:
        raise ValueError(
            f"World {world.world_id!r} does not have expected delay-3 nodes 3, 4, 5"
        )
    if not is_fork_vec(node_vecs[5]):
        raise ValueError(
            f"World {world.world_id!r} node 5 is not the e0 fork landmark"
        )
    if edges.get((3, 0)) != 4 or edges.get((4, 0)) != 5:
        raise ValueError(
            f"World {world.world_id!r} does not have expected edges (3,0)->4->5"
        )

    del node_vecs[4]
    del edges[(4, 0)]
    edges[(3, 0)] = 5

    return dataclasses.replace(
        world,
        world_id=f"{world.world_id}_short",
        stratum=f"{world.stratum}_short",
        node_vecs=node_vecs,
        edges=edges,
    )


def optimal_prefix_actions(length: str) -> Tuple[int, ...]:
    """Optimal INSPECT_0 action prefix to reach fork node 5 from tag root -1."""
    if length == "long":
        return (j257.INSPECT_0,) * 6  # -1 -> 0 -> 1 -> 2 -> 3 -> 4 -> 5
    if length == "short":
        return (j257.INSPECT_0,) * 5  # -1 -> 0 -> 1 -> 2 -> 3 -> 5
    raise ValueError(f"Unknown length: {length!r}")


def optimal_full_actions(length: str, winning_side: int) -> Tuple[int, ...]:
    branch = j257.INSPECT_0 if winning_side == 0 else j257.INSPECT_1
    return optimal_prefix_actions(length) + (branch, j257.ANSWER)


def budget_for_length(length: str) -> int:
    if length == "long":
        return LONG_BUDGET
    if length == "short":
        return SHORT_BUDGET
    raise ValueError(f"Unknown length: {length!r}")


@dataclass
class EpisodeRecord:
    """Replayable telemetry for one tagged episode (long or short)."""

    world_id: str
    group_id: str
    length: str
    order: str
    goal_label: str
    correct_side: int
    policy_id: str
    actions: Tuple[int, ...]
    outcomes: Tuple[int, ...]
    ops_used: int
    correct: bool
    fork_reached: bool
    fork_choice: Optional[int]
    fork_correct: bool
    fork_step_idx: Optional[int]
    fork_logits: Optional[Tuple[float, ...]]
    fork_margin: Optional[float]
    fork_obs_hash: Optional[str]
    prefix_optimal: bool
    first_divergence: Optional[int]
    obs_hashes: Tuple[str, ...]
    obs_seq_hash: str
    terminated_by: str


def run_neural_episode(
    world: j257.BranchWorld,
    params: Mapping[str, jax.Array],
    *,
    group_id: str,
    length: str,
    order: str,
    goal_label: str,
    policy_id: str,
) -> Tuple[EpisodeRecord, List[np.ndarray]]:
    """Run one tagged episode to completion using frozen J272 params."""
    max_ops = budget_for_length(length)
    env = j257.BranchEnv(world, max_ops=max_ops)
    obs = env.reset()
    state = params["h0"]

    actions: List[int] = []
    outcomes: List[int] = []
    obs_vecs: List[np.ndarray] = []
    obs_hashes: List[str] = []

    fork_reached = False
    fork_choice: Optional[int] = None
    fork_step_idx: Optional[int] = None
    fork_logits: Optional[Tuple[float, ...]] = None
    fork_margin: Optional[float] = None
    fork_obs_hash: Optional[str] = None

    done = False
    step_idx = 0
    while not done:
        obs_vec = j260.pack(obs)
        obs_vecs.append(obs_vec)
        obs_hashes.append(hash_packed_obs(obs_vec))

        out = _step(params, jnp.asarray(obs_vec, dtype=jnp.float32), state)
        logits_np = np.asarray(out.logits, dtype=np.float32)
        action = int(np.argmax(logits_np))
        state = out.state

        if is_fork_vec(obs.current_vec) and not fork_reached:
            fork_reached = True
            fork_step_idx = step_idx
            fork_logits = tuple(float(x) for x in logits_np)
            fork_margin = float(logits_np[j257.INSPECT_0] - logits_np[j257.INSPECT_1])
            fork_obs_hash = obs_hashes[-1]
            if action == j257.INSPECT_0:
                fork_choice = 0
            elif action == j257.INSPECT_1:
                fork_choice = 1

        obs, outcome, done = env.step(action)
        actions.append(action)
        outcomes.append(int(outcome))
        step_idx += 1

    correct, _premature = env.score()
    opt_prefix = optimal_prefix_actions(length)
    prefix_optimal = (
        fork_reached
        and fork_step_idx == len(opt_prefix)
        and tuple(actions[: len(opt_prefix)]) == opt_prefix
    )
    opt_full = optimal_full_actions(length, world.winning_side)
    div = j281.first_divergence(actions, opt_full)

    rec = EpisodeRecord(
        world_id=world.world_id,
        group_id=group_id,
        length=length,
        order=order,
        goal_label=goal_label,
        correct_side=int(world.winning_side),
        policy_id=policy_id,
        actions=tuple(actions),
        outcomes=tuple(outcomes),
        ops_used=int(env._ops_used),
        correct=bool(correct),
        fork_reached=fork_reached,
        fork_choice=fork_choice,
        fork_correct=bool(fork_reached and fork_choice == world.winning_side),
        fork_step_idx=fork_step_idx,
        fork_logits=fork_logits,
        fork_margin=fork_margin,
        fork_obs_hash=fork_obs_hash,
        prefix_optimal=prefix_optimal,
        first_divergence=div,
        obs_hashes=tuple(obs_hashes),
        obs_seq_hash=hash_obs_seq(obs_vecs),
        terminated_by=str(env._terminated_by),
    )
    return rec, obs_vecs


def verify_script_solves_all(
    quartets: Sequence[j279.PreviewQuartet],
    tagged_fn: Callable[[j257.BranchWorld], j257.BranchWorld],
    script_policy_cls: Callable[[], Any],
) -> Tuple[bool, Dict[str, Any]]:
    """Verify the script policy solves every long and short world exactly."""
    total = 0
    solved = 0
    prefix_match_checked = 0
    prefix_match_ok = 0
    failures: List[str] = []

    for q in quartets:
        for (order, goal_label), world in q.worlds.items():
            long_w = tagged_fn(world)
            short_w = shorten_delay3_world(long_w)

            obs_by_len: Dict[str, List[np.ndarray]] = {}
            for length, w in (("long", long_w), ("short", short_w)):
                total += 1
                max_ops = budget_for_length(length)
                env = j257.BranchEnv(w, max_ops=max_ops)
                obs = env.reset()
                policy = script_policy_cls()
                state = policy.init_state()
                vecs: List[np.ndarray] = []
                done = False
                while not done:
                    vecs.append(j260.pack(obs))
                    action, state = policy.step(obs, state)
                    obs, _outcome, done = env.step(int(action))
                ok, _ = env.score()
                obs_by_len[length] = vecs
                if ok:
                    solved += 1
                else:
                    failures.append(f"{w.world_id}:{length}")

            # Confirm identical pre-fork packed prefixes until extra observation (node 4).
            # Indices 0..4 correspond to nodes -1, 0, 1, 2, 3 (before node 4 vs fork 5).
            long_vecs = obs_by_len["long"]
            short_vecs = obs_by_len["short"]
            if len(long_vecs) >= 5 and len(short_vecs) >= 5:
                prefix_match_checked += 1
                if all(np.array_equal(long_vecs[i], short_vecs[i]) for i in range(5)):
                    prefix_match_ok += 1

    all_ok = (solved == total) and (prefix_match_ok == prefix_match_checked)
    return all_ok, {
        "total_worlds": total,
        "solved": solved,
        "failures": failures,
        "pre_fork_prefix_checked": prefix_match_checked,
        "pre_fork_prefix_ok": prefix_match_ok,
    }


def _evaluate_split_for_fit(
    *,
    policy_id: str,
    params: Mapping[str, jax.Array],
    quartets: Sequence[j279.PreviewQuartet],
    tagged_fn: Callable[[j257.BranchWorld], j257.BranchWorld],
    trace_path: Optional[Path] = None,
) -> Tuple[Dict[str, EpisodeRecord], Dict[str, Any]]:
    """Run one fit on both long and short versions of all quartets in a split."""
    records: Dict[str, EpisodeRecord] = {}
    long_obs_map: Dict[Tuple[str, str, str], List[np.ndarray]] = {}
    short_obs_map: Dict[Tuple[str, str, str], List[np.ndarray]] = {}

    if trace_path is not None:
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        trace_file = gzip.open(trace_path, "wt", encoding="utf-8")
    else:
        trace_file = None

    try:
        for q in quartets:
            for (order, goal_label) in q.presentation_order:
                base_world = q.worlds[(order, goal_label)]
                long_w = tagged_fn(base_world)
                short_w = shorten_delay3_world(long_w)

                for length, w in (("long", long_w), ("short", short_w)):
                    rec, obs_vecs = run_neural_episode(
                        w,
                        params,
                        group_id=q.group_id,
                        length=length,
                        order=order,
                        goal_label=goal_label,
                        policy_id=policy_id,
                    )
                    key = f"{q.group_id}|{length}|{order}|{goal_label}"
                    records[key] = rec
                    if length == "long":
                        long_obs_map[(q.group_id, order, goal_label)] = obs_vecs
                    else:
                        short_obs_map[(q.group_id, order, goal_label)] = obs_vecs

                    if trace_file is not None:
                        trace_file.write(json.dumps(asdict(rec)) + "\n")
    finally:
        if trace_file is not None:
            trace_file.close()

    # Verify identical pre-fork packed prefixes between short and long on common optimal paths.
    common_prefix_checked = 0
    common_prefix_mismatches = 0
    for k in long_obs_map:
        l_vecs = long_obs_map[k]
        s_vecs = short_obs_map[k]
        g, o, gl = k
        l_rec = records[f"{g}|long|{o}|{gl}"]
        s_rec = records[f"{g}|short|{o}|{gl}"]
        if l_rec.prefix_optimal and s_rec.prefix_optimal:
            common_prefix_checked += 1
            if not all(np.array_equal(l_vecs[i], s_vecs[i]) for i in range(5)):
                common_prefix_mismatches += 1

    # Verify identical packed fork inputs within same-goal opposite-order pairs on optimal prefixes.
    fork_input_checked = 0
    fork_input_mismatches = 0
    for q in quartets:
        for goal_label in ("A", "B"):
            for length in ("long", "short"):
                r_ab = records[f"{q.group_id}|{length}|AB|{goal_label}"]
                r_ba = records[f"{q.group_id}|{length}|BA|{goal_label}"]
                if r_ab.prefix_optimal and r_ba.prefix_optimal:
                    fork_input_checked += 1
                    if r_ab.fork_obs_hash != r_ba.fork_obs_hash:
                        fork_input_mismatches += 1

    checks = {
        "common_prefix_checked": common_prefix_checked,
        "common_prefix_mismatches": common_prefix_mismatches,
        "fork_input_checked": fork_input_checked,
        "fork_input_mismatches": fork_input_mismatches,
    }
    return records, checks


def compute_calibration_midpoint(
    records: Mapping[str, EpisodeRecord],
    quartets: Sequence[j279.PreviewQuartet],
) -> Dict[str, Any]:
    """Compute frozen midpoint between means of eligible long m by true branch."""
    m_branch0: List[float] = []
    m_branch1: List[float] = []

    for q in quartets:
        for goal_label in ("A", "B"):
            r_ab = records[f"{q.group_id}|long|AB|{goal_label}"]
            r_ba = records[f"{q.group_id}|long|BA|{goal_label}"]
            both_eligible = (
                r_ab.prefix_optimal
                and r_ba.prefix_optimal
                and r_ab.fork_choice in (0, 1)
                and r_ba.fork_choice in (0, 1)
            )
            if not both_eligible:
                continue
            for r in (r_ab, r_ba):
                if r.fork_margin is None:
                    continue
                if r.correct_side == 0:
                    m_branch0.append(r.fork_margin)
                else:
                    m_branch1.append(r.fork_margin)

    mean0 = float(np.mean(m_branch0)) if m_branch0 else None
    mean1 = float(np.mean(m_branch1)) if m_branch1 else None
    midpoint = (
        float(0.5 * (mean0 + mean1))
        if (mean0 is not None and mean1 is not None)
        else None
    )
    return {
        "n_branch0": len(m_branch0),
        "n_branch1": len(m_branch1),
        "mean_branch0": mean0,
        "mean_branch1": mean1,
        "midpoint": midpoint,
    }


def _length_summary(
    records: Mapping[str, EpisodeRecord],
    quartets: Sequence[j279.PreviewQuartet],
    length: str,
    threshold: Optional[float],
) -> Dict[str, Any]:
    total_eps = 0
    correct_eps = 0
    fork_reached = 0
    div_counts: Dict[str, int] = {}
    action_counts: Dict[str, int] = {}

    all_four_ok = 0

    total_pairs = 0
    eligible_pairs = 0
    ineligible_pairs = 0
    eligible_pair_baseline_ok = 0
    eligible_pair_zero_ok = 0
    eligible_pair_mid_ok = 0
    headline_pair_zero_ok = 0
    headline_pair_mid_ok = 0

    failed_eligible_pairs = 0
    failed_ordered_ok = 0
    failed_exact_ties = 0
    err_first_to_second = 0
    err_second_to_first = 0
    err_both_wrong = 0

    for q in quartets:
        q_ok = True
        for (order, goal_label) in q.presentation_order:
            r = records[f"{q.group_id}|{length}|{order}|{goal_label}"]
            total_eps += 1
            if r.correct:
                correct_eps += 1
            else:
                q_ok = False
            if r.fork_reached:
                fork_reached += 1
            dk = "none" if r.first_divergence is None else str(r.first_divergence)
            div_counts[dk] = div_counts.get(dk, 0) + 1
            for a in r.actions:
                ak = str(a)
                action_counts[ak] = action_counts.get(ak, 0) + 1
        if q_ok:
            all_four_ok += 1

        for goal_label in ("A", "B"):
            total_pairs += 1
            r_ab = records[f"{q.group_id}|{length}|AB|{goal_label}"]
            r_ba = records[f"{q.group_id}|{length}|BA|{goal_label}"]

            # Identify which world requires branch 0 (first) vs branch 1 (second).
            if r_ab.correct_side == 0 and r_ba.correct_side == 1:
                w_first, w_second = r_ab, r_ba
            elif r_ba.correct_side == 0 and r_ab.correct_side == 1:
                w_first, w_second = r_ba, r_ab
            else:
                raise ValueError(
                    f"Same-goal pair {q.group_id}/{goal_label} does not have opposite required sides"
                )

            def _pred_ok(rec: EpisodeRecord, thresh: float) -> bool:
                if not rec.prefix_optimal or rec.fork_choice not in (0, 1) or rec.fork_margin is None:
                    return False
                pred_branch = 0 if rec.fork_margin > thresh else 1
                # Keep other actions/misses as failures: must be correct on non-branch actions too.
                opt_full = optimal_full_actions(length, rec.correct_side)
                if len(rec.actions) != len(opt_full):
                    return False
                # Check ANSWER at the final step.
                if rec.actions[-1] != j257.ANSWER:
                    return False
                return pred_branch == rec.correct_side

            z_ok = _pred_ok(w_first, 0.0) and _pred_ok(w_second, 0.0)
            if z_ok:
                headline_pair_zero_ok += 1
            m_ok = (
                threshold is not None
                and _pred_ok(w_first, threshold)
                and _pred_ok(w_second, threshold)
            )
            if m_ok:
                headline_pair_mid_ok += 1

            is_eligible = (
                w_first.prefix_optimal
                and w_second.prefix_optimal
                and w_first.fork_choice in (0, 1)
                and w_second.fork_choice in (0, 1)
            )
            if not is_eligible:
                ineligible_pairs += 1
                continue

            eligible_pairs += 1
            f_ok = w_first.fork_choice == 0
            s_ok = w_second.fork_choice == 1
            if f_ok and s_ok:
                eligible_pair_baseline_ok += 1
            # The diagnostic scores the choice alone. Headline counts above
            # also require a real final ANSWER and keep non-branch failures.
            if w_first.fork_margin > 0 >= w_second.fork_margin:
                eligible_pair_zero_ok += 1
            if threshold is not None and w_first.fork_margin > threshold >= w_second.fork_margin:
                eligible_pair_mid_ok += 1

            if not (f_ok and s_ok):
                failed_eligible_pairs += 1
                if not f_ok and s_ok:
                    err_first_to_second += 1
                elif f_ok and not s_ok:
                    err_second_to_first += 1
                else:
                    err_both_wrong += 1

                if w_first.fork_margin is not None and w_second.fork_margin is not None:
                    if w_first.fork_margin > w_second.fork_margin:
                        failed_ordered_ok += 1
                    elif w_first.fork_margin == w_second.fork_margin:
                        failed_exact_ties += 1

    net_fixed = eligible_pair_mid_ok - eligible_pair_baseline_ok
    return {
        "total_episodes": total_eps,
        "correct_episodes": correct_eps,
        "fork_reached": fork_reached,
        "all_four_ok": all_four_ok,
        "total_quartets": len(quartets),
        "first_divergence_counts": div_counts,
        "action_counts": action_counts,
        "total_pairs": total_pairs,
        "eligible_pairs": eligible_pairs,
        "ineligible_pairs": ineligible_pairs,
        "headline_pair_zero_ok": headline_pair_zero_ok,
        "headline_pair_mid_ok": headline_pair_mid_ok,
        "eligible_pair_baseline_ok": eligible_pair_baseline_ok,
        "eligible_pair_zero_ok": eligible_pair_zero_ok,
        "eligible_pair_mid_ok": eligible_pair_mid_ok,
        "eligible_pair_mid_net_fixed": net_fixed,
        "failed_eligible_pairs": failed_eligible_pairs,
        "failed_ordered_ok": failed_ordered_ok,
        "failed_exact_ties": failed_exact_ties,
        "err_first_to_second": err_first_to_second,
        "err_second_to_first": err_second_to_first,
        "err_both_wrong": err_both_wrong,
    }


def classify_fit_decision(
    *,
    script_ok: bool,
    fork_input_mismatches: int,
    long_summary: Mapping[str, Any],
    short_summary: Mapping[str, Any],
    midpoint: Optional[float],
) -> Dict[str, Any]:
    """Apply J282 decision gates for a single fit."""
    if not script_ok:
        return {"status": "inconclusive", "reason": "invalid_script"}
    if fork_input_mismatches > 0:
        return {"status": "inconclusive", "reason": "unequal_fork_inputs"}

    n_failed = int(long_summary["failed_eligible_pairs"])
    if n_failed < MIN_FAILED_ELIGIBLE_PAIRS:
        return {
            "status": "inconclusive",
            "reason": f"insufficient_failed_eligible_pairs ({n_failed} < {MIN_FAILED_ELIGIBLE_PAIRS})",
        }

    order_rate = float(long_summary["failed_ordered_ok"]) / float(n_failed)
    net_fix_rate = float(long_summary["eligible_pair_mid_net_fixed"]) / float(n_failed)

    short_elig = int(short_summary["eligible_pairs"])
    if short_elig > 0:
        short_base_acc = float(short_summary["eligible_pair_baseline_ok"]) / float(short_elig)
        short_mid_acc = float(short_summary["eligible_pair_mid_ok"]) / float(short_elig)
        short_drop_pp = short_base_acc - short_mid_acc
    else:
        short_drop_pp = float("inf")

    readout_ok = (
        midpoint is not None
        and order_rate >= READOUT_ORDER_RATE
        and net_fix_rate >= READOUT_NET_FIX_RATE
        and short_drop_pp <= READOUT_MAX_SHORT_DROP_PP + 1e-12
    )
    recurrence_ok = order_rate <= RECURRENCE_MAX_ORDER_RATE

    return {
        "status": "readout_ok" if readout_ok else ("recurrence_ok" if recurrence_ok else "mixed"),
        "order_rate": order_rate,
        "net_fix_rate": net_fix_rate,
        "short_drop_pp": short_drop_pp,
        "readout_ok": readout_ok,
        "recurrence_ok": recurrence_ok,
    }


def aggregate_decision(fit_decisions: Mapping[str, Mapping[str, Any]]) -> str:
    statuses = [d["status"] for d in fit_decisions.values()]
    if not statuses or any(s == "inconclusive" for s in statuses):
        return "inconclusive"
    if all(s == "readout_ok" for s in statuses):
        return "prioritize_readout"
    if all(s == "recurrence_ok" for s in statuses):
        return "prioritize_recurrence"
    return "mixed_inconclusive"


def run_retained_evidence(
    *,
    data_dir: Path,
    output_dir: Path,
    load_frozen_fn: Optional[Callable[[Path], Mapping[str, Mapping[str, jax.Array]]]] = None,
    tagged_fn: Optional[Callable[[j257.BranchWorld], j257.BranchWorld]] = None,
    script_policy_cls: Optional[Callable[[], Any]] = None,
    cal_seed: int = CALIBRATION_SEED,
    cal_n: int = CALIBRATION_QUARTETS,
    test_seed: int = TEST_SEED,
    test_n: int = TEST_QUARTETS,
    write_traces: bool = True,
) -> Dict[str, Any]:
    """Run full J282 retained-evidence protocol."""
    if load_frozen_fn is None or tagged_fn is None or script_policy_cls is None:
        from experiments import joint_route as j280

        if load_frozen_fn is None:
            load_frozen_fn = j280.load_frozen
        if tagged_fn is None:
            tagged_fn = j280.tagged
        if script_policy_cls is None:
            script_policy_cls = j280.TaggedPolicy

    output_dir.mkdir(parents=True, exist_ok=False)
    fits = dict(load_frozen_fn(data_dir))
    fits.pop("authored", None)  # Only the three jointly fitted controllers enter the gate.

    # Generate calibration quartets BEFORE test generation.
    cal_quartets = j279.preview_worlds(seed=cal_seed, n=cal_n, delay=LONG_DELAY)
    cal_script_ok, cal_script_info = verify_script_solves_all(
        cal_quartets, tagged_fn, script_policy_cls
    )

    calibration_by_fit: Dict[str, Any] = {}
    for fit_id, params in fits.items():
        cal_trace = output_dir / f"trace_cal_{fit_id}.jsonl.gz" if write_traces else None
        cal_recs, cal_checks = _evaluate_split_for_fit(
            policy_id=fit_id,
            params=params,
            quartets=cal_quartets,
            tagged_fn=tagged_fn,
            trace_path=cal_trace,
        )
        cal_mid = compute_calibration_midpoint(cal_recs, cal_quartets)
        calibration_by_fit[fit_id] = {
            "midpoint_info": cal_mid,
            "checks": cal_checks,
        }

    # Now generate test quartets.
    test_quartets = j279.preview_worlds(seed=test_seed, n=test_n, delay=LONG_DELAY)
    test_script_ok, test_script_info = verify_script_solves_all(
        test_quartets, tagged_fn, script_policy_cls
    )

    fit_reports: Dict[str, Any] = {}
    fit_decisions: Dict[str, Any] = {}

    for fit_id, params in fits.items():
        midpoint = calibration_by_fit[fit_id]["midpoint_info"]["midpoint"]
        test_trace = output_dir / f"trace_test_{fit_id}.jsonl.gz" if write_traces else None
        test_recs, test_checks = _evaluate_split_for_fit(
            policy_id=fit_id,
            params=params,
            quartets=test_quartets,
            tagged_fn=tagged_fn,
            trace_path=test_trace,
        )
        long_sum = _length_summary(test_recs, test_quartets, "long", midpoint)
        short_sum = _length_summary(test_recs, test_quartets, "short", midpoint)
        decision = classify_fit_decision(
            script_ok=cal_script_ok and test_script_ok,
            fork_input_mismatches=sum(
                checks[k] for checks in (test_checks, calibration_by_fit[fit_id]["checks"])
                for k in ("fork_input_mismatches", "common_prefix_mismatches")
            ),
            long_summary=long_sum,
            short_summary=short_sum,
            midpoint=midpoint,
        )
        fit_decisions[fit_id] = decision
        fit_reports[fit_id] = {
            "calibration": calibration_by_fit[fit_id],
            "test_checks": test_checks,
            "test_long": long_sum,
            "test_short": short_sum,
            "paired_change_long_minus_short": {
                "all_four_ok": long_sum["all_four_ok"] - short_sum["all_four_ok"],
                "fork_reached": long_sum["fork_reached"] - short_sum["fork_reached"],
                "correct_episodes": long_sum["correct_episodes"] - short_sum["correct_episodes"],
            },
            "decision": decision,
        }

    report = {
        "experiment": EXPERIMENT_ID,
        "calibration_seed": cal_seed,
        "calibration_quartets": cal_n,
        "test_seed": test_seed,
        "test_quartets": test_n,
        "long_budget": LONG_BUDGET,
        "short_budget": SHORT_BUDGET,
        "calibration_script_check": cal_script_info,
        "test_script_check": test_script_info,
        "overall_decision": aggregate_decision(fit_decisions),
        "fits": fit_reports,
    }

    report_path = output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=EXPERIMENT_ID)
    parser.add_argument("--data-dir", type=Path, required=True, help="J280 frozen checkpoint directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for report.json and traces")
    args = parser.parse_args(argv)
    run_retained_evidence(data_dir=args.data_dir, output_dir=args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

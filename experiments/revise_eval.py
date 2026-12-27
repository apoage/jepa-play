"""J396-revise-eval: Closed-loop evaluator for Gate B tentative-route revision.

Lazy sibling imports only (no top-level imports of sibling ``experiments.*``
modules) so tests can substitute mocks cleanly:
  - ``experiments.revise_world``: ``cases(seed, n, delays)``, ``expert_actions(d, s, kind)``
  - ``experiments.revise_fit``: ``load_all(root: Path) -> dict[str, params]``
  - ``experiments.memory_fit``: ``init_memory_params(fit_seed: int)``
  - ``experiments.branch_clock``: ``pack(obs)``
  - ``experiments.branch_env``: ``BranchEnv`` and constants
  - ``experiments.chain_rollout``: ``_make_jit_step(params)``

CLI:
  python -m experiments.revise_eval --root FIT_DIR --out NEW_DIR --held-out
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import jax.numpy as jnp
import numpy as np

from jepa_play import read_action

EXPERIMENT_ID: str = "J396-revise-eval"

ARMS: Tuple[str, ...] = ("plain", "stable")
DEFAULT_FIT_SEEDS: Tuple[int, ...] = (2901, 2902, 2903)
HELD_OUT_SEED: int = 396000
HELD_OUT_N: int = 32
HELD_OUT_DELAYS: Tuple[int, ...] = (1, 2, 3)
DEV_SEED: int = 1402
DEV_N: int = 2
KINDS: Tuple[int, ...] = (0, 1, 2)  # 0=direct, 1=switch, 2=gap
SIDES: Tuple[int, ...] = (0, 1)

# Standard branch_env action/outcome constants
SAVE: int = 0
INSPECT_0: int = 1
INSPECT_1: int = 2
RETURN: int = 3
ANSWER: int = 4
ABSTAIN: int = 5
READ_ACTION: int = read_action.READ  # 6

OUTCOME_INITIAL: int = 0
OUTCOME_MOVED: int = 1
OUTCOME_DEAD_EDGE: int = 2
OUTCOME_MISSING_EDGE: int = 3
OUTCOME_SAVED: int = 4
OUTCOME_RESTORED: int = 5
OUTCOME_INVALID: int = 6

MIN_COMPLETE_GROUPS_32: int = 29
MIN_GAIN_PP: float = 10.0
MIN_WITNESS_RATE: float = 0.90
EXPECTED_FIXED_LEFT_EFFICIENT_FRAC: float = 5.0 / 6.0

CaseKey = Tuple[int, int, int, int]  # (i, d, s, kind)


def _load_revise_world() -> Any:
    return importlib.import_module("experiments.revise_world")


def _load_revise_fit() -> Any:
    return importlib.import_module("experiments.revise_fit")


def _load_memory_fit() -> Any:
    return importlib.import_module("experiments.memory_fit")


def _load_branch_clock() -> Any:
    return importlib.import_module("experiments.branch_clock")


def _load_branch_env() -> Any:
    return importlib.import_module("experiments.branch_env")


def _load_chain_rollout() -> Any:
    return importlib.import_module("experiments.chain_rollout")


def _max_ops_for(d: int) -> int:
    return int(d) + 7


def _budget_for(d: int, kind: int) -> int:
    if int(kind) == 0:
        return int(d) + 5
    return int(d) + 7


def _fork_step_index(d: int) -> int:
    return int(d) + 2


def _save_step_index(d: int) -> int:
    return int(d) + 2


def _tentative_choice_index(d: int) -> int:
    return int(d) + 3


def _first_leaf_decision_index(d: int) -> int:
    return int(d) + 4


def _second_choice_index(d: int) -> int:
    return int(d) + 5


def _second_leaf_decision_index(d: int) -> int:
    return int(d) + 6


def _vec_hex_f32(vec: np.ndarray) -> str:
    return np.asarray(vec, dtype=np.float32).tobytes().hex()


def _goal_matched(obs: Any, tol: float = 0.999) -> bool:
    cur = np.asarray(obs.current_vec, dtype=np.float32)
    goal = np.asarray(obs.goal_vec, dtype=np.float32)
    return bool(float(np.dot(cur, goal)) >= tol)


def _first_deviation(
    actions: Sequence[int], expert: Sequence[int]
) -> Optional[int]:
    for idx, (a, e) in enumerate(zip(actions, expert)):
        if int(a) != int(e):
            return idx
    if len(actions) != len(expert):
        return min(len(actions), len(expert))
    return None


def _expected_fit_keys(seeds: Sequence[int] = DEFAULT_FIT_SEEDS) -> Tuple[str, ...]:
    return tuple(f"{arm}_{int(seed)}" for arm in ARMS for seed in seeds)


def _fingerprint_dict(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _validate_cases(
    cases_list: Sequence[Tuple[CaseKey, Any]],
    n: int,
    delays: Sequence[int],
) -> List[Tuple[CaseKey, Any]]:
    """Refuse missing, duplicate, or out-of-order cases."""
    expected_keys: List[CaseKey] = sorted(
        (int(i), int(d), int(s), int(kind))
        for i in range(int(n))
        for d in delays
        for s in SIDES
        for kind in KINDS
    )
    actual_keys = [tuple(int(x) for x in k) for k, _ in cases_list]
    if actual_keys != expected_keys:
        missing = sorted(set(expected_keys) - set(actual_keys))
        extra = sorted(set(actual_keys) - set(expected_keys))
        raise ValueError(
            f"Case set mismatch: expected {len(expected_keys)}, got {len(actual_keys)}; "
            f"missing={missing[:5]}, extra={extra[:5]}"
        )
    return [(tuple(int(x) for x in k), w) for k, w in cases_list]


def _replay_episode(
    world: Any,
    d: int,
    kind: int,
    recorded_actions: Sequence[int],
    recorded_outcomes: Sequence[int],
    recorded_raw_success: Optional[bool],
    recorded_efficient_success: Optional[bool],
    branch_env_mod: Any,
) -> Dict[str, Any]:
    """Independently replay recorded actions on a fresh BranchEnv."""
    max_ops = _max_ops_for(d)
    fork_idx = _fork_step_index(d)
    budget = _budget_for(d, kind)
    env = branch_env_mod.BranchEnv(world, max_ops=max_ops, extra_forks={fork_idx})
    env.reset()

    replay_outcomes: List[int] = []
    read_failed = False
    done = False
    for act in recorded_actions:
        act_i = int(act)
        if act_i == READ_ACTION:
            read_failed = True
            break
        _, outcome, done = env.step(act_i)
        replay_outcomes.append(int(outcome))
        if done:
            break

    outcomes_match = (
        len(recorded_actions) == len(replay_outcomes) + int(read_failed)
        and tuple(replay_outcomes) == tuple(int(o) for o in recorded_outcomes)
    )
    invalid = bool(getattr(env, "_invalid_ops", False))
    timed_out = (not read_failed) and (
        not done or getattr(env, "_terminated_by", None) == "TIMEOUT"
    )
    ops = len(recorded_actions)
    rejected_answer = (
        (not read_failed)
        and len(recorded_actions) > 0
        and int(recorded_actions[-1]) == ANSWER
        and not env.score()[0]
    )

    if read_failed:
        raw_success = False
        efficient_success = False
    else:
        score_ok, _ = env.score()
        raw_success = bool(score_ok) and (not invalid) and (not timed_out)
        efficient_success = bool(raw_success and ops <= budget)

    raw_match = True if recorded_raw_success is None else (raw_success == bool(recorded_raw_success))
    eff_match = (
        True
        if recorded_efficient_success is None
        else (efficient_success == bool(recorded_efficient_success))
    )

    return {
        "replay_ok": bool(outcomes_match and raw_match and eff_match),
        "outcomes_match": bool(outcomes_match),
        "raw_match": bool(raw_match),
        "eff_match": bool(eff_match),
        "raw_success": bool(raw_success),
        "efficient_success": bool(efficient_success),
        "read_failed": bool(read_failed),
        "invalid": bool(invalid),
        "timed_out": bool(timed_out),
        "rejected_answer": bool(rejected_answer),
    }


def _collect_expert_inputs_and_check_invariants(
    cases_list: Sequence[Tuple[CaseKey, Any]],
    revise_world_mod: Any,
    branch_clock_mod: Any,
    branch_env_mod: Any,
) -> Dict[CaseKey, List[np.ndarray]]:
    """Run expert trajectories, collect packed FP32 inputs, and verify all world invariants."""
    inputs_by_key: Dict[CaseKey, List[np.ndarray]] = {}
    outcomes_by_key: Dict[CaseKey, List[int]] = {}

    for key, world in cases_list:
        i, d, s, kind = key
        expert = tuple(int(a) for a in revise_world_mod.expert_actions(d, s, kind))
        expected_len = _budget_for(d, kind)
        if len(expert) != expected_len:
            raise ValueError(
                f"Expert length mismatch for {key}: got {len(expert)}, expected {expected_len}"
            )
        max_ops = _max_ops_for(d)
        fork_idx = _fork_step_index(d)
        env = branch_env_mod.BranchEnv(world, max_ops=max_ops, extra_forks={fork_idx})
        obs = env.reset()

        packed_list: List[np.ndarray] = []
        outcomes: List[int] = []
        done = False
        for step_idx, act in enumerate(expert):
            pvec = np.asarray(branch_clock_mod.pack(obs), dtype=np.float32)
            packed_list.append(pvec)
            obs, outcome, done = env.step(act)
            outcomes.append(int(outcome))
            if done and step_idx != len(expert) - 1:
                raise ValueError(f"Expert ended early for {key} at step {step_idx}")

        score_ok, _ = env.score()
        invalid = bool(getattr(env, "_invalid_ops", False))
        if not (done and score_ok and not invalid):
            raise ValueError(
                f"Expert failed for {key}: done={done}, score_ok={score_ok}, invalid={invalid}"
            )

        # Invariant: SAVED and RESTORED packed inputs are bit-identical for switch/gap
        if kind in (1, 2):
            saved_idx = _tentative_choice_index(d)
            restored_idx = _second_choice_index(d)
            if not np.array_equal(packed_list[saved_idx], packed_list[restored_idx]):
                raise ValueError(
                    f"SAVED and RESTORED packed inputs differ for {key} "
                    f"(steps {saved_idx} vs {restored_idx})"
                )

        inputs_by_key[key] = packed_list
        outcomes_by_key[key] = outcomes

    # Group-level invariants
    by_ids: Dict[Tuple[int, int, int], Dict[int, List[np.ndarray]]] = defaultdict(dict)
    by_id: Dict[Tuple[int, int], Dict[Tuple[int, int], List[np.ndarray]]] = defaultdict(dict)
    for key, pvecs in inputs_by_key.items():
        i, d, s, kind = key
        by_ids[(i, d, s)][kind] = pvecs
        by_id[(i, d)][(s, kind)] = pvecs

    for (i, d, s), by_kind in by_ids.items():
        if set(by_kind.keys()) == {0, 1, 2}:
            # Same packed prefix through tentative inspection (steps 0 .. d+3 inclusive)
            prefix_end = _tentative_choice_index(d) + 1
            for t in range(prefix_end):
                if not (
                    np.array_equal(by_kind[0][t], by_kind[1][t])
                    and np.array_equal(by_kind[0][t], by_kind[2][t])
                ):
                    raise ValueError(
                        f"Prefix mismatch across kinds at (i={i}, d={d}, s={s}, t={t})"
                    )
            # Gap and switch identical through opposite inspection choice (steps 0 .. d+5 inclusive)
            opp_end = _second_choice_index(d) + 1
            for t in range(opp_end):
                if not np.array_equal(by_kind[1][t], by_kind[2][t]):
                    raise ValueError(
                        f"Switch/gap mismatch at (i={i}, d={d}, s={s}, t={t})"
                    )

    for (i, d), by_sk in by_id.items():
        fork_t = _tentative_choice_index(d)
        ref = by_sk[(0, 0)][fork_t]
        for (s, kind), pvecs in by_sk.items():
            if (ref.tobytes() != pvecs[fork_t].tobytes() or
                    by_sk[(0, 0)][fork_t-1].tobytes() != pvecs[fork_t-1].tobytes()):
                raise ValueError(
                    f"First fork input differs across (s, kind) at (i={i}, d={d}, s={s}, kind={kind})"
                )

    return inputs_by_key


def _rollout_rule_policy(
    world: Any,
    d: int,
    kind: int,
    *,
    mode: str,  # "script" or "fixed_left"
    branch_clock_mod: Any,
    branch_env_mod: Any,
    expert_actions: Sequence[int],
) -> Dict[str, Any]:
    """Run script or fixed-left policy WITHOUT ever passing kind or side."""
    if mode not in ("script", "fixed_left"):
        raise ValueError(f"Unknown rule mode: {mode}")

    max_ops = _max_ops_for(d)
    fork_idx = _fork_step_index(d)
    budget = _budget_for(d, kind)
    env = branch_env_mod.BranchEnv(world, max_ops=max_ops, extra_forks={fork_idx})
    obs = env.reset()

    actions: List[int] = []
    outcomes: List[int] = []
    done = False

    first_preview_matches_goal = _goal_matched(obs)
    first_side = 0 if (mode == "fixed_left" or first_preview_matches_goal) else 1
    returned_once = False
    saved = False
    in_branch = False

    from experiments.preview_worlds import FORK_VEC
    for _ in range(max_ops):
        if not saved and not np.array_equal(obs.current_vec, FORK_VEC):
            action = INSPECT_0
        elif not saved:
            action = SAVE
            saved = True
        elif not in_branch:
            chosen = first_side if not returned_once else (1 - first_side)
            action = INSPECT_0 if chosen == 0 else INSPECT_1
            in_branch = True
        else:
            last_out = int(np.argmax(np.asarray(obs.last_outcome)))
            if last_out == OUTCOME_MISSING_EDGE:
                action = ABSTAIN
            elif _goal_matched(obs):
                action = ANSWER
            elif not returned_once:
                action = RETURN
                returned_once = True
                in_branch = False
            else:
                action = ABSTAIN

        actions.append(int(action))
        obs, outcome, done = env.step(int(action))
        outcomes.append(int(outcome))
        if done:
            break

    invalid = bool(getattr(env, "_invalid_ops", False))
    timed_out = not done or getattr(env, "_terminated_by", None) == "TIMEOUT"
    ops = len(actions)
    score_ok, _ = env.score()
    raw_success = bool(score_ok) and (not invalid) and (not timed_out)
    efficient_success = bool(raw_success and ops <= budget)
    rejected_answer = (
        len(actions) > 0 and int(actions[-1]) == ANSWER and not score_ok
    )
    exact = tuple(actions) == tuple(int(a) for a in expert_actions)
    first_dev = _first_deviation(actions, expert_actions)

    replay = _replay_episode(
        world,
        d,
        kind,
        actions,
        outcomes,
        raw_success,
        efficient_success,
        branch_env_mod,
    )

    return {
        "actions": actions,
        "outcomes": outcomes,
        "ops": ops,
        "budget": budget,
        "raw_success": raw_success,
        "efficient_success": efficient_success,
        "rejected_answer": rejected_answer,
        "invalid": invalid,
        "read_failed": False,
        "timed_out": timed_out,
        "exact": exact,
        "first_deviation": first_dev,
        "replay_ok": replay["replay_ok"],
        "post_states": None,
        "margins": None,
    }


def _rollout_neural_policy(
    world: Any,
    d: int,
    kind: int,
    jit_step: Callable[[jnp.ndarray, jnp.ndarray], Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]],
    h0: jnp.ndarray,
    branch_clock_mod: Any,
    branch_env_mod: Any,
    expert_actions: Sequence[int],
    *,
    reset_after_return: bool = False,
) -> Dict[str, Any]:
    """Closed-loop FP32 7-way neural rollout using chain_rollout._make_jit_step."""
    max_ops = _max_ops_for(d)
    fork_idx = _fork_step_index(d)
    budget = _budget_for(d, kind)
    env = branch_env_mod.BranchEnv(world, max_ops=max_ops, extra_forks={fork_idx})
    obs = env.reset()

    state = h0
    actions: List[int] = []
    outcomes: List[int] = []
    margins: List[float] = []
    post_states: List[List[float]] = []
    read_failed = False
    done = False
    last_outcome = OUTCOME_INITIAL

    for _step_idx in range(max_ops):
        if reset_after_return and last_outcome == OUTCOME_RESTORED:
            state = h0

        pvec = np.asarray(branch_clock_mod.pack(obs), dtype=np.float32)
        next_state, action_arr, margin_arr = jit_step(jnp.asarray(pvec), state)
        action = int(action_arr)
        margin = float(margin_arr)
        s_after = np.asarray(next_state, dtype=np.float32)

        actions.append(action)
        margins.append(margin)
        post_states.append(s_after.tolist())
        state = next_state

        if action == READ_ACTION:
            read_failed = True
            break

        obs, outcome, done = env.step(action)
        last_outcome = int(outcome)
        outcomes.append(last_outcome)
        if done:
            break

    invalid = bool(getattr(env, "_invalid_ops", False))
    timed_out = (not read_failed) and (
        not done or getattr(env, "_terminated_by", None) == "TIMEOUT"
    )
    ops = len(actions)
    if read_failed:
        raw_success = False
        efficient_success = False
        rejected_answer = False
    else:
        score_ok, _ = env.score()
        raw_success = bool(score_ok) and (not invalid) and (not timed_out)
        efficient_success = bool(raw_success and ops <= budget)
        rejected_answer = (
            len(actions) > 0 and int(actions[-1]) == ANSWER and not score_ok
        )

    exact = tuple(actions) == tuple(int(a) for a in expert_actions)
    first_dev = _first_deviation(actions, expert_actions)

    replay = _replay_episode(
        world,
        d,
        kind,
        actions,
        outcomes,
        raw_success,
        efficient_success,
        branch_env_mod,
    )

    return {
        "actions": actions,
        "outcomes": outcomes,
        "ops": ops,
        "budget": budget,
        "raw_success": raw_success,
        "efficient_success": efficient_success,
        "rejected_answer": rejected_answer,
        "invalid": invalid,
        "read_failed": read_failed,
        "timed_out": timed_out,
        "exact": exact,
        "first_deviation": first_dev,
        "replay_ok": replay["replay_ok"],
        "post_states": post_states,
        "margins": margins,
    }


def _summarize_records(
    records: Sequence[Dict[str, Any]],
    delays: Sequence[int],
    n_groups: int,
) -> Dict[str, Any]:
    total = len(records)
    by_delay: Dict[str, Dict[str, Any]] = {}
    by_delay_kind: Dict[str, Dict[str, Any]] = {}

    for d in delays:
        d_recs = [r for r in records if int(r["key"][1]) == int(d)]
        groups: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for r in d_recs:
            groups[int(r["key"][0])].append(r)
        complete_groups = sum(
            1
            for g in groups.values()
            if len(g) == 6 and all(bool(r["efficient_success"]) for r in g)
        )
        # Identical-input decision witness on switch and gap episodes:
        # Opposite correct decisions on identical SAVED/RESTORED inputs,
        # with exact expert prefix to both decisions.
        sg_recs = [r for r in d_recs if int(r["key"][3]) in (1, 2)]
        witness_ok = 0
        for r in sg_recs:
            s = int(r["key"][2])
            acts = r["actions"]
            exp = r["expert"]
            t_save = _tentative_choice_index(d)
            t_rest = _second_choice_index(d)
            if (
                len(acts) > t_rest
                and tuple(acts[:t_save]) == tuple(exp[:t_save])
                and tuple(acts[:t_rest]) == tuple(exp[:t_rest])
                and int(acts[t_save]) == (1 + s)
                and int(acts[t_rest]) == (2 - s)
            ):
                witness_ok += 1

        by_delay[str(d)] = {
            "n_episodes": len(d_recs),
            "n_groups": n_groups,
            "complete_groups": complete_groups,
            "raw_success": sum(1 for r in d_recs if r["raw_success"]),
            "efficient_success": sum(1 for r in d_recs if r["efficient_success"]),
            "efficient_rate": (
                sum(1 for r in d_recs if r["efficient_success"]) / len(d_recs)
                if d_recs
                else 0.0
            ),
            "exact": sum(1 for r in d_recs if r["exact"]),
            "rejected_answer": sum(1 for r in d_recs if r["rejected_answer"]),
            "invalid": sum(1 for r in d_recs if r["invalid"]),
            "read_failed": sum(1 for r in d_recs if r["read_failed"]),
            "timed_out": sum(1 for r in d_recs if r["timed_out"]),
            "replay_ok": sum(1 for r in d_recs if r["replay_ok"]),
            "witness_ok": witness_ok,
            "witness_total": len(sg_recs),
            "witness_rate": (witness_ok / len(sg_recs)) if sg_recs else 0.0,
        }
        for kind in KINDS:
            dk_recs = [r for r in d_recs if int(r["key"][3]) == kind]
            by_delay_kind[f"{d}_{kind}"] = {
                "n_episodes": len(dk_recs),
                "raw_success": sum(1 for r in dk_recs if r["raw_success"]),
                "efficient_success": sum(1 for r in dk_recs if r["efficient_success"]),
                "exact": sum(1 for r in dk_recs if r["exact"]),
                "rejected_answer": sum(1 for r in dk_recs if r["rejected_answer"]),
                "invalid": sum(1 for r in dk_recs if r["invalid"]),
                "read_failed": sum(1 for r in dk_recs if r["read_failed"]),
                "timed_out": sum(1 for r in dk_recs if r["timed_out"]),
                "replay_ok": sum(1 for r in dk_recs if r["replay_ok"]),
            }

    return {
        "total": total,
        "raw_success": sum(1 for r in records if r["raw_success"]),
        "efficient_success": sum(1 for r in records if r["efficient_success"]),
        "efficient_rate": (
            sum(1 for r in records if r["efficient_success"]) / total if total else 0.0
        ),
        "exact": sum(1 for r in records if r["exact"]),
        "rejected_answer": sum(1 for r in records if r["rejected_answer"]),
        "invalid": sum(1 for r in records if r["invalid"]),
        "read_failed": sum(1 for r in records if r["read_failed"]),
        "timed_out": sum(1 for r in records if r["timed_out"]),
        "replay_ok": sum(1 for r in records if r["replay_ok"]),
        "by_delay": by_delay,
        "by_delay_kind": by_delay_kind,
    }


def _evaluate_arm_gate(
    arm_summaries: Dict[str, Dict[str, Any]],
    fixed_left_summary: Dict[str, Any],
    script_summary: Dict[str, Any],
    delays: Sequence[int],
    n_groups: int,
) -> Dict[str, Any]:
    min_complete = MIN_COMPLETE_GROUPS_32 if n_groups == HELD_OUT_N else n_groups
    script_ok = (
        script_summary["exact"] == script_summary["total"]
        and script_summary["efficient_success"] == script_summary["total"]
        and script_summary["replay_ok"] == script_summary["total"]
    )
    fixed_left_ok = (
        fixed_left_summary["replay_ok"] == fixed_left_summary["total"]
        and fixed_left_summary["raw_success"] == fixed_left_summary["total"]
        and all(fixed_left_summary["by_delay"][str(d)]["efficient_success"] == 5*n_groups
                for d in delays)
        and abs(
            fixed_left_summary["efficient_rate"] - EXPECTED_FIXED_LEFT_EFFICIENT_FRAC
        )
        < 1e-9
    )

    fit_results: Dict[str, Any] = {}
    for fit_key, summ in arm_summaries.items():
        gains_pp: Dict[str, float] = {}
        reasons: List[str] = []
        if summ["rejected_answer"] != 0:
            reasons.append("rejected_answer")
        if summ["invalid"] != 0:
            reasons.append("invalid")
        if summ["read_failed"] != 0:
            reasons.append("read_failed")
        if summ["replay_ok"] != summ["total"]:
            reasons.append("replay_mismatch")
        for d in delays:
            ds = summ["by_delay"][str(d)]
            fl_ds = fixed_left_summary["by_delay"][str(d)]
            gain_pp = (ds["efficient_rate"] - fl_ds["efficient_rate"]) * 100.0
            gains_pp[str(d)] = gain_pp
            if ds["complete_groups"] < min_complete:
                reasons.append(f"d{d}_complete_groups<{min_complete}")
            if gain_pp < MIN_GAIN_PP:
                reasons.append(f"d{d}_gain_pp<{MIN_GAIN_PP}")
            if ds["witness_rate"] < MIN_WITNESS_RATE:
                reasons.append(f"d{d}_witness_rate<{MIN_WITNESS_RATE}")
        fit_results[fit_key] = {
            "passed": len(reasons) == 0,
            "gains_pp": gains_pp,
            "reasons": reasons,
        }

    arm_passed = (
        script_ok
        and fixed_left_ok
        and len(fit_results) == len(DEFAULT_FIT_SEEDS)
        and all(r["passed"] for r in fit_results.values())
    )
    return {
        "passed": arm_passed,
        "script_ok": script_ok,
        "fixed_left_ok": fixed_left_ok,
        "fits": fit_results,
    }


def evaluate(
    *,
    fits: Dict[str, Dict[str, Any]],
    seed: int = DEV_SEED,
    n: int = DEV_N,
    delays: Sequence[int] = HELD_OUT_DELAYS,
    fit_seeds: Sequence[int] = DEFAULT_FIT_SEEDS,
) -> Dict[str, Any]:
    """Run full J396 evaluation in memory and return summary, traces, and inputs."""
    revise_world_mod = _load_revise_world()
    memory_fit_mod = _load_memory_fit()
    branch_clock_mod = _load_branch_clock()
    branch_env_mod = _load_branch_env()
    chain_rollout_mod = _load_chain_rollout()

    expected_keys = _expected_fit_keys(fit_seeds)
    if set(fits.keys()) != set(expected_keys):
        raise ValueError(
            f"Expected fit keys {expected_keys}, got {tuple(sorted(fits.keys()))}"
        )

    raw_cases = list(revise_world_mod.cases(seed, n, tuple(delays)))
    cases_list = _validate_cases(raw_cases, n, delays)

    # Verify all world/input invariants & archive expert packed inputs
    inputs_by_key = _collect_expert_inputs_and_check_invariants(
        cases_list, revise_world_mod, branch_clock_mod, branch_env_mod
    )
    archived_inputs = [
        {
            "key": list(key),
            "inputs_hex_f32": [_vec_hex_f32(v) for v in inputs_by_key[key]],
        }
        for key, _ in cases_list
    ]

    expert_by_key: Dict[CaseKey, Tuple[int, ...]] = {
        key: tuple(int(a) for a in revise_world_mod.expert_actions(key[1], key[2], key[3]))
        for key, _ in cases_list
    }

    traces: List[Dict[str, Any]] = []
    records_by_policy: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    # Rule controls: script and fixed_left
    for mode in ("script", "fixed_left"):
        for key, world in cases_list:
            _, d, _, kind = key
            res = _rollout_rule_policy(
                world,
                d,
                kind,
                mode=mode,
                branch_clock_mod=branch_clock_mod,
                branch_env_mod=branch_env_mod,
                expert_actions=expert_by_key[key],
            )
            rec = {
                "policy": mode,
                "key": list(key),
                "expert": list(expert_by_key[key]),
                **res,
            }
            records_by_policy[mode].append(rec)
            traces.append(rec)

    # Neural arms + reset controls
    for arm in ARMS:
        for fseed in fit_seeds:
            fit_key = f"{arm}_{int(fseed)}"
            params = fits[fit_key]
            jit_step = chain_rollout_mod._make_jit_step(params)
            if "h0" in params:
                h0 = jnp.asarray(params["h0"], dtype=jnp.float32)
            else:
                init_p = memory_fit_mod.init_memory_params(int(fseed))
                h0 = jnp.asarray(init_p["h0"], dtype=jnp.float32)

            for reset_flag in (False, True):
                pol_name = f"{arm}_reset_{int(fseed)}" if reset_flag else fit_key
                for key, world in cases_list:
                    _, d, _, kind = key
                    res = _rollout_neural_policy(
                        world,
                        d,
                        kind,
                        jit_step,
                        h0,
                        branch_clock_mod,
                        branch_env_mod,
                        expert_by_key[key],
                        reset_after_return=reset_flag,
                    )
                    rec = {
                        "policy": pol_name,
                        "key": list(key),
                        "expert": list(expert_by_key[key]),
                        **res,
                    }
                    records_by_policy[pol_name].append(rec)
                    traces.append(rec)

    summaries: Dict[str, Dict[str, Any]] = {
        pol: _summarize_records(recs, delays, n)
        for pol, recs in records_by_policy.items()
    }

    gate_by_arm: Dict[str, Dict[str, Any]] = {}
    for arm in ARMS:
        arm_summs = {
            f"{arm}_{int(fseed)}": summaries[f"{arm}_{int(fseed)}"]
            for fseed in fit_seeds
        }
        gate_by_arm[arm] = _evaluate_arm_gate(
            arm_summs,
            summaries["fixed_left"],
            summaries["script"],
            delays,
            n,
        )

    if any(v["replay_ok"] != v["total"] for v in summaries.values()):
        raise ValueError("action replay mismatch")
    if gate_by_arm["plain"]["passed"] and gate_by_arm["stable"]["passed"]:
        recommendation = "prefer_plain"
    elif gate_by_arm["stable"]["passed"] and not gate_by_arm["plain"]["passed"]:
        recommendation = "prioritize_stable_for_transfer"
    elif gate_by_arm["plain"]["passed"] and not gate_by_arm["stable"]["passed"]:
        recommendation = "plain_passed_only"
    else:
        recommendation = "neither_passed_localize_first_failure"

    fingerprints = {
        "inputs_sha256": _fingerprint_dict(archived_inputs),
        "cases_count": len(cases_list),
        "fit_keys": list(expected_keys),
    }

    summary = {
        "experiment_id": EXPERIMENT_ID,
        "seed": int(seed),
        "n": int(n),
        "delays": [int(d) for d in delays],
        "fit_seeds": [int(s) for s in fit_seeds],
        "policies": summaries,
        "gate": gate_by_arm,
        "recommendation": recommendation,
        "fingerprints": fingerprints,
    }
    return {
        "summary": summary,
        "traces": traces,
        "inputs": archived_inputs,
    }


def _write_outputs(out_dir: Path, result: Dict[str, Any]) -> None:
    if out_dir.exists():
        raise FileExistsError(f"Output directory already exists (no overwrites): {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=False)

    (out_dir / "summary.json").write_text(
        json.dumps(result["summary"], indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with gzip.open(out_dir / "traces.jsonl.gz", "wt", encoding="utf-8") as fh:
        for row in result["traces"]:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    with gzip.open(out_dir / "inputs.jsonl.gz", "wt", encoding="utf-8") as fh:
        for row in result["inputs"]:
            fh.write(json.dumps(row, sort_keys=True) + "\n")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=EXPERIMENT_ID)
    parser.add_argument("--root", type=Path, required=True, help="Directory with fitted params")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--held-out", action="store_true", required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(args.out)
    import jax
    jax.config.update("jax_default_matmul_precision", "highest")
    fits = _load_revise_fit().load_all(args.root)
    hashes = {k: read_action.param_fingerprint(p) for k, p in fits.items()}
    result = evaluate(fits=fits, seed=HELD_OUT_SEED, n=HELD_OUT_N, delays=HELD_OUT_DELAYS)
    result["summary"]["fingerprints"]["params"] = hashes
    _write_outputs(args.out, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

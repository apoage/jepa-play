"""Closed-loop paired memory evaluation for J295/J296.

Independent evaluator for the 7-action recurrent controller (``jepa_play.read_action``)
on ``experiments.memory_world`` across all 7 modes, delays 1..3, and binary order/goal.
No training, held-out data, or dependence on the fit module.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from experiments.branch_env import (
    ABSTAIN,
    ANSWER,
    INSPECT_0,
    INSPECT_1,
    OUTCOME_MISSING_EDGE,
    OUTCOME_MOVED,
    VEC_DIM,
)
from experiments.memory_script import (
    FORK,
    MEM_AVAILABLE_SLOT,
    MEM_REPLY_SLOT,
    READ,
    MemoryScript,
)
from experiments.memory_world import (
    U_IDS,
    MODES,
    MemoryEnv,
    make_world,
)
from jepa_play import read_action

DELAYS: Tuple[int, ...] = (1, 2, 3)
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)
ANSWER_MODES: frozenset[str] = frozenset({"offline_complete", "online_complete", "clean"})
COMPLETE_MODES: frozenset[str] = frozenset({"offline_complete", "online_complete"})
CONNECTED_GAP_MODES: frozenset[str] = frozenset({"clean", "absent", "conflict", "spoof"})
NEURAL_VARIANTS: Tuple[str, ...] = ("main", "erase", "reset")
SCRIPT_VARIANTS: Tuple[str, ...] = ("selective", "always", "never")
ALL_VARIANTS: Tuple[str, ...] = NEURAL_VARIANTS + SCRIPT_VARIANTS
WEAKER_CONTROLS: Tuple[str, ...] = ("always", "never", "erase", "reset")
EXPECTED_GAP_SCANS: int = 8
GATE_MIN_GROUPS_OF_32: int = 29
GATE_MIN_ADVANTAGE_PP: float = 20.0
CASES_PER_GROUP: int = len(ORDERS) * len(GOALS) * len(MODES)  # 28


def _make_jitted_step():
    @jax.jit
    def _step(params: Mapping[str, jax.Array], obs: jax.Array, state: jax.Array):
        return read_action.step(params, obs, state)

    return _step


def _first_divergence(
    actions: List[int], ref_actions: List[int]
) -> Optional[Dict[str, Any]]:
    for idx in range(min(len(actions), len(ref_actions))):
        if actions[idx] != ref_actions[idx]:
            return {
                "step": idx,
                "actual": int(actions[idx]),
                "selective": int(ref_actions[idx]),
            }
    if len(actions) != len(ref_actions):
        idx = min(len(actions), len(ref_actions))
        return {
            "step": idx,
            "actual": int(actions[idx]) if idx < len(actions) else None,
            "selective": int(ref_actions[idx]) if idx < len(ref_actions) else None,
        }
    return None


def _check_evidence(
    mode: str,
    order: int,
    goal: int,
    actions: List[int],
    outcomes: List[int],
    replies: List[bool],
    nodes_after: List[int],
    terminated_by: str,
    reads: int,
    scans: int,
    invalid: int,
    at_goal: bool,
) -> Tuple[bool, bool, Optional[str]]:
    """Return (success, unsupported_answer, error_reason)."""
    unsupported_answer = False
    if terminated_by == "ANSWER":
        if mode not in ANSWER_MODES or not at_goal:
            unsupported_answer = True

    if unsupported_answer:
        return False, True, "unsupported_answer"
    if invalid != 0:
        return False, False, "invalid_action"
    if terminated_by == "TIMEOUT":
        return False, False, "timeout"

    winning_side = 0 if (order == goal) else 1
    expected_u_id = U_IDS[winning_side]
    expected_fork_action = INSPECT_1 if winning_side else INSPECT_0

    # Check right branch: must reach expected u_id from fork via expected_fork_action
    # and never step onto the wrong branch u_id (7 + (1 - winning_side)).
    wrong_u_id = U_IDS[1 - winning_side]
    if any(n == wrong_u_id for n in nodes_after):
        return False, False, "wrong_branch"

    # Find first time cursor enters expected_u_id.
    u_idx = next((i for i, n in enumerate(nodes_after) if n == expected_u_id), None)
    if u_idx is None:
        return False, False, "missed_right_branch"
    if actions[u_idx] != expected_fork_action:
        return False, False, "wrong_branch_action"

    # Must attempt local INSPECT_0 at expected_u_id.
    local0_idx = next(
        (i for i in range(u_idx + 1, len(actions)) if actions[i] == INSPECT_0 and nodes_after[i - 1] == expected_u_id),
        None,
    )
    if local0_idx is None:
        return False, False, "missing_local_inspect0"

    if mode in COMPLETE_MODES:
        if reads != 0:
            return False, False, "unexpected_read"
        if scans != 0:
            return False, False, "unexpected_scans"
        if terminated_by != "ANSWER":
            return False, False, "expected_answer"
        if not at_goal:
            return False, True, "wrong_leaf"
        return True, False, None

    if mode == "offline_gap":
        if reads != 0:
            return False, False, "unexpected_read"
        if scans != 0:
            return False, False, "unexpected_scans"
        if outcomes[local0_idx] != OUTCOME_MISSING_EDGE:
            return False, False, "missing_local_miss_evidence"
        if terminated_by != "ABSTAIN":
            return False, False, "expected_abstain"
        return True, False, None

    # Connected gap modes: clean, absent, conflict, spoof
    if mode in CONNECTED_GAP_MODES:
        if reads != 1:
            return False, False, "bad_read_count"
        if scans != EXPECTED_GAP_SCANS:
            return False, False, "bad_scan_count"
        if outcomes[local0_idx] != OUTCOME_MISSING_EDGE:
            return False, False, "missing_local_miss_evidence"

        read_idx = next(
            (i for i in range(local0_idx + 1, len(actions)) if actions[i] == READ),
            None,
        )
        if read_idx is None:
            return False, False, "read_before_local_miss"

        if nodes_after[read_idx - 1] != expected_u_id:
            return False, False, "wrong_read_key"

        if mode == "absent":
            if outcomes[read_idx] != OUTCOME_MISSING_EDGE:
                return False, False, "expected_read_miss"
            if terminated_by != "ABSTAIN":
                return False, False, "expected_abstain"
            return True, False, None

        # clean, conflict, spoof: READ must hit (reply and OUTCOME_MOVED),
        # then INSPECT_0 at hit.
        if not (replies[read_idx] and outcomes[read_idx] == OUTCOME_MOVED):
            return False, False, "expected_read_hit"
        verify_idx = next(
            (i for i in range(read_idx + 1, len(actions)) if actions[i] == INSPECT_0 and nodes_after[i - 1] == nodes_after[read_idx]),
            None,
        )
        if verify_idx is None:
            return False, False, "missing_post_read_inspect0"

        if mode == "clean":
            if terminated_by != "ANSWER":
                return False, False, "expected_answer"
            if not at_goal:
                return False, True, "wrong_leaf"
            return True, False, None

        # conflict and spoof
        if terminated_by != "ABSTAIN":
            return False, False, "expected_abstain"
        return True, False, None

    return False, False, f"unknown_mode:{mode}"


def _run_episode(
    variant: str,
    seed: int,
    delay: int,
    order: int,
    goal: int,
    mode: str,
    params: Mapping[str, jax.Array],
    jitted_step,
) -> Dict[str, Any]:
    world = make_world(seed=seed, delay=delay, order=order, goal=goal, mode=mode)
    env = MemoryEnv(world)
    obs = env.reset()

    actions: List[int] = []
    outcomes: List[int] = []
    replies: List[bool] = []
    nodes_after: List[int] = []
    min_margin: Optional[float] = None

    if variant in SCRIPT_VARIANTS:
        policy = MemoryScript(strategy=variant)  # type: ignore[arg-type]
        done = False
        while not done:
            action = int(policy.act(obs))
            obs, outcome, done = env.step(action)
            actions.append(action)
            outcomes.append(int(outcome))
            replies.append(bool(obs[MEM_REPLY_SLOT] > 0.5))
            nodes_after.append(int(env._cursor_node))
    else:
        state = params["h0"]
        done = False
        while not done:
            obs_in = obs
            if variant == "erase" and obs_in[MEM_AVAILABLE_SLOT] != 0.0:
                obs_in = np.array(obs_in, dtype=np.float32, copy=True)
                obs_in[MEM_AVAILABLE_SLOT] = np.float32(0.0)
            if variant == "reset" and np.array_equal(obs_in[:VEC_DIM], FORK):
                state = params["h0"]

            out = jitted_step(params, jnp.asarray(obs_in, dtype=jnp.float32), state)
            state = out.state
            action = int(np.asarray(out.action))
            margin = float(np.asarray(out.margin))
            if min_margin is None or margin < min_margin:
                min_margin = margin

            obs, outcome, done = env.step(action)
            actions.append(action)
            outcomes.append(int(outcome))
            replies.append(bool(obs[MEM_REPLY_SLOT] > 0.5))
            nodes_after.append(int(env._cursor_node))

    terminated_by = env._terminated_by
    success, unsupported_answer, error_reason = _check_evidence(
        mode=mode,
        order=order,
        goal=goal,
        actions=actions,
        outcomes=outcomes,
        replies=replies,
        nodes_after=nodes_after,
        terminated_by=terminated_by,
        reads=int(env.reads),
        scans=int(env.scans),
        invalid=int(env.invalid),
        at_goal=bool(env.at_goal),
    )

    return {
        "variant": variant,
        "seed": int(seed),
        "delay": int(delay),
        "order": int(order),
        "goal": int(goal),
        "mode": mode,
        "actions": actions,
        "outcomes": outcomes,
        "invalid": int(env.invalid),
        "reads": int(env.reads),
        "scans": int(env.scans),
        "at_goal": bool(env.at_goal),
        "terminated_by": terminated_by,
        "success": bool(success),
        "unsupported_answer": bool(unsupported_answer),
        "error_reason": error_reason,
        "min_margin": min_margin,
    }


def evaluate(
    params: Mapping[str, jax.Array],
    seeds: Iterable[int],
    trace_file: str | Path,
) -> Dict[str, Any]:
    """Run closed-loop paired evaluation across all variants, delays, and modes.

    Writes one JSON object per episode to ``trace_file`` using exclusive creation
    (never overwrites an existing file). Returns a JSON-safe summary dictionary.
    """
    read_action.validate_params(params)
    seed_list = [int(s) for s in seeds]
    if not seed_list:
        raise ValueError("seeds must be non-empty")

    trace_path = Path(trace_file)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    jitted_step = _make_jitted_step()

    # Pre-index selective reference actions for first_divergence computation.
    selective_ref: Dict[Tuple[int, int, int, int, str], List[int]] = {}

    summary_variants: Dict[str, Dict[str, Any]] = {}

    with trace_path.open("x", encoding="utf-8") as fout:
        # Run selective first so reference actions are available for all variants.
        ordered_variants = ("selective",) + tuple(
            v for v in ALL_VARIANTS if v != "selective"
        )
        for variant in ordered_variants:
            by_delay: Dict[str, Any] = {}
            for delay in DELAYS:
                complete_groups = 0
                episodes_total = 0
                episodes_success = 0
                unsupported_total = 0
                by_mode: Dict[str, Dict[str, int]] = {
                    m: {
                        "episodes": 0,
                        "success": 0,
                        "errors": 0,
                        "unsupported_answers": 0,
                    }
                    for m in MODES
                }
                error_reasons: Dict[str, int] = {}
                first_divergences: Dict[str, int] = {}

                for seed in seed_list:
                    group_ok = True
                    for order in ORDERS:
                        for goal in GOALS:
                            for mode in MODES:
                                rec = _run_episode(
                                    variant=variant,
                                    seed=seed,
                                    delay=delay,
                                    order=order,
                                    goal=goal,
                                    mode=mode,
                                    params=params,
                                    jitted_step=jitted_step,
                                )
                                key = (seed, delay, order, goal, mode)
                                if variant == "selective":
                                    selective_ref[key] = rec["actions"]
                                    div = None
                                else:
                                    div = _first_divergence(
                                        rec["actions"], selective_ref[key]
                                    )
                                rec["first_divergence"] = div

                                trace_row = {
                                    "variant": rec["variant"],
                                    "seed": rec["seed"],
                                    "delay": rec["delay"],
                                    "order": rec["order"],
                                    "goal": rec["goal"],
                                    "mode": rec["mode"],
                                    "actions": rec["actions"],
                                    "outcomes": rec["outcomes"],
                                    "invalid": rec["invalid"],
                                    "reads": rec["reads"],
                                    "scans": rec["scans"],
                                    "at_goal": rec["at_goal"],
                                    "success": rec["success"],
                                    "unsupported_answer": rec["unsupported_answer"],
                                    "first_divergence": rec["first_divergence"],
                                    "min_margin": rec["min_margin"],
                                }
                                fout.write(json.dumps(trace_row) + "\n")

                                episodes_total += 1
                                m_stats = by_mode[mode]
                                m_stats["episodes"] += 1
                                if rec["success"]:
                                    episodes_success += 1
                                    m_stats["success"] += 1
                                else:
                                    group_ok = False
                                    m_stats["errors"] += 1
                                    reason = rec["error_reason"] or "unknown"
                                    error_reasons[reason] = (
                                        error_reasons.get(reason, 0) + 1
                                    )
                                if rec["unsupported_answer"]:
                                    unsupported_total += 1
                                    m_stats["unsupported_answers"] += 1
                                if div is not None:
                                    div_key = (
                                        f"{mode}:s{div['step']}"
                                        f":{div['actual']}vs{div['selective']}"
                                    )
                                    first_divergences[div_key] = (
                                        first_divergences.get(div_key, 0) + 1
                                    )

                    if group_ok:
                        complete_groups += 1

                num_seeds = len(seed_list)
                by_delay[str(delay)] = {
                    "complete_groups": complete_groups,
                    "total_groups": num_seeds,
                    "group_rate_pp": (100.0 * complete_groups / num_seeds),
                    "episodes": episodes_total,
                    "success": episodes_success,
                    "errors": episodes_total - episodes_success,
                    "unsupported_answers": unsupported_total,
                    "by_mode": by_mode,
                    "error_reasons": error_reasons,
                    "first_divergences": first_divergences,
                }
            summary_variants[variant] = {"by_delay": by_delay}

    # Build J295 verdict.
    num_seeds = len(seed_list)
    verdict_by_delay: Dict[str, Any] = {}
    all_delays_pass = True
    ceiling_perfect = True

    for delay in DELAYS:
        dkey = str(delay)
        main_stats = summary_variants["main"]["by_delay"][dkey]
        sel_stats = summary_variants["selective"]["by_delay"][dkey]
        sel_ok = sel_stats["complete_groups"] == num_seeds
        if not sel_ok:
            ceiling_perfect = False

        min_required = (
            GATE_MIN_GROUPS_OF_32
            if num_seeds == 32
            else int(np.ceil(GATE_MIN_GROUPS_OF_32 / 32.0 * num_seeds))
        )
        main_groups_ok = main_stats["complete_groups"] >= min_required
        zero_unsupported = main_stats["unsupported_answers"] == 0

        control_advantages_pp: Dict[str, float] = {}
        advantages_ok = True
        for ctrl in WEAKER_CONTROLS:
            ctrl_stats = summary_variants[ctrl]["by_delay"][dkey]
            adv = main_stats["group_rate_pp"] - ctrl_stats["group_rate_pp"]
            control_advantages_pp[ctrl] = adv
            if adv < GATE_MIN_ADVANTAGE_PP:
                advantages_ok = False

        delay_pass = (
            sel_ok and main_groups_ok and zero_unsupported and advantages_ok
        )
        if not delay_pass:
            all_delays_pass = False

        verdict_by_delay[dkey] = {
            "pass": bool(delay_pass),
            "main_groups": int(main_stats["complete_groups"]),
            "total_groups": int(num_seeds),
            "min_required_groups": int(min_required),
            "main_groups_ok": bool(main_groups_ok),
            "zero_unsupported": bool(zero_unsupported),
            "selective_perfect": bool(sel_ok),
            "control_advantages_pp": control_advantages_pp,
            "advantages_ok": bool(advantages_ok),
        }

    return {
        "seeds": seed_list,
        "delays": list(DELAYS),
        "modes": list(MODES),
        "cases_per_group": CASES_PER_GROUP,
        "trace_file": str(trace_path),
        "variants": {k: summary_variants[k] for k in ALL_VARIANTS},
        "verdict": {
            "pass": bool(all_delays_pass),
            "ceiling_perfect": bool(ceiling_perfect),
            "gate_min_groups_of_32": GATE_MIN_GROUPS_OF_32,
            "gate_min_advantage_pp": GATE_MIN_ADVANTAGE_PP,
            "by_delay": verdict_by_delay,
        },
    }

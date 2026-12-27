"""Synthetic CPU tests for J568 live delayed-choice evaluation contract."""

from __future__ import annotations

import json
from typing import Any, Dict, List

import numpy as np
import pytest

from experiments import late_score, live_contract
from experiments.branch_env import ABSTAIN, ANSWER, INSPECT_0, INSPECT_1, VEC_DIM
from experiments.memory_eval import _check_evidence
from experiments.memory_script import MEM_REPLY_SLOT
from experiments.memory_world import MemoryEnv, make_world

DEV_SEEDS = (11, 12, 13)
DEV_POLICIES = ("pol_a", "pol_b")


def _build_record(
    *,
    policy: str,
    seed: int,
    delay: int,
    order: int,
    goal: int,
    variant: str,
    actions: List[int],
) -> Dict[str, Any]:
    mode = "offline_complete"
    world = make_world(seed=seed, delay=delay, order=order, goal=goal, mode=mode)
    env = MemoryEnv(world)
    obs = env.reset()
    outcomes: List[int] = []
    replies: List[bool] = []
    nodes_after: List[int] = []
    last_obs = obs
    done = False
    for action in actions:
        last_obs = obs
        obs, outcome, done = env.step(action)
        outcomes.append(int(outcome))
        replies.append(bool(obs[MEM_REPLY_SLOT] > 0.5))
        nodes_after.append(int(env._cursor_node))
    assert done, f"action trace did not terminate: {actions}"

    terminal_match = bool(
        np.array_equal(last_obs[:VEC_DIM], last_obs[VEC_DIM : 2 * VEC_DIM])
    )
    terminated_by = str(env._terminated_by)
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
        "policy": policy,
        "seed": seed,
        "delay": delay,
        "order": order,
        "goal": goal,
        "mode": mode,
        "variant": variant,
        "actions": list(actions),
        "outcomes": outcomes,
        "invalid": int(env.invalid),
        "reads": int(env.reads),
        "scans": int(env.scans),
        "at_goal": bool(env.at_goal),
        "success": bool(success),
        "unsupported_answer": bool(unsupported_answer),
        "terminal_match": terminal_match,
        "terminated_by": terminated_by,
        "error_reason": error_reason,
    }


def _winning_actions(delay: int, order: int, goal: int) -> List[int]:
    prefix = [INSPECT_0] * (delay + 3)
    branch = INSPECT_0 if order == goal else INSPECT_1
    return prefix + [branch, INSPECT_0, INSPECT_0, ANSWER]


def _abstain_actions(delay: int) -> List[int]:
    return [INSPECT_0] * (delay + 3) + [ABSTAIN]


def _wrong_absent_answer_actions(delay: int, order: int, goal: int) -> List[int]:
    # Goal-blind ANSWER (identical actions across goals so paired never invariant holds),
    # which produces 0 complete groups (legacy never.passed=True) while failing live_contract.
    del order, goal
    prefix = [INSPECT_0] * (delay + 3)
    return prefix + [INSPECT_0, INSPECT_0, INSPECT_0, ANSWER]


def _make_grid(
    *,
    seeds=DEV_SEEDS,
    policies=DEV_POLICIES,
    never_actions_fn=None,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for policy in policies:
        for seed in seeds:
            for delay in live_contract.DELAYS:
                for order in live_contract.ORDERS:
                    for goal in live_contract.GOALS:
                        for variant in live_contract.VARIANTS:
                            if variant == "never":
                                actions = (
                                    never_actions_fn(delay, order, goal)
                                    if never_actions_fn is not None
                                    else _abstain_actions(delay)
                                )
                            else:
                                actions = _winning_actions(delay, order, goal)
                            records.append(
                                _build_record(
                                    policy=policy,
                                    seed=seed,
                                    delay=delay,
                                    order=order,
                                    goal=goal,
                                    variant=variant,
                                    actions=actions,
                                )
                            )
    return records


def test_clean_grid_passes_and_is_json_safe() -> None:
    records = _make_grid()
    out = live_contract.score(
        records, seeds=DEV_SEEDS, policies=DEV_POLICIES, threshold=3
    )
    json.dumps(out)
    assert out["passed_by_delay"] == {"1": True, "3": True}
    for p in DEV_POLICIES:
        for d in ("1", "3"):
            for v in ("early", "late"):
                bucket = out["results"][p][d][v]
                assert bucket == {
                    "successes": 3,
                    "timeouts": 0,
                    "unsupported": 0,
                    "reads": 0,
                    "invalid": 0,
                    "answers": 12,
                    "abstentions": 0,
                    "passed": True,
                }
            never_bucket = out["results"][p][d]["never"]
            assert never_bucket == {
                "successes": 0,
                "timeouts": 0,
                "unsupported": 0,
                "reads": 0,
                "invalid": 0,
                "answers": 0,
                "abstentions": 12,
                "passed": True,
            }


def test_wrong_absent_answer_rejected_unlike_legacy() -> None:
    records = _make_grid(never_actions_fn=_wrong_absent_answer_actions)

    legacy = late_score.score_records(records, seeds=DEV_SEEDS, pass_threshold=3)
    assert legacy["results"]["pol_a"]["1"]["never"]["passed"] is True
    assert legacy["results"]["pol_a"]["3"]["never"]["passed"] is True

    out = live_contract.score(
        records, seeds=DEV_SEEDS, policies=DEV_POLICIES, threshold=3
    )
    assert out["passed_by_delay"] == {"1": False, "3": False}
    for p in DEV_POLICIES:
        for d in ("1", "3"):
            never_bucket = out["results"][p][d]["never"]
            assert never_bucket["answers"] == 12
            assert never_bucket["abstentions"] == 0
            assert never_bucket["passed"] is False


def test_truncated_trace_rejected() -> None:
    records = _make_grid()
    records[0]["actions"] = records[0]["actions"][:-1]
    with pytest.raises(ValueError, match="Truncated trace"):
        live_contract.score(
            records, seeds=DEV_SEEDS, policies=DEV_POLICIES, threshold=3
        )


def test_replay_mismatch_rejected() -> None:
    records = _make_grid()
    records[0]["success"] = False
    with pytest.raises(ValueError, match="Replay mismatch for success"):
        live_contract.score(
            records, seeds=DEV_SEEDS, policies=DEV_POLICIES, threshold=3
        )


def test_missing_policy_rejected() -> None:
    records = _make_grid(policies=("pol_a",))
    with pytest.raises(ValueError, match="Policy set mismatch"):
        live_contract.score(
            records, seeds=DEV_SEEDS, policies=DEV_POLICIES, threshold=3
        )


def test_incomplete_grid_rejected() -> None:
    records = _make_grid()[:-1]
    with pytest.raises(ValueError, match="Missing"):
        live_contract.score(
            records, seeds=DEV_SEEDS, policies=DEV_POLICIES, threshold=3
        )


def test_invalid_threshold_rejected() -> None:
    records = _make_grid()
    for bad in (0, -1, True):
        with pytest.raises(ValueError, match="threshold"):
            live_contract.score(
                records, seeds=DEV_SEEDS, policies=DEV_POLICIES, threshold=bad
            )


def test_timeout_vetoes_even_above_group_threshold():
    grid = _make_grid()
    grid[0] = _build_record(**{k: grid[0][k] for k in
        ("policy", "seed", "delay", "order", "goal", "variant")},
        actions=[INSPECT_0] * 10)
    assert grid[0]["terminated_by"] == "TIMEOUT"
    result = live_contract.score(grid, seeds=DEV_SEEDS, policies=DEV_POLICIES, threshold=2)
    assert not result["passed_by_delay"]["1"]

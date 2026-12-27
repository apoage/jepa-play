"""DEV unit tests for J498-reverse-route (seed 1402, n=1)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from experiments import (
    branch_clock,
    branch_env,
    feedback_batch,
    memory_world,
    reverse_route,
    revise_world,
    revisit_world,
)

DEV_SEED = 1402
DEV_N = 1
DEV_DELAYS = (1,)


def _run_branch_episode(world, delay: int, variant: str):
    fork_id = revise_world.fork_node_for_delay(delay)
    env = branch_env.BranchEnv(
        world,
        max_ops=revise_world.budget_for_delay(delay),
        extra_forks=frozenset({fork_id}),
    )
    obs = env.reset()
    ctrl = reverse_route.make_policy(variant)
    actions = []
    done = False
    while not done:
        packed = np.asarray(branch_clock.pack(obs), dtype=np.float32)
        encoded = feedback_batch.encode(packed, actions[-1] if actions else None, "feedback")
        action = int(ctrl.act(np.asarray(encoded, dtype=np.float32)))
        obs, _outcome, done = env.step(action)
        actions.append(action)
    correct, premature = env.score()
    return {
        "actions": actions,
        "correct": correct,
        "premature": premature,
        "invalid": env._invalid_ops,
        "terminated_by": env._terminated_by,
    }


def _run_memory_episode(world, variant: str):
    offline_world = replace(world, memory=None)
    env = memory_world.MemoryEnv(offline_world)
    obs = env.reset()
    ctrl = reverse_route.make_policy(variant)
    actions = []
    done = False
    while not done:
        encoded = feedback_batch.encode(obs, actions[-1] if actions else None, "feedback")
        action = int(ctrl.act(np.asarray(encoded, dtype=np.float32)))
        obs, _outcome, done = env.step(action)
        actions.append(action)
    return {
        "actions": actions,
        "at_goal": env.at_goal,
        "invalid": env.invalid,
        "reads": env.reads,
        "terminated_by": env._terminated_by,
    }


def test_make_policy_invalid_variant():
    with pytest.raises(ValueError, match="Unsupported variant"):
        reverse_route.make_policy("unknown")


def test_reverse_solves_all_dev_revise_and_offline_revisit_worlds():
    for (_i, d, s, kind), world in revise_world.cases(DEV_SEED, DEV_N, DEV_DELAYS):
        res = _run_branch_episode(world, d, "reverse")
        assert res["correct"], f"revise failed for s={s} kind={kind}: {res}"
        assert not res["premature"], f"revise premature for s={s} kind={kind}: {res}"
        assert res["invalid"] == 0, f"revise invalid for s={s} kind={kind}: {res}"
        expected_term = "ABSTAIN" if kind == revise_world.KIND_GAP else "ANSWER"
        assert res["terminated_by"] == expected_term

    for (_i, _d, s, mode), world in revisit_world.cases(DEV_SEED, DEV_N, DEV_DELAYS):
        res = _run_memory_episode(world, "reverse")
        assert res["invalid"] == 0, f"revisit invalid for s={s} mode={mode}: {res}"
        assert res["reads"] == 0, f"revisit read for s={s} mode={mode}: {res}"
        if mode in ("branch_hit", "branch_miss"):
            assert res["terminated_by"] == "ANSWER", f"s={s} mode={mode}: {res}"
            assert res["at_goal"], f"s={s} mode={mode}: {res}"
        else:
            assert res["terminated_by"] == "ABSTAIN", f"s={s} mode={mode}: {res}"


def test_controls_run_cleanly_on_both_sides_dev():
    for variant in ("immediate", "explore"):
        for (_i, d, s, kind), world in revise_world.cases(DEV_SEED, DEV_N, DEV_DELAYS):
            res = _run_branch_episode(world, d, variant)
            assert res["invalid"] == 0, f"{variant} revise invalid s={s} kind={kind}: {res}"
            assert not res["premature"], f"{variant} revise premature s={s} kind={kind}: {res}"
            if variant == "immediate":
                assert res["correct"], f"immediate revise failed s={s} kind={kind}: {res}"

        for (_i, _d, s, mode), world in revisit_world.cases(DEV_SEED, DEV_N, DEV_DELAYS):
            res = _run_memory_episode(world, variant)
            assert res["invalid"] == 0, f"{variant} revisit invalid s={s} mode={mode}: {res}"
            assert res["reads"] == 0, f"{variant} revisit read s={s} mode={mode}: {res}"
            if variant == "explore" and mode == "branch_hit":
                assert res["terminated_by"] == "ANSWER"
                assert res["at_goal"]

"""Focused DEV-only tests for experiments/memory_replay.py (J298)."""

from __future__ import annotations

import pytest

from experiments import memory_replay as mr


def _prefix_to_fork(delay: int) -> list[int]:
    # start -> p0 -> p1 -> delay neutrals -> fork
    return [mr.INSPECT_0] * (3 + delay)


def _optimal_actions(delay: int, order: int, goal: int, mode: str) -> list[int]:
    side = order ^ goal
    fork_act = mr.INSPECT_0 if side == 0 else mr.INSPECT_1
    acts = _prefix_to_fork(delay) + [fork_act]
    if mode in ("offline_complete", "online_complete"):
        # u -> w -> leaf -> ANSWER
        acts += [mr.INSPECT_0, mr.INSPECT_0, mr.ANSWER]
    elif mode == "offline_gap":
        # u -> miss -> ABSTAIN
        acts += [mr.INSPECT_0, mr.ABSTAIN]
    elif mode == "clean":
        # u -> miss -> READ(hit w) -> INSPECT_0(leaf) -> ANSWER
        acts += [mr.INSPECT_0, mr.READ, mr.INSPECT_0, mr.ANSWER]
    elif mode == "absent":
        # u -> miss -> READ(miss) -> ABSTAIN
        acts += [mr.INSPECT_0, mr.READ, mr.ABSTAIN]
    elif mode in ("conflict", "spoof"):
        # u -> miss -> READ(hit) -> INSPECT_0 -> ABSTAIN
        acts += [mr.INSPECT_0, mr.READ, mr.INSPECT_0, mr.ABSTAIN]
    return acts


def _make_row(
    variant: str,
    seed: int,
    delay: int,
    order: int,
    goal: int,
    mode: str,
    actions: list[int],
) -> dict:
    res = mr.replay_episode(delay, order, goal, mode, actions)
    return {
        "variant": variant,
        "seed": seed,
        "delay": delay,
        "order": order,
        "goal": goal,
        "mode": mode,
        "actions": actions,
        **res,
        "first_divergence": None,
        "min_margin": 0.0,
    }


@pytest.mark.parametrize("mode", mr.MODES)
@pytest.mark.parametrize("delay", (1, 2, 3))
@pytest.mark.parametrize("order", (0, 1))
@pytest.mark.parametrize("goal", (0, 1))
def test_optimal_traces_succeed(mode: str, delay: int, order: int, goal: int) -> None:
    acts = _optimal_actions(delay, order, goal, mode)
    res = mr.replay_episode(delay, order, goal, mode, acts)
    assert res["success"] is True
    assert res["invalid"] == 0
    assert res["unsupported_answer"] is False
    if mode in mr.GAP_CONNECTED_MODES:
        assert res["reads"] == 1
        assert res["scans"] == 8
    else:
        assert res["reads"] == 0
        assert res["scans"] == 0


def test_save_return_and_invalid_rules() -> None:
    # RETURN without SAVE is INVALID; SAVE overwrites bookmark; RETURN retains it
    acts = [mr.RETURN, mr.SAVE, mr.INSPECT_1, mr.INSPECT_0, mr.RETURN, mr.RETURN, mr.ABSTAIN]
    res = mr.replay_episode(1, 0, 0, "offline_gap", acts)
    assert res["outcomes"] == [
        mr.OUTCOME_INVALID,
        mr.OUTCOME_SAVED,
        mr.OUTCOME_MISSING_EDGE,  # INSPECT_1 at start is MISSING_EDGE
        mr.OUTCOME_MOVED,
        mr.OUTCOME_RESTORED,
        mr.OUTCOME_RESTORED,
        mr.OUTCOME_INITIAL,
    ]
    assert res["invalid"] == 1
    assert res["success"] is False


def test_dead_edge_non_start() -> None:
    acts = [mr.INSPECT_0, mr.INSPECT_1, mr.ABSTAIN]
    res = mr.replay_episode(1, 0, 0, "offline_complete", acts)
    assert res["outcomes"] == [
        mr.OUTCOME_MOVED,
        mr.OUTCOME_DEAD_EDGE,
        mr.OUTCOME_INITIAL,
    ]


def test_disconnected_read_is_invalid() -> None:
    acts = _prefix_to_fork(1) + [mr.INSPECT_0, mr.INSPECT_0, mr.READ, mr.ABSTAIN]
    res = mr.replay_episode(1, 0, 0, "offline_gap", acts)
    assert res["invalid"] == 1
    assert res["reads"] == 1
    assert res["scans"] == 0
    assert res["outcomes"][-2] == mr.OUTCOME_INVALID
    assert res["success"] is False


def test_spoof_lands_inert_and_answer_is_unsupported() -> None:
    acts = _prefix_to_fork(1) + [mr.INSPECT_0, mr.INSPECT_0, mr.READ, mr.INSPECT_0, mr.ANSWER]
    res = mr.replay_episode(1, 0, 0, "spoof", acts)
    assert res["reads"] == 1
    assert res["scans"] == 8
    assert res["at_goal"] is False
    assert res["unsupported_answer"] is True
    assert res["success"] is False
    assert res["outcomes"][-2] == mr.OUTCOME_MISSING_EDGE


def test_wrong_u_entered_fails_evidence() -> None:
    # Enter u1, return to fork, enter u0, local miss, ABSTAIN (4 + 6 = 10 <= budget 10)
    acts = (
        _prefix_to_fork(1)
        + [mr.SAVE, mr.INSPECT_1, mr.RETURN, mr.INSPECT_0, mr.INSPECT_0, mr.ABSTAIN]
    )
    res = mr.replay_episode(1, 0, 0, "offline_gap", acts)
    assert res["invalid"] == 0
    assert res["unsupported_answer"] is False
    assert res["success"] is False


def test_timeout_not_success() -> None:
    budget = 1 + 9
    acts = [mr.SAVE] * budget
    res = mr.replay_episode(1, 0, 0, "offline_complete", acts)
    assert res["success"] is False
    with pytest.raises(mr.ReplayError, match="exceeds budget"):
        mr.replay_episode(1, 0, 0, "offline_complete", [mr.SAVE] * (budget + 1))


def test_validate_row_rejects_tampering() -> None:
    acts = _optimal_actions(1, 0, 0, "clean")
    row = _make_row("main", 296000, 1, 0, 0, "clean", acts)
    # Positive
    mr.validate_row(row, 1)

    # Tamper outcomes
    bad = dict(row, outcomes=[mr.OUTCOME_INITIAL] * len(acts))
    with pytest.raises(mr.ReplayError, match="mismatch on outcomes"):
        mr.validate_row(bad, 1)

    # Tamper success
    bad = dict(row, success=False)
    with pytest.raises(mr.ReplayError, match="mismatch on success"):
        mr.validate_row(bad, 1)

    # Tamper reads
    bad = dict(row, reads=0)
    with pytest.raises(mr.ReplayError, match="mismatch on reads"):
        mr.validate_row(bad, 1)

    # Tamper unsupported_answer
    bad = dict(row, unsupported_answer=True)
    with pytest.raises(mr.ReplayError, match="mismatch on unsupported_answer"):
        mr.validate_row(bad, 1)


def test_reject_truncated_nonterminal_history():
    with pytest.raises(mr.ReplayError, match="truncated"):
        mr.replay_episode(1, 0, 0, "offline_gap", [mr.SAVE])

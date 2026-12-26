"""Unit tests for experiments.two_updates (J324-two-updates).

Uses DEV seed 1402 only; never touches training or fresh seeds.
"""

from __future__ import annotations

import numpy as np
import pytest

from experiments import fork_audit as j317
from experiments import revision_world as j313
from experiments import two_updates as j324
from experiments.branch_env import INSPECT_0, INSPECT_1
from jepa_play.read_action import READ

DEV_SEED = 1402


def _script_predict_fork_from_obs(
    obs: np.ndarray,
    *,
    ignore_first: bool = False,
    ignore_second: bool = False,
) -> int:
    """Predict fork action from observations only using repeated e3 reads."""
    e3 = np.eye(32, dtype=np.float32)[3]
    p0 = obs[1, :32]
    p1 = obs[2, :32]
    goal_vec = obs[0, 32:64]

    # Determine order from previews matching goal_vec.
    d0 = float(np.dot(p0, goal_vec))
    d1 = float(np.dot(p1, goal_vec))
    side = 0 if d0 > d1 else 1

    # Scan for e3 queries followed by reply observations.
    reply_count = 0
    for t in range(len(obs) - 1):
        if np.allclose(obs[t, :32], e3) and obs[t + 1, 65] > 0.5:
            reply_count += 1
            is_flip = bool(np.allclose(obs[t + 1, :32], goal_vec))
            if reply_count == 1 and ignore_first:
                continue
            if reply_count == 2 and ignore_second:
                continue
            if is_flip:
                side ^= 1

    return INSPECT_1 if side == 1 else INSPECT_0


def test_conditions_and_validation() -> None:
    assert j324.CONDITIONS == ("single", "length", "double")
    with pytest.raises(ValueError, match="second must be 0"):
        j324.make_case(DEV_SEED, 1, 0, 0, 0, 1, "single")
    with pytest.raises(ValueError, match="second must be 0"):
        j324.make_case(DEV_SEED, 1, 0, 0, 0, 1, "length")
    with pytest.raises(ValueError, match="condition"):
        j324.make_case(DEV_SEED, 1, 0, 0, 0, 0, "invalid")


@pytest.mark.parametrize("d1", [1, 2])
@pytest.mark.parametrize("goal", [0, 1])
def test_group_invariants_dev_seed(d1: int, goal: int) -> None:
    j324.validate_group(DEV_SEED, d1, goal)


@pytest.mark.parametrize("d1", [1, 2])
@pytest.mark.parametrize("goal", [0, 1])
@pytest.mark.parametrize("order", [0, 1])
@pytest.mark.parametrize("first", [0, 1])
def test_exact_identity_to_original_single(
    d1: int, goal: int, order: int, first: int
) -> None:
    mode = "flip" if first == 1 else "keep"
    world = j313.make_world(DEV_SEED, d1, 1, order, goal, mode)
    demo = j313.demo_actions(d1, 1, order, goal, mode)
    ref_obs = np.stack(j317._replay_teacher_prefix(world, demo), axis=0).astype(np.float32)
    ref_actions = np.asarray((*demo[:-2], demo[-2]), dtype=np.int32)

    obs, actions = j324.make_case(DEV_SEED, d1, goal, order, first, 0, "single")
    assert obs.dtype == np.float32
    assert actions.dtype == np.int32
    assert np.array_equal(obs, ref_obs)
    assert np.array_equal(actions, ref_actions)


@pytest.mark.parametrize("d1", [1, 2])
@pytest.mark.parametrize("goal", [0, 1])
def test_double_structure_and_lengths(d1: int, goal: int) -> None:
    single_cases = list(j324.iter_cases(DEV_SEED, d1, goal, "single"))
    length_cases = list(j324.iter_cases(DEV_SEED, d1, goal, "length"))
    double_cases = list(j324.iter_cases(DEV_SEED, d1, goal, "double"))

    assert len(single_cases) == 4
    assert len(length_cases) == 4
    assert len(double_cases) == 8

    # Check lexicographic ordering.
    assert [(o, f, s) for o, f, s, _, _ in double_cases] == [
        (o, f, s) for o in (0, 1) for f in (0, 1) for s in (0, 1)
    ]

    length_T = length_cases[0][3].shape[0]
    for _o, _f, _s, obs, actions in double_cases:
        assert obs.shape == (length_T, 78)
        assert actions.shape == (length_T,)
        q_idx1 = d1 + 3
        q_idx2 = d1 + 5
        assert actions[q_idx1] == READ
        assert actions[q_idx1 + 1] == INSPECT_0
        assert actions[q_idx2] == READ
        assert actions[q_idx2 + 1] == INSPECT_0


@pytest.mark.parametrize("d1", [1, 2])
@pytest.mark.parametrize("goal", [0, 1])
def test_script_solves_all_and_ignoring_witness_fails_octet(
    d1: int, goal: int
) -> None:
    for cond in j324.CONDITIONS:
        for _o, _f, _s, obs, actions in j324.iter_cases(DEV_SEED, d1, goal, cond):
            assert _script_predict_fork_from_obs(obs) == int(actions[-1])

    double_cases = list(j324.iter_cases(DEV_SEED, d1, goal, "double"))
    assert not all(
        _script_predict_fork_from_obs(obs, ignore_first=True) == int(actions[-1])
        for _o, _f, _s, obs, actions in double_cases
    )
    assert not all(
        _script_predict_fork_from_obs(obs, ignore_second=True) == int(actions[-1])
        for _o, _f, _s, obs, actions in double_cases
    )

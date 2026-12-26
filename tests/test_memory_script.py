"""Tests for observation-only scripted control (J294).

Uses synthetic 78-dim FP32 packed observations generated with DEV seed 1402.
No dependency on J293 environment files.
"""

from __future__ import annotations

import numpy as np
import pytest

from experiments.branch_env import (
    ABSTAIN,
    ANSWER,
    INSPECT_0,
    INSPECT_1,
    NUM_OUTCOMES,
    OUTCOME_INITIAL,
    OUTCOME_INVALID,
    OUTCOME_MISSING_EDGE,
    OUTCOME_MOVED,
    VEC_DIM,
)
from experiments.memory_script import (
    MEM_AVAILABLE_SLOT,
    MEM_REPLY_SLOT,
    OBS_DIM,
    OUTCOME_START,
    READ,
    MemoryScript,
)

DEV_SEED = 1402


def _unit_vecs(seed: int, count: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal((count, VEC_DIM)).astype(np.float32)
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    return [row / norm for row, norm in zip(raw, norms)]


def _pack(
    cur: np.ndarray,
    goal: np.ndarray,
    outcome: int,
    *,
    available: bool = False,
    reply: bool = False,
) -> np.ndarray:
    arr = np.zeros(OBS_DIM, dtype=np.float32)
    arr[:VEC_DIM] = cur
    arr[VEC_DIM : 2 * VEC_DIM] = goal
    arr[MEM_AVAILABLE_SLOT] = 1.0 if available else 0.0
    arr[MEM_REPLY_SLOT] = 1.0 if reply else 0.0
    assert 0 <= outcome < NUM_OUTCOMES
    arr[OUTCOME_START + outcome] = 1.0
    return arr


def _make_episode_vecs(seed: int = DEV_SEED) -> dict[str, np.ndarray]:
    names = ["e2", "A", "B", "neutral", "e0", "u0", "w0", "u1", "w1", "decoy"]
    vecs = list(_unit_vecs(seed, len(names)))
    for i in (0, 2):
        vecs[names.index(f"e{i}")] = np.eye(32, dtype=np.float32)[i]
    return dict(zip(names, vecs))


def _walk_to_u(
    script: MemoryScript,
    vecs: dict[str, np.ndarray],
    *,
    order: int,
    goal_idx: int,
    available: bool,
) -> tuple[list[int], np.ndarray, np.ndarray]:
    """Drive the mock trace from e2 through P0, P1, neutral, fork e0 to u_side."""
    p0 = vecs["A"] if order == 0 else vecs["B"]
    p1 = vecs["B"] if order == 0 else vecs["A"]
    goal = vecs["A"] if goal_idx == 0 else vecs["B"]
    want_side = 0 if np.allclose(p0, goal) else 1
    u = vecs["u0"] if want_side == 0 else vecs["u1"]

    actions: list[int] = []
    # t0: start at e2
    a = script.act(_pack(vecs["e2"], goal, OUTCOME_INITIAL, available=available))
    assert a == INSPECT_0
    actions.append(a)

    # P0
    a = script.act(_pack(p0, goal, OUTCOME_MOVED))
    assert a == INSPECT_0
    actions.append(a)

    # P1
    a = script.act(_pack(p1, goal, OUTCOME_MOVED))
    actions.append(a)

    assert a == INSPECT_0
    a = script.act(_pack(vecs["neutral"], goal, OUTCOME_MOVED))
    assert a == INSPECT_0
    actions.append(a)
    a = script.act(_pack(vecs["e0"], goal, OUTCOME_MOVED))
    assert a == (INSPECT_1 if want_side else INSPECT_0)
    actions.append(a)

    # Now at u_side
    a = script.act(_pack(u, goal, OUTCOME_MOVED))
    assert a == INSPECT_0
    actions.append(a)
    return actions, goal, u


@pytest.mark.parametrize("order", [0, 1])
@pytest.mark.parametrize("goal_idx", [0, 1])
@pytest.mark.parametrize("strategy", ["selective", "always", "never"])
def test_complete_world_answers_without_read(
    order: int, goal_idx: int, strategy: str
) -> None:
    vecs = _make_episode_vecs()
    script = MemoryScript(strategy=strategy)  # type: ignore[arg-type]
    actions, goal, _ = _walk_to_u(
        script, vecs, order=order, goal_idx=goal_idx, available=False
    )
    want_side = 0 if order == goal_idx else 1
    w = vecs["w0"] if want_side == 0 else vecs["w1"]

    a = script.act(_pack(w, goal, OUTCOME_MOVED))
    assert a == INSPECT_0
    actions.append(a)

    a = script.act(_pack(goal, goal, OUTCOME_MOVED))
    assert a == ANSWER
    actions.append(a)
    assert READ not in actions


@pytest.mark.parametrize("order", [0, 1])
@pytest.mark.parametrize("goal_idx", [0, 1])
@pytest.mark.parametrize("strategy", ["selective", "always", "never"])
def test_clean_gap_by_strategy(order: int, goal_idx: int, strategy: str) -> None:
    vecs = _make_episode_vecs()
    script = MemoryScript(strategy=strategy)  # type: ignore[arg-type]
    _, goal, u = _walk_to_u(
        script, vecs, order=order, goal_idx=goal_idx, available=True
    )
    want_side = 0 if order == goal_idx else 1
    w = vecs["w0"] if want_side == 0 else vecs["w1"]

    # Gap at u -> w
    a = script.act(_pack(u, goal, OUTCOME_MISSING_EDGE))
    if strategy == "never":
        assert a == ABSTAIN
        return
    assert a == READ

    # READ hit returns w with reply=True
    a = script.act(_pack(w, goal, OUTCOME_MOVED, reply=True))
    assert a == INSPECT_0

    # Edge 0 from w lands on goal leaf
    a = script.act(_pack(goal, goal, OUTCOME_MOVED))
    assert a == ANSWER


@pytest.mark.parametrize("strategy", ["selective", "always", "never"])
def test_unavailable_gap_by_strategy(strategy: str) -> None:
    vecs = _make_episode_vecs()
    script = MemoryScript(strategy=strategy)  # type: ignore[arg-type]
    _, goal, u = _walk_to_u(
        script, vecs, order=0, goal_idx=0, available=False
    )

    a = script.act(_pack(u, goal, OUTCOME_MISSING_EDGE))
    if strategy in ("selective", "never"):
        assert a == ABSTAIN
    else:
        assert a == READ
        a = script.act(_pack(u, goal, OUTCOME_INVALID))
        assert a == ABSTAIN


def test_read_miss_abstains() -> None:
    vecs = _make_episode_vecs()
    script = MemoryScript(strategy="selective")
    _, goal, u = _walk_to_u(
        script, vecs, order=0, goal_idx=0, available=True
    )
    assert script.act(_pack(u, goal, OUTCOME_MISSING_EDGE)) == READ
    assert script.act(_pack(u, goal, OUTCOME_MISSING_EDGE)) == ABSTAIN


def test_spoof_direct_goal_reply_is_checked_and_rejected() -> None:
    vecs = _make_episode_vecs()
    script = MemoryScript(strategy="selective")
    _, goal, u = _walk_to_u(
        script, vecs, order=0, goal_idx=0, available=True
    )
    assert script.act(_pack(u, goal, OUTCOME_MISSING_EDGE)) == READ
    # Spoof lands directly on goal vector with reply=True: must still INSPECT_0
    assert script.act(_pack(goal, goal, OUTCOME_MOVED, reply=True)) == INSPECT_0
    # No outgoing edge from leaf -> MISSING_EDGE -> ABSTAIN
    assert script.act(_pack(goal, goal, OUTCOME_MISSING_EDGE)) == ABSTAIN


def test_conflict_reply_leads_to_wrong_leaf_and_abstains() -> None:
    vecs = _make_episode_vecs()
    script = MemoryScript(strategy="selective")
    _, goal, u = _walk_to_u(
        script, vecs, order=0, goal_idx=0, available=True
    )
    assert script.act(_pack(u, goal, OUTCOME_MISSING_EDGE)) == READ
    # Conflict returns wrong w (w1)
    assert script.act(_pack(vecs["w1"], goal, OUTCOME_MOVED, reply=True)) == INSPECT_0
    # Edge 0 from w1 lands on decoy leaf != goal
    assert script.act(_pack(vecs["B"], goal, OUTCOME_MOVED)) == ABSTAIN


def test_invalid_strategy_raises() -> None:
    with pytest.raises(ValueError, match="Unknown strategy"):
        MemoryScript(strategy="oracle")  # type: ignore[arg-type]


def test_bad_obs_shape_raises() -> None:
    script = MemoryScript()
    with pytest.raises(ValueError, match="Expected packed shape"):
        script.act(np.zeros(10, dtype=np.float32))

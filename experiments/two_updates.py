"""J324-two-updates: Two-witness supplied-prefix composition benchmark.

Constructs matched ``single``, ``length``, and ``double`` supplied observation
streams from J313 (``experiments.revision_world``) and J317
(``experiments.fork_audit._replay_teacher_prefix``) without training, fitting,
weights, or autonomous rollout.
"""

from __future__ import annotations

from typing import Iterator, List, Tuple

import numpy as np

from experiments import fork_audit as j317
from experiments import revision_world as j313
from experiments.branch_env import INSPECT_0, INSPECT_1
from jepa_play.read_action import READ

EXPERIMENT_ID: str = "J324-two-updates"
CONDITIONS: Tuple[str, ...] = ("single", "length", "double")
TRAIN_SEEDS: Tuple[int, ...] = tuple(range(313000, 313032))
FRESH_SEEDS: Tuple[int, ...] = tuple(range(324000, 324032))
DELAYS: Tuple[int, ...] = (1, 2)
GOALS: Tuple[int, ...] = (0, 1)
ORDERS: Tuple[int, ...] = (0, 1)
BITS: Tuple[int, ...] = (0, 1)

__all__ = [
    "BITS",
    "CONDITIONS",
    "DELAYS",
    "EXPERIMENT_ID",
    "FRESH_SEEDS",
    "GOALS",
    "ORDERS",
    "TRAIN_SEEDS",
    "iter_cases",
    "make_case",
    "validate_group",
]


def _mode_for_bit(bit: int) -> str:
    if bit not in (0, 1) or isinstance(bit, bool):
        raise ValueError(f"witness bit must be int 0 or 1, got {bit!r}")
    return "flip" if bit == 1 else "keep"


def _validate_args(
    d1: int, goal: int, order: int, first: int, second: int, condition: str
) -> None:
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}, got {condition!r}")
    if d1 not in (1, 2, 3):
        raise ValueError(f"d1 must be in 1..3, got {d1}")
    if goal not in (0, 1):
        raise ValueError(f"goal must be 0 or 1, got {goal}")
    if order not in (0, 1):
        raise ValueError(f"order must be 0 or 1, got {order}")
    _mode_for_bit(first)
    _mode_for_bit(second)
    if condition in ("single", "length") and second != 0:
        raise ValueError(
            f"second must be 0 for condition={condition!r}, got {second}"
        )


def _expected_fork_action(
    order: int, goal: int, first: int, second: int, condition: str
) -> int:
    side = int(order) ^ int(goal) ^ int(first)
    if condition == "double":
        side ^= int(second)
    return INSPECT_1 if side == 1 else INSPECT_0


def _build_single_prefix(
    seed: int, d1: int, d2: int, goal: int, order: int, bit: int
) -> Tuple[np.ndarray, Tuple[int, ...]]:
    mode = _mode_for_bit(bit)
    world = j313.make_world(
        seed=seed, d1=d1, d2=d2, order=order, goal=goal, mode=mode
    )
    demo = j313.demo_actions(d1=d1, d2=d2, order=order, goal=goal, mode=mode)
    prefix_obs = j317._replay_teacher_prefix(world, demo)
    return np.stack(prefix_obs, axis=0).astype(np.float32), demo


def make_case(
    seed: int,
    d1: int,
    goal: int,
    order: int,
    first: int,
    second: int,
    condition: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(obs, actions)`` for one supplied-prefix two-updates case.

    ``obs`` has shape ``[T, 78]`` float32 and ``actions`` has shape ``[T]``
    int32, covering reset through the fork landmark ``e0`` and including the
    predicted fork action at the final step.
    """
    _validate_args(d1, goal, order, first, second, condition)

    fork_action = _expected_fork_action(order, goal, first, second, condition)

    if condition == "single":
        obs, demo = _build_single_prefix(seed, d1, 1, goal, order, first)
        actions = np.asarray((*demo[:-2], fork_action), dtype=np.int32)
        return obs, actions

    if condition == "length":
        obs, demo = _build_single_prefix(seed, d1, 3, goal, order, first)
        actions = np.asarray((*demo[:-2], fork_action), dtype=np.int32)
        return obs, actions

    # condition == "double"
    obs1, demo1 = _build_single_prefix(seed, d1, 1, goal, order, first)
    obs2, _demo2 = _build_single_prefix(seed, d1, 1, goal, order, second)

    q_idx = d1 + 3
    reply_idx = d1 + 4
    obs = np.concatenate(
        [
            obs1[: reply_idx + 1],
            obs2[q_idx : reply_idx + 1],
            obs1[reply_idx + 1 :],
        ],
        axis=0,
    ).astype(np.float32)
    actions = np.asarray(
        (
            *demo1[: reply_idx + 1],
            READ,
            INSPECT_0,
            *demo1[reply_idx + 1 : -2],
            fork_action,
        ),
        dtype=np.int32,
    )
    return obs, actions


def iter_cases(
    seed: int,
    d1: int,
    goal: int,
    condition: str,
) -> Iterator[Tuple[int, int, int, np.ndarray, np.ndarray]]:
    """Yield ``(order, first, second, obs, actions)`` in lexicographic order."""
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}, got {condition!r}")
    second_values: Tuple[int, ...] = BITS if condition == "double" else (0,)
    for order in ORDERS:
        for first in BITS:
            for second in second_values:
                obs, actions = make_case(
                    seed=seed,
                    d1=d1,
                    goal=goal,
                    order=order,
                    first=first,
                    second=second,
                    condition=condition,
                )
                yield order, first, second, obs, actions


def validate_group(seed: int, d1: int, goal: int) -> None:
    """Validate structural invariants for a matched (seed, d1, goal) group."""
    by_cond = {
        cond: list(iter_cases(seed, d1, goal, cond)) for cond in CONDITIONS
    }

    single_ref = by_cond["single"][0][3]
    length_ref = by_cond["length"][0][3]
    double_ref = by_cond["double"][0][3]

    if length_ref.shape != double_ref.shape:
        raise ValueError(
            f"length and double T mismatch: {length_ref.shape} vs {double_ref.shape}"
        )
    if single_ref.shape[1] != 78 or length_ref.shape[1] != 78:
        raise ValueError("Expected observation width 78")

    # Equal fork observations across all conditions and cases.
    ref_fork = single_ref[-1]
    for cond in CONDITIONS:
        cases = by_cond[cond]
        ref_obs = cases[0][3]
        reply_idxs = np.flatnonzero(ref_obs[:, 65])
        expected_replies = 2 if cond == "double" else 1
        if len(reply_idxs) != expected_replies:
            raise ValueError(
                f"{cond}: expected {expected_replies} reply steps, got {reply_idxs}"
            )
        if np.any(ref_obs[:, 66:70]) or np.any(ref_obs[:, 77]):
            raise ValueError(f"{cond}: unexpected action or timing channel activity")

        for order, first, second, obs, _actions in cases:
            if obs.shape != ref_obs.shape:
                raise ValueError(f"{cond}: shape mismatch {obs.shape} != {ref_obs.shape}")
            if not np.array_equal(obs[-1], ref_fork):
                raise ValueError(f"{cond}: fork observation differs for {(order, first, second)}")
            if not np.array_equal(obs[:, 32:], ref_obs[:, 32:]):
                raise ValueError(f"{cond}: noncue channels differ for {(order, first, second)}")
            changed = set(np.flatnonzero(np.any(obs[:, :32] != ref_obs[:, :32], axis=1)))
            expected = {1, 2} if order != 0 else set()
            if first != 0:
                expected.add(int(reply_idxs[0]))
            if cond == "double" and second != 0:
                expected.add(int(reply_idxs[1]))
            if changed != expected:
                raise ValueError(
                    f"{cond}: unexpected changed steps {changed} != {expected} "
                    f"for {(order, first, second)}"
                )

"""Independent NumPy-only permutation and STOP tape replay audit (J914).

No project imports. Verifies completed action tapes against goal permutations
using scalar/NumPy replay of legal upper-triangle swaps and cycle-count
shortest distance.
"""

from __future__ import annotations

import numpy as np


def _validate_inputs(actions: object, goal: object) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(actions, np.ndarray) or not isinstance(goal, np.ndarray):
        raise ValueError("actions and goal must be numpy integer arrays")
    if actions.ndim != 2 or goal.ndim != 2:
        raise ValueError(
            f"actions and goal must be 2D arrays, got {actions.shape} and {goal.shape}"
        )
    if actions.shape != goal.shape:
        raise ValueError(
            f"shape mismatch: actions {actions.shape} != goal {goal.shape}"
        )
    if not np.issubdtype(actions.dtype, np.integer):
        raise ValueError(f"actions must have integer dtype, got {actions.dtype}")
    if not np.issubdtype(goal.dtype, np.integer):
        raise ValueError(f"goal must have integer dtype, got {goal.dtype}")
    return actions, goal


def _shortest_distance(goal_row: list[int]) -> int:
    n = len(goal_row)
    visited = [False] * n
    cycles = 0
    for start in range(n):
        if visited[start]:
            continue
        cycles += 1
        cur = start
        while not visited[cur]:
            visited[cur] = True
            cur = goal_row[cur]
    return n - cycles


def _validate_goal_row(goal_row: np.ndarray, row_idx: int, n: int) -> list[int]:
    vals = [int(v) for v in goal_row]
    seen = [False] * n
    for v in vals:
        if v < 0 or v >= n:
            raise ValueError(f"goal[{row_idx}] value {v} out of range [0, {n})")
        if seen[v]:
            raise ValueError(f"goal[{row_idx}] has duplicate value {v}")
        seen[v] = True
    return vals


def grade(actions: np.ndarray, goal: np.ndarray) -> dict[str, int]:
    """Replay action tapes independently and return exchange_eval.grade stats."""
    acts, tgt = _validate_inputs(actions, goal)
    b, n = tgt.shape
    if b == 0:
        return dict(
            shortest=0,
            wrong_stop=0,
            timeout=0,
            moves=0,
            multi=0,
            multi_shortest=0,
        )
    if n < 1:
        raise ValueError(f"N must be >= 1 for non-empty batch, got {n}")

    max_cmd = 1 + n * n
    shortest = 0
    wrong_stop = 0
    timeout = 0
    moves = 0
    multi = 0
    multi_shortest = 0

    for row in range(b):
        goal_list = _validate_goal_row(tgt[row], row, n)
        dist = _shortest_distance(goal_list)
        is_multi = dist >= 2
        if is_multi:
            multi += 1

        actual = list(range(n))
        ended = False
        row_moves = 0

        for step in range(n):
            cmd = int(acts[row, step])
            if ended:
                if cmd != -1:
                    raise ValueError(
                        f"actions[{row}, {step}]={cmd} invalid after STOP (expected -1)"
                    )
                continue

            if cmd == 0:
                ended = True
            elif 1 <= cmd < max_cmd:
                idx = cmd - 1
                i, j = divmod(idx, n)
                if not (0 <= i < j < n):
                    raise ValueError(
                        f"actions[{row}, {step}]={cmd} encodes illegal pair ({i}, {j})"
                    )
                actual[i], actual[j] = actual[j], actual[i]
                row_moves += 1
            else:
                raise ValueError(
                    f"actions[{row}, {step}]={cmd} out of legal range [0, {max_cmd})"
                )

        moves += row_moves
        if not ended:
            timeout += 1
        elif actual == goal_list:
            if row_moves == dist:
                shortest += 1
                if is_multi:
                    multi_shortest += 1
        else:
            wrong_stop += 1

    return dict(
        shortest=shortest,
        wrong_stop=wrong_stop,
        timeout=timeout,
        moves=moves,
        multi=multi,
        multi_shortest=multi_shortest,
    )

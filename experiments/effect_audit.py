"""Independent paired action-failure replay grader (J927, J925).

NumPy-only grader for swap-command tapes with optional dropped first swap.
Command encoding matches experiments/exchange_world.py:
  -1: post-STOP padding
   0: STOP (must be followed exclusively by -1)
   1 + i*N + j (0 <= i < j < N): swap slots i and j
"""

from __future__ import annotations

import numpy as np


def _validate_goal(goal: np.ndarray) -> np.ndarray:
    tgt = np.asarray(goal)
    if tgt.ndim != 2:
        raise ValueError(f"goal must have shape [B, N], got {tgt.shape}")
    if tgt.dtype == np.bool_ or not np.issubdtype(tgt.dtype, np.integer):
        raise ValueError(f"goal must have integer dtype, got {tgt.dtype}")
    b, n = tgt.shape
    if n < 1:
        raise ValueError(f"goal must have N >= 1, got {n}")
    expected = np.arange(n, dtype=tgt.dtype)
    for row in range(b):
        if not np.array_equal(np.sort(tgt[row]), expected):
            raise ValueError(f"goal[{row}] is not a valid permutation of 0..{n - 1}")
    return tgt


def _decode_swap(cmd: int, n: int, row: int, t: int) -> tuple[int, int]:
    max_cmd = 1 + n * n
    if cmd < 1 or cmd >= max_cmd:
        raise ValueError(f"tape[{row}, {t}]={cmd} out of legal swap range [1, {max_cmd})")
    i, j = divmod(cmd - 1, n)
    if not (i < j):
        raise ValueError(
            f"tape[{row}, {t}]={cmd} encodes illegal pair ({i}, {j}) with i >= j"
        )
    return i, j


def grade(
    tape: np.ndarray,
    reads: np.ndarray,
    goal: np.ndarray,
    dropped: bool,
) -> dict[str, int]:
    """Replay and grade a batch of command tapes against goals.

    Args:
        tape: integer array of shape [B, N+1].
        reads: boolean array of shape [B, N+1].
        goal: integer permutation array of shape [B, N].
        dropped: Python bool; if True, the first positive swap command on each
            row has no physical effect.

    Returns:
        Dictionary of plain Python int counts.
    """
    if not isinstance(dropped, bool):
        raise ValueError(f"dropped must be a Python bool, got {type(dropped).__name__}")

    tgt = _validate_goal(goal)
    b, n = tgt.shape
    t_steps = n + 1

    cmds = np.asarray(tape)
    if cmds.shape != (b, t_steps):
        raise ValueError(f"tape must have shape {(b, t_steps)}, got {cmds.shape}")
    if cmds.dtype == np.bool_ or not np.issubdtype(cmds.dtype, np.integer):
        raise ValueError(f"tape must have integer dtype, got {cmds.dtype}")

    rds = np.asarray(reads)
    if rds.shape != (b, t_steps):
        raise ValueError(f"reads must have shape {(b, t_steps)}, got {rds.shape}")
    if rds.dtype != np.bool_:
        raise ValueError(f"reads must have bool dtype, got {rds.dtype}")

    total = int(b)
    attempted = 0
    stopped = 0
    correct = 0
    wrong_stop = 0
    timeout = 0
    moves = 0
    requests = 0
    exact_reads = 0
    recovered = 0
    missed = 0

    for row in range(b):
        state = np.arange(n, dtype=tgt.dtype)
        row_stopped = False
        row_attempted = False
        row_dropped_used = False
        fail_mask = np.zeros(t_steps, dtype=bool)

        for t in range(t_steps):
            cmd = int(cmds[row, t])
            req = bool(rds[row, t])

            if row_stopped:
                if cmd != -1:
                    raise ValueError(
                        f"tape[{row}, {t}]={cmd} after STOP; expected -1"
                    )
                if req:
                    raise ValueError(
                        f"reads[{row}, {t}] is True on post-STOP padding -1"
                    )
                continue

            if cmd == -1:
                raise ValueError(f"tape[{row}, {t}]=-1 before STOP")

            if cmd == 0:
                if req:
                    raise ValueError(f"reads[{row}, {t}] is True on STOP (0)")
                row_stopped = True
                stopped += 1
                if np.array_equal(state, tgt[row]):
                    correct += 1
                    if row_attempted:
                        recovered += 1
                else:
                    wrong_stop += 1
                continue

            i, j = _decode_swap(cmd, n, row, t)
            row_attempted = True
            moves += 1
            if req:
                requests += 1

            if dropped and not row_dropped_used:
                row_dropped_used = True
                fail_mask[t] = True
                if not req:
                    missed += 1
            else:
                state[i], state[j] = state[j], state[i]

        if row_attempted:
            attempted += 1
        if not row_stopped:
            timeout += 1
        if np.array_equal(rds[row], fail_mask):
            exact_reads += 1

    return {
        "total": total,
        "attempted": attempted,
        "stopped": stopped,
        "correct": correct,
        "wrong_stop": wrong_stop,
        "timeout": timeout,
        "moves": moves,
        "requests": requests,
        "exact_reads": exact_reads,
        "recovered": recovered,
        "missed": missed,
    }

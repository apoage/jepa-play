"""Independent permutation exchange world (J879, Idea 09).

NumPy-only environment helpers for goal rearrangement by pairwise swaps.
`labels` and `distance` are for supervised training / oracle evaluation only;
no inference path may call them.
"""

from __future__ import annotations

import numpy as np

OBS_DIM = 32


def _validate_batch_perm(arr: np.ndarray, name: str) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim != 2:
        raise ValueError(f"{name} must have shape [B, N], got {a.shape}")
    if not np.issubdtype(a.dtype, np.integer):
        raise ValueError(f"{name} must have integer dtype, got {a.dtype}")
    b, n = a.shape
    if n < 1:
        raise ValueError(f"{name} must have N >= 1, got {n}")
    expected = np.arange(n, dtype=a.dtype)
    for row in range(b):
        if not np.array_equal(np.sort(a[row]), expected):
            raise ValueError(f"{name}[{row}] is not a valid permutation of 0..{n - 1}")
    return a


def _validate_pair(actual: np.ndarray, goal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    act = _validate_batch_perm(actual, "actual")
    tgt = _validate_batch_perm(goal, "goal")
    if act.shape != tgt.shape:
        raise ValueError(f"actual shape {act.shape} != goal shape {tgt.shape}")
    return act, tgt


def worlds(seed: int, batch: int, slots: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate independent Gaussian object features and goal permutations.

    Returns:
        x: float32 array of shape [batch, slots, 32] (standard normal).
        goal: int32 array of shape [batch, slots], where goal[b, i] is the
            initial object ID desired at slot i (initial actual is arange(N)).
    """
    if not isinstance(batch, (int, np.integer)) or batch < 0:
        raise ValueError(f"batch must be a non-negative integer, got {batch!r}")
    if not isinstance(slots, (int, np.integer)) or slots < 1:
        raise ValueError(f"slots must be a positive integer, got {slots!r}")
    b = int(batch)
    n = int(slots)
    q = b // 4
    if q > 0 and n < 2:
        raise ValueError("slots must be >= 2 when generating single-swap worlds")

    rng = np.random.default_rng(seed)
    x = rng.standard_normal((b, n, OBS_DIM)).astype(np.float32)

    goal = np.empty((b, n), dtype=np.int32)
    base = np.arange(n, dtype=np.int32)
    for row in range(b):
        if row < q:
            goal[row] = base
        elif row < 2 * q:
            perm = base.copy()
            i, j = rng.choice(n, size=2, replace=False)
            perm[i], perm[j] = perm[j], perm[i]
            goal[row] = perm
        else:
            goal[row] = rng.permutation(n).astype(np.int32)

    return x, goal


def labels(actual: np.ndarray, goal: np.ndarray) -> np.ndarray:
    """Supervised-only boolean target mask of shape [B, 1 + N*N].

    STOP (index 0) is True iff solved. Swap (1 + i*N + j for i < j) is True
    iff swapping slots i and j strictly increases the number of exactly placed
    objects. Indices with i >= j are always False.
    """
    act, tgt = _validate_pair(actual, goal)
    b, n = act.shape
    mask = np.zeros((b, 1 + n * n), dtype=bool)
    matches = act == tgt
    solved = np.all(matches, axis=1)
    mask[:, 0] = solved

    for i in range(n):
        for j in range(i + 1, n):
            before = matches[:, i].astype(np.int32) + matches[:, j].astype(np.int32)
            after = (act[:, j] == tgt[:, i]).astype(np.int32) + (
                act[:, i] == tgt[:, j]
            ).astype(np.int32)
            mask[:, 1 + i * n + j] = after > before

    return mask


def distance(actual: np.ndarray, goal: np.ndarray) -> np.ndarray:
    """Oracle minimum unrestricted swap count [B] via permutation cycles."""
    act, tgt = _validate_pair(actual, goal)
    b, n = act.shape
    out = np.empty((b,), dtype=np.int32)
    for row in range(b):
        # Map each object ID to its current slot, then build target-slot map.
        pos = np.empty(n, dtype=np.int32)
        pos[act[row]] = np.arange(n, dtype=np.int32)
        perm = pos[tgt[row]]
        visited = np.zeros(n, dtype=bool)
        cycles = 0
        for start in range(n):
            if visited[start]:
                continue
            cycles += 1
            cur = start
            while not visited[cur]:
                visited[cur] = True
                cur = int(perm[cur])
        out[row] = n - cycles
    return out


def execute(actual: np.ndarray, action: np.ndarray) -> np.ndarray:
    """Execute one legal command per world and return a new copied [B, N] array.

    Legal commands: 0 (STOP, no change) or 1 + i*N + j with 0 <= i < j < N.
    """
    act = _validate_batch_perm(actual, "actual")
    a = np.asarray(action)
    b, n = act.shape
    if a.shape != (b,):
        raise ValueError(f"action must have shape ({b},), got {a.shape}")
    if not np.issubdtype(a.dtype, np.integer):
        raise ValueError(f"action must have integer dtype, got {a.dtype}")

    max_action = 1 + n * n
    out = act.copy()
    for row in range(b):
        cmd = int(a[row])
        if cmd == 0:
            continue
        if cmd < 0 or cmd >= max_action:
            raise ValueError(f"action[{row}]={cmd} out of legal range [0, {max_action})")
        idx = cmd - 1
        i, j = divmod(idx, n)
        if not (i < j):
            raise ValueError(f"action[{row}]={cmd} encodes illegal pair ({i}, {j}) with i >= j")
        out[row, i], out[row, j] = out[row, j], out[row, i]

    return out

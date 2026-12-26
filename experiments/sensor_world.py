"""J345 sensor world simulator for Gate B primitive.

Passive observation stream with two complementary sensors (left/right) and a
requested label vector. No expert action targets, no masks, no policy logic
beyond the reference `script`.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

from experiments.branch_env import VEC_DIM, _unit_vec

OBS_DIM: int = 78
NUM_ACTIONS: int = 7
INSPECT_0: int = 1
INSPECT_1: int = 2
MAX_DELAY: int = 3
TRAIN_DELAYS: Tuple[int, ...] = (1, 2)
MAX_TRAIN_LEN: int = max(TRAIN_DELAYS) + 2  # 4
DEFAULT_TRAIN_SEEDS: Tuple[int, ...] = tuple(range(345000, 345512))
ACTION_RNG_SEED: int = 345
SHUFFLE_RNG_SEED: int = 346


def _require_int(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    return int(value)


def _validate_seed(seed: int) -> int:
    seed_i = _require_int(seed, "seed")
    if seed_i < 0:
        raise ValueError(f"seed must be non-negative, got {seed_i}")
    return seed_i


def _validate_delay(d: int) -> int:
    d_i = _require_int(d, "d")
    if d_i < 1 or d_i > MAX_DELAY:
        raise ValueError(f"d must be in 1..{MAX_DELAY}, got {d_i}")
    return d_i


def _validate_bit(value: int, name: str) -> int:
    v_i = _require_int(value, name)
    if v_i not in (0, 1):
        raise ValueError(f"{name} must be 0 or 1, got {v_i}")
    return v_i


def _validate_action(action: int) -> int:
    a_i = _require_int(action, "action")
    if a_i < 0 or a_i >= NUM_ACTIONS:
        raise ValueError(f"action must be in 0..{NUM_ACTIONS - 1}, got {a_i}")
    return a_i


def _sample_world(
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    seed_i = _validate_seed(seed)
    rng = np.random.default_rng(seed_i)
    vec_a = _unit_vec(rng, VEC_DIM)
    vec_b = _unit_vec(rng, VEC_DIM)
    while np.array_equal(vec_a, vec_b):
        vec_b = _unit_vec(rng, VEC_DIM)
    distractors = (
        _unit_vec(rng, VEC_DIM),
        _unit_vec(rng, VEC_DIM),
        _unit_vec(rng, VEC_DIM),
    )
    return vec_a, vec_b, distractors


def frames(seed: int, d: int, order: int, goal: int) -> np.ndarray:
    """Return passive observation stream of shape [d+2, 78], dtype float32."""
    d_i = _validate_delay(d)
    order_i = _validate_bit(order, "order")
    goal_i = _validate_bit(goal, "goal")

    vec_a, vec_b, distractors = _sample_world(seed)
    left = vec_a if order_i == 0 else vec_b
    request = vec_a if goal_i == 0 else vec_b

    out = np.zeros((d_i + 2, OBS_DIM), dtype=np.float32)
    # Initial passive frame: left label at [:32], request at [32:64].
    out[0, :VEC_DIM] = left
    out[0, VEC_DIM : 2 * VEC_DIM] = request

    # Distractor frames: identical across order and goal for a given seed/d.
    for i in range(d_i):
        out[i + 1, :VEC_DIM] = distractors[i]
        out[i + 1, VEC_DIM : 2 * VEC_DIM] = request

    # Final passive frame: zeros except [0]=1 and request at [32:64].
    out[d_i + 1, 0] = np.float32(1.0)
    out[d_i + 1, VEC_DIM : 2 * VEC_DIM] = request
    return out


def response(seed: int, order: int, goal: int, action: int) -> int:
    """Return observed packet presence bit (0 or 1) for a single action."""
    order_i = _validate_bit(order, "order")
    goal_i = _validate_bit(goal, "goal")
    action_i = _validate_action(action)

    vec_a, vec_b, _ = _sample_world(seed)
    left = vec_a if order_i == 0 else vec_b
    right = vec_b if order_i == 0 else vec_a
    request = vec_a if goal_i == 0 else vec_b

    if action_i == INSPECT_0:
        return int(np.array_equal(left, request))
    if action_i == INSPECT_1:
        return int(np.array_equal(right, request))
    return 0


def script(obs_frames: np.ndarray) -> int:
    """Reference script solving the task with a single vector comparison."""
    arr = np.asarray(obs_frames)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] != OBS_DIM:
        raise ValueError(f"obs_frames must have shape [T>=2, {OBS_DIM}], got {arr.shape}")
    if np.array_equal(arr[0, :VEC_DIM], arr[0, VEC_DIM : 2 * VEC_DIM]):
        return INSPECT_0
    return INSPECT_1


def training_data(
    seeds: Sequence[int] = DEFAULT_TRAIN_SEEDS,
    *,
    shuffled: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build observed or action-bucket-shuffled intervention dataset.

    Nesting order: seed -> delay in (1, 2) -> order in (0, 1) -> goal in (0, 1).
    Returns (obs [N, 4, 78] float32, lengths [N] int32, actions [N] int32, packets [N] int32).
    """
    seed_list = [_validate_seed(s) for s in seeds]
    n = len(seed_list) * len(TRAIN_DELAYS) * 2 * 2

    obs = np.zeros((n, MAX_TRAIN_LEN, OBS_DIM), dtype=np.float32)
    lengths = np.zeros((n,), dtype=np.int32)
    actions = np.random.default_rng(ACTION_RNG_SEED).integers(
        0, NUM_ACTIONS, size=n
    ).astype(np.int32)
    packets = np.zeros((n,), dtype=np.int32)

    idx = 0
    for seed_i in seed_list:
        for d_i in TRAIN_DELAYS:
            for order_i in (0, 1):
                for goal_i in (0, 1):
                    f = frames(seed_i, d_i, order_i, goal_i)
                    t = f.shape[0]
                    obs[idx, :t, :] = f
                    lengths[idx] = t
                    packets[idx] = response(seed_i, order_i, goal_i, int(actions[idx]))
                    idx += 1

    if shuffled:
        shuffle_rng = np.random.default_rng(SHUFFLE_RNG_SEED)
        for a in range(NUM_ACTIONS):
            bucket = np.flatnonzero(actions == a)
            if bucket.size > 0:
                packets[bucket] = shuffle_rng.permutation(packets[bucket])

    return obs, lengths, actions, packets

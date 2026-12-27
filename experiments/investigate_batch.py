"""J479-investigate-batch: Matched revisit-and-revise demonstrations batch.

Builds a ``{obs, actions, valid, reset, keys}`` batch at ``T = 13``,
``obs_dim = 78`` (default ``3968`` rows for ``n=48``, ``delays=(1, 2)``):
  - First ``3200`` rows: ``combination_batch.training_batch("mixed")[:3200]``,
    with all sequence arrays padded by one zero step at ``t = 12`` (``keys``
    unchanged).
  - Remaining rows (``768`` at default ``n=48``): replace incompatible
    demonstrations with ``revisit_world.cases(seed, n, (1, 2))`` across all 4
    modes (``branch_hit``, ``branch_miss``, ``bridge_hit``, ``bridge_miss``)
    and both sides in generator order. Exact routes are rolled out via
    ``revisit_score.expected_route(d, s, mode)`` on real ``MemoryEnv`` using
    ``feedback_batch.encode(obs, prev, "feedback")``, no resets, valid through
    terminal.
  - Keys on new rows: ``(0, 3000 + i, d, s, 30 + mode_idx, 0, 0)``, where
    ``mode_idx`` is the index in ``("branch_hit", "branch_miss",
    "bridge_hit", "bridge_miss")``.

All sibling ``experiments.*`` imports are lazy.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

EXPERIMENT_ID: str = "J479-investigate-batch"

TASK_REVISION: int = 0
BASE_ROWS: int = 3200
MAX_LEN: int = 13
PACK_DIM: int = 78

DEFAULT_SEED: int = 479000
DEFAULT_N: int = 48
DEFAULT_DELAYS: Tuple[int, ...] = (1, 2)

MODES: Tuple[str, ...] = (
    "branch_hit",
    "branch_miss",
    "bridge_hit",
    "bridge_miss",
)
KEY_INDEX_OFFSET: int = 3000
KEY_MODE_OFFSET: int = 30


def _get_combination_batch():
    from experiments import combination_batch

    return combination_batch


def _get_feedback_batch():
    from experiments import feedback_batch

    return feedback_batch


def _get_memory_world():
    from experiments import memory_world

    return memory_world


def _get_revisit_world():
    from experiments import revisit_world

    return revisit_world


def _get_revisit_score():
    from experiments import revisit_score

    return revisit_score


def _pad_one_step(arr: np.ndarray) -> np.ndarray:
    """Pad a ``[N, T, ...]`` array with one zero/False step along axis 1."""
    pad_width = [(0, 0), (0, 1)] + [(0, 0)] * (arr.ndim - 2)
    return np.pad(arr, pad_width, mode="constant", constant_values=0)


def _rollout_route(
    world: object,
    d: int,
    s: int,
    mode: str,
    feedback_batch,
    memory_world,
    revisit_score,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    actions = revisit_score.expected_route(int(d), int(s), mode)
    ep_len = len(actions)
    if ep_len == 0:
        raise RuntimeError(f"Empty route for d={d}, s={s}, mode={mode!r}")
    if ep_len > MAX_LEN:
        raise ValueError(
            f"Route length {ep_len} exceeds MAX_LEN={MAX_LEN} for d={d}, s={s}, mode={mode!r}"
        )

    env = memory_world.MemoryEnv(world)
    obs = env.reset()

    obs_pad = np.zeros((MAX_LEN, PACK_DIM), dtype=np.float32)
    act_pad = np.zeros((MAX_LEN,), dtype=np.int32)
    val_pad = np.zeros((MAX_LEN,), dtype=bool)
    rst_pad = np.zeros((MAX_LEN,), dtype=bool)

    done = False
    for t, action in enumerate(actions):
        prev = None if t == 0 else int(actions[t - 1])
        obs_pad[t] = feedback_batch.encode(obs, prev, "feedback")
        act_pad[t] = int(action)
        val_pad[t] = True

        obs, outcome, done = env.step(int(action))
        if outcome == memory_world.OUTCOME_INVALID or env.invalid > 0:
            raise RuntimeError(
                f"Invalid route step at t={t} for d={d}, s={s}, mode={mode!r}"
            )
        if done and t < ep_len - 1:
            raise RuntimeError(
                f"Early termination at t={t} (expected len {ep_len}) "
                f"for d={d}, s={s}, mode={mode!r}"
            )

    if not done:
        raise RuntimeError(
            f"Nonterminal route rollout after {ep_len} steps "
            f"for d={d}, s={s}, mode={mode!r}"
        )

    return obs_pad, act_pad, val_pad, rst_pad


def _build_revisit_rows(
    *,
    seed: int,
    n: int,
    delays: Tuple[int, ...] = DEFAULT_DELAYS,
) -> Dict[str, np.ndarray]:
    feedback_batch = _get_feedback_batch()
    memory_world = _get_memory_world()
    revisit_world = _get_revisit_world()
    revisit_score = _get_revisit_score()

    obs_rows = []
    action_rows = []
    valid_rows = []
    reset_rows = []
    key_rows = []

    for (i, d, s, mode), world in revisit_world.cases(
        int(seed), int(n), tuple(int(x) for x in delays)
    ):
        mode_idx = MODES.index(mode)
        obs_pad, act_pad, val_pad, rst_pad = _rollout_route(
            world=world,
            d=int(d),
            s=int(s),
            mode=mode,
            feedback_batch=feedback_batch,
            memory_world=memory_world,
            revisit_score=revisit_score,
        )
        obs_rows.append(obs_pad)
        action_rows.append(act_pad)
        valid_rows.append(val_pad)
        reset_rows.append(rst_pad)
        key_rows.append(
            (
                TASK_REVISION,
                KEY_INDEX_OFFSET + int(i),
                int(d),
                int(s),
                KEY_MODE_OFFSET + mode_idx,
                0,
                0,
            )
        )

    return {
        "obs": np.asarray(obs_rows, dtype=np.float32),
        "actions": np.asarray(action_rows, dtype=np.int32),
        "valid": np.asarray(valid_rows, dtype=bool),
        "reset": np.asarray(reset_rows, dtype=bool),
        "keys": np.asarray(key_rows, dtype=np.int32),
    }


def training_batch(*, seed: int = DEFAULT_SEED, n: int = DEFAULT_N) -> Dict[str, np.ndarray]:
    """Build 3200 padded mixed rows plus revisit-world demonstrations at T=13."""
    combination_batch = _get_combination_batch()
    base = combination_batch.training_batch("mixed")

    base_obs = _pad_one_step(np.asarray(base["obs"][:BASE_ROWS], dtype=np.float32))
    base_actions = _pad_one_step(np.asarray(base["actions"][:BASE_ROWS], dtype=np.int32))
    base_valid = _pad_one_step(np.asarray(base["valid"][:BASE_ROWS], dtype=bool))
    base_reset = _pad_one_step(np.asarray(base["reset"][:BASE_ROWS], dtype=bool))
    base_keys = np.array(base["keys"][:BASE_ROWS], dtype=np.int32, copy=True)

    revisit = _build_revisit_rows(seed=int(seed), n=int(n), delays=DEFAULT_DELAYS)

    return {
        "obs": np.concatenate([base_obs, revisit["obs"]], axis=0),
        "actions": np.concatenate([base_actions, revisit["actions"]], axis=0),
        "valid": np.concatenate([base_valid, revisit["valid"]], axis=0),
        "reset": np.concatenate([base_reset, revisit["reset"]], axis=0),
        "keys": np.concatenate([base_keys, revisit["keys"]], axis=0),
    }

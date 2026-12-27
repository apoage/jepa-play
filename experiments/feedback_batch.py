"""J420-feedback-batch: Executed-action feedback batch for joint control.

Extends the J406/J407 joint batch schema ``{obs, actions, valid, reset, keys}``
at ``T = 12``, ``obs_dim = 78`` with:
  - Optional one-hot previous executed-action feedback in observation slots
    ``66`` (``INSPECT_0``) and ``67`` (``INSPECT_1``) for memory and forced
    episodes (``arm="feedback"``). ``arm="hidden"`` always zeroes slots 66/67.
  - Appended forced ``history_pair`` episodes (``task == 2``) where loss is
    valid ONLY at the final observation (clean -> ``ANSWER``, conflict ->
    ``ABSTAIN``), all prior inputs are scanned with no reset, and no stability
    penalty is applied (since ``joint_batch.selection_mask`` selects only
    ``task == 0`` and ``task == 1``).

Keys layout ``[task, index, d, order_or_side, goal_or_kind, mode_index, 0]``:
    - ``task == 0``: revision (unchanged from ``joint_batch.training_batch()``)
    - ``task == 1``: memory (feedback applied if ``arm == "feedback"``)
    - ``task == 2``: forced history_pair (``mode_index``: 0=clean, 1=conflict)

All sibling ``experiments.*`` imports are lazy. ``joint_batch.loss`` is unchanged.
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np

EXPERIMENT_ID: str = "J420-feedback-batch"
ARMS: Tuple[str, ...] = ("hidden", "feedback")

TASK_REVISION: int = 0
TASK_MEMORY: int = 1
TASK_FORCED: int = 2

MAX_LEN: int = 12
PACK_DIM: int = 78
FEEDBACK_SLOT_0: int = 66
FEEDBACK_SLOT_1: int = 67

DEFAULT_FORCED_SEEDS: Tuple[int, ...] = tuple(range(420000, 420032))
DEFAULT_FORCED_DELAYS: Tuple[int, ...] = (1, 2)
FORCED_ORDERS: Tuple[int, ...] = (0, 1)
FORCED_GOALS: Tuple[int, ...] = (0, 1)


def _get_branch_env():
    from experiments import branch_env

    return branch_env


def _get_joint_batch():
    from experiments import joint_batch

    return joint_batch


def _get_history_pair():
    from experiments import history_pair

    return history_pair


def _validate_arm(arm: str) -> str:
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")
    return arm


def encode(obs: np.ndarray, previous_action: int | None, arm: str) -> np.ndarray:
    """Return a fresh FP32 ``[78]`` observation with feedback slots encoded.

    Slots 64/65 and all other features are preserved.
    - ``arm == "hidden"``: slots 66 and 67 are always ``0.0``.
    - ``arm == "feedback"``: slots 66/67 are one-hot for immediately previous
      executed ``INSPECT_0`` (66) or ``INSPECT_1`` (67), and ``0.0`` otherwise.
    """
    _validate_arm(arm)
    out = np.array(obs, dtype=np.float32, copy=True)
    if out.shape != (PACK_DIM,):
        raise ValueError(f"Expected obs shape ({PACK_DIM},), got {out.shape}")

    out[FEEDBACK_SLOT_0] = 0.0
    out[FEEDBACK_SLOT_1] = 0.0

    if arm == "feedback" and previous_action is not None:
        branch_env = _get_branch_env()
        prev = int(previous_action)
        if prev == branch_env.INSPECT_0:
            out[FEEDBACK_SLOT_0] = 1.0
        elif prev == branch_env.INSPECT_1:
            out[FEEDBACK_SLOT_1] = 1.0

    return out


def _encode_sequence(
    obs_seq: np.ndarray,
    actions_seq: np.ndarray,
    valid_seq: np.ndarray,
    arm: str,
) -> np.ndarray:
    """Encode a ``[T, 78]`` sequence with previous-action feedback."""
    out = np.array(obs_seq, dtype=np.float32, copy=True)
    t_len = int(out.shape[0])
    for t in range(t_len):
        if t == 0:
            if bool(valid_seq[t]):
                out[t] = encode(out[t], None, arm)
        else:
            if bool(valid_seq[t]):
                out[t] = encode(out[t], int(actions_seq[t - 1]), arm)
    return out


def _build_forced_batch(
    arm: str,
    seeds: Sequence[int] = DEFAULT_FORCED_SEEDS,
    delays: Sequence[int] = DEFAULT_FORCED_DELAYS,
) -> Dict[str, np.ndarray]:
    """Build forced ``history_pair`` episodes padded to ``MAX_LEN=12``."""
    _validate_arm(arm)
    history_pair = _get_history_pair()

    obs_rows = []
    action_rows = []
    valid_rows = []
    reset_rows = []
    key_rows = []

    for seed_offset, seed in enumerate(seeds):
        for delay in delays:
            for order in FORCED_ORDERS:
                for goal in FORCED_GOALS:
                    clean, conflict = history_pair.make_pair(
                        int(seed), int(delay), int(order), int(goal)
                    )
                    for mode_idx, ep in enumerate((clean, conflict)):
                        ep_obs = np.asarray(ep["obs"], dtype=np.float32)
                        ep_actions = ep["actions"]
                        ep_len = int(ep_obs.shape[0])
                        if ep_len > MAX_LEN:
                            raise ValueError(
                                f"Forced episode length {ep_len} exceeds MAX_LEN={MAX_LEN}"
                            )
                        if len(ep_actions) != ep_len - 1:
                            raise ValueError(
                                f"Expected {ep_len - 1} prefix actions, got {len(ep_actions)}"
                            )

                        obs_pad = np.zeros((MAX_LEN, PACK_DIM), dtype=np.float32)
                        for t in range(ep_len):
                            prev = None if t == 0 else int(ep_actions[t - 1])
                            obs_pad[t] = encode(ep_obs[t], prev, arm)

                        act_pad = np.zeros((MAX_LEN,), dtype=np.int32)
                        val_pad = np.zeros((MAX_LEN,), dtype=bool)
                        rst_pad = np.zeros((MAX_LEN,), dtype=bool)

                        final_t = ep_len - 1
                        act_pad[final_t] = int(ep["witness"])
                        val_pad[final_t] = True

                        obs_rows.append(obs_pad)
                        action_rows.append(act_pad)
                        valid_rows.append(val_pad)
                        reset_rows.append(rst_pad)
                        key_rows.append(
                            (
                                TASK_FORCED,
                                int(seed_offset),
                                int(delay),
                                int(order),
                                int(goal),
                                int(mode_idx),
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


def training_batch(arm: str) -> Dict[str, np.ndarray]:
    """Build standard joint batch with optional feedback and forced episodes."""
    _validate_arm(arm)
    joint_batch = _get_joint_batch()
    base = joint_batch.training_batch()

    base_obs = np.array(base["obs"], dtype=np.float32, copy=True)
    base_actions = np.asarray(base["actions"], dtype=np.int32)
    base_valid = np.asarray(base["valid"], dtype=bool)
    base_reset = np.asarray(base["reset"], dtype=bool)
    base_keys = np.asarray(base["keys"], dtype=np.int32)

    mem_indices = np.nonzero(base_keys[:, 0] == TASK_MEMORY)[0]
    for i in mem_indices:
        base_obs[i] = _encode_sequence(
            base_obs[i], base_actions[i], base_valid[i], arm
        )

    forced = _build_forced_batch(
        arm, seeds=DEFAULT_FORCED_SEEDS, delays=DEFAULT_FORCED_DELAYS
    )

    return {
        "obs": np.concatenate([base_obs, forced["obs"]], axis=0),
        "actions": np.concatenate([base_actions, forced["actions"]], axis=0),
        "valid": np.concatenate([base_valid, forced["valid"]], axis=0),
        "reset": np.concatenate([base_reset, forced["reset"]], axis=0),
        "keys": np.concatenate([base_keys, forced["keys"]], axis=0),
    }

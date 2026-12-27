"""J443-combination-batch: Uniform-feedback paired batches for combination transfer.

Builds paired ``{obs, actions, valid, reset, keys}`` batches at ``T = 12``,
``obs_dim = 78`` for the ``separate`` and ``mixed`` arms:
  - Begins with ``feedback_batch.training_batch("feedback")`` and also applies
    ``feedback_batch._encode_sequence(..., "feedback")`` to all ``task == 0``
    revision rows so executed-action feedback (slots 66/67) is uniform from
    step 0 across the entire batch.
  - Retains all base rows in order.
  - Appends 512 expert rows from ``composed_world.cases(443000, 32, (1, 2))``
    in generator order by triple (128 ``(i, d, s)`` triples, 4 modes per triple):
      * ``mixed``: ``online_direct``, ``online_switch``, ``clean``, ``absent``
      * ``separate``: ``online_direct``, ``online_switch``, ``offline_direct``,
        ``offline_gap``
    ``conflict`` is never appended.
  - Keys on appended rows are ``[0, 1000 + i, d, s, 10 + mode_index, 0, 0]``
    where ``mode_index = composed_world.MODES.index(mode)``.

All sibling ``experiments.*`` imports are lazy.
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np

EXPERIMENT_ID: str = "J443-combination-batch"
ARMS: Tuple[str, ...] = ("separate", "mixed")

TASK_REVISION: int = 0
MAX_LEN: int = 12
PACK_DIM: int = 78

DEFAULT_SEED: int = 443000
DEFAULT_N: int = 32
DEFAULT_DELAYS: Tuple[int, ...] = (1, 2)

MIXED_MODES = ("online_direct", "online_switch", "clean", "absent")
SEPARATE_MODES = ("online_direct", "online_switch", "offline_direct", "offline_gap")


def _get_feedback_batch():
    from experiments import feedback_batch

    return feedback_batch


def _get_composed_world():
    from experiments import composed_world

    return composed_world


def _get_memory_world():
    from experiments import memory_world

    return memory_world


def _validate_arm(arm: str) -> str:
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")
    return arm


def _allowed_modes(arm: str) -> tuple[str, ...]:
    _validate_arm(arm)
    return MIXED_MODES if arm == "mixed" else SEPARATE_MODES


def _rollout_expert(
    world: object,
    d: int,
    s: int,
    mode: str,
    feedback_batch,
    composed_world,
    memory_world,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    actions = composed_world.expert_actions(int(d), int(s), mode)
    ep_len = len(actions)
    if ep_len == 0:
        raise RuntimeError(f"Empty expert action sequence for mode={mode!r}")
    if ep_len > MAX_LEN:
        raise ValueError(
            f"Expert sequence length {ep_len} exceeds MAX_LEN={MAX_LEN} for mode={mode!r}"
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
                f"Invalid expert step at t={t} for d={d}, s={s}, mode={mode!r}"
            )
        if done and t < ep_len - 1:
            raise RuntimeError(
                f"Early termination at t={t} (expected len {ep_len}) "
                f"for d={d}, s={s}, mode={mode!r}"
            )

    if not done:
        raise RuntimeError(
            f"Nonterminal expert rollout after {ep_len} steps "
            f"for d={d}, s={s}, mode={mode!r}"
        )

    return obs_pad, act_pad, val_pad, rst_pad


def _build_appended_batch(
    arm: str,
    seed: int = DEFAULT_SEED,
    n: int = DEFAULT_N,
    delays: Sequence[int] = DEFAULT_DELAYS,
) -> Dict[str, np.ndarray]:
    allowed = _allowed_modes(arm)
    feedback_batch = _get_feedback_batch()
    composed_world = _get_composed_world()
    memory_world = _get_memory_world()

    modes_tuple = composed_world.MODES
    obs_rows = []
    action_rows = []
    valid_rows = []
    reset_rows = []
    key_rows = []

    triples = {}
    for (i, d, s, mode), world in composed_world.cases(
        int(seed), int(n), tuple(int(x) for x in delays)
    ):
        if mode == "conflict" or mode not in allowed:
            continue
        triples.setdefault((i, d, s), {})[mode] = world

    # Preserve generator order between triples and paired positions within each.
    for (i, d, s), worlds in triples.items():
        for mode in allowed:
            world = worlds[mode]
            mode_index = modes_tuple.index(mode)
            obs_pad, act_pad, val_pad, rst_pad = _rollout_expert(
                world=world,
                d=int(d),
                s=int(s),
                mode=mode,
                feedback_batch=feedback_batch,
                composed_world=composed_world,
                memory_world=memory_world,
            )
            obs_rows.append(obs_pad)
            action_rows.append(act_pad)
            valid_rows.append(val_pad)
            reset_rows.append(rst_pad)
            key_rows.append((TASK_REVISION, 1000 + int(i), int(d), int(s), 10 + mode_index, 0, 0))

    return {
        "obs": np.asarray(obs_rows, dtype=np.float32),
        "actions": np.asarray(action_rows, dtype=np.int32),
        "valid": np.asarray(valid_rows, dtype=bool),
        "reset": np.asarray(reset_rows, dtype=bool),
        "keys": np.asarray(key_rows, dtype=np.int32),
    }


def training_batch(arm: str) -> Dict[str, np.ndarray]:
    """Build uniform-feedback base batch plus 512 arm-specific composed rows."""
    _validate_arm(arm)
    feedback_batch = _get_feedback_batch()

    base = feedback_batch.training_batch("feedback")
    base_obs = np.array(base["obs"], dtype=np.float32, copy=True)
    base_actions = np.asarray(base["actions"], dtype=np.int32)
    base_valid = np.asarray(base["valid"], dtype=bool)
    base_reset = np.asarray(base["reset"], dtype=bool)
    base_keys = np.asarray(base["keys"], dtype=np.int32)

    rev_indices = np.nonzero(base_keys[:, 0] == TASK_REVISION)[0]
    for idx in rev_indices:
        base_obs[idx] = feedback_batch._encode_sequence(
            base_obs[idx], base_actions[idx], base_valid[idx], "feedback"
        )

    appended = _build_appended_batch(
        arm=arm,
        seed=DEFAULT_SEED,
        n=DEFAULT_N,
        delays=DEFAULT_DELAYS,
    )

    return {
        "obs": np.concatenate([base_obs, appended["obs"]], axis=0),
        "actions": np.concatenate([base_actions, appended["actions"]], axis=0),
        "valid": np.concatenate([base_valid, appended["valid"]], axis=0),
        "reset": np.concatenate([base_reset, appended["reset"]], axis=0),
        "keys": np.concatenate([base_keys, appended["keys"]], axis=0),
    }

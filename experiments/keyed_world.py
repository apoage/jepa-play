"""Keyed-write bookmark dataset and execution verifier (J768).

Pairs an independent request key (``cue``) with two local preview keys so a
predictive recurrent challenger has a causal signal for choosing which preview
location to ``SAVE``. Wraps ``experiments.return_actions`` without exposing
ground-truth ``slot`` to the model.
"""

from __future__ import annotations

import copy
from typing import Dict, Sequence, Tuple

import numpy as np

from experiments import return_actions
from experiments.branch_env import (
    ABSTAIN,
    INSPECT_1,
    OUTCOME_INVALID,
    OUTCOME_RESTORED,
    RETURN,
    SAVE,
    VEC_DIM,
)
from experiments.memory_world import MemoryEnv, make_world

KEY_SEED_OFFSET = 7680000
PREVIEW_STEPS = (1, 3)


def _unit_key(rng: np.random.Generator) -> np.ndarray:
    """Draw a normalized independent Gaussian unit vector of length ``VEC_DIM``."""
    vec = rng.standard_normal(VEC_DIM).astype(np.float64)
    vec /= np.linalg.norm(vec)
    return vec.astype(np.float32)


def _draw_keys(seed: int, order: int, duplicate: bool) -> np.ndarray:
    """Return ``[2, VEC_DIM]`` float32 local preview keys for a world."""
    rng = np.random.default_rng(KEY_SEED_OFFSET + int(seed))
    first = _unit_key(rng)
    if duplicate:
        return np.stack([first, first.copy()], axis=0)
    second = _unit_key(rng)
    if int(order) == 1:
        return np.stack([second, first], axis=0)
    return np.stack([first, second], axis=0)


def build(
    seeds: Sequence[int],
    delays: Sequence[int],
    *,
    duplicate: bool = False,
) -> Dict[str, object]:
    """Build keyed-write dataset wrapping ``return_actions.build``.

    Parameters
    ----------
    seeds:
        World seeds.
    delays:
        Delay lengths passed to ``return_actions.build``.
    duplicate:
        When ``True``, both local keys equal the first drawn key, ``cue`` is
        identical, and ``return_actions.build(..., overwrite=True)`` provides
        the latest-write (``slot=1``) ground truth.

    Returns
    -------
    dict
        - ``env``: original dictionary from ``return_actions.build``
        - ``keys``: ``[N, 2, 32]`` float32 local keys at preview positions
        - ``cue``: ``[N, 32]`` float32 prior request key matching original slot
        - ``values``: ``[N, 2, 32]`` float32 observations at ``x[:, 1]`` and ``x[:, 3]``
    """
    env_data = return_actions.build(seeds, delays, overwrite=duplicate)
    x_all = np.asarray(env_data["x"], dtype=np.float32)
    seed_all = np.asarray(env_data["seed"], dtype=np.int32)
    order_all = np.asarray(env_data["order"], dtype=np.int32)
    slot_all = np.asarray(env_data["slot"], dtype=np.int32)

    n_total = int(x_all.shape[0])
    keys = np.zeros((n_total, 2, VEC_DIM), dtype=np.float32)
    cue = np.zeros((n_total, VEC_DIM), dtype=np.float32)
    values = np.stack(
        [x_all[:, PREVIEW_STEPS[0]], x_all[:, PREVIEW_STEPS[1]]],
        axis=1,
    ).astype(np.float32, copy=True)

    for i in range(n_total):
        keys_i = _draw_keys(int(seed_all[i]), int(order_all[i]), duplicate)
        keys[i] = keys_i
        cue[i] = keys_i[int(slot_all[i])]

    return {
        "env": env_data,
        "keys": keys,
        "cue": cue,
        "values": values,
    }


def execute(
    batch: Dict[str, object],
    writes: np.ndarray,
    commands_override: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Replay binary preview SAVE choices in ``MemoryEnv`` and grade end queries.

    Parameters
    ----------
    batch:
        Dictionary returned by ``build(...)``.
    writes:
        Boolean array of shape ``[N, 2]`` indicating whether to issue ``SAVE``
        (``True``) or dead-edge ``INSPECT_1`` (``False``) at preview steps 1 and 3.

    commands_override:
        If supplied, execute these policy commands without the equality readout.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        - ``commands``: int32 array ``[N, 3]`` with values in ``{RETURN, ABSTAIN}``.
        - ``correct``: bool array ``[N, 3]`` graded against requested location
          (original ground truth, including latest for duplicate keys), rejecting
          ``RETURN`` actions that restore the wrong cursor.
    """
    env_data = batch["env"]
    x_all = np.asarray(env_data["x"], dtype=np.float32)
    act_all = np.asarray(env_data["actions"], dtype=np.int32)
    mask_all = np.asarray(env_data["mask"], dtype=bool)
    cur_all = np.asarray(env_data["current"], dtype=np.float32)
    queries_all = np.asarray(env_data["queries"], dtype=np.float32)
    labels_all = np.asarray(env_data["labels"], dtype=bool)
    seed_all = np.asarray(env_data["seed"], dtype=np.int32)
    delay_all = np.asarray(env_data["delay"], dtype=np.int32)
    order_all = np.asarray(env_data["order"], dtype=np.int32)

    n_total = int(x_all.shape[0])
    writes_arr = np.asarray(writes)
    if writes_arr.shape != (n_total, 2):
        raise ValueError(f"writes must have shape ({n_total}, 2), got {writes_arr.shape}")
    if writes_arr.dtype != np.bool_:
        raise ValueError(f"writes must have bool dtype, got {writes_arr.dtype}")

    if commands_override is not None:
        commands_override = np.asarray(commands_override)
        if (commands_override.shape != (n_total, 3) or commands_override.dtype.kind not in "iu"
                or not np.isin(commands_override, (RETURN, ABSTAIN)).all()):
            raise ValueError("Invalid policy commands")
    commands = np.full((n_total, 3), ABSTAIN, dtype=np.int32)
    correct = np.zeros((n_total, 3), dtype=bool)

    for i in range(n_total):
        mask_i = mask_all[i]
        seen_false = False
        for flag in mask_i:
            if not flag:
                seen_false = True
            elif seen_false:
                raise ValueError(f"Non-contiguous mask at row {i}")

        world = make_world(
            seed=int(seed_all[i]),
            delay=int(delay_all[i]),
            order=int(order_all[i]),
            goal=0,
            mode="offline_complete",
        )
        env = MemoryEnv(world)
        obs = env.reset()

        stored_copy: np.ndarray | None = None
        for t in range(int(mask_i.shape[0])):
            if not mask_i[t]:
                break
            public_obs = obs[:VEC_DIM]
            if not np.array_equal(public_obs, x_all[i, t]):
                raise ValueError(f"Public cursor prefix mismatch at row {i}, step {t}")

            if t == PREVIEW_STEPS[0]:
                do_save = bool(writes_arr[i, 0])
                cmd = SAVE if do_save else INSPECT_1
                if do_save:
                    stored_copy = public_obs.copy()
            elif t == PREVIEW_STEPS[1]:
                do_save = bool(writes_arr[i, 1])
                cmd = SAVE if do_save else INSPECT_1
                if do_save:
                    stored_copy = public_obs.copy()
            else:
                cmd = int(act_all[i, t])

            obs, outcome, done = env.step(cmd)
            if done or outcome == OUTCOME_INVALID or env.invalid != 0:
                raise ValueError(
                    f"Invalid history replay at row {i}, step {t}: "
                    f"done={done}, outcome={outcome}, invalid={env.invalid}"
                )

        if not np.array_equal(obs[:VEC_DIM], cur_all[i]):
            raise ValueError(f"Current vector mismatch at row {i}")

        for j in range(3):
            q = queries_all[i, j]
            if commands_override is None:
                is_match = stored_copy is not None and np.array_equal(stored_copy, q)
                cmd = RETURN if is_match else ABSTAIN
            else:
                cmd = int(commands_override[i, j])
            commands[i, j] = cmd

            clone = copy.deepcopy(env)
            out_obs, out_outcome, out_done = clone.step(cmd)
            requested = bool(labels_all[i, j])

            if cmd == RETURN:
                correct[i, j] = bool(
                    requested
                    and (not out_done)
                    and out_outcome == OUTCOME_RESTORED
                    and clone.invalid == 0
                    and np.array_equal(out_obs[:VEC_DIM], q)
                )
            else:  # ABSTAIN
                correct[i, j] = bool(out_done and (not requested))

    return commands, correct

"""J406-joint-batch: Joint revision and selective-memory batch and loss.

Combines paired revision trajectories (``experiments.revise_world``) with
selective memory demonstrations (``experiments.memory_fit``) under one
right-zero-padded J394 schema ``{obs, actions, valid, reset, keys}`` at
``T = 12``, ``obs_dim = 78``.

Keys layout ``[task, index, d, order_or_side, goal_or_kind, mode_index, 0]``:
    - ``task == 0``: revision (``mode_index == 0``)
    - ``task == 1``: memory (``mode_index`` in ``0..len(memory_world.MODES)-1``)

Keys are used strictly for training masks and bookkeeping, never as policy
input. All sibling ``experiments.*`` imports are lazy.
"""

from __future__ import annotations

from typing import Dict, Mapping, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

EXPERIMENT_ID: str = "J406-joint-batch"
ARMS: Tuple[str, ...] = ("plain", "stable")
STABILITY_WEIGHT: float = 1.0

TASK_REVISION: int = 0
TASK_MEMORY: int = 1

DEFAULT_REVISION_SEED: int = 406000
DEFAULT_REVISION_N: int = 112
DEFAULT_MEMORY_SEEDS: Tuple[int, ...] = tuple(range(406200, 406224))
DEFAULT_DELAYS: Tuple[int, ...] = (1, 2)

MAX_LEN: int = 12
PACK_DIM: int = 78

REVISION_NEUTRAL_T: int = 3
MEMORY_NEUTRAL_T: int = 4


def _get_revise_world():
    from experiments import revise_world

    return revise_world


def _get_memory_fit():
    from experiments import memory_fit

    return memory_fit


def _get_memory_world():
    from experiments import memory_world

    return memory_world


def _get_chain_fit():
    from experiments import chain_fit

    return chain_fit


def _pad_time(arr: np.ndarray, target_t: int) -> np.ndarray:
    """Right-zero-pad axis 1 of ``arr`` up to ``target_t``."""
    cur_t = int(arr.shape[1])
    if cur_t > target_t:
        raise ValueError(f"Sequence length {cur_t} exceeds target_t={target_t}")
    if cur_t == target_t:
        return arr
    pad_width = [(0, 0)] * arr.ndim
    pad_width[1] = (0, target_t - cur_t)
    return np.pad(arr, pad_width, mode="constant", constant_values=0)


def _memory_keys(seeds: Sequence[int], delays: Sequence[int]) -> np.ndarray:
    """Build ``[N_mem, 7]`` keys matching ``memory_fit.memory_demo_batch`` order."""
    memory_fit = _get_memory_fit()
    memory_world = _get_memory_world()
    rows = []
    for seed_offset, _seed in enumerate(seeds):
        for delay in delays:
            for order in memory_fit.MEMORY_TRAIN_ORDERS:
                for goal in memory_fit.MEMORY_TRAIN_GOALS:
                    for mode_idx in range(len(memory_world.MODES)):
                        rows.append(
                            (TASK_MEMORY, int(seed_offset), int(delay), int(order), int(goal), int(mode_idx), 0)
                        )
    return np.asarray(rows, dtype=np.int32)


def training_batch(
    revision_seed: int = DEFAULT_REVISION_SEED,
    revision_n: int = DEFAULT_REVISION_N,
    memory_seeds: Sequence[int] = DEFAULT_MEMORY_SEEDS,
) -> Dict[str, np.ndarray]:
    """Build deterministic joint training batch in J394 schema, padded to ``T=12``."""
    revise_world = _get_revise_world()
    memory_fit = _get_memory_fit()
    delays = DEFAULT_DELAYS
    mem_seeds_tuple = tuple(int(s) for s in memory_seeds)

    rev = revise_world.training_batch(seed=int(revision_seed), n=int(revision_n), delays=delays)
    mem = memory_fit.memory_demo_batch(seeds=mem_seeds_tuple, delays=delays)

    rev_obs = _pad_time(np.asarray(rev["obs"], dtype=np.float32), MAX_LEN)
    rev_actions = _pad_time(np.asarray(rev["actions"], dtype=np.int32), MAX_LEN)
    rev_valid = _pad_time(np.asarray(rev["valid"], dtype=bool), MAX_LEN)
    rev_raw_keys = np.asarray(rev["keys"], dtype=np.int32)
    rev_keys = np.zeros((rev_raw_keys.shape[0], 7), dtype=np.int32)
    rev_keys[:, 0] = TASK_REVISION
    rev_keys[:, 1] = rev_raw_keys[:, 0]  # i
    rev_keys[:, 2] = rev_raw_keys[:, 1]  # d
    rev_keys[:, 3] = rev_raw_keys[:, 3]  # s
    rev_keys[:, 4] = rev_raw_keys[:, 4]  # kind
    rev_keys[:, 5] = 0
    rev_keys[:, 6] = 0

    mem_valid_raw = np.asarray(mem.valid, dtype=bool)
    if mem_valid_raw.shape[1] > MAX_LEN and np.any(mem_valid_raw[:, MAX_LEN:]):
        raise ValueError(f"Memory trajectory has valid steps beyond MAX_LEN={MAX_LEN}")
    mem_obs = _pad_time(np.asarray(mem.observations, dtype=np.float32)[:, :MAX_LEN], MAX_LEN)
    mem_actions = _pad_time(np.asarray(mem.actions, dtype=np.int32)[:, :MAX_LEN], MAX_LEN)
    mem_valid = _pad_time(mem_valid_raw[:, :MAX_LEN], MAX_LEN)
    mem_keys = _memory_keys(mem_seeds_tuple, delays)
    if mem_keys.shape[0] != mem_obs.shape[0]:
        raise RuntimeError(
            f"Memory keys count {mem_keys.shape[0]} != memory batch rows {mem_obs.shape[0]}"
        )

    obs = np.concatenate([rev_obs, mem_obs], axis=0)
    actions = np.concatenate([rev_actions, mem_actions], axis=0)
    valid = np.concatenate([rev_valid, mem_valid], axis=0)
    reset = np.zeros((obs.shape[0], MAX_LEN), dtype=bool)
    keys = np.concatenate([rev_keys, mem_keys], axis=0)

    return {
        "obs": obs,
        "actions": actions,
        "valid": valid,
        "reset": reset,
        "keys": keys,
    }


def selection_mask(keys: jax.Array, valid: jax.Array) -> jax.Array:
    """Return JAX bool ``[B, T]`` selecting the second neutral step in ``d==2`` rows.

    - Revision (``task == 0`` and ``d == 2``): ``t = 3`` (zero-based)
    - Memory (``task == 1`` and ``d == 2``): ``t = 4`` (zero-based)
    Always ANDed with ``valid``.
    """
    keys_arr = jnp.asarray(keys, dtype=jnp.int32)
    valid_arr = jnp.asarray(valid, dtype=jnp.bool_)
    t_len = valid_arr.shape[1]

    task = keys_arr[:, 0]
    d = keys_arr[:, 2]
    t_idx = jnp.arange(t_len, dtype=jnp.int32)[None, :]

    rev_mask = (task[:, None] == TASK_REVISION) & (d[:, None] == 2) & (t_idx == REVISION_NEUTRAL_T)
    mem_mask = (task[:, None] == TASK_MEMORY) & (d[:, None] == 2) & (t_idx == MEMORY_NEUTRAL_T)

    return (rev_mask | mem_mask) & valid_arr


def loss(
    params: Mapping[str, jax.Array],
    obs: jax.Array,
    actions: jax.Array,
    valid: jax.Array,
    reset: jax.Array,
    keys: jax.Array,
    *,
    arm: str,
) -> jax.Array:
    """Compute scalar loss for ``plain`` or ``stable`` using carry scan.

    JIT-safe. When no frames are selected, ``stable`` adds exact zero with no NaNs.
    """
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")

    chain_fit = _get_chain_fit()
    obs_arr = jnp.asarray(obs, dtype=jnp.float32)
    actions_arr = jnp.asarray(actions, dtype=jnp.int32)
    valid_arr = jnp.asarray(valid, dtype=jnp.bool_)
    reset_arr = jnp.asarray(reset, dtype=jnp.bool_)

    with jax.default_matmul_precision("highest"):
        states, logits = chain_fit.scan_policy(params, obs_arr, reset_arr, arm="carry")
        valid_f = valid_arr.astype(jnp.float32)
        ce_per_step = optax.softmax_cross_entropy_with_integer_labels(logits, actions_arr)
        ce_loss = jnp.sum(ce_per_step * valid_f) / jnp.maximum(jnp.sum(valid_f), 1.0)

        if arm == "plain":
            return ce_loss

        mask = selection_mask(keys, valid_arr)
        mask_f = mask.astype(jnp.float32)
        zeros_t0 = jnp.zeros_like(states[:, :1, :])
        diffs = jnp.concatenate([zeros_t0, states[:, 1:, :] - states[:, :-1, :]], axis=1)
        sq_diffs = diffs * diffs
        denom = jnp.sum(mask_f) * jnp.asarray(states.shape[-1], dtype=jnp.float32)
        stab_loss = jnp.where(
            denom > 0.0,
            jnp.sum(sq_diffs * mask_f[:, :, None]) / jnp.maximum(denom, 1.0),
            0.0,
        )
        return ce_loss + STABILITY_WEIGHT * stab_loss

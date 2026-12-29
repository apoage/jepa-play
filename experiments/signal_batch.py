"""J735-mixed-signals: Mixed pulse/sustained retain+revise batch builder.

Returns ``(obs, actions, valid)`` matching ``experiments.route_fit.build_batch()``:
- First half: original paired early and late timing batch unchanged.
- Second half: retain+revise derived from early rows (even indices), where for
  each ``(seed, delay)`` a balanced schedule assignment chooses
  ``(schedule in ("pulse", "sustained"), tick in (1, 2, 3))`` using
  ``np.random.default_rng(735)``, shared across both orders, goals, and modes.
  - Revision replaces goal slice ``[32:64]`` for ticks ``0..t-1`` with the
    paired opposite early goal row; no other features change.
  - For ``pulse``, goal slice ``[32:64]`` is zeroed for ``tick > t`` in both
    retain and revise.
  - For ``sustained``, goal slice ``[32:64]`` after ``t`` is kept original.

All sibling ``experiments.*`` imports are lazy for mock testing.
"""

from __future__ import annotations

from typing import Any, Sequence, Tuple

import numpy as np

EXPERIMENT_ID: str = "J735-mixed-signals"
TRAIN_SEEDS: Tuple[int, ...] = tuple(range(640000, 640128))
RNG_SEED: int = 735
N_DELAYS: int = 2
N_ORDERS: int = 2
N_GOALS: int = 2
GOAL_START: int = 32
GOAL_END: int = 64
SCHEDULES: Tuple[str, ...] = ("pulse", "sustained")
TICKS: Tuple[int, ...] = (1, 2, 3)
COMBOS: Tuple[Tuple[str, int], ...] = tuple(
    (sched, tick) for sched in SCHEDULES for tick in TICKS
)


def _get_timing_batch() -> Any:
    from experiments import timing_batch

    return timing_batch


def _get_timing_fit() -> Any:
    from experiments import timing_fit

    return timing_fit


def sample_assignments(
    n_seeds: int,
    n_delays: int = N_DELAYS,
    *,
    rng_seed: int = RNG_SEED,
) -> list[list[Tuple[str, int]]]:
    """Assign ``(schedule, tick)`` per ``(seed, delay)`` balanced within 1.

    For each delay, tiles the 6 combinations ``(pulse/sustained) x (1, 2, 3)``
    to length ``n_seeds`` and shuffles with ``np.random.default_rng(rng_seed)``.
    Returns a list indexed by ``[delay][seed_idx]``.
    """
    n_seeds_i = int(n_seeds)
    n_delays_i = int(n_delays)
    if n_seeds_i < 0 or n_delays_i < 0:
        raise ValueError("n_seeds and n_delays must be non-negative")

    rng = np.random.default_rng(int(rng_seed))
    n_combos = len(COMBOS)
    assignments: list[list[Tuple[str, int]]] = []
    for _ in range(n_delays_i):
        reps = (n_seeds_i + n_combos - 1) // n_combos
        tiled = (list(COMBOS) * reps)[:n_seeds_i]
        order = rng.permutation(n_seeds_i)
        assignments.append([tiled[int(i)] for i in order])
    return assignments


def transform_mixed_timing_batch(
    obs: np.ndarray,
    actions: np.ndarray,
    valid: np.ndarray,
    *,
    n_seeds: int,
    n_delays: int = N_DELAYS,
    n_orders: int = N_ORDERS,
    n_goals: int = N_GOALS,
    rng_seed: int = RNG_SEED,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert a paired early/late timing batch into mixed retain+revise rows.

    Takes early rows only (even indices), reshapes to
    ``(seed, delay, order, goal, mode, seq_len, obs_dim)``, assigns one
    ``(schedule, tick)`` per ``(seed, delay)`` shared across orders, goals, and
    modes, duplicates for ``retain`` and ``revise``, replaces revise goal ticks
    ``0..t-1`` with the paired opposite goal early row, and zeros goal slice
    ``[32:64]`` for ``t > tick`` on ``pulse`` rows (leaving ``sustained`` rows
    original after ``tick``).
    """
    obs_early = np.asarray(obs[::2], dtype=np.float32)
    act_early = np.asarray(actions[::2], dtype=np.int32)
    val_early = np.asarray(valid[::2], dtype=bool)

    n_early = obs_early.shape[0]
    denom = int(n_seeds) * int(n_delays) * int(n_orders) * int(n_goals)
    if denom <= 0 or n_early % denom != 0:
        raise ValueError(
            f"Early batch size {n_early} is not divisible by "
            f"n_seeds*n_delays*n_orders*n_goals={denom}"
        )
    n_modes = n_early // denom
    seq_len, obs_dim = obs_early.shape[1], obs_early.shape[2]
    if obs_dim < GOAL_END:
        raise ValueError(f"obs_dim={obs_dim} must be >= GOAL_END={GOAL_END}")

    grid_shape = (int(n_seeds), int(n_delays), int(n_orders), int(n_goals), n_modes)
    obs_grid = obs_early.reshape(*grid_shape, seq_len, obs_dim)
    act_grid = act_early.reshape(*grid_shape, seq_len)
    val_grid = val_early.reshape(*grid_shape, seq_len)

    retain_obs = obs_grid.copy()
    revise_obs = obs_grid.copy()

    assignments = sample_assignments(n_seeds, n_delays, rng_seed=rng_seed)

    for d_idx in range(int(n_delays)):
        for s_idx in range(int(n_seeds)):
            schedule, tick = assignments[d_idx][s_idx]
            # Check initial actions match paired opposite goal prefix through t-1 where both valid.
            paired_act = act_grid[s_idx, d_idx, :, ::-1, :, :tick]
            paired_val = val_grid[s_idx, d_idx, :, ::-1, :, :tick]
            both_val = val_grid[s_idx, d_idx, :, :, :, :tick] & paired_val
            if np.any(act_grid[s_idx, d_idx, :, :, :, :tick][both_val] != paired_act[both_val]):
                raise ValueError(
                    f"Initial action mismatch before tick={tick} for seed_idx={s_idx}, delay={d_idx}"
                )

            # Replace revise first `tick` goal slots with paired opposite early goal row.
            revise_obs[s_idx, d_idx, :, :, :, :tick, GOAL_START:GOAL_END] = obs_grid[
                s_idx, d_idx, :, ::-1, :, :tick, GOAL_START:GOAL_END
            ]

            if schedule == "pulse":
                retain_obs[s_idx, d_idx, :, :, :, tick + 1:, GOAL_START:GOAL_END] = 0.0
                revise_obs[s_idx, d_idx, :, :, :, tick + 1:, GOAL_START:GOAL_END] = 0.0

    retain_flat = retain_obs.reshape(n_early, seq_len, obs_dim)
    revise_flat = revise_obs.reshape(n_early, seq_len, obs_dim)

    out_obs = np.concatenate([retain_flat, revise_flat], axis=0)
    out_act = np.concatenate([act_early, act_early], axis=0)
    out_val = np.concatenate([val_early, val_early], axis=0)
    return out_obs, out_act, out_val


def build_batch(
    seeds: Sequence[int] = TRAIN_SEEDS,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build concatenated original (early+late) and mixed pulse/sustained batch.

    Returns ``(obs, actions, valid)`` matching ``experiments.route_fit.build_batch()``.
    """
    tb = _get_timing_batch()
    tf = _get_timing_fit()

    seed_tuple = tuple(int(s) for s in seeds)
    raw_batch = tb.build(seeds=seed_tuple)
    raw_obs, raw_act, raw_val = tf._validate_batch(raw_batch)
    mixed_obs, mixed_act, mixed_val = transform_mixed_timing_batch(
        raw_obs, raw_act, raw_val, n_seeds=len(seed_tuple)
    )

    if raw_obs.shape[0] != mixed_obs.shape[0]:
        raise ValueError(
            f"Original batch rows {raw_obs.shape[0]} != mixed batch rows {mixed_obs.shape[0]}"
        )

    obs = np.concatenate([raw_obs, mixed_obs], axis=0)
    actions = np.concatenate([raw_act, mixed_act], axis=0)
    valid = np.concatenate([raw_val, mixed_val], axis=0)
    return obs, actions, valid

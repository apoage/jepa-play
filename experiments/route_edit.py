"""J304-route-edit: Supervised rank-one edit on INSPECT_0/INSPECT_1 action rows.

Calibrates a rank-one update ``delta`` (state weights + intercept) on the
post-update recurrent state entering the fork decision, turning recoverable
intention into autonomous fork choices while preserving prior logits via a
balanced retention block from J295 ``training_batch``.

Attribution: supervised calibration only (no authored or emergent claim).
No runtime changes, no hooks, no fork detection, no checkpoint persistence.

API:
    - ``calibrate(params, ...) -> dict[str, dict[str, jax.Array]]``
      returning ``'original'``, ``'linear'``, ``'constant'``, ``'reverse'``.
    - Pure helpers for unit tests without real data:
      ``make_design_matrix``, ``fork_targets``, ``solve_linear_delta``,
      ``solve_constant_delta``, ``apply_delta``, ``build_fork_block``,
      ``build_retention_stats``.
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from experiments import branch_env as j257
from experiments import control_traces as j264
from experiments import memory_fit as j295
from experiments import memory_world
from jepa_play import read_action

EXPERIMENT_ID: str = "J304-route-edit"
CALIB_SEEDS: Tuple[int, ...] = tuple(range(304000, 304064))  # 64 seeds
CALIB_DELAYS: Tuple[int, ...] = (1, 2, 3)
CALIB_ORDERS: Tuple[int, ...] = (0, 1)
CALIB_GOALS: Tuple[int, ...] = (0, 1)
CALIB_MODES: Tuple[str, ...] = ("offline_complete", "online_complete")
REG: float = 0.001
DEFAULT_CHUNK_SIZE: int = 256

INSPECT_0: int = int(j257.INSPECT_0)
INSPECT_1: int = int(j257.INSPECT_1)


def _check_finite(name: str, arr: jax.Array) -> None:
    if not bool(jnp.all(jnp.isfinite(arr))):
        raise ValueError(f"Non-finite values detected in {name}")


def _copy_params(params: Mapping[str, jax.Array]) -> Dict[str, jax.Array]:
    read_action.validate_params(params)
    return {k: jnp.array(v, dtype=jnp.float32, copy=True) for k, v in params.items()}


def make_design_matrix(states: jax.Array) -> jax.Array:
    """Append a constant 1 column to ``states`` of shape ``[..., STATE_DIM]``."""
    s = jnp.asarray(states, dtype=jnp.float32)
    if s.shape[-1] != read_action.STATE_DIM:
        raise ValueError(
            f"Expected last dim {read_action.STATE_DIM}, got {s.shape[-1]}"
        )
    _check_finite("states", s)
    ones = jnp.ones(s.shape[:-1] + (1,), dtype=jnp.float32)
    return jnp.concatenate([s, ones], axis=-1)


def fork_targets(logits: jax.Array, y: jax.Array) -> jax.Array:
    """Compute hinge-gap targets ``y * max(0, 1 - y * (logit1 - logit0))``."""
    lg = jnp.asarray(logits, dtype=jnp.float32)
    yf = jnp.asarray(y, dtype=jnp.float32)
    if lg.shape[-1] != read_action.NUM_ACTIONS:
        raise ValueError(
            f"Expected logits last dim {read_action.NUM_ACTIONS}, got {lg.shape[-1]}"
        )
    if lg.shape[:-1] != yf.shape:
        raise ValueError(f"Shape mismatch: logits {lg.shape[:-1]} vs y {yf.shape}")
    _check_finite("logits", lg)
    _check_finite("y", yf)
    d = lg[..., INSPECT_1] - lg[..., INSPECT_0]
    t = yf * jnp.maximum(0.0, 1.0 - yf * d)
    _check_finite("targets", t)
    return t


def solve_linear_delta(
    states_f: jax.Array,
    logits_f: jax.Array,
    y_f: jax.Array,
    states_r: Optional[jax.Array] = None,
    *,
    gram_r: Optional[jax.Array] = None,
    n_r: Optional[int] = None,
    reg: float = REG,
) -> jax.Array:
    """Solve for ``delta`` (shape ``[STATE_DIM + 1]``) minimizing the balanced objective.

    Objective:
        mean_F (v.delta - y * max(0, 1 - y*D))^2 + mean_R (v.delta)^2 + reg * ||delta||^2
    where ``v = [post_state, 1]`` and ``D = logit1 - logit0``.
    """
    if reg < 0.0 or not np.isfinite(reg):
        raise ValueError(f"reg must be finite and non-negative, got {reg}")
    vf = make_design_matrix(states_f)
    tf = fork_targets(logits_f, y_f)
    n_f = int(vf.shape[0])
    if n_f <= 0:
        raise ValueError("Fork calibration block F must be non-empty")

    d_dim = read_action.STATE_DIM + 1
    with jax.default_matmul_precision("highest"):
        gram_f_mean = (vf.T @ vf) / jnp.float32(n_f)
        rhs = (vf.T @ tf) / jnp.float32(n_f)

        if gram_r is not None and n_r is not None:
            if int(n_r) <= 0:
                raise ValueError("Retention block R must be non-empty")
            gr = jnp.asarray(gram_r, dtype=jnp.float32)
            if gr.shape != (d_dim, d_dim):
                raise ValueError(f"Expected gram_r shape {(d_dim, d_dim)}, got {gr.shape}")
            _check_finite("gram_r", gr)
            gram_r_mean = gr / jnp.float32(n_r)
        elif states_r is not None:
            vr = make_design_matrix(states_r)
            nr_val = int(vr.shape[0])
            if nr_val <= 0:
                raise ValueError("Retention block R must be non-empty")
            gram_r_mean = (vr.T @ vr) / jnp.float32(nr_val)
        else:
            raise ValueError("Provide either states_r or both gram_r and n_r")

        mat = gram_f_mean + gram_r_mean + jnp.float32(reg) * jnp.eye(d_dim, dtype=jnp.float32)
        delta = jnp.linalg.solve(mat, rhs)

    _check_finite("delta_linear", delta)
    return delta


def solve_constant_delta(
    logits_f: jax.Array,
    y_f: jax.Array,
    *,
    reg: float = REG,
) -> jax.Array:
    """Minimize the same balanced objective over intercept only.

    For constant intercept ``c``:
        mean_F (c - t)^2 + mean_R c^2 + reg * c^2
    has closed-form minimizer ``c = mean_F(t) / (2 + reg)``.
    """
    if reg < 0.0 or not np.isfinite(reg):
        raise ValueError(f"reg must be finite and non-negative, got {reg}")
    tf = fork_targets(logits_f, y_f)
    if int(tf.shape[0]) <= 0:
        raise ValueError("Fork calibration block F must be non-empty")
    c = jnp.mean(tf) / jnp.float32(2.0 + reg)
    _check_finite("delta_const_intercept", c)
    return jnp.zeros((read_action.STATE_DIM + 1,), dtype=jnp.float32).at[-1].set(c)


def apply_delta(
    params: Mapping[str, jax.Array],
    delta: jax.Array,
) -> Dict[str, jax.Array]:
    """Apply ``+/- delta/2`` to ``(wa, ba)`` rows ``INSPECT_1`` and ``INSPECT_0``.

    No other parameter entries are modified. The input ``params`` is not mutated.
    """
    copied = _copy_params(params)
    d = jnp.asarray(delta, dtype=jnp.float32)
    expected_shape = (read_action.STATE_DIM + 1,)
    if tuple(d.shape) != expected_shape:
        raise ValueError(f"Expected delta shape {expected_shape}, got {tuple(d.shape)}")
    _check_finite("delta", d)

    half_w = d[:-1] * jnp.float32(0.5)
    half_b = d[-1] * jnp.float32(0.5)

    wa = copied["wa"]
    ba = copied["ba"]
    wa = wa.at[INSPECT_1].add(half_w).at[INSPECT_0].add(-half_w)
    ba = ba.at[INSPECT_1].add(half_b).at[INSPECT_0].add(-half_b)

    copied["wa"] = wa
    copied["ba"] = ba
    read_action.validate_params(copied)
    return copied


def _collect_fork_obs_and_labels(
    seeds: Sequence[int],
    delays: Sequence[int],
    orders: Sequence[int],
    goals: Sequence[int],
    modes: Sequence[str],
) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    """Build per-delay observation sequences up to (and including) the fork input.

    Forces only the ``3 + d`` preceding ``INSPECT_0`` moves and does not execute
    a fork action. Supervised label ``y = +1`` if desired side is 1 else ``-1``
    from preview P0 vs goal.
    """
    by_delay: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for d in delays:
        seq_len = 4 + int(d)  # start, p0, p1, d neutral steps -> fork input
        obs_list = []
        y_list = []
        for seed in seeds:
            for order in orders:
                for goal in goals:
                    for mode in modes:
                        world = memory_world.make_world(
                            seed=int(seed),
                            delay=int(d),
                            order=int(order),
                            goal=int(goal),
                            mode=str(mode),
                        )
                        env = memory_world.MemoryEnv(world)
                        obs = env.reset()
                        seq = [np.asarray(obs, dtype=np.float32)]
                        for _ in range(3 + int(d)):
                            obs, _outcome, done = env.step(INSPECT_0)
                            if done:
                                raise RuntimeError(
                                    f"Episode terminated early before fork "
                                    f"(seed={seed}, delay={d}, order={order}, goal={goal}, mode={mode})"
                                )
                            seq.append(np.asarray(obs, dtype=np.float32))
                        if len(seq) != seq_len:
                            raise RuntimeError(
                                f"Expected fork sequence length {seq_len}, got {len(seq)}"
                            )
                        # Derive the target entirely from the first observed preview.
                        p0_matches = np.array_equal(seq[1][:32], seq[1][32:64])
                        y_list.append(-1.0 if p0_matches else 1.0)
                        obs_list.append(np.stack(seq, axis=0))
        by_delay[int(d)] = (
            np.stack(obs_list, axis=0).astype(np.float32),
            np.asarray(y_list, dtype=np.float32),
        )
    return by_delay


def build_fork_block(
    params: Mapping[str, jax.Array],
    *,
    seeds: Sequence[int] = CALIB_SEEDS,
    delays: Sequence[int] = CALIB_DELAYS,
    orders: Sequence[int] = CALIB_ORDERS,
    goals: Sequence[int] = CALIB_GOALS,
    modes: Sequence[str] = CALIB_MODES,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Return ``(states_f, logits_f, y_f)`` just AFTER processing fork input."""
    by_delay = _collect_fork_obs_and_labels(seeds, delays, orders, goals, modes)
    states_parts = []
    logits_parts = []
    y_parts = []

    with jax.default_matmul_precision("highest"):
        for d in delays:
            obs_np, y_np = by_delay[int(d)]
            states_seq, logits_seq = j295.scan_policy(
                params, jnp.asarray(obs_np, dtype=jnp.float32)
            )
            states_parts.append(states_seq[:, -1, :])
            logits_parts.append(logits_seq[:, -1, :])
            y_parts.append(jnp.asarray(y_np, dtype=jnp.float32))

    states_f = jnp.concatenate(states_parts, axis=0)
    logits_f = jnp.concatenate(logits_parts, axis=0)
    y_f = jnp.concatenate(y_parts, axis=0)
    _check_finite("states_f", states_f)
    _check_finite("logits_f", logits_f)
    _check_finite("y_f", y_f)
    return states_f, logits_f, y_f


def build_retention_stats(
    params: Mapping[str, jax.Array],
    batch: j264.TrainingBatch,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> Tuple[jax.Array, int]:
    """Accumulate ``V_R^T V_R`` and valid step count over ``batch`` in bounded chunks."""
    n_episodes = int(batch.observations.shape[0])
    if n_episodes <= 0:
        raise ValueError("Retention batch must be non-empty")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    d_dim = read_action.STATE_DIM + 1
    gram_r = jnp.zeros((d_dim, d_dim), dtype=jnp.float32)
    n_r = 0

    with jax.default_matmul_precision("highest"):
        for start in range(0, n_episodes, int(chunk_size)):
            end = min(start + int(chunk_size), n_episodes)
            obs_chunk = jnp.asarray(batch.observations[start:end], dtype=jnp.float32)
            val_chunk = np.asarray(batch.valid[start:end], dtype=bool)
            states_chunk, _ = j295.scan_policy(params, obs_chunk)
            states_np = np.asarray(states_chunk, dtype=np.float32)
            valid_states = states_np[val_chunk]
            if valid_states.shape[0] == 0:
                continue
            vr = make_design_matrix(jnp.asarray(valid_states, dtype=jnp.float32))
            gram_r = gram_r + (vr.T @ vr)
            n_r += int(valid_states.shape[0])

    if n_r <= 0:
        raise ValueError("Retention batch contains zero valid steps")
    _check_finite("gram_r", gram_r)
    return gram_r, n_r


def calibrate(
    params: Mapping[str, jax.Array],
    *,
    batch: Optional[j264.TrainingBatch] = None,
    seeds: Sequence[int] = CALIB_SEEDS,
    delays: Sequence[int] = CALIB_DELAYS,
    orders: Sequence[int] = CALIB_ORDERS,
    goals: Sequence[int] = CALIB_GOALS,
    modes: Sequence[str] = CALIB_MODES,
    reg: float = REG,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> Dict[str, Dict[str, jax.Array]]:
    """Calibrate rank-one action-row edit and return the four J305 arms.

    Returns a dict with keys ``'original'``, ``'linear'``, ``'constant'``,
    and ``'reverse'``. Each value is a fresh FP32 parameter dict copy.
    """
    original = _copy_params(params)
    states_f, logits_f, y_f = build_fork_block(
        original,
        seeds=seeds,
        delays=delays,
        orders=orders,
        goals=goals,
        modes=modes,
    )
    train_batch = j295.training_batch() if batch is None else batch
    gram_r, n_r = build_retention_stats(original, train_batch, chunk_size=chunk_size)

    delta_linear = solve_linear_delta(
        states_f, logits_f, y_f, gram_r=gram_r, n_r=n_r, reg=reg
    )
    delta_const = solve_constant_delta(logits_f, y_f, reg=reg)

    linear = apply_delta(original, delta_linear)
    constant = apply_delta(original, delta_const)
    reverse = apply_delta(original, -delta_linear)

    return {
        "original": original,
        "linear": linear,
        "constant": constant,
        "reverse": reverse,
    }

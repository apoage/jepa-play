"""Frozen replay with four supplied prefix observations (J864)."""
from __future__ import annotations

import numpy as np

from experiments import inspect_core as model
from experiments import verified_store

ALLOWED_MODES = ("clean", "first_ok", "first_flip", "first_void")
START_PREV = verified_store.START_PREV  # 6
OBS_DIM = verified_store.OBS_DIM  # 32
PREFIX_TICKS = 4
BODY_TICKS = 12


def _normalize_sign(obs: np.ndarray) -> np.ndarray:
    """Return a copy of obs with the last channel normalized to its sign."""
    out = np.array(obs, dtype=np.float32, copy=True)
    out[:, -1] = np.sign(out[:, -1])
    return out


def rollout(batch: dict, params: dict, prefix, *, reset: bool = False, step_fn=None):
    """Roll out a frozen model with four supplied prefix observations.

    Args:
        batch: dataset dict from ``verified_store.build`` with mode in
            ``("clean", "first_ok", "first_flip", "first_void")``.
        params: model parameter dictionary compatible with ``inspect_core.step``.
        prefix: float32 array-like of shape ``(N, 4, 32)`` containing four
            prefix observations fed causally before the body ticks.
        reset: if True, reset only hidden state ``h`` to zeros after the prefix
            ticks while preserving ``prev`` (the last prefix action).
        step_fn: optional callable ``step_fn(params, h, obs, prev) -> (h, logits)``.

    Returns:
        ``(prefix_actions, actions, done, correct, premature,
        primary_reads, secondary_reads)`` where ``prefix_actions`` has shape
        ``(N, 4)`` and ``actions`` has shape ``(N, 12)`` with ``-1`` padding
        after episode termination.
    """
    mode = batch.get("mode")
    if mode not in ALLOWED_MODES:
        raise ValueError(f"mode must be one of {ALLOWED_MODES}, got {mode!r}")

    env = verified_store.Env(batch)
    if step_fn is None:
        step_fn = model.step
    obs = env.reset()
    n = len(obs)

    prefix_arr = np.asarray(prefix)
    if prefix_arr.dtype != np.float32:
        raise ValueError(f"prefix must have dtype float32, got {prefix_arr.dtype}")
    if prefix_arr.shape != (n, PREFIX_TICKS, OBS_DIM):
        raise ValueError(
            f"prefix must have shape {(n, PREFIX_TICKS, OBS_DIM)}, got {prefix_arr.shape}"
        )
    if not np.isfinite(prefix_arr).all():
        raise ValueError("prefix must contain only finite values")

    width = int(params["gru_w_hh"].shape[0])
    h = np.zeros((n, width), dtype=np.float32)
    prev = np.full(n, START_PREV, dtype=np.int32)
    prefix_actions = np.full((n, PREFIX_TICKS), -1, dtype=np.int32)

    for tick in range(PREFIX_TICKS):
        p_obs = prefix_arr[:, tick, :]
        h, logits = step_fn(params, h, p_obs, prev)
        if not np.isfinite(logits).all():
            raise ValueError("Nonfinite prefix action")
        act = np.asarray(logits).argmax(-1).astype(np.int32)
        prefix_actions[:, tick] = act
        prev = act

    if reset:
        h = np.zeros_like(h)

    actions = np.full((n, BODY_TICKS), -1, dtype=np.int32)
    done = np.zeros(n, dtype=bool)
    correct = np.zeros(n, dtype=bool)
    premature = np.zeros(n, dtype=bool)

    for tick in range(BODY_TICKS):
        step_obs = _normalize_sign(obs)
        h, logits = step_fn(params, h, step_obs, prev)
        if not np.isfinite(logits).all():
            raise ValueError("Nonfinite action")
        act = np.asarray(logits).argmax(-1).astype(np.int32)
        actions[~done, tick] = act[~done]
        obs, done, correct, premature = env.step(act)
        prev = act
        if done.all():
            break

    return (
        prefix_actions,
        actions,
        done,
        correct,
        premature,
        env.primary_reads.copy(),
        env.secondary_reads.copy(),
    )

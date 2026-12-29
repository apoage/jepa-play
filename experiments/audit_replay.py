"""Frozen replay of history-controlled verification (Round 160 / J840)."""
from __future__ import annotations

import numpy as np

from experiments import inspect_core as model
from experiments import verified_store

ALLOWED_MODES = ("clean", "first_ok", "first_flip", "first_void")
CONTROLS = ("normal", "swap", "erase", "reset")
START_PREV = verified_store.START_PREV  # 6
OBS_DIM = verified_store.OBS_DIM  # 32
PREFIX_TICKS = 2
BODY_TICKS = 12


def _prefix_signs(mode: str, sign: float, control: str) -> tuple[float, float]:
    s0 = float(sign)
    s1 = s0 if mode == "clean" else -s0
    if control == "swap":
        s1 = -s1
    elif control == "erase":
        s0 = 0.0
        s1 = 0.0
    return s0, s1


def _normalize_sign(obs: np.ndarray) -> np.ndarray:
    """Return a copy of obs with the last channel normalized to its sign."""
    out = np.array(obs, dtype=np.float32, copy=True)
    out[:, -1] = np.sign(out[:, -1])
    return out


def rollout(batch: dict, params: dict, sign: float, control: str = "normal", emit=None, *, step_fn=None):
    """Roll out a frozen model with two history-controlled prefix ticks.

    Args:
        batch: dataset dict from ``verified_store.build`` with mode in
            ``("clean", "first_ok", "first_flip", "first_void")``.
        params: model parameter dictionary compatible with ``inspect_core.step``.
        sign: scalar ``+1`` or ``-1`` for the prefix observation sign.
        control: one of ``"normal"``, ``"swap"``, ``"erase"``, ``"reset"``.
        emit: optional callback ``emit(tick, action, reveal, h)`` called for
            row 0 over ticks 0..13 (prefix ticks 0..1, body ticks 2..13).

    Returns:
        ``(prefix_actions, actions, done, correct, premature,
        primary_reads, secondary_reads)`` where ``prefix_actions`` has shape
        ``(n, 2)`` and ``actions`` has shape ``(n, 12)`` with ``-1`` padding
        after episode termination.
    """
    mode = batch.get("mode")
    if mode not in ALLOWED_MODES:
        raise ValueError(f"mode must be one of {ALLOWED_MODES}, got {mode!r}")
    if control not in CONTROLS:
        raise ValueError(f"control must be one of {CONTROLS}, got {control!r}")
    sign_f = float(sign)
    if sign_f not in (-1.0, 1.0):
        raise ValueError(f"sign must be +1 or -1, got {sign!r}")

    env = verified_store.Env(batch)
    if step_fn is None:
        step_fn = model.step
    obs = env.reset()
    n = len(obs)
    width = int(params["gru_w_hh"].shape[0])

    h = np.zeros((n, width), dtype=np.float32)
    prev = np.full(n, START_PREV, dtype=np.int32)
    prefix_actions = np.full((n, PREFIX_TICKS), -1, dtype=np.int32)

    s0, s1 = _prefix_signs(mode, sign_f, control)
    for tick, s_val in enumerate((s0, s1)):
        p_obs = np.zeros((n, OBS_DIM), dtype=np.float32)
        p_obs[:, -1] = s_val
        h, logits = step_fn(params, h, p_obs, prev)
        if not np.isfinite(logits).all():
            raise ValueError("Nonfinite prefix action")
        act = np.asarray(logits).argmax(-1).astype(np.int32)
        prefix_actions[:, tick] = act
        if emit is not None:
            emit(tick, int(act[0]), float(p_obs[0, -1]), np.asarray(h[0]))
        prev = act

    if control == "reset":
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
        emitting = emit is not None and not done[0]
        obs, done, correct, premature = env.step(act)
        if emitting:
            emit(PREFIX_TICKS + tick, int(act[0]), float(obs[0, -1]), np.asarray(h[0]))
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

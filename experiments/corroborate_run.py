"""Selective corroboration controller for provisional observations (Round 159)."""
from __future__ import annotations

import argparse
from pathlib import Path

import jax
import numpy as np

from experiments import inspect_core as model

MODES = (
    "clean",
    "first_ok",
    "first_flip",
    "first_void",
    "second_ok",
    "second_flip",
    "second_void",
    "both_ok",
    "both_flip",
)
TRAIN_SEEDS = range(797000, 797128)
TRAIN_GAPS = (1, 2)
TRAIN_MODES = MODES[:7]
NUM_ACTIONS = 6
START_PREV = 6
TICKS = 12

ADVANCE = 0
INSPECT = 1
SAME = 2
DIFFERENT = 3
ABSTAIN = 4
VERIFY = 5

SCRIPTED_CONTROLS = ("normal", "always", "never")
MODEL_CONTROLS = ("normal", "reset", "blind")


def _world():
    from experiments import corroborate as world
    return world


def train(out: Path, seed: int) -> Path:
    """Train a single policy seed on the first seven corroboration modes."""
    if jax.default_backend() != "gpu":
        raise RuntimeError("Training requires GPU lease")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    world = _world()
    worlds = [world.build(TRAIN_SEEDS, TRAIN_GAPS, mode) for mode in TRAIN_MODES]
    traces = [world.expert(b) for b in worlds]
    demos = {key: np.concatenate([t[key] for t in traces]) for key in traces[0]}
    p, t, loss = model.fit(
        demos,
        demos,
        int(seed),
        "policy",
        steps=2000,
        num_actions=NUM_ACTIONS,
    )
    data = {f"p_{k}": v for k, v in p.items()}
    data.update({f"t_{k}": v for k, v in t.items()})
    if not all(np.isfinite(v).all() for v in [loss, *data.values()]):
        raise ValueError("Nonfinite fit")
    path = out / f"policy-{int(seed)}.npz"
    np.savez(path, losses=loss, **data)
    print("policy", int(seed), float(loss[-1]), flush=True)
    return path


def _scripted_actions(
    obs: np.ndarray,
    prev: np.ndarray,
    first_sign: np.ndarray,
    has_first: np.ndarray,
    pending_sign: np.ndarray,
    control: str,
) -> np.ndarray:
    """Threshold policy using observable history only."""
    n = len(obs)
    sign = obs[:, -1]
    cue = obs[:, :-1].sum(-1) > 0.5
    act = np.where(cue, INSPECT, ADVANCE).astype(np.int32)

    inspected = prev == INSPECT
    verified = prev == VERIFY
    resolved = np.zeros(n, dtype=bool)
    pol = np.zeros(n, dtype=np.float32)

    if np.any(inspected):
        if control == "always":
            need_verify = inspected
        elif control == "never":
            need_verify = np.zeros(n, dtype=bool)
        else:
            need_verify = inspected & (np.abs(sign) < 0.75) & (sign != 0)
        pending_sign[need_verify] = sign[need_verify]
        act[need_verify] = VERIFY
        direct = inspected & ~need_verify
        resolved |= direct
        pol[direct] = np.sign(sign[direct])

    if np.any(verified):
        bad = verified & ((sign == 0) | (np.sign(sign) != np.sign(pending_sign)))
        good = verified & ~bad
        act[bad] = ABSTAIN
        resolved |= good
        pol[good] = np.sign(pending_sign[good])

    if np.any(resolved):
        second = resolved & has_first
        first = resolved & ~has_first
        act[first] = ADVANCE
        first_sign[first] = pol[first]
        has_first[first] = True
        act[second] = np.where(first_sign[second] == pol[second], SAME, DIFFERENT)

    return act


def rollout(batch, params=None, control: str = "normal", *, env=None, emit=None, step_fn=None):
    """Roll out a learned policy or scripted threshold control on corroborate.Env."""
    if params is None:
        if control not in SCRIPTED_CONTROLS:
            raise ValueError(f"Unknown scripted control: {control!r}")
    elif control not in MODEL_CONTROLS:
        raise ValueError(f"Unknown model control: {control!r}")

    world = _world()
    if env is None:
        env = world.Env(batch)
    if step_fn is None:
        step_fn = model.step
    obs = env.reset()
    n = len(obs)
    prev = np.full(n, START_PREV, np.int32)
    actions = np.full((n, TICKS), -1, np.int32)
    width = params["gru_w_hh"].shape[0] if params is not None and "gru_w_hh" in params else 38
    h = np.zeros((n, width), np.float32)
    first_sign = np.zeros(n, np.float32)
    has_first = np.zeros(n, bool)
    pending_sign = np.zeros(n, np.float32)
    done = np.zeros(n, bool)
    correct = np.zeros(n, bool)
    premature = np.zeros(n, bool)

    for tick in range(TICKS):
        if params is None:
            act = _scripted_actions(
                obs, prev, first_sign, has_first, pending_sign, control
            )
        else:
            step_obs = obs
            if control == "blind":
                step_obs = obs.copy()
                step_obs[:, -1] = 0
            h_in = np.zeros_like(h) if control == "reset" else h
            h, logits = step_fn(params, h_in, step_obs, prev)
            if not np.isfinite(logits).all():
                raise ValueError("Nonfinite action")
            act = np.asarray(logits).argmax(-1).astype(np.int32)
        actions[~done, tick] = act[~done]
        emitting = emit is not None and not done[0]
        obs, done, correct, premature = env.step(act)
        if emitting:
            emit(tick, int(act[0]), float(obs[0, -1]), np.asarray(h[0]))
        prev = act
        if done.all():
            break
    return actions, done, correct, premature


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    with jax.default_matmul_precision("highest"):
        train(args.out, args.seed)

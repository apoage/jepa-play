"""J492-unified-batch: Harmonize incompatible offline revision rows under T=13.

Starts from ``investigate_batch.training_batch()`` (unchanged keys, order, and
all non-target rows) and replaces the older offline revision rows
(``task == 0``, ``0 <= i < n``, ``kind in (1, 2)``) with offline
``revisit_world`` rollouts (``dataclasses.replace(world, memory=None)``):
  - ``kind == 1`` -> offline ``branch_miss``
  - ``kind == 2`` -> offline ``bridge_miss``

Routes come from ``disconnect_score.expected_offline_route(d, s, mode)`` and
are replayed on ``memory_world.MemoryEnv`` with ``feedback_batch.encode(...,
"feedback")`` at ``T = 13``, ``obs_dim = 78``.

All sibling ``experiments.*`` imports are lazy so isolated unit tests can run
with injected mocks or small DEV fixtures.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, Mapping, Tuple

import numpy as np

EXPERIMENT_ID: str = "J492-unified-batch"

TASK_REVISION: int = 0
DEFAULT_SEED: int = 406000
DEFAULT_N: int = 112
DEFAULT_DELAYS: Tuple[int, ...] = (1, 2)

MAX_LEN: int = 13
PACK_DIM: int = 78

REPLACEMENT_MODES: Dict[int, str] = {
    1: "branch_miss",
    2: "bridge_miss",
}


def _get_investigate_batch():
    from experiments import investigate_batch

    return investigate_batch


def _get_revisit_world():
    from experiments import revisit_world

    return revisit_world


def _get_disconnect_score():
    from experiments import disconnect_score

    return disconnect_score


def _get_memory_world():
    from experiments import memory_world

    return memory_world


def _get_feedback_batch():
    from experiments import feedback_batch

    return feedback_batch


def _get_branch_env():
    from experiments import branch_env

    return branch_env


def _get_read_action():
    from jepa_play import read_action

    return read_action


def _rollout_offline_route(
    world: Any,
    d: int,
    s: int,
    mode: str,
    *,
    feedback_batch: Any,
    memory_world: Any,
    disconnect_score: Any,
    read_action: Any,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    actions = list(disconnect_score.expected_offline_route(int(d), int(s), mode))
    ep_len = len(actions)
    if ep_len == 0:
        raise RuntimeError(f"Empty offline route for d={d}, s={s}, mode={mode!r}")
    if ep_len > MAX_LEN:
        raise ValueError(
            f"Offline route length {ep_len} exceeds MAX_LEN={MAX_LEN} "
            f"for d={d}, s={s}, mode={mode!r}"
        )

    env = memory_world.MemoryEnv(world)
    obs = env.reset()

    obs_pad = np.zeros((MAX_LEN, PACK_DIM), dtype=np.float32)
    act_pad = np.zeros((MAX_LEN,), dtype=np.int32)
    val_pad = np.zeros((MAX_LEN,), dtype=bool)
    rst_pad = np.zeros((MAX_LEN,), dtype=bool)

    done = False
    for t, action in enumerate(actions):
        act_int = int(action)
        if act_int == int(read_action.READ):
            raise RuntimeError(
                f"Unexpected READ action at t={t} for offline d={d}, s={s}, mode={mode!r}"
            )
        prev = None if t == 0 else int(actions[t - 1])
        obs_pad[t] = np.asarray(
            feedback_batch.encode(obs, prev, "feedback"), dtype=np.float32
        )
        act_pad[t] = act_int
        val_pad[t] = True

        obs, outcome, done = env.step(act_int)
        if outcome == memory_world.OUTCOME_INVALID or int(getattr(env, "invalid", 0)) > 0:
            raise RuntimeError(
                f"Invalid offline route step at t={t} for d={d}, s={s}, mode={mode!r}"
            )
        if int(getattr(env, "reads", 0)) > 0:
            raise RuntimeError(
                f"Unexpected memory read at t={t} for offline d={d}, s={s}, mode={mode!r}"
            )
        if done and t < ep_len - 1:
            raise RuntimeError(
                f"Early termination at t={t} (expected len {ep_len}) "
                f"for offline d={d}, s={s}, mode={mode!r}"
            )

    if not done:
        raise RuntimeError(
            f"Nonterminal offline route rollout after {ep_len} steps "
            f"for d={d}, s={s}, mode={mode!r}"
        )

    should_answer = mode == "branch_miss"
    terminal = memory_world.ANSWER if should_answer else memory_world.ABSTAIN
    if actions[-1] != terminal or bool(env.at_goal) != should_answer or env.scans:
        raise RuntimeError(f"Incorrect terminal outcome for {mode}")
    if actions[d+4] != memory_world.INSPECT_0 or actions[d+5] != memory_world.RETURN:
        raise RuntimeError("Missing offline probe or return")
    return obs_pad, act_pad, val_pad, rst_pad


def _validate_replacement(
    old_obs: np.ndarray,
    old_act: np.ndarray,
    old_val: np.ndarray,
    new_obs: np.ndarray,
    new_act: np.ndarray,
    new_val: np.ndarray,
    *,
    branch_env: Any,
    key: Tuple[int, ...],
) -> None:
    old_len = int(old_val.sum())
    new_len = int(new_val.sum())
    if new_len != old_len + 1:
        raise ValueError(
            f"Expected exactly one extra valid step for key={key}: "
            f"old_len={old_len}, new_len={new_len}"
        )
    if not np.all(old_val[:old_len]) or np.any(old_val[old_len:]):
        raise ValueError(f"Old valid mask is not contiguous for key={key}")
    if not np.all(new_val[:new_len]) or np.any(new_val[new_len:]):
        raise ValueError(f"New valid mask is not contiguous for key={key}")

    t_div = None
    limit = min(old_len, new_len)
    for t in range(limit):
        if int(old_act[t]) != int(new_act[t]):
            t_div = t
            break
    if t_div is None:
        raise ValueError(f"No divergent action found for replacement key={key}")

    if int(old_act[t_div]) != int(branch_env.RETURN):
        raise ValueError(
            f"Expected old action at decision t={t_div} to be RETURN "
            f"({branch_env.RETURN}), got {int(old_act[t_div])} for key={key}"
        )
    if int(new_act[t_div]) != int(branch_env.INSPECT_0):
        raise ValueError(
            f"Expected new action at decision t={t_div} to be INSPECT_0 "
            f"({branch_env.INSPECT_0}), got {int(new_act[t_div])} for key={key}"
        )

    if not np.array_equal(old_act[:t_div], new_act[:t_div]):
        raise ValueError(f"Prefix actions mismatch before t={t_div} for key={key}")
    if not np.array_equal(old_obs[: t_div + 1], new_obs[: t_div + 1]):
        raise ValueError(
            f"Prefix observations mismatch through decision t={t_div} for key={key}"
        )


def training_batch(
    *,
    base: Mapping[str, np.ndarray] | None = None,
    seed: int = DEFAULT_SEED,
    n: int = DEFAULT_N,
) -> Dict[str, np.ndarray]:
    """Return unified training batch with offline revision rows harmonized at T=13."""
    if base is None:
        base = _get_investigate_batch().training_batch()

    obs = np.array(base["obs"], dtype=np.float32, copy=True)
    actions = np.array(base["actions"], dtype=np.int32, copy=True)
    valid = np.array(base["valid"], dtype=bool, copy=True)
    reset = np.array(base["reset"], dtype=bool, copy=True)
    keys = np.array(base["keys"], dtype=np.int32, copy=True)

    if obs.ndim != 3 or obs.shape[1:] != (MAX_LEN, PACK_DIM):
        raise ValueError(f"Expected obs shape (N, {MAX_LEN}, {PACK_DIM}), got {obs.shape}")
    num_rows = int(obs.shape[0])
    if actions.shape != (num_rows, MAX_LEN):
        raise ValueError(f"Expected actions shape ({num_rows}, {MAX_LEN}), got {actions.shape}")
    if valid.shape != (num_rows, MAX_LEN):
        raise ValueError(f"Expected valid shape ({num_rows}, {MAX_LEN}), got {valid.shape}")
    if reset.shape != (num_rows, MAX_LEN):
        raise ValueError(f"Expected reset shape ({num_rows}, {MAX_LEN}), got {reset.shape}")
    if keys.shape != (num_rows, 7):
        raise ValueError(f"Expected keys shape ({num_rows}, 7), got {keys.shape}")

    revisit_world = _get_revisit_world()
    disconnect_score = _get_disconnect_score()
    memory_world = _get_memory_world()
    feedback_batch = _get_feedback_batch()
    branch_env = _get_branch_env()
    read_action = _get_read_action()

    target_modes = set(REPLACEMENT_MODES.values())
    offline_worlds: Dict[Tuple[int, int, int, str], Any] = {}
    for (i, d, s, mode), world in revisit_world.cases(
        int(seed), int(n), DEFAULT_DELAYS
    ):
        if mode in target_modes:
            offline_worlds[(int(i), int(d), int(s), mode)] = replace(world, memory=None)

    used = set()
    replaced = 0
    for row_idx in range(num_rows):
        row_key = tuple(int(x) for x in keys[row_idx])
        task, i, d, s, kind, _mode_idx, _extra = row_key
        if task != TASK_REVISION or not (0 <= i < int(n)) or kind not in REPLACEMENT_MODES:
            continue

        mode = REPLACEMENT_MODES[kind]
        lookup = (i, d, s, mode)
        if lookup in used:
            raise ValueError(f"Duplicate replacement key {lookup}")
        used.add(lookup)
        if lookup not in offline_worlds:
            raise KeyError(f"Missing offline world for key={row_key}, lookup={lookup}")

        new_obs, new_act, new_val, new_rst = _rollout_offline_route(
            offline_worlds[lookup],
            d,
            s,
            mode,
            feedback_batch=feedback_batch,
            memory_world=memory_world,
            disconnect_score=disconnect_score,
            read_action=read_action,
        )
        _validate_replacement(
            obs[row_idx],
            actions[row_idx],
            valid[row_idx],
            new_obs,
            new_act,
            new_val,
            branch_env=branch_env,
            key=row_key,
        )
        obs[row_idx] = new_obs
        actions[row_idx] = new_act
        valid[row_idx] = new_val
        reset[row_idx] = new_rst
        replaced += 1

    expected_replacements = int(n) * len(DEFAULT_DELAYS) * 2 * len(REPLACEMENT_MODES)
    if replaced != expected_replacements:
        raise ValueError(
            f"Expected {expected_replacements} replacement rows, found {replaced}"
        )

    return {
        "obs": obs,
        "actions": actions,
        "valid": valid,
        "reset": reset,
        "keys": keys,
    }

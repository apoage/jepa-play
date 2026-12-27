"""J456-tail-batch: Paired continuation-probe vs stop batches for recurrent reuse.

Builds paired ``{obs, actions, valid, reset, keys}`` batches at ``T = 12``,
``obs_dim = 78`` for the ``probe`` and ``stop`` curricula:
  - Begins with ``combination_batch.training_batch("mixed")`` unchanged
    (3712 rows).
  - Appends exactly 256 rows from ``hidden_tail.cases(456000, 32, (1, 2))``
    keeping ``shallow_hit`` and ``shallow_miss`` ONLY in generator order.
    ``immediate``, ``deep_hit``, and ``deep_miss`` are never appended.
  - Common route: ``composed_score.expected_sequence(d, s, "clean")[:-1]``
    * ``probe`` appends ``INSPECT_0`` then ``ANSWER`` (``shallow_hit``) or
      ``ABSTAIN`` (``shallow_miss``).
    * ``stop`` appends ``ABSTAIN`` immediately at the mismatch for both modes.
  - Replays actual ``memory_world.MemoryEnv`` with uniform previous-action
    feedback via ``feedback_batch.encode(obs, prev, "feedback")``, ``valid``
    True through terminal, ``reset`` all False, zero-padded to ``MAX_LEN = 12``.
  - Same keys in both curricula:
    ``(0, 2000 + i, d, s, 20 + int(miss), 0, 0)``.

All sibling ``experiments.*`` imports are lazy.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

EXPERIMENT_ID: str = "J456-tail-batch"
CURRICULA: Tuple[str, ...] = ("probe", "stop")

TASK_REVISION: int = 0
MAX_LEN: int = 12
PACK_DIM: int = 78

DEFAULT_SEED: int = 456000
DEFAULT_N: int = 32
DEFAULT_DELAYS: Tuple[int, ...] = (1, 2)

ALLOWED_MODES: Tuple[str, ...] = ("shallow_hit", "shallow_miss")


def _get_combination_batch():
    from experiments import combination_batch

    return combination_batch


def _get_composed_score():
    from experiments import composed_score

    return composed_score


def _get_feedback_batch():
    from experiments import feedback_batch

    return feedback_batch


def _get_hidden_tail():
    from experiments import hidden_tail

    return hidden_tail


def _get_memory_world():
    from experiments import memory_world

    return memory_world


def _validate_curriculum(curriculum: str) -> str:
    if curriculum not in CURRICULA:
        raise ValueError(
            f"Unknown curriculum {curriculum!r}; expected one of {CURRICULA}"
        )
    return curriculum


def _target_actions(
    d: int,
    s: int,
    mode: str,
    curriculum: str,
    composed_score,
) -> List[int]:
    _validate_curriculum(curriculum)
    if mode not in ALLOWED_MODES:
        raise ValueError(f"Mode {mode!r} not allowed; expected one of {ALLOWED_MODES}")

    common = list(composed_score.expected_sequence(int(d), int(s), "clean")[:-1])
    if curriculum == "probe":
        tail = (
            [composed_score.INSPECT_0, composed_score.ANSWER]
            if mode == "shallow_hit"
            else [composed_score.INSPECT_0, composed_score.ABSTAIN]
        )
    else:
        tail = [composed_score.ABSTAIN]
    return common + tail


def _rollout_sequence(
    world: object,
    d: int,
    s: int,
    mode: str,
    curriculum: str,
    feedback_batch,
    composed_score,
    memory_world,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    actions = _target_actions(d, s, mode, curriculum, composed_score)
    ep_len = len(actions)
    if ep_len == 0:
        raise RuntimeError(f"Empty action sequence for mode={mode!r}")
    if ep_len > MAX_LEN:
        raise ValueError(
            f"Action sequence length {ep_len} exceeds MAX_LEN={MAX_LEN} "
            f"for d={d}, s={s}, mode={mode!r}, curriculum={curriculum!r}"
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
                f"Invalid step at t={t} for d={d}, s={s}, mode={mode!r}, "
                f"curriculum={curriculum!r}"
            )
        if done and t < ep_len - 1:
            raise RuntimeError(
                f"Early termination at t={t} (expected len {ep_len}) "
                f"for d={d}, s={s}, mode={mode!r}, curriculum={curriculum!r}"
            )

    if not done:
        raise RuntimeError(
            f"Nonterminal rollout after {ep_len} steps "
            f"for d={d}, s={s}, mode={mode!r}, curriculum={curriculum!r}"
        )

    return obs_pad, act_pad, val_pad, rst_pad


def _build_appended_batch(
    curriculum: str,
    seed: int = DEFAULT_SEED,
    n: int = DEFAULT_N,
    delays: Sequence[int] = DEFAULT_DELAYS,
) -> Dict[str, np.ndarray]:
    _validate_curriculum(curriculum)
    feedback_batch = _get_feedback_batch()
    composed_score = _get_composed_score()
    hidden_tail = _get_hidden_tail()
    memory_world = _get_memory_world()

    obs_rows = []
    action_rows = []
    valid_rows = []
    reset_rows = []
    key_rows = []

    for (i, d, s, mode), world in hidden_tail.cases(
        int(seed), int(n), tuple(int(x) for x in delays)
    ):
        if mode not in ALLOWED_MODES:
            continue
        miss = int(mode == "shallow_miss")
        obs_pad, act_pad, val_pad, rst_pad = _rollout_sequence(
            world=world,
            d=int(d),
            s=int(s),
            mode=mode,
            curriculum=curriculum,
            feedback_batch=feedback_batch,
            composed_score=composed_score,
            memory_world=memory_world,
        )
        obs_rows.append(obs_pad)
        action_rows.append(act_pad)
        valid_rows.append(val_pad)
        reset_rows.append(rst_pad)
        key_rows.append((TASK_REVISION, 2000 + int(i), int(d), int(s), 20 + miss, 0, 0))

    return {
        "obs": np.asarray(obs_rows, dtype=np.float32),
        "actions": np.asarray(action_rows, dtype=np.int32),
        "valid": np.asarray(valid_rows, dtype=bool)
        if valid_rows
        else np.zeros((0, MAX_LEN), dtype=bool),
        "reset": np.asarray(reset_rows, dtype=bool)
        if reset_rows
        else np.zeros((0, MAX_LEN), dtype=bool),
        "keys": np.asarray(key_rows, dtype=np.int32)
        if key_rows
        else np.zeros((0, 7), dtype=np.int32),
    }


def training_batch(curriculum: str) -> Dict[str, np.ndarray]:
    """Build combination_batch('mixed') plus 256 hidden-tail rows."""
    _validate_curriculum(curriculum)
    combination_batch = _get_combination_batch()

    base = combination_batch.training_batch("mixed")
    base_obs = np.asarray(base["obs"], dtype=np.float32)
    base_actions = np.asarray(base["actions"], dtype=np.int32)
    base_valid = np.asarray(base["valid"], dtype=bool)
    base_reset = np.asarray(base["reset"], dtype=bool)
    base_keys = np.asarray(base["keys"], dtype=np.int32)

    appended = _build_appended_batch(
        curriculum=curriculum,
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

"""Frozen-gate key-reuse dataset and execution verifier (J772).

Wraps ``experiments.keyed_world`` for three conditions:
- ``"single"``: one matching key in the preview pair.
- ``"duplicate"``: both preview keys match ``cue``; latest write wins.
- ``"missing"``: deduplicated ``slot=0`` worlds with an independent unit-vector
  ``cue`` drawn from ``default_rng(7720000 + seed)`` and all-``False`` labels.

No exact-equality fallback is performed during ``execute``: callers supply
both the ``writes`` and the final ``RETURN``/``ABSTAIN`` ``commands``.
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

from experiments import keyed_world
from experiments.branch_env import ABSTAIN, RETURN, VEC_DIM

VALID_CONDITIONS = ("single", "duplicate", "missing")
MISSING_CUE_SEED_OFFSET = 7720000
VALID_COMMANDS = (RETURN, ABSTAIN)


def _unit_vector(rng: np.random.Generator) -> np.ndarray:
    """Draw a normalized independent Gaussian unit vector of length ``VEC_DIM``."""
    vec = rng.standard_normal(VEC_DIM).astype(np.float64)
    vec /= np.linalg.norm(vec)
    return vec.astype(np.float32)


def _slice_dict(data: Dict[str, np.ndarray], idx: np.ndarray) -> Dict[str, np.ndarray]:
    """Slice every array entry in ``data`` along axis 0 using ``idx``."""
    return {k: np.asarray(v)[idx].copy() for k, v in data.items()}


def build(
    seeds: Sequence[int],
    delays: Sequence[int],
    *,
    condition: str,
) -> Dict[str, object]:
    """Build reuse-world dataset wrapping ``keyed_world.build``.

    Parameters
    ----------
    seeds:
        World seeds.
    delays:
        Delay lengths passed to ``keyed_world.build``.
    condition:
        One of ``"single"``, ``"duplicate"``, or ``"missing"``.

    Returns
    -------
    dict
        All keys from ``keyed_world.build`` (``env``, ``keys``, ``cue``,
        ``values``) plus:
        - ``required``: ``[N, 2]`` bool desired preview ``SAVE`` targets
          (none for ``"missing"``, both for ``"duplicate"``, single original
          slot for ``"single"``).
    """
    if condition not in VALID_CONDITIONS:
        raise ValueError(
            f"condition must be one of {VALID_CONDITIONS}, got {condition!r}"
        )

    if condition == "duplicate":
        batch = keyed_world.build(seeds, delays, duplicate=True)
        n_total = int(np.asarray(batch["keys"]).shape[0])
        batch["required"] = np.ones((n_total, 2), dtype=bool)
        return batch

    batch = keyed_world.build(seeds, delays, duplicate=False)
    env_data = batch["env"]
    slot_all = np.asarray(env_data["slot"], dtype=np.int32)

    if condition == "single":
        n_total = int(slot_all.shape[0])
        required = np.zeros((n_total, 2), dtype=bool)
        required[np.arange(n_total), slot_all] = True
        batch["required"] = required
        return batch

    # condition == "missing": retain only slot==0 rows to deduplicate.
    keep = np.flatnonzero(slot_all == 0)
    env_missing = _slice_dict(env_data, keep)
    env_missing["labels"] = np.zeros_like(env_missing["labels"], dtype=bool)

    keys_missing = np.asarray(batch["keys"], dtype=np.float32)[keep].copy()
    values_missing = np.asarray(batch["values"], dtype=np.float32)[keep].copy()
    seed_missing = np.asarray(env_missing["seed"], dtype=np.int32)

    n_total = int(keep.shape[0])
    cue_cache: Dict[int, np.ndarray] = {}
    cue_missing = np.zeros((n_total, VEC_DIM), dtype=np.float32)
    for i in range(n_total):
        s = int(seed_missing[i])
        if s not in cue_cache:
            rng = np.random.default_rng(MISSING_CUE_SEED_OFFSET + s)
            cue_cache[s] = _unit_vector(rng)
        cue_missing[i] = cue_cache[s]

    return {
        "env": env_missing,
        "keys": keys_missing,
        "cue": cue_missing,
        "values": values_missing,
        "required": np.zeros((n_total, 2), dtype=bool),
    }


def execute(
    batch: Dict[str, object],
    writes: np.ndarray,
    commands: np.ndarray,
) -> np.ndarray:
    """Replay supplied ``writes`` and final ``commands`` in ``MemoryEnv``.

    Delegates replay and grading to ``keyed_world.execute`` with
    ``commands_override=commands`` (no exact-equality comparator).

    Parameters
    ----------
    batch:
        Dictionary returned by ``build(...)``.
    writes:
        Boolean array of shape ``[N, 2]`` for preview ``SAVE`` choices.
    commands:
        Integer array of shape ``[N, 3]`` with values strictly in
        ``{RETURN, ABSTAIN}``.

    Returns
    -------
    np.ndarray
        Boolean array of shape ``[N, 3]`` grading each query command.
    """
    n_total = int(np.asarray(batch["env"]["x"]).shape[0])

    writes_arr = np.asarray(writes)
    if writes_arr.shape != (n_total, 2):
        raise ValueError(
            f"writes must have shape ({n_total}, 2), got {writes_arr.shape}"
        )
    if writes_arr.dtype != np.bool_:
        raise ValueError(f"writes must have bool dtype, got {writes_arr.dtype}")

    commands_arr = np.asarray(commands)
    if commands_arr.shape != (n_total, 3):
        raise ValueError(
            f"commands must have shape ({n_total}, 3), got {commands_arr.shape}"
        )
    if not np.issubdtype(commands_arr.dtype, np.integer):
        raise ValueError(
            f"commands must have integer dtype, got {commands_arr.dtype}"
        )
    invalid_mask = ~np.isin(commands_arr, VALID_COMMANDS)
    if np.any(invalid_mask):
        bad_vals = sorted({int(v) for v in commands_arr[invalid_mask]})
        raise ValueError(
            f"commands must contain only RETURN ({RETURN}) or ABSTAIN ({ABSTAIN}), "
            f"got {bad_vals}"
        )

    _, correct = keyed_world.execute(
        batch,
        writes_arr,
        commands_override=commands_arr,
    )
    return np.asarray(correct, dtype=bool)

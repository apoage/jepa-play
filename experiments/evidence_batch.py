"""Paired training batches for Gate B evidence composition (J400).

Builds matched ``compose`` and ``covered`` batches in the J394 schema:
- ``obs``: float32 ``[N, 9, 78]``
- ``actions``: int32 ``[N, 9]``
- ``valid``: bool ``[N, 9]``
- ``reset``: bool ``[N, 9]`` (all False)
- ``keys``: int32 ``[N, 7]`` with ``[i, d, 1, s, slot, 0, 0]``

For each ``(i, d, s)`` in sorted order:
- Slots 0, 1, 2: exact ``revise_world`` direct / switch / gap.
- Slot 3 (``compose``): always ``absence_world`` ``k1`` (one missing, other goal).
- Slot 3 (``covered``): ``absence_world`` ``k2`` (both missing) iff
  ``(i + s + d) % 2 == 0``, else the same ``k1``.

Uses lazy imports of sibling ``experiments.*`` modules so module import has no
top-level coupling to J400-J402 or sibling experiment modules.
"""

from __future__ import annotations

from typing import Dict, Mapping, Tuple

import numpy as np

TRAIN_SEED: int = 400000
TRAIN_N: int = 96
TRAIN_DELAYS: Tuple[int, ...] = (1, 2)
TRAIN_MAX_LEN: int = 9
PACK_DIM: int = 78

ARMS: Tuple[str, ...] = ("compose", "covered")
SLOTS: Tuple[int, ...] = (0, 1, 2, 3)

ACTION_ANSWER: int = 4
ACTION_ABSTAIN: int = 5

SCHEMA_KEYS: Tuple[str, ...] = ("obs", "actions", "valid", "reset", "keys")


def _revise_world_mod():
    from experiments import revise_world

    return revise_world


def _absence_world_mod():
    from experiments import absence_world

    return absence_world


def _is_covered_both_missing(i: int, d: int, s: int) -> bool:
    return (i + s + d) % 2 == 0


def training_batch(
    arm: str,
    seed: int = TRAIN_SEED,
    n: int = TRAIN_N,
    delays: Tuple[int, ...] = TRAIN_DELAYS,
) -> Dict[str, np.ndarray]:
    """Build a right-zero-padded J394-schema training batch for ``arm``.

    ``arm`` must be ``"compose"`` or ``"covered"``.
    """
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
    if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
        raise ValueError(f"n must be a positive integer, got {n!r}")
    sorted_delays = tuple(sorted(delays))
    if not sorted_delays:
        raise ValueError("delays must be non-empty")

    rw = _revise_world_mod()
    aw = _absence_world_mod()

    rev_by_key = dict(rw.cases(seed=seed, n=n, delays=sorted_delays))
    abs_by_key = dict(aw.cases(seed=seed, n=n, delays=sorted_delays))

    count = n * len(sorted_delays) * 2 * len(SLOTS)
    obs = np.zeros((count, TRAIN_MAX_LEN, PACK_DIM), dtype=np.float32)
    actions = np.zeros((count, TRAIN_MAX_LEN), dtype=np.int32)
    valid = np.zeros((count, TRAIN_MAX_LEN), dtype=bool)
    reset = np.zeros((count, TRAIN_MAX_LEN), dtype=bool)
    keys = np.zeros((count, 7), dtype=np.int32)

    row = 0
    for i in range(n):
        for d in sorted_delays:
            for s in (0, 1):
                for slot in SLOTS:
                    if slot in (0, 1, 2):
                        key = (i, d, s, slot)
                        world = rev_by_key[key]
                        acts = rw.expert_actions(d, s, slot)
                        inputs = rw.expert_inputs(key, world)
                    else:
                        if arm == "covered" and _is_covered_both_missing(i, d, s):
                            abs_kind = aw.KIND_BOTH_MISSING
                        else:
                            abs_kind = aw.KIND_ONE_MISSING
                        key = (i, d, s, abs_kind)
                        world = abs_by_key[key]
                        acts = aw.expert_actions(d, s, abs_kind)
                        inputs = aw.expert_inputs(key, world)

                    length = len(acts)
                    if length > TRAIN_MAX_LEN:
                        raise ValueError(
                            f"Trajectory length {length} exceeds {TRAIN_MAX_LEN} "
                            f"for arm={arm!r} key={(i, d, s, slot)}"
                        )
                    if inputs.shape != (length, PACK_DIM) or inputs.dtype != np.float32:
                        raise ValueError(
                            f"Unexpected inputs shape/dtype {inputs.shape} {inputs.dtype} "
                            f"for arm={arm!r} key={(i, d, s, slot)}"
                        )

                    obs[row, :length] = inputs
                    actions[row, :length] = np.asarray(acts, dtype=np.int32)
                    valid[row, :length] = True
                    keys[row] = np.asarray((i, d, 1, s, slot, 0, 0), dtype=np.int32)
                    row += 1

    if row != count:
        raise RuntimeError(f"Expected {count} rows, built {row}")

    return {
        "obs": obs,
        "actions": actions,
        "valid": valid,
        "reset": reset,
        "keys": keys,
    }


def _validate_single_schema(batch: Mapping[str, np.ndarray], name: str) -> None:
    if set(batch.keys()) != set(SCHEMA_KEYS):
        raise ValueError(f"{name}: schema keys mismatch: got {sorted(batch.keys())}, expected {sorted(SCHEMA_KEYS)}")
    obs = batch["obs"]
    actions = batch["actions"]
    valid = batch["valid"]
    reset = batch["reset"]
    keys = batch["keys"]

    if obs.ndim != 3 or obs.shape[1:] != (TRAIN_MAX_LEN, PACK_DIM) or obs.dtype != np.float32:
        raise ValueError(f"{name}: invalid obs shape/dtype {obs.shape} {obs.dtype}")
    count = obs.shape[0]
    if count <= 0:
        raise ValueError(f"{name}: empty batch")
    if actions.shape != (count, TRAIN_MAX_LEN) or actions.dtype != np.int32:
        raise ValueError(f"{name}: invalid actions shape/dtype {actions.shape} {actions.dtype}")
    if valid.shape != (count, TRAIN_MAX_LEN) or valid.dtype != bool:
        raise ValueError(f"{name}: invalid valid shape/dtype {valid.shape} {valid.dtype}")
    if reset.shape != (count, TRAIN_MAX_LEN) or reset.dtype != bool:
        raise ValueError(f"{name}: invalid reset shape/dtype {reset.shape} {reset.dtype}")
    if keys.shape != (count, 7) or keys.dtype != np.int32:
        raise ValueError(f"{name}: invalid keys shape/dtype {keys.shape} {keys.dtype}")
    if np.any(reset):
        raise ValueError(f"{name}: reset must be all False")
    if np.any(obs[~valid] != 0.0):
        raise ValueError(f"{name}: non-zero obs in padded positions")
    if np.any(actions[~valid] != 0):
        raise ValueError(f"{name}: non-zero actions in padded positions")


def validate_pair(
    compose: Mapping[str, np.ndarray],
    covered: Mapping[str, np.ndarray],
) -> None:
    """Strictly validate paired ``compose`` and ``covered`` batches.

    Raises ``ValueError`` on any schema mismatch, ordering difference,
    double-missing leak into ``compose``, imbalance in ``covered``, or
    unintended difference outside the substituted final frame/action.
    """
    _validate_single_schema(compose, "compose")
    _validate_single_schema(covered, "covered")

    c_obs, c_act, c_val, c_rst, c_keys = (
        compose["obs"],
        compose["actions"],
        compose["valid"],
        compose["reset"],
        compose["keys"],
    )
    v_obs, v_act, v_val, v_rst, v_keys = (
        covered["obs"],
        covered["actions"],
        covered["valid"],
        covered["reset"],
        covered["keys"],
    )

    if c_obs.shape[0] != v_obs.shape[0]:
        raise ValueError(f"Row count mismatch: compose={c_obs.shape[0]}, covered={v_obs.shape[0]}")
    if not np.array_equal(c_keys, v_keys):
        raise ValueError("keys mismatch between compose and covered")
    if not np.array_equal(c_val, v_val):
        raise ValueError("valid mask mismatch between compose and covered")
    if not np.array_equal(c_rst, v_rst):
        raise ValueError("reset mask mismatch between compose and covered")

    # Keys must be strictly sorted by (i, d, s, slot) with fixed compatibility fields.
    if np.any(c_keys[:, 2] != 1) or np.any(c_keys[:, 5] != 0) or np.any(c_keys[:, 6] != 0):
        raise ValueError("Unexpected fixed compatibility columns in keys")
    sort_tuples = [(int(r[0]), int(r[1]), int(r[3]), int(r[4])) for r in c_keys]
    if sort_tuples != sorted(sort_tuples) or len(set(sort_tuples)) != len(sort_tuples):
        raise ValueError("keys are not strictly sorted and unique by (i, d, s, slot)")

    from itertools import product
    count, remainder = divmod(len(c_keys), 16)
    if not count or remainder or sort_tuples != list(product(range(count), (1, 2), (0, 1), SLOTS)):
        raise ValueError("Incomplete training grid")

    k2_counts: Dict[Tuple[int, int], int] = {}
    k1_counts: Dict[Tuple[int, int], int] = {}

    for row in range(c_obs.shape[0]):
        i, d, _c2, s, slot, _c5, _c6 = (int(x) for x in c_keys[row])
        if slot not in SLOTS:
            raise ValueError(f"Invalid slot {slot} at row {row}")

        length = int(np.sum(c_val[row]))
        if length <= 0 or not np.all(c_val[row, :length]) or np.any(c_val[row, length:]):
            raise ValueError(f"valid mask is not contiguous right-padded at row {row}")

        if slot in (0, 1, 2):
            if not np.array_equal(c_obs[row], v_obs[row]):
                raise ValueError(f"obs mismatch in revise slot {slot} at row {row} ({i}, {d}, {s})")
            if not np.array_equal(c_act[row], v_act[row]):
                raise ValueError(f"actions mismatch in revise slot {slot} at row {row} ({i}, {d}, {s})")
            continue

        # Slot 3: absence_world k1 (compose) vs k1/k2 (covered).
        expected_len = d + 6
        if length != expected_len:
            raise ValueError(f"Slot 3 length mismatch at row {row}: got {length}, expected {expected_len}")

        last = length - 1
        prev = last - 1

        # Compose must NEVER contain double-missing examples or ABSTAIN at slot 3.
        if int(c_act[row, last]) != ACTION_ANSWER:
            raise ValueError(
                f"Leak in compose slot 3 at row {row} ({i}, {d}, {s}): "
                f"expected ANSWER ({ACTION_ANSWER}), got {int(c_act[row, last])}"
            )
        if np.array_equal(c_obs[row, prev], c_obs[row, last]):
            raise ValueError(
                f"Double-missing input leak in compose slot 3 at row {row} ({i}, {d}, {s})"
            )

        # Prefix before final step must match identically between compose and covered.
        if not np.array_equal(c_obs[row, :last], v_obs[row, :last]):
            raise ValueError(f"Slot 3 prefix obs mismatch at row {row} ({i}, {d}, {s})")
        if not np.array_equal(c_act[row, :last], v_act[row, :last]):
            raise ValueError(f"Slot 3 prefix actions mismatch at row {row} ({i}, {d}, {s})")

        if _is_covered_both_missing(i, d, s):
            if int(v_act[row, last]) != ACTION_ABSTAIN:
                raise ValueError(
                    f"covered slot 3 expected ABSTAIN ({ACTION_ABSTAIN}) at row {row} ({i}, {d}, {s}), "
                    f"got {int(v_act[row, last])}"
                )
            if not np.array_equal(v_obs[row, prev], v_obs[row, last]):
                raise ValueError(
                    f"covered slot 3 k2 post-missing frames differ at row {row} ({i}, {d}, {s})"
                )
            if np.array_equal(c_obs[row, last], v_obs[row, last]):
                raise ValueError(
                    f"covered slot 3 k2 final frame unexpectedly equals compose k1 at row {row} ({i}, {d}, {s})"
                )
            k2_counts[(d, s)] = k2_counts.get((d, s), 0) + 1
        else:
            if int(v_act[row, last]) != ACTION_ANSWER:
                raise ValueError(
                    f"covered slot 3 expected ANSWER ({ACTION_ANSWER}) at row {row} ({i}, {d}, {s}), "
                    f"got {int(v_act[row, last])}"
                )
            if not np.array_equal(c_obs[row], v_obs[row]):
                raise ValueError(
                    f"covered slot 3 k1 obs mismatch with compose at row {row} ({i}, {d}, {s})"
                )
            if not np.array_equal(c_act[row], v_act[row]):
                raise ValueError(
                    f"covered slot 3 k1 actions mismatch with compose at row {row} ({i}, {d}, {s})"
                )
            k1_counts[(d, s)] = k1_counts.get((d, s), 0) + 1

    # Verify covered k2/k1 balance across sides and delays.
    all_ds = sorted(set(k2_counts) | set(k1_counts))
    for ds in all_ds:
        if k2_counts.get(ds, 0) != k1_counts.get(ds, 0):
            raise ValueError(
                f"Imbalanced covered slot 3 for (d, s)={ds}: "
                f"k2={k2_counts.get(ds, 0)} vs k1={k1_counts.get(ds, 0)}"
            )

    # Inspect the actual packed outcome channel, including the shared slots.
    # A row label alone cannot establish the absence of a two-miss example.
    from experiments.branch_env import OUTCOME_MISSING_EDGE
    for name, batch in (("compose", compose), ("covered", covered)):
        if not np.isfinite(batch["obs"]).all():
            raise ValueError(f"{name}: nonfinite observations")
        missing = batch["obs"][:, :, 70 + OUTCOME_MISSING_EDGE] == 1
        wanted = np.zeros_like(missing)
        for row, (i, d, _, s, slot, _, _) in enumerate(batch["keys"]):
            if slot == 2:
                wanted[row, d+6] = True
            if slot == 3:
                wanted[row, d+4] = True
                wanted[row, d+5] = name == "covered" and _is_covered_both_missing(i, d, s)
        if not np.array_equal(missing, wanted):
            raise ValueError(f"{name}: unexpected missing-edge history")

    rw, aw = _revise_world_mod(), _absence_world_mod()
    for row, (i, d, side, slot) in enumerate(sort_tuples):
        for arm, actions in (("compose", c_act), ("covered", v_act)):
            if slot < 3:
                expert = rw.expert_actions(d, side, slot)
            else:
                two = arm == "covered" and _is_covered_both_missing(i, d, side)
                expert = aw.expert_actions(d, side, 2 if two else 1)
            if not np.array_equal(actions[row, c_val[row]], expert):
                raise ValueError(f"{arm}: nonexpert action sequence at row {row}")

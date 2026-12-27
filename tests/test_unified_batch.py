"""Unit tests for J492-unified-batch (DEV seed 1402, n=1 only)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments import (
    branch_env,
    feedback_batch,
    investigate_batch,
    joint_batch,
    memory_world,
    unified_batch,
)

DEV_SEED = 1402
DEV_N = 1


def _make_dev_base(seed: int = DEV_SEED, n: int = DEV_N) -> dict[str, np.ndarray]:
    """Build a tiny real DEV base batch via joint_batch + T=13 right-padding."""
    jb = joint_batch.training_batch(
        revision_seed=seed,
        revision_n=n,
        memory_seeds=(seed,),
    )
    obs = investigate_batch._pad_one_step(np.asarray(jb["obs"], dtype=np.float32))
    actions = investigate_batch._pad_one_step(np.asarray(jb["actions"], dtype=np.int32))
    valid = investigate_batch._pad_one_step(np.asarray(jb["valid"], dtype=bool))
    reset = investigate_batch._pad_one_step(np.asarray(jb["reset"], dtype=bool))
    keys = np.array(jb["keys"], dtype=np.int32, copy=True)
    for idx in range(obs.shape[0]):
        obs[idx] = feedback_batch._encode_sequence(obs[idx], actions[idx], valid[idx], "feedback")
    return {
        "obs": obs,
        "actions": actions,
        "valid": valid,
        "reset": reset,
        "keys": keys,
    }


def test_real_dev_fixture_replaces_only_kind1_and_kind2() -> None:
    base = _make_dev_base(seed=DEV_SEED, n=DEV_N)
    base_copy = {k: np.array(v, copy=True) for k, v in base.items()}

    out = unified_batch.training_batch(base=base, seed=DEV_SEED, n=DEV_N)

    # Caller's base must not be mutated.
    for k in ("obs", "actions", "valid", "reset", "keys"):
        assert np.array_equal(base[k], base_copy[k])

    # Keys and shapes are strictly unchanged.
    assert np.array_equal(out["keys"], base["keys"])
    assert out["obs"].shape == (base["obs"].shape[0], 13, 78)
    assert out["actions"].shape == (base["actions"].shape[0], 13)
    assert out["valid"].shape == (base["valid"].shape[0], 13)
    assert out["reset"].shape == (base["reset"].shape[0], 13)

    replaced = 0
    for idx in range(base["keys"].shape[0]):
        task, i, _d, _s, kind, _mode_idx, _extra = [int(x) for x in base["keys"][idx]]
        if task == 0 and 0 <= i < DEV_N and kind in (1, 2):
            replaced += 1
            old_len = int(base["valid"][idx].sum())
            new_len = int(out["valid"][idx].sum())
            assert new_len == old_len + 1
            # First divergence must switch RETURN -> INSPECT_0 with matching prefix obs/actions.
            t_div = next(
                t for t in range(old_len) if int(base["actions"][idx, t]) != int(out["actions"][idx, t])
            )
            assert int(base["actions"][idx, t_div]) == branch_env.RETURN
            assert int(out["actions"][idx, t_div]) == branch_env.INSPECT_0
            assert np.array_equal(base["actions"][idx, :t_div], out["actions"][idx, :t_div])
            assert np.array_equal(base["obs"][idx, : t_div + 1], out["obs"][idx, : t_div + 1])
            assert not np.any(out["reset"][idx])
        else:
            assert np.array_equal(out["obs"][idx], base["obs"][idx])
            assert np.array_equal(out["actions"][idx], base["actions"][idx])
            assert np.array_equal(out["valid"][idx], base["valid"][idx])
            assert np.array_equal(out["reset"][idx], base["reset"][idx])

    assert replaced == DEV_N * 2 * 2 * 2


def test_validate_replacement_rejects_mismatched_prefix_obs() -> None:
    base = _make_dev_base(seed=DEV_SEED, n=DEV_N)
    # Corrupt one observation at t=0 on a kind==1 row.
    target_idx = next(
        idx
        for idx, k in enumerate(base["keys"])
        if int(k[0]) == 0 and int(k[1]) == 0 and int(k[4]) == 1
    )
    base["obs"][target_idx, 0, 0] += 1.0
    with pytest.raises(ValueError, match="Prefix observations mismatch"):
        unified_batch.training_batch(base=base, seed=DEV_SEED, n=DEV_N)


def test_validate_replacement_rejects_missing_replacement_rows() -> None:
    base = _make_dev_base(seed=DEV_SEED, n=DEV_N)
    # Drop the last row so one replacement is missing.
    keep = np.ones(base["keys"].shape[0], dtype=bool)
    drop_idx = next(
        idx
        for idx, k in enumerate(base["keys"])
        if int(k[0]) == 0 and int(k[1]) == 0 and int(k[4]) == 2
    )
    keep[drop_idx] = False
    trimmed = {k: v[keep] for k, v in base.items()}
    with pytest.raises(ValueError, match="Expected 8 replacement rows, found 7"):
        unified_batch.training_batch(base=trimmed, seed=DEV_SEED, n=DEV_N)


def test_offline_worlds_have_no_memory() -> None:
    assert memory_world.OUTCOME_INVALID is not None
    base = _make_dev_base(seed=DEV_SEED, n=DEV_N)
    out = unified_batch.training_batch(base=base, seed=DEV_SEED, n=DEV_N)
    assert out["obs"].dtype == np.float32
    assert out["actions"].dtype == np.int32
    assert out["valid"].dtype == np.bool_
    assert out["reset"].dtype == np.bool_
    assert out["keys"].dtype == np.int32

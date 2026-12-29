"""Focused CPU tests for J729-alias-live (experiments.alias_dual)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import alias_dual, alias_inputs, feedback_batch
from experiments.branch_env import VEC_DIM


def _unit_projected(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    arr = rng.standard_normal(
        (alias_inputs.NUM_PAIRS, 2, 2, alias_inputs.PROJ_DIM)
    ).astype(np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return (arr / norms).astype(np.float32)


def test_load_projected_validates_shape_and_dtype(tmp_path: Path) -> None:
    good = _unit_projected(1)
    good_path = tmp_path / "good.npy"
    np.save(good_path, good, allow_pickle=False)
    loaded = alias_dual.load_projected(good_path)
    assert loaded.shape == (16, 2, 2, 32)
    assert loaded.dtype == np.float32

    bad_shape_path = tmp_path / "bad_shape.npy"
    np.save(bad_shape_path, good[:, :, :, :16], allow_pickle=False)
    with pytest.raises(ValueError, match="shape"):
        alias_dual.load_projected(bad_shape_path)

    bad_norm_path = tmp_path / "bad_norm.npy"
    np.save(bad_norm_path, good * 2.0, allow_pickle=False)
    with pytest.raises(ValueError, match="unit length"):
        alias_dual.load_projected(bad_norm_path)


def test_zero_predictive_columns_preserves_prefix_and_other_keys() -> None:
    rng = np.random.default_rng(7)
    rm = rng.standard_normal((7, 66)).astype(np.float32)
    other = np.ones((4,), dtype=np.float32)
    bundle = {"read_map": rm.copy(), "h0": other}

    zeroed = alias_dual.zero_predictive_columns(bundle)
    assert np.array_equal(zeroed["read_map"][:, :33], rm[:, :33])
    assert np.all(zeroed["read_map"][:, 33:] == 0.0)
    assert np.array_equal(bundle["read_map"], rm)  # input not mutated
    assert zeroed["h0"] is other

    with pytest.raises(ValueError, match="columns"):
        alias_dual.zero_predictive_columns({"read_map": rm[:, :33]})


def test_run_eval_causal_loop_schema_and_late_mask(tmp_path: Path) -> None:
    projected = _unit_projected(2)
    params = {"h0": jnp.zeros((4,), dtype=jnp.float32)}
    observed_goal_norms: dict[str, list[float]] = {"early": [], "late": []}

    def dummy_step(p, obs, state):
        del p
        # Record norm of goal slice seen by policy in first call per tick.
        return SimpleNamespace(
            state=state + 1.0,
            action=jnp.asarray(0, dtype=jnp.int32),
        )

    def recording_encode(obs, prev_action, arm):
        return feedback_batch.encode(obs, prev_action, arm)

    def make_spy_step(timing: str):
        def _step(p, obs, state):
            observed_goal_norms[timing].append(
                float(jnp.linalg.norm(obs[VEC_DIM : 2 * VEC_DIM]))
            )
            return dummy_step(p, obs, state)

        return _step

    expected_keys = {
        "policy",
        "seed",
        "delay",
        "order",
        "goal",
        "mode",
        "variant",
        "actions",
        "outcomes",
        "invalid",
        "reads",
        "scans",
        "at_goal",
        "success",
        "unsupported_answer",
        "terminal_match",
        "terminated_by",
        "error_reason",
        "condition",
        "goal_timing",
        "model",
        "digest",
    }

    for timing in ("early", "late"):
        out_dir = tmp_path / f"out_{timing}"
        count = alias_dual.run_eval(
            params,
            make_spy_step(timing),
            projected,
            model="single",
            policy_name="rotated_2902",
            out_dir=out_dir,
            seeds=(alias_inputs.SEED_BASE,),
            conditions=("exact", "alias", "swapped"),
            goal_timings=(timing,),
            delays=(1,),
            orders=(0,),
            goals=(0,),
            base_encode=recording_encode,
        )
        assert count == 3
        rows = [
            json.loads(line)
            for line in (out_dir / "rows.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        assert len(rows) == 3
        for row in rows:
            assert set(row.keys()) == expected_keys
            assert row["model"] == "single"
            assert row["goal_timing"] == timing
            assert row["mode"] == "offline_complete"
            assert isinstance(row["at_goal"], bool)
            assert isinstance(row["digest"], str) and len(row["digest"]) == 64

    # In early timing the policy sees the goal on tick 0; in late timing tick 0 is masked.
    assert observed_goal_norms["early"][0] > 0.0
    assert observed_goal_norms["late"][0] == 0.0


def test_default_grid_size_is_768() -> None:
    total = (
        len(alias_dual.SEEDS)
        * len(alias_dual.CONDITIONS)
        * len(alias_dual.GOAL_TIMINGS)
        * len(alias_dual.DELAYS)
        * len(alias_dual.ORDERS)
        * len(alias_dual.GOALS)
    )
    assert total == 768

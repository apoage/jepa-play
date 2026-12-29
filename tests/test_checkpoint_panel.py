"""Tests for J701-one-checkpoint (experiments/checkpoint_panel.py)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import checkpoint_panel as cp
from jepa_play import recurrent


def _mock_bundle(state_width: int) -> dict[str, Any]:
    return {
        "h0": jnp.zeros((state_width,), dtype=jnp.float32),
        "nested": {
            "w": jnp.ones((4, 3), dtype=jnp.float32),
            "inert": jnp.zeros((2,), dtype=jnp.float32),
        },
        "read_map": jnp.zeros((6, 2), dtype=jnp.float32),
    }


def _make_mock_step(state_width: int):
    def step(params, obs, state):
        # Simple deterministic action selection based on state/obs shape only.
        assert state.shape[-1] == state_width
        logits = jnp.zeros((6,), dtype=jnp.float32).at[5].set(1.0)
        next_state = state + 0.0
        return recurrent.StepOutput(
            state=next_state,
            logits=logits,
            action=jnp.asarray(5, dtype=jnp.int32),
            margin=jnp.asarray(1.0, dtype=jnp.float32),
            segment_latent=jax.lax.stop_gradient(next_state),
        )

    return step


def test_digest_tracks_name_dtype_shape_and_value():
    a = {"h0": jnp.zeros((4,), dtype=jnp.float32), "nested": {"x": jnp.ones((2, 2), dtype=jnp.float32)}}
    b = {"h0": jnp.zeros((4,), dtype=jnp.float32), "nested": {"x": jnp.ones((2, 2), dtype=jnp.float32)}}
    assert cp.numeric_tree_digest(a) == cp.numeric_tree_digest(b)

    diff_val = {"h0": jnp.zeros((4,), dtype=jnp.float32), "nested": {"x": jnp.full((2, 2), 2.0, dtype=jnp.float32)}}
    assert cp.numeric_tree_digest(a) != cp.numeric_tree_digest(diff_val)

    diff_dtype = {"h0": jnp.zeros((4,), dtype=jnp.float32), "nested": {"x": jnp.ones((2, 2), dtype=jnp.int32)}}
    assert cp.numeric_tree_digest(a) != cp.numeric_tree_digest(diff_dtype)

    diff_shape = {"h0": jnp.zeros((4,), dtype=jnp.float32), "nested": {"x": jnp.ones((4,), dtype=jnp.float32)}}
    assert cp.numeric_tree_digest(a) != cp.numeric_tree_digest(diff_shape)

    diff_name = {"h0": jnp.zeros((4,), dtype=jnp.float32), "nested": {"y": jnp.ones((2, 2), dtype=jnp.float32)}}
    assert cp.numeric_tree_digest(a) != cp.numeric_tree_digest(diff_name)


def test_count_stored_entries_includes_nested_and_inert():
    bundle = _mock_bundle(71)
    # 71 (h0) + 12 (w) + 2 (inert) + 12 (read_map) = 97
    assert cp.count_stored_entries(bundle) == 97


def test_run_panel_non_32_state_same_frozen_identity(tmp_path: Path):
    state_width = 71
    bundle = _mock_bundle(state_width)
    step_fn = _make_mock_step(state_width)
    out_dir = tmp_path / "panel_out"

    summary = cp.run_panel(
        bundle,
        step_fn,
        model="compact",
        checkpoint_label="mock_compact_71",
        out_dir=out_dir,
        seeds=(11,),
        delays_j695=(1,),
        orders_j695=(0,),
        goals_j695=(0,),
        variants_j695=("early", "never"),
        modes_j695=("offline_complete",),
        delays_j691=(1,),
        orders_j691=(0,),
        goals_j691=(0, 1),
    )

    assert summary["experiment_id"] == cp.EXPERIMENT_ID
    assert summary["model"] == "compact"
    assert summary["checkpoint_label"] == "mock_compact_71"
    assert summary["digest_stable"] is True
    assert summary["digest_sha256"] == cp.numeric_tree_digest(bundle)
    assert summary["state_width"] == 71
    assert summary["state_width_expected"] == 71
    assert summary["active_params_expected"] == 36539
    assert summary["stored_entries"] == 97
    assert summary["promotion"] is False

    # J695 artifacts and matching digest
    j695_summary_path = out_dir / "j695_replay" / "summary.json"
    assert j695_summary_path.is_file()
    j695_summary = json.loads(j695_summary_path.read_text(encoding="utf-8"))
    assert j695_summary["checkpoint_sha256"] == summary["digest_sha256"]
    assert j695_summary["state_size"] == 71
    assert (out_dir / "j695_replay" / "replay.html").is_file()
    assert (out_dir / "j695_replay" / "episodes.jsonl").is_file()

    # J691 artifacts: all 6 JSONL files + scores.json
    j691_dir = out_dir / "j691_pulse"
    for fname in cp.goal_pulse.FILE_NAMES.values():
        assert (j691_dir / fname).is_file()
    assert (j691_dir / "scores.json").is_file()
    assert all(count == 2 for count in summary["j691"]["counts"].values())

    # panel_summary.json written
    assert (out_dir / "panel_summary.json").is_file()


def test_run_panel_refuses_overwrite(tmp_path: Path):
    out_dir = tmp_path / "existing"
    out_dir.mkdir()
    (out_dir / "keep.txt").write_text("x", encoding="utf-8")
    with pytest.raises(FileExistsError):
        cp.run_panel(
            _mock_bundle(71),
            _make_mock_step(71),
            model="compact",
            checkpoint_label="mock",
            out_dir=out_dir,
        )

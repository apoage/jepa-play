"""Unit tests for demos.timing_stream (J646-timing-stream)."""

from __future__ import annotations

import io
import json
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any, Mapping

import jax.numpy as jnp
import numpy as np
import pytest

from demos import timing_stream
from experiments import late_live
from experiments.branch_env import ABSTAIN, RETURN, SAVE


def _make_dummy_bundle(state_dim: int = 145) -> dict[str, Any]:
    return {"h0": jnp.zeros((state_dim,), dtype=jnp.float32)}


def _make_abstain_step(state_dim: int = 145):
    def step_fn(params: Mapping[str, Any], obs: Any, state: Any):
        del params, obs
        next_state = jnp.asarray(state, dtype=jnp.float32) + 1.0
        return SimpleNamespace(action=jnp.int32(ABSTAIN), state=next_state)

    return step_fn


def test_make_never_base_encode_masks_goal_on_copy() -> None:
    raw = np.arange(66, dtype=np.float32) + 1.0
    raw_before = raw.copy()

    def base_encode(obs: np.ndarray, prev_action: Any, arm: str) -> np.ndarray:
        del obs, prev_action, arm
        return raw

    masked_fn = timing_stream.make_never_base_encode(base_encode=base_encode)
    out = masked_fn(np.zeros((1,), dtype=np.float32), None, "feedback")

    # Original buffer must not be mutated
    assert np.array_equal(raw, raw_before)
    assert out.dtype == np.float32
    assert np.all(out[late_live.GOAL_START : late_live.GOAL_END] == 0.0)
    assert np.array_equal(out[: late_live.GOAL_START], raw[: late_live.GOAL_START])
    assert np.array_equal(out[late_live.GOAL_END :], raw[late_live.GOAL_END :])


def test_run_timing_sample_writes_late_never_and_index(tmp_path: Path) -> None:
    out_dir = tmp_path / "timing_out"
    stdout = io.StringIO()
    result = timing_stream.run_timing_sample(
        _make_dummy_bundle(),
        out_dir=out_dir,
        step_fn=_make_abstain_step(),
        stdout=stdout,
    )

    for variant in ("late", "never"):
        sample_json = out_dir / variant / "sample.json"
        sample_html = out_dir / variant / "sample.html"
        assert sample_json.is_file()
        assert sample_html.is_file()
        payload = json.loads(sample_json.read_text(encoding="utf-8"))
        cov = payload["coverage"]
        assert cov["expected"] == len(payload["ordered_actions"])
        assert cov["rendered"] == len(payload["ordered_tiles"])
        assert cov["exact_order_match"] is True
        assert cov["complete"] is True
        assert len(payload["episodes"]) == 7

    index_path = out_dir / "index.html"
    assert index_path.is_file()
    index_html = index_path.read_text(encoding="utf-8")
    assert "late/sample.html" in index_html
    assert "never/sample.html" in index_html
    assert "late/sample.json" in index_html
    assert "never/sample.json" in index_html
    assert "Retention check only" in index_html
    assert "No teacher" in index_html
    assert result["coverage"]["late"]["complete"] is True
    assert result["coverage"]["never"]["complete"] is True


def test_refuses_non_empty_output_dir(tmp_path: Path) -> None:
    out_dir = tmp_path / "nonempty"
    out_dir.mkdir()
    (out_dir / "existing.txt").write_text("keep", encoding="utf-8")

    with pytest.raises(FileExistsError):
        timing_stream.run_timing_sample(
            _make_dummy_bundle(),
            out_dir=out_dir,
            step_fn=_make_abstain_step(),
        )


def test_blocked_renderer_does_not_block_text_and_preserves_order(tmp_path: Path) -> None:
    """Text stdout must be emitted before a blocked renderer finishes."""
    release_render = threading.Event()
    render_started = threading.Event()
    render_calls = 0

    def blocked_render(vec: np.ndarray) -> np.ndarray:
        nonlocal render_calls
        render_calls += 1
        render_started.set()
        release_render.wait(timeout=5.0)
        val = int(abs(float(vec[0])) * 10) % 255
        return np.full((4, 4, 3), val, dtype=np.uint8)

    class _SignalingBuffer(io.StringIO):
        def write(self, s: str) -> int:
            n = super().write(s)
            if "offline_complete[0]:" in s:
                # Text was emitted while renderer is still blocked or before release
                release_render.set()
            return n

    stdout = _SignalingBuffer()
    step_seq = [SAVE, RETURN, ABSTAIN]

    def seq_step(params: Mapping[str, Any], obs: Any, state: Any):
        del params, obs
        idx = int(float(state[0]))
        act = step_seq[min(idx, len(step_seq) - 1)]
        next_state = jnp.asarray(state, dtype=jnp.float32) + 1.0
        return SimpleNamespace(action=jnp.int32(act), state=next_state)

    out_dir = tmp_path / "blocked_out"
    result = timing_stream.run_timing_sample(
        _make_dummy_bundle(),
        out_dir=out_dir,
        modes=("offline_complete",),
        step_fn=seq_step,
        render_fn=blocked_render,
        write_html=False,
        stdout=stdout,
    )

    assert render_started.is_set()
    assert render_calls > 0
    text_out = stdout.getvalue()
    assert "offline_complete[0]: SAVE" in text_out

    for variant in ("late", "never"):
        payload = result[variant]
        expected_ids = [
            (e["query_id"], e["segment_index"]) for e in payload["ordered_actions"]
        ]
        rendered_ids = [
            (t["query_id"], t["segment_index"]) for t in payload["ordered_tiles"]
        ]
        assert expected_ids == rendered_ids
        assert payload["coverage"]["exact_order_match"] is True
        assert payload["coverage"]["complete"] is True

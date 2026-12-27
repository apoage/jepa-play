"""Tests for demos.joint_goal_stream (J627)."""

from __future__ import annotations

import io
import json
from pathlib import Path
import threading
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from demos import joint_goal_stream as jgs
from experiments.branch_env import ABSTAIN, VEC_DIM
from experiments.memory_world import MODES


def _mock_bundle(state_dim: int = 144) -> dict[str, jnp.ndarray]:
    return {"h0": jnp.zeros((state_dim,), dtype=jnp.float32)}


def _abstain_step_fn(params, obs, state):
    next_state = state + 0.1 + jnp.mean(obs) * 0.01
    return SimpleNamespace(action=jnp.int32(ABSTAIN), state=next_state)


@pytest.mark.parametrize("family,state_dim", [("live", 144), ("visibility", 145)])
def test_run_sample_both_families_full_coverage(
    tmp_path: Path, family: str, state_dim: int
) -> None:
    out_dir = tmp_path / f"sample_{family}"
    stdout = io.StringIO()
    seen_dims: list[int] = []
    seen_goal_norms: list[float] = []

    def step_fn(params, obs, state):
        seen_goal_norms.append(float(jnp.linalg.norm(obs[VEC_DIM : 2 * VEC_DIM])))
        return _abstain_step_fn(params, obs, state)

    def render_fn(latent: np.ndarray) -> np.ndarray:
        seen_dims.append(int(latent.shape[0]))
        val = int(np.clip(np.mean(latent) * 100.0 + 128.0, 0, 255))
        return np.full((8, 8, 3), val, dtype=np.uint8)

    payload = jgs.run_sample(
        _mock_bundle(state_dim),
        out_dir=out_dir,
        family=family,
        step_fn=step_fn,
        render_fn=render_fn,
        stdout=stdout,
    )

    sample_file = out_dir / "sample.json"
    html_file = out_dir / "sample.html"
    assert sample_file.is_file()
    assert html_file.is_file()

    loaded = json.loads(sample_file.read_text(encoding="utf-8"))
    assert loaded["experiment_id"] == "J627-joint-stream"
    assert loaded["family"] == family
    assert loaded["arm"] == "normal"
    assert loaded["policy"] == "rotated_2902"
    assert loaded["seed"] == 625000
    assert loaded["delay"] == 1
    assert loaded["order"] == 0
    assert loaded["goal"] == 0
    assert loaded["state_dim"] == state_dim
    assert loaded["modes"] == list(MODES)
    assert len(loaded["episodes"]) == 7

    # Fresh late encoder zeroes the goal slice at t=0 for every episode.
    assert seen_goal_norms == [0.0] * 7
    assert seen_dims == [state_dim] * 7

    assert loaded["coverage"] == {
        "expected": 7,
        "rendered": 7,
        "exact_order_match": True,
        "complete": True,
    }
    assert len(loaded["ordered_actions"]) == 7
    assert len(loaded["ordered_tiles"]) == 7
    assert [
        (a["query_id"], a["segment_index"]) for a in loaded["ordered_actions"]
    ] == [(t["query_id"], t["segment_index"]) for t in loaded["ordered_tiles"]]

    lines = [ln for ln in stdout.getvalue().splitlines() if ln.strip()]
    assert len(lines) == 7
    for mode, line in zip(MODES, lines):
        assert line == f"{mode}[0]: ABSTAIN"

    html_text = html_file.read_text(encoding="utf-8")
    assert "data:image/png;base64," in html_text
    assert "No language claim" in html_text
    assert payload["coverage"]["complete"] is True


def test_blocked_renderer_does_not_block_text(tmp_path: Path) -> None:
    out_dir = tmp_path / "blocked_out"
    stdout = io.StringIO()
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    errors: list[BaseException] = []

    def blocked_render_fn(latent: np.ndarray) -> np.ndarray:
        started.set()
        release.wait(timeout=5.0)
        return np.zeros((8, 8, 3), dtype=np.uint8)

    def runner() -> None:
        try:
            jgs.run_sample(
                _mock_bundle(145),
                out_dir=out_dir,
                family="visibility",
                modes=("offline_complete", "clean"),
                step_fn=_abstain_step_fn,
                render_fn=blocked_render_fn,
                stdout=stdout,
            )
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)
        finally:
            finished.set()

    thread = threading.Thread(target=runner, daemon=True)
    thread.start()

    assert started.wait(timeout=2.0), "renderer worker never started"
    lines: list[str] = []
    for _ in range(100):
        lines = [ln for ln in stdout.getvalue().splitlines() if ln.strip()]
        if len(lines) == 2:
            break
        threading.Event().wait(0.01)

    assert len(lines) == 2, f"expected 2 action labels while blocked, got {lines!r}"
    assert not finished.is_set(), "run_sample should still be waiting in drain()"

    release.set()
    assert finished.wait(timeout=2.0), "run_sample did not finish after releasing renderer"
    thread.join(timeout=2.0)

    assert not errors
    loaded = json.loads((out_dir / "sample.json").read_text(encoding="utf-8"))
    assert loaded["coverage"] == {
        "expected": 2,
        "rendered": 2,
        "exact_order_match": True,
        "complete": True,
    }


def test_refuses_overwrite_nonempty_dir(tmp_path: Path) -> None:
    out_dir = tmp_path / "existing"
    out_dir.mkdir()
    (out_dir / "keep.txt").write_text("x", encoding="utf-8")

    with pytest.raises(FileExistsError):
        jgs.run_sample(
            _mock_bundle(144),
            out_dir=out_dir,
            step_fn=_abstain_step_fn,
            render_fn=lambda _: np.zeros((8, 8, 3), dtype=np.uint8),
            stdout=io.StringIO(),
        )

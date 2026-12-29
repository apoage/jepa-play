"""CPU fixture tests for demos.inspect_trace (J783)."""
from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import pytest

from demos import inspect_trace
from experiments import inspect_core as model
from experiments import inspect_world as world


def _dummy_params() -> dict[str, np.ndarray]:
    import jax

    params = model.init_params(jax.random.PRNGKey(0), width=model.WIDTH)
    return {k: np.asarray(v, dtype=np.float32) for k, v in params.items()}


def _fixed_action_params(sequence: list[int]) -> dict[str, np.ndarray]:
    """Return a fake step wrapper target via monkeypatch in tests."""
    return _dummy_params()


def test_select_episode_returns_single_row():
    ep = inspect_trace.select_episode(seed=11, gap=4, lead=2, a=1, b=-1)
    assert ep["seed"].shape == (1,)
    assert int(ep["seed"][0]) == 11
    assert int(ep["gap"][0]) == 4
    assert int(ep["lead"][0]) == 2
    assert int(ep["a"][0]) == 1
    assert int(ep["b"][0]) == -1


def test_select_episode_invalid_raises():
    with pytest.raises(ValueError, match="Expected exactly 1 row"):
        inspect_trace.select_episode(seed=11, gap=4, lead=99, a=1, b=-1)


def test_load_policy_params_only_p_prefix(tmp_path: Path):
    ckpt = tmp_path / "ckpt.npz"
    np.savez(
        ckpt,
        p_policy_w=np.zeros((model.WIDTH, model.NUM_ACTIONS), dtype=np.float32),
        t_policy_w=np.ones((model.WIDTH, model.NUM_ACTIONS), dtype=np.float32),
        losses=np.zeros((2,), dtype=np.float32),
    )
    loaded = inspect_trace.load_policy_params(ckpt)
    assert list(loaded.keys()) == ["policy_w"]


def test_replay_flushes_text_before_blocked_renderer_finishes(monkeypatch):
    ep = inspect_trace.select_episode(seed=11, gap=4, lead=2, a=1, b=-1)
    params = _dummy_params()

    seq = iter([world.ADVANCE, world.SAME])
    monkeypatch.setattr(
        model,
        "step",
        lambda p, h, obs, prev: (
            np.full((1, model.WIDTH), 0.25, dtype=np.float32),
            np.eye(1, model.NUM_ACTIONS, next(seq), dtype=np.float32),
        ),
    )

    events: list[tuple[str, float]] = []
    release_renderer = threading.Event()
    started_renderer = threading.Event()

    def slow_renderer(latent: np.ndarray) -> np.ndarray:
        started_renderer.set()
        release_renderer.wait(timeout=2.0)
        events.append(("render", time.monotonic()))
        return np.zeros((16, 16, 3), dtype=np.uint8)

    def emit(line: str) -> None:
        events.append(("emit", time.monotonic()))
        # Renderer is blocked, yet text lines are still flushed immediately.
        assert not any(kind == "render" for kind, _ in events)
        if len([k for k, _ in events if k == "emit"]) == 2:
            release_renderer.set()

    result = inspect_trace.replay(params, ep, emit, renderer=slow_renderer)
    assert started_renderer.is_set()
    assert result["actions"] == [world.ADVANCE, world.SAME]
    assert result["outcome"] == "premature"
    assert result["premature"] is True
    assert result["correct"] is False
    assert [(t.query_id, t.segment_index) for t in result["tiles"]] == [(0, 0), (0, 1)]
    assert [k for k, _ in events][:2] == ["emit", "emit"]
    assert [k for k, _ in events][2:] == ["render", "render"]


@pytest.mark.parametrize(
    "actions,expected_outcome",
    [
        ([world.SAME], "premature"),
        (
            [
                world.INSPECT,
                world.INSPECT,
                world.INSPECT,
            ],
            "over_budget",
        ),
        (
            # lead=0, gap=1 -> p1=0, p2=2; a=1, b=1 -> SAME is correct, DIFFERENT is wrong
            [
                world.INSPECT,
                world.ADVANCE,
                world.ADVANCE,
                world.INSPECT,
                world.DIFFERENT,
            ],
            "wrong",
        ),
    ],
)
def test_failure_paths_preserved(monkeypatch, actions: list[int], expected_outcome: str):
    ep = inspect_trace.select_episode(seed=11, gap=1, lead=0, a=1, b=1)
    params = _dummy_params()
    it = iter(actions)

    monkeypatch.setattr(
        model,
        "step",
        lambda p, h, obs, prev: (
            np.zeros((1, model.WIDTH), dtype=np.float32),
            np.eye(1, model.NUM_ACTIONS, next(it), dtype=np.float32),
        ),
    )

    lines: list[str] = []
    result = inspect_trace.replay(params, ep, lines.append)
    assert result["actions"] == actions
    assert result["outcome"] == expected_outcome
    assert result["correct"] is False
    assert len(result["tiles"]) == len(actions)
    for line in lines:
        assert "correct" not in line.lower()
        assert "premature" not in line.lower()
        assert "over_budget" not in line.lower()
        assert "relevant" not in line.lower()
        assert "future" not in line.lower()


def test_cli_writes_offline_html(tmp_path: Path):
    ckpt = tmp_path / "ckpt.npz"
    out = tmp_path / "trace.html"
    params = _dummy_params()
    np.savez(ckpt, **{f"p_{k}": v for k, v in params.items()})

    rc = inspect_trace.main(
        [
            str(ckpt),
            str(out),
            "--seed",
            "11",
            "--gap",
            "4",
            "--lead",
            "2",
            "--a",
            "1",
            "--b",
            "-1",
        ]
    )
    assert rc == 0
    html_text = out.read_text(encoding="utf-8")
    assert "One episode only" in html_text
    assert "Action sequence:" in html_text
    assert 'data-segment="0"' in html_text
    assert "Terminal outcome:" in html_text

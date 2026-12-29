"""Tests for demos.flagship using injected CPU mocks (no real checkpoint)."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from demos import flagship
from jepa_play import recurrent


def _mock_params() -> dict[str, jnp.ndarray]:
    return {"h0": jnp.zeros((recurrent.STATE_DIM,), dtype=jnp.float32)}


def _mock_step_abstain(params, obs, state):
    """Immediately emit ABSTAIN (action 5) with a deterministic segment_latent."""
    del params
    seed_val = float(np.asarray(obs)[0])
    latent = jnp.full((recurrent.STATE_DIM,), seed_val, dtype=jnp.float32)
    return SimpleNamespace(
        state=state,
        action=jnp.asarray(5, dtype=jnp.int32),
        segment_latent=latent,
    )


def _mock_render(latent: np.ndarray) -> np.ndarray:
    val = int(np.clip(np.round(abs(float(np.asarray(latent)[0])) * 100.0), 0, 255))
    return np.full((16, 16, 3), val, dtype=np.uint8)


def test_verify_sha256_rejects_bad_digest(tmp_path: Path) -> None:
    bad = tmp_path / "bad.npz"
    np.savez(bad, dummy=np.zeros((1,), dtype=np.float32))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        flagship.load_checkpoint(bad)


def test_verify_sha256_accepts_matching_digest(tmp_path: Path) -> None:
    p = tmp_path / "sample.bin"
    payload = b"knot-flagship-test"
    p.write_bytes(payload)
    expected = hashlib.sha256(payload).hexdigest()
    assert flagship.verify_sha256(p, expected=expected) == expected


def test_run_demo_one_ordered_tile_per_action_and_html(tmp_path: Path) -> None:
    buf = io.StringIO()
    result = flagship.run_demo(
        _mock_params(),
        step_fn=_mock_step_abstain,
        render_fn=_mock_render,
        stdout=buf,
    )
    assert result["modes"] == list(flagship.MODES)
    assert result["total_actions"] == 6
    assert result["total_tiles"] == 6

    lines = [line for line in buf.getvalue().splitlines() if line.strip()]
    assert len(lines) == result["total_actions"]
    for idx, line in enumerate(lines):
        assert f"ep={idx} mode={flagship.MODES[idx]} step=0 action=ABSTAIN" == line

    for ep_idx, ep in enumerate(result["episodes"]):
        assert len(ep["tiles"]) == len(ep["row"]["actions"])
        for step_idx, tile in enumerate(ep["tiles"]):
            assert (tile.query_id, tile.segment_index) == (ep_idx, step_idx)
            assert tile.rgb is not None and tile.rgb.shape == (16, 16, 3)

    html_text = flagship.render_html(result)
    assert "data:image/png;base64," in html_text
    assert "http://" not in html_text and "https://" not in html_text
    for mode in flagship.MODES:
        assert mode in html_text
    assert "reads:" in html_text
    assert "ABSTAIN" in html_text

    out = tmp_path / "report.html"
    flagship.write_html(out, html_text)
    assert out.exists()
    with pytest.raises(FileExistsError):
        flagship.write_html(out, html_text)


def test_run_demo_does_not_block_stdout_on_slow_renderer() -> None:
    gate = threading.Event()
    stdout_time: list[float] = []
    render_started = threading.Event()

    class _TrackingIO(io.StringIO):
        def write(self, s: str) -> int:
            if not stdout_time:
                stdout_time.append(time.monotonic())
            return super().write(s)

    def _blocked_render(latent: np.ndarray) -> np.ndarray:
        render_started.set()
        gate.wait(timeout=2.0)
        return _mock_render(latent)

    buf = _TrackingIO()
    done = threading.Event()
    holder: dict[str, object] = {}

    def _runner() -> None:
        holder["result"] = flagship.run_demo(
            _mock_params(),
            modes=("clean",),
            step_fn=_mock_step_abstain,
            render_fn=_blocked_render,
            stdout=buf,
        )
        done.set()

    thread = threading.Thread(target=_runner)
    t0 = time.monotonic()
    thread.start()
    assert render_started.wait(timeout=1.0)
    # stdout must have received the text label while the renderer is still blocked
    deadline = time.monotonic() + 1.0
    while not stdout_time and time.monotonic() < deadline:
        time.sleep(0.01)
    assert stdout_time, "stdout label was blocked on renderer"
    assert (stdout_time[0] - t0) < 0.5
    assert not done.is_set(), "run_demo drained before gate released"
    gate.set()
    thread.join(timeout=2.0)
    assert done.is_set()
    assert holder["result"]["total_tiles"] == 1


def test_action_labels_match_executed_operations() -> None:
    from experiments import branch_env
    from jepa_play import read_action

    ids = (branch_env.SAVE, branch_env.INSPECT_0, branch_env.INSPECT_1,
           branch_env.RETURN, branch_env.ANSWER, branch_env.ABSTAIN, read_action.READ)
    assert ids == tuple(range(7))
    assert [flagship.action_label(i) for i in ids] == [
        "SAVE", "INSPECT_0", "INSPECT_1", "RETURN", "ANSWER", "ABSTAIN", "READ"
    ]
    assert flagship.action_label(7) == "ACTION_7"

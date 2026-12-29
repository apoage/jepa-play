"""CPU fixture tests for demos.bookmark (J761)."""
from __future__ import annotations

import threading
import time
from pathlib import Path

import jax
import numpy as np
import pytest

from demos import bookmark
from experiments import return_actions, return_core, return_policy


def _fixture_core_and_head(seed: int = 0) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]:
    key = jax.random.PRNGKey(seed)
    params_jax = return_core._init_params(key, width=38)
    params = {k: np.asarray(v, dtype=np.float32) for k, v in params_jax.items()}
    target = {k: np.asarray(v, dtype=np.float32) for k, v in params_jax.items()}
    weights = np.zeros((33,), dtype=np.float32)
    weights[0] = 1.0
    weights[-1] = 0.05
    return params, target, weights


def test_render_decision_preserves_identity_and_uses_product_vector() -> None:
    params, target, weights = _fixture_core_and_head()
    data = return_actions.build([11], [1], overwrite=False)
    seen_latents: list[np.ndarray] = []

    def capture_render(latent: np.ndarray) -> np.ndarray:
        seen_latents.append(np.array(latent, dtype=np.float32, copy=True))
        return np.full((16, 16, 3), 128, dtype=np.uint8)

    result = bookmark.render_decision(
        data,
        params,
        target,
        weights,
        seed=11,
        order=0,
        delay=1,
        slot=0,
        query=1,
        overwrite=False,
        render_fn=capture_render,
    )

    assert len(seen_latents) == 1
    np.testing.assert_allclose(seen_latents[0], result["product"], rtol=0, atol=1e-6)
    assert result["tile"].query_id == result["segment"].query_id == 1
    assert result["tile"].segment_index == result["segment"].segment_index == 0
    assert result["action"] in (return_policy.RETURN_ACTION, return_policy.ABSTAIN_ACTION)
    assert result["history_actions"]


def test_text_emitted_while_renderer_blocked() -> None:
    params, target, weights = _fixture_core_and_head()
    data = return_actions.build([11], [1], overwrite=False)
    render_started = threading.Event()
    release_render = threading.Event()
    text_timestamps: list[float] = []
    render_finished: list[float] = []

    def blocked_render(_latent: np.ndarray) -> np.ndarray:
        render_started.set()
        release_render.wait(timeout=2.0)
        render_finished.append(time.monotonic())
        return np.zeros((16, 16, 3), dtype=np.uint8)

    def on_text(segment) -> None:
        text_timestamps.append(time.monotonic())
        assert segment.query_id == 0
        assert segment.segment_index == 0
        # Renderer must still be blocked when text arrives.
        assert not render_finished
        release_render.set()

    result = bookmark.render_decision(
        data,
        params,
        target,
        weights,
        seed=11,
        order=0,
        delay=1,
        slot=0,
        query=0,
        render_fn=blocked_render,
        on_text=on_text,
    )

    assert len(text_timestamps) == 1
    assert len(render_finished) == 1
    assert text_timestamps[0] <= render_finished[0]
    assert result["tile"].query_id == 0


def test_render_html_offline_and_sections() -> None:
    params, target, weights = _fixture_core_and_head()
    data = return_actions.build([11], [1], overwrite=False)
    result = bookmark.render_decision(
        data, params, target, weights, seed=11, order=0, delay=1, slot=0, query=2
    )
    page = bookmark.render_html(result)
    assert "http://" not in page
    assert "https://" not in page
    assert "Supplied Action History" in page
    assert "Learned Decision" in page
    assert "Simulator Outcome" in page
    assert "Asynchronous Latent Tile" in page
    assert "Limitations" in page
    assert result["tile"].digest in page


def test_cli_fixture_roundtrip(tmp_path: Path) -> None:
    params, target, weights = _fixture_core_and_head()
    core_path = tmp_path / "core.npz"
    head_path = tmp_path / "head.npz"
    out_path = tmp_path / "out.html"

    core_payload = {f"p_{k}": v for k, v in params.items()}
    core_payload.update({f"t_{k}": v for k, v in target.items()})
    np.savez(core_path, **core_payload)
    np.savez(head_path, weights=weights)

    rc = bookmark.main(
        [
            str(core_path),
            str(head_path),
            str(out_path),
            "--seed",
            "11",
            "--order",
            "0",
            "--delay",
            "1",
            "--slot",
            "0",
            "--query",
            "0",
        ]
    )
    assert rc == 0
    assert out_path.is_file()
    content = out_path.read_text(encoding="utf-8")
    assert "Bookmark Decision Inspector (J761)" in content
    assert "<svg" in content


def test_overwrite_rejects_slot_0() -> None:
    params, target, weights = _fixture_core_and_head()
    data = return_actions.build([11], [1], overwrite=True)
    with pytest.raises(ValueError, match="Expected exactly 1 row"):
        bookmark.render_decision(
            data,
            params,
            target,
            weights,
            seed=11,
            order=0,
            delay=1,
            slot=0,
            query=0,
            overwrite=True,
        )

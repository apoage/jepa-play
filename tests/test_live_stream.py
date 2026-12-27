"""DEV unit tests for experiments/live_stream.py (J512-live-stream)."""

from __future__ import annotations

import json
import time

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import branch_env, live_stream, memory_world
from jepa_play.expression import ExpressionStream, LatentVisualRenderer, tile_digest
from jepa_play.recurrent import StepOutput


def _make_world(seed: int = 1402):
    return memory_world.make_world(
        seed=seed, delay=1, order=0, goal=0, mode="clean"
    )


def _make_step_fn(actions: list[int], latents: list[np.ndarray]):
    idx = {"i": 0}

    def step_fn(params, obs, state):
        i = idx["i"]
        idx["i"] = i + 1
        act = actions[min(i, len(actions) - 1)]
        lat = jnp.asarray(latents[min(i, len(latents) - 1)], dtype=jnp.float32)
        logits = jnp.zeros((7,), dtype=jnp.float32).at[act].set(10.0)
        return StepOutput(
            state=lat,
            logits=logits,
            action=jnp.asarray(act, dtype=jnp.int32),
            margin=jnp.asarray(10.0, dtype=jnp.float32),
            segment_latent=lat,
        )

    return step_fn


def _make_latents(count: int, seed: int = 1402) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [
        rng.normal(0.0, 1.0, size=(live_stream.LATENT_DIM,)).astype(np.float32)
        for _ in range(count)
    ]


def test_episode_normal_json_safe_and_recomputed_digests():
    world = _make_world(seed=1402)
    actions = [int(branch_env.ANSWER)]
    latents = _make_latents(1, seed=1402)
    params = {"h0": jnp.zeros((live_stream.LATENT_DIM,), dtype=jnp.float32)}

    out = live_stream.episode(
        params,
        world,
        query_id=0,
        step_fn=_make_step_fn(actions, latents),
        blocked=False,
    )

    # Must be JSON-serializable.
    encoded = json.dumps(out)
    assert isinstance(encoded, str)

    assert out["query_id"] == 0
    assert out["actions"] == actions
    assert out["blocked_verified"] is None
    assert out["text_s"] >= 0.0
    assert out["drain_s"] >= 0.0
    assert len(out["segments"]) == 1

    seg = out["segments"][0]
    assert seg["query_id"] == 0
    assert seg["segment_index"] == 0
    assert seg["action"] == actions[0]
    assert seg["is_terminal"] is True
    assert seg["text"]

    renderer = LatentVisualRenderer(live_stream.LATENT_DIM, size=live_stream.TILE_SIZE)
    expected_rgb = renderer.render(latents[0])
    assert seg["digest"] == tile_digest(expected_rgb)
    assert seg["rgb_hex"] == expected_rgb.tobytes().hex()


def test_episode_blocked_probe_verifies_async_overlap():
    world = _make_world(seed=1402)
    # Multi-step trajectory so step 2 runs while render 1 is blocked.
    actions = [0, int(branch_env.ANSWER)]
    latents = _make_latents(2, seed=1403)
    params = {"h0": jnp.zeros((live_stream.LATENT_DIM,), dtype=jnp.float32)}

    out = live_stream.episode(
        params,
        world,
        query_id=3,
        step_fn=_make_step_fn(actions, latents),
        blocked=True,
        block_timeout_s=2.0,
    )

    assert out["query_id"] == 3
    assert out["actions"] == actions
    assert out["blocked_verified"] is True
    assert len(out["segments"]) == len(actions)
    for i, seg in enumerate(out["segments"]):
        assert seg["query_id"] == 3
        assert seg["segment_index"] == i


def test_episode_renderer_failure_surfaces_on_drain(monkeypatch):
    world = _make_world(seed=1402)
    actions = [int(branch_env.ANSWER)]
    latents = _make_latents(1, seed=1404)
    params = {"h0": jnp.zeros((live_stream.LATENT_DIM,), dtype=jnp.float32)}

    def boom(self, latent):
        time.sleep(0.01)
        raise RuntimeError("renderer boom")

    monkeypatch.setattr(LatentVisualRenderer, "render", boom)

    with pytest.raises(RuntimeError, match="renderer boom"):
        live_stream.episode(
            params,
            world,
            query_id=0,
            step_fn=_make_step_fn(actions, latents),
            blocked=False,
        )


def test_verify_and_build_segments_rejects_bad_digest():
    renderer = LatentVisualRenderer(live_stream.LATENT_DIM, size=live_stream.TILE_SIZE)
    lat = _make_latents(1, seed=1405)[0]
    tile_rgb = renderer.render(lat)

    class _Seg:
        query_id = 0
        segment_index = 0
        action = 4
        text = "op=ANSWER"
        outcome_name = "initial"
        budget_exhausted = False
        is_terminal = True

    class _Tile:
        query_id = 0
        segment_index = 0
        digest = "0000000000000000"
        rgb = tile_rgb

    class _Res:
        actions = (4,)
        segments = (_Seg(),)
        latents = (lat,)

    with pytest.raises(ValueError, match="Digest mismatch"):
        live_stream._verify_and_build_segments(0, _Res(), _Res.segments, [_Tile()], renderer)


def test_terminal_first_and_wrong_text(tmp_path, monkeypatch):
    from dataclasses import replace
    from experiments import stream_replay
    params = {"h0": jnp.zeros(32)}
    def run():
        return live_stream.episode(params, _make_world(), 0, blocked=True,
            step_fn=_make_step_fn([branch_env.ABSTAIN], _make_latents(1)))
    result = run()
    assert result["blocked_verified"]
    result["segments"][0]["text"] = "op=ANSWER"
    with pytest.raises(ValueError):
        stream_replay.verify(result, 0, [branch_env.ABSTAIN], True)
    original = live_stream._verify_and_build_segments
    def forged(q, trajectory, segments, *args):
        segments[0] = replace(segments[0], text="op=ANSWER")
        return original(q, trajectory, segments, *args)
    monkeypatch.setattr(live_stream, "_verify_and_build_segments", forged)
    with pytest.raises(ValueError):
        run()

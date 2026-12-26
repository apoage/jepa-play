"""Integration tests for experiments/control_expression.py (J274)."""

from __future__ import annotations

import threading
import time

import jax.numpy as jnp
import numpy as np
import pytest

from experiments.branch_clock import pack
from experiments.branch_env import (
    ABSTAIN,
    ANSWER,
    BranchEnv,
    DEV_SEED,
    MAX_OPS,
    STRATA,
    generate_dev_pairs,
)
from experiments.control_expression import ControlSegment, run_control_expression
from experiments.written_controller import build_params as build_j261_params
from jepa_play.expression import ExpressionStream, LatentVisualRenderer, tile_digest
from jepa_play.recurrent import STATE_DIM, init_params
from jepa_play.recurrent import step as recurrent_step

GLOROT_SEED = 1742
RENDER_SEED = 25


class _MinimalEnv:
    """Thin wrapper exposing reset/step only (no world or scoring attributes)."""

    def __init__(self, world, max_ops: int = MAX_OPS) -> None:
        self._inner = BranchEnv(world, max_ops=max_ops)

    def reset(self):
        return self._inner.reset()

    def step(self, action: int):
        return self._inner.step(action)


def _dev_worlds() -> list:
    """J257 DEV seed 1001, canonical first pair per stratum, complete and missing."""
    pairs_by_stratum = generate_dev_pairs(seed=DEV_SEED, pairs_per_stratum=2)
    worlds = []
    for stratum in STRATA:
        pair = pairs_by_stratum[stratum][0]
        worlds.append(pair.complete)
        worlds.append(pair.missing)
    return worlds


def _plain_replay(params, world, max_ops: int = MAX_OPS):
    """Reference replay calling jepa_play.recurrent.step with no rendering."""
    env = _MinimalEnv(world, max_ops=max_ops)
    obs = env.reset()
    state = params["h0"]
    actions: list[int] = []
    latents: list[np.ndarray] = []
    for _ in range(max_ops):
        packed = jnp.asarray(pack(obs), dtype=jnp.float32)
        out = recurrent_step(params, packed, state)
        action = int(out.action)
        latents.append(np.asarray(out.segment_latent, dtype=np.float32).copy())
        obs, _outcome, done = env.step(action)
        actions.append(action)
        if done:
            break
        state = out.state
    return tuple(actions), tuple(latents)


@pytest.mark.parametrize("fixture_name", ["j261_authored", "glorot_1742"])
def test_action_latent_and_tile_digest_parity(fixture_name: str) -> None:
    params = (
        build_j261_params()
        if fixture_name == "j261_authored"
        else init_params(GLOROT_SEED, kind="glorot")
    )
    worlds = _dev_worlds()
    renderer = LatentVisualRenderer(STATE_DIM, size=16, seed=RENDER_SEED)

    emitted: list[ControlSegment] = []
    expected_tiles: list[tuple[int, int, str]] = []
    text_times: list[float] = []
    saw_answer = False
    saw_abstain = False
    saw_timeout = False

    with ExpressionStream(renderer.render, keep_tiles=False) as stream:
        drain_start = time.perf_counter()
        for qid, world in enumerate(worlds):
            ref_actions, ref_latents = _plain_replay(params, world, max_ops=MAX_OPS)
            query_segments: list[ControlSegment] = []

            result = run_control_expression(
                params,
                qid,
                _MinimalEnv(world, max_ops=MAX_OPS),
                query_segments.append,
                stream,
                max_ops=MAX_OPS,
            )
            text_times.append(result.text_elapsed_s)

            # Action & latent identity vs plain step replay.
            assert result.actions == ref_actions
            assert len(result.latents) == len(ref_latents)
            for got, ref in zip(result.latents, ref_latents):
                assert np.array_equal(got, ref)

            # Segment IDs, monotonic zero-based indices, and terminal flags.
            assert len(query_segments) == len(result.actions)
            for idx, seg in enumerate(query_segments):
                assert seg.query_id == qid
                assert seg.segment_index == idx
                assert seg.action == result.actions[idx]
                assert seg.is_terminal == (idx == len(query_segments) - 1)
                if seg.action == ANSWER:
                    saw_answer = True
                if seg.action == ABSTAIN:
                    saw_abstain = True
                if seg.budget_exhausted:
                    saw_timeout = True
                    assert idx == len(query_segments) - 1
                    assert "budget_exhausted" in seg.text

                expected_rgb = renderer.render(ref_latents[idx])
                expected_tiles.append((qid, idx, tile_digest(expected_rgb)))

            emitted.extend(query_segments)

        tiles = stream.drain()
        total_drain_elapsed = time.perf_counter() - drain_start

    # Tile coverage, order, and exact digest parity vs synchronous projection.
    assert len(tiles) == len(emitted) == len(expected_tiles)
    for tile, (exp_qid, exp_idx, exp_digest) in zip(tiles, expected_tiles):
        assert tile.query_id == exp_qid
        assert tile.segment_index == exp_idx
        assert tile.digest == exp_digest

    if fixture_name == "j261_authored":
        assert saw_answer, "J261 DEV complete worlds should emit ANSWER"
        assert saw_abstain, "J261 DEV missing worlds should emit ABSTAIN"
        assert not saw_timeout
    else:
        assert total_drain_elapsed >= 0.0
        assert all(t >= 0.0 for t in text_times)


@pytest.mark.parametrize("env_cap,caller_cap", [(2, 2), (2, 16), (16, 2)])
def test_timeout_flags_budget_exhaustion_in_last_segment(env_cap, caller_cap) -> None:
    params = build_j261_params()
    world = _dev_worlds()[0]
    renderer = LatentVisualRenderer(STATE_DIM, size=16, seed=RENDER_SEED)
    segments: list[ControlSegment] = []

    with ExpressionStream(renderer.render, keep_tiles=False) as stream:
        result = run_control_expression(
            params,
            query_id=99,
            env=_MinimalEnv(world, max_ops=env_cap),
            on_segment=segments.append,
            expression_stream=stream,
            max_ops=caller_cap,
        )
        tiles = stream.drain()

    assert result.budget_exhausted is True
    assert len(segments) == 2
    assert segments[0].budget_exhausted is False
    assert segments[0].is_terminal is False
    assert segments[1].budget_exhausted is True
    assert segments[1].is_terminal is True
    assert "budget_exhausted" in segments[1].text
    assert len(tiles) == 2


def test_blocked_renderer_delivers_all_text_before_release() -> None:
    params = build_j261_params()
    world = _dev_worlds()[0]
    renderer = LatentVisualRenderer(STATE_DIM, size=16, seed=RENDER_SEED)

    warmup_done = threading.Event()
    entered_blocked = threading.Event()
    release_render = threading.Event()
    call_count = 0
    count_lock = threading.Lock()

    def gated_render(latent: np.ndarray) -> np.ndarray:
        nonlocal call_count
        with count_lock:
            call_count += 1
            idx = call_count
        if idx == 1:
            rgb = renderer.render(latent)
            warmup_done.set()
            return rgb
        entered_blocked.set()
        assert release_render.wait(timeout=5.0), "renderer release timed out"
        return renderer.render(latent)

    emitted: list[ControlSegment] = []
    stream = ExpressionStream(gated_render, keep_tiles=False)
    try:
        # Warmup item so worker thread is already active and past startup.
        stream.submit(query_id=-1, segment_index=0, latent=np.zeros(STATE_DIM, dtype=np.float32))
        assert warmup_done.wait(timeout=5.0)
        stream.submit(query_id=-1, segment_index=1, latent=np.zeros(STATE_DIM, dtype=np.float32))
        assert entered_blocked.wait(timeout=5.0)

        t0 = time.perf_counter()
        result = run_control_expression(
            params,
            query_id=0,
            env=_MinimalEnv(world, max_ops=MAX_OPS),
            on_segment=emitted.append,
            expression_stream=stream,
            max_ops=MAX_OPS,
        )
        t_text = time.perf_counter() - t0

        # All text segments including terminal arrived while renderer was blocked.
        assert entered_blocked.is_set()
        assert len(emitted) == len(result.actions)
        assert emitted[-1].is_terminal is True
        assert t_text >= 0.0

        # Now release renderer and verify all tiles drain cleanly.
        release_render.set()
        tiles = stream.drain()
        assert len(tiles) == 2 + len(emitted)
        assert tiles[-1].query_id == 0
        assert tiles[-1].segment_index == len(emitted) - 1
    finally:
        release_render.set()
        stream.close()


def test_callback_error_cleans_up_stream() -> None:
    params = build_j261_params()
    world = _dev_worlds()[0]
    renderer = LatentVisualRenderer(STATE_DIM, size=16, seed=RENDER_SEED)

    def failing_callback(_seg: ControlSegment) -> None:
        raise RuntimeError("boom")

    stream = ExpressionStream(renderer.render, keep_tiles=False)
    with pytest.raises(RuntimeError, match="boom"):
        try:
            run_control_expression(
                params,
                query_id=0,
                env=_MinimalEnv(world, max_ops=MAX_OPS),
                on_segment=failing_callback,
                expression_stream=stream,
                max_ops=MAX_OPS,
            )
        finally:
            stream.close()

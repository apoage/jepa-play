"""Unit tests for jepa_play/trajectory.py (J290)."""

from __future__ import annotations

from dataclasses import dataclass
import threading

import jax.numpy as jnp
import numpy as np
import pytest

from jepa_play.expression import ExpressionStream, LatentVisualRenderer, tile_digest
from jepa_play.trajectory import ControlSegment, run_trajectory

ACTION_NAMES = ("probe", "extra_op", "answer", "refuse")
OUTCOME_NAMES = ("ok", "failed", "terminal")
TERMINAL_ACTIONS = (2, 3)  # answer, refuse
LATENT_DIM = 4


@dataclass(frozen=True)
class _MockStepOutput:
    action: jnp.ndarray
    state: jnp.ndarray
    segment_latent: jnp.ndarray


class _MockEnv:
    """Scripted environment exposing only reset/step."""

    def __init__(self, outcomes: list[tuple[int, bool]]) -> None:
        self._outcomes = list(outcomes)
        self._idx = 0

    def reset(self) -> np.ndarray:
        self._idx = 0
        return np.zeros(LATENT_DIM, dtype=np.float32)

    def step(self, action: int) -> tuple[np.ndarray, int, bool]:
        outcome, done = self._outcomes[self._idx]
        self._idx += 1
        return np.full(LATENT_DIM, float(action + 1), dtype=np.float32), outcome, done


def _make_mock_step(planned_actions: list[int], call_log: list[int]):
    """Build a mock step_fn emitting planned actions and distinct latents."""

    def step_fn(_params, obs, state):
        idx = len(call_log)
        action = planned_actions[idx]
        call_log.append(action)
        latent = jnp.full((LATENT_DIM,), float(idx + 1) * 0.5, dtype=jnp.float32)
        next_state = state + latent
        return _MockStepOutput(
            action=jnp.asarray(action, dtype=jnp.int32),
            state=next_state,
            segment_latent=latent,
        )

    return step_fn


def test_extra_operation_and_terminal_refusal_parity() -> None:
    planned = [0, 1, 3]  # probe, extra_op (failed), refuse (terminal)
    outcomes = [(0, False), (1, False), (2, True)]
    call_log: list[int] = []
    step_fn = _make_mock_step(planned, call_log)
    params = {"h0": jnp.zeros((LATENT_DIM,), dtype=jnp.float32)}
    renderer = LatentVisualRenderer(LATENT_DIM, size=16, seed=7)
    emitted: list[ControlSegment] = []

    with ExpressionStream(renderer.render, keep_tiles=False) as stream:
        result = run_trajectory(
            params,
            query_id=42,
            env=_MockEnv(outcomes),
            on_segment=emitted.append,
            expression_stream=stream,
            step_fn=step_fn,
            pack_fn=lambda obs: obs,
            action_names=ACTION_NAMES,
            outcome_names=OUTCOME_NAMES,
            terminal_actions=TERMINAL_ACTIONS,
            max_ops=8,
        )
        tiles = stream.drain()

    # Exactly one step call per actual action.
    assert call_log == planned
    assert result.actions == tuple(planned)
    assert result.budget_exhausted is False
    assert len(emitted) == len(planned)
    assert len(result.latents) == len(planned)

    expected_tiles = []
    for idx, seg in enumerate(emitted):
        assert seg.query_id == 42
        assert seg.segment_index == idx
        assert seg.action == planned[idx]
        assert seg.text == f"op={ACTION_NAMES[planned[idx]]}"
        assert seg.outcome_name == OUTCOME_NAMES[outcomes[idx][0]]
        assert seg.is_terminal == (idx == len(planned) - 1)
        assert seg.budget_exhausted is False

        latent = result.latents[idx]
        assert not latent.flags.writeable
        expected_latent = np.full((LATENT_DIM,), float(idx + 1) * 0.5, dtype=np.float32)
        assert np.array_equal(latent, expected_latent)
        expected_tiles.append((42, idx, tile_digest(renderer.render(expected_latent))))

    assert len(tiles) == len(expected_tiles)
    for tile, (exp_qid, exp_idx, exp_digest) in zip(tiles, expected_tiles):
        assert tile.query_id == exp_qid
        assert tile.segment_index == exp_idx
        assert tile.digest == exp_digest


def test_blocked_renderer_delivers_all_text_before_release() -> None:
    planned = [1, 3]  # extra_op, refuse
    outcomes = [(0, False), (2, True)]
    call_log: list[int] = []
    step_fn = _make_mock_step(planned, call_log)
    params = {"h0": jnp.zeros((LATENT_DIM,), dtype=jnp.float32)}
    renderer = LatentVisualRenderer(LATENT_DIM, size=16, seed=11)

    entered_blocked = threading.Event()
    release_render = threading.Event()

    def gated_render(latent: np.ndarray) -> np.ndarray:
        entered_blocked.set()
        assert release_render.wait(timeout=5.0), "renderer release timed out"
        return renderer.render(latent)

    emitted: list[ControlSegment] = []
    stream = ExpressionStream(gated_render, keep_tiles=False)
    try:
        stream.submit(query_id=-1, segment_index=0, latent=np.zeros(LATENT_DIM, dtype=np.float32))
        assert entered_blocked.wait(timeout=5.0)

        result = run_trajectory(
            params,
            query_id=7,
            env=_MockEnv(outcomes),
            on_segment=emitted.append,
            expression_stream=stream,
            step_fn=step_fn,
            pack_fn=lambda obs: obs,
            action_names=ACTION_NAMES,
            outcome_names=OUTCOME_NAMES,
            terminal_actions=TERMINAL_ACTIONS,
            max_ops=8,
        )

        # All text segments delivered while renderer is blocked.
        assert entered_blocked.is_set()
        assert call_log == planned
        assert len(emitted) == len(result.actions) == 2
        assert emitted[-1].is_terminal is True
        assert emitted[-1].text == "op=refuse"

        release_render.set()
        tiles = stream.drain()
        assert len(tiles) == 3
        assert tiles[-1].query_id == 7
        assert tiles[-1].segment_index == 1
    finally:
        release_render.set()
        stream.close()


@pytest.mark.parametrize("bad_max_ops", [0, -1, 0.5])
def test_invalid_max_ops_raises(bad_max_ops) -> None:
    params = {"h0": jnp.zeros((LATENT_DIM,), dtype=jnp.float32)}
    renderer = LatentVisualRenderer(LATENT_DIM, size=16, seed=3)
    with ExpressionStream(renderer.render, keep_tiles=False) as stream:
        with pytest.raises(ValueError, match="max_ops"):
            run_trajectory(
                params,
                query_id=0,
                env=_MockEnv([(0, False)]),
                on_segment=lambda _seg: None,
                expression_stream=stream,
                step_fn=_make_mock_step([0], []),
                pack_fn=lambda obs: obs,
                action_names=ACTION_NAMES,
                outcome_names=OUTCOME_NAMES,
                terminal_actions=TERMINAL_ACTIONS,
                max_ops=bad_max_ops,
            )

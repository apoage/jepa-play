"""J512-live-stream: Live single-episode trajectory + async expression stream.

Runs one frozen-controller episode through ``jepa_play.trajectory.run_trajectory``
and ``jepa_play.expression.ExpressionStream`` on the real ``MemoryEnv`` with
aligned feedback encoding (via ``experiments.wait_stream._FeedbackMemoryEnv``).
Never receives expected actions, never overrides actions, and verifies 100%
ordered segment/tile coverage and recomputed RGB tile digests from step latents.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional

import jax
import jax.numpy as jnp
import numpy as np

from experiments import wait_stream
from jepa_play.expression import ExpressionStream, LatentVisualRenderer, tile_digest
from jepa_play.trajectory import format_operation_text, run_trajectory

LATENT_DIM: int = wait_stream.LATENT_DIM
TILE_SIZE: int = 16
DEFAULT_BLOCK_TIMEOUT_S: float = 5.0


def _get_branch_env():
    from experiments import branch_env

    return branch_env


def _verify_and_build_segments(
    query_id: int,
    result: Any,
    segments: List[Any],
    tiles: List[Any],
    renderer: LatentVisualRenderer,
) -> List[Dict[str, Any]]:
    """Verify IDs, ordering, action/text coverage, and recomputed digests."""
    actions = [int(a) for a in result.actions]
    latents = list(result.latents)
    if not (len(segments) == len(actions) == len(tiles) == len(latents)):
        raise ValueError(
            f"Coverage mismatch for query_id={query_id}: "
            f"actions={len(actions)}, segments={len(segments)}, "
            f"tiles={len(tiles)}, latents={len(latents)}"
        )

    out_segments: List[Dict[str, Any]] = []
    for i, (act, seg, tile, latent) in enumerate(
        zip(actions, segments, tiles, latents, strict=True)
    ):
        if (int(seg.query_id), int(seg.segment_index)) != (int(query_id), i):
            raise ValueError(
                f"Segment ID mismatch at i={i}: "
                f"got ({seg.query_id}, {seg.segment_index}), expected ({query_id}, {i})"
            )
        if (int(tile.query_id), int(tile.segment_index)) != (int(query_id), i):
            raise ValueError(
                f"Tile ID mismatch at i={i}: "
                f"got ({tile.query_id}, {tile.segment_index}), expected ({query_id}, {i})"
            )
        if int(seg.action) != act:
            raise ValueError(
                f"Segment action mismatch at i={i}: got {seg.action}, expected {act}"
            )
        branch = _get_branch_env()
        timeout = i == len(actions) - 1 and act not in (branch.ANSWER, branch.ABSTAIN)
        expected = format_operation_text((*branch.ACTION_NAMES, "READ"), act, timeout)
        if (seg.text != expected or seg.outcome_name not in branch.OUTCOME_NAMES
                or seg.is_terminal != (i == len(actions) - 1)
                or seg.budget_exhausted != timeout or seg != result.segments[i]):
            raise ValueError(f"Incorrect operation metadata at {i}")
        if tile.rgb is None:
            raise ValueError(f"Missing rendered RGB tile at i={i} for query_id={query_id}")

        expected_rgb = renderer.render(latent)
        expected_digest = tile_digest(expected_rgb)
        actual_rgb = np.ascontiguousarray(tile.rgb, dtype=np.uint8)
        if str(tile.digest) != expected_digest:
            raise ValueError(
                f"Digest mismatch at i={i}: got {tile.digest!r}, expected {expected_digest!r}"
            )
        if actual_rgb.shape != (TILE_SIZE, TILE_SIZE, 3):
            raise ValueError(
                f"Unexpected RGB tile shape at i={i}: {actual_rgb.shape}"
            )
        if not np.array_equal(actual_rgb, expected_rgb):
            raise ValueError(f"RGB pixels mismatch recomputed tile at i={i}")

        out_segments.append(
            {
                "query_id": int(seg.query_id),
                "segment_index": int(seg.segment_index),
                "text": str(seg.text),
                "action": int(seg.action),
                "outcome_name": str(seg.outcome_name),
                "is_terminal": bool(seg.is_terminal),
                "digest": str(tile.digest),
                "rgb_hex": actual_rgb.tobytes().hex(),
            }
        )
    return out_segments


def episode(
    params: Mapping[str, Any],
    world: object,
    query_id: int,
    *,
    step_fn: Callable[[Mapping[str, Any], jax.Array, jax.Array], Any],
    blocked: bool = False,
    encode_fn: Optional[Callable[[np.ndarray, Optional[int], str], np.ndarray]] = None,
    block_timeout_s: float = DEFAULT_BLOCK_TIMEOUT_S,
) -> Dict[str, Any]:
    """Execute one live episode with ``run_trajectory`` and ``ExpressionStream``.

    Args:
        params: Frozen parameter mapping containing ``h0``.
        world: World passed to ``wait_stream._FeedbackMemoryEnv``.
        query_id: Caller-supplied zero-based query identifier.
        step_fn: Step function ``(params, obs, state) -> StepOutput``.
        blocked: If True, block the first render with a watchdog ``Event`` until
            after ``run_trajectory`` returns, verifying asynchronous execution.
        encode_fn: Optional override for ``feedback_batch.encode``.
        block_timeout_s: Watchdog timeout in seconds for the blocked probe.

    Returns:
        JSON-safe dict with ``query_id``, ``actions``, ``segments``, ``text_s``,
        ``drain_s``, and ``blocked_verified`` (``bool`` if ``blocked=True``, else ``None``).
    """
    branch = _get_branch_env()
    action_names = tuple(branch.ACTION_NAMES) + ("READ",)
    outcome_names = tuple(branch.OUTCOME_NAMES)
    terminal_actions = (int(branch.ANSWER), int(branch.ABSTAIN))

    env = wait_stream._FeedbackMemoryEnv(world, encode_fn=encode_fn)
    renderer = LatentVisualRenderer(LATENT_DIM, size=TILE_SIZE)
    segments: List[Any] = []

    first_started = threading.Event()
    release_event = threading.Event()
    render_calls = 0
    overlap = False
    blocked_verified: Optional[bool] = None

    def _render_fn(latent: np.ndarray) -> np.ndarray:
        nonlocal render_calls
        render_calls += 1
        if blocked and render_calls == 1:
            first_started.set()
            if not release_event.wait(timeout=block_timeout_s):
                raise TimeoutError(
                    f"Blocked first render watchdog timed out after {block_timeout_s}s"
                )
        return renderer.render(latent)

    def _probe_segment(segment):
        # Only the untimed control synchronizes with worker startup.
        nonlocal overlap
        segments.append(segment)
        if len(segments) == 1:
            overlap = first_started.wait(timeout=block_timeout_s)

    with jax.default_matmul_precision("highest"):
        with ExpressionStream(_render_fn, keep_tiles=True) as stream:
            try:
                result = run_trajectory(
                    params,
                    int(query_id),
                    env,
                    _probe_segment if blocked else segments.append,
                    stream,
                    step_fn=step_fn,
                    pack_fn=jnp.asarray,
                    action_names=action_names,
                    outcome_names=outcome_names,
                    terminal_actions=terminal_actions,
                    max_ops=env.budget,
                )
                text_s = float(result.text_elapsed_s)
                if blocked:
                    still_blocked = not release_event.is_set()
                    blocked_verified = bool(overlap and still_blocked)
            finally:
                if blocked:
                    release_event.set()

            t_drain_start = time.perf_counter()
            tiles = stream.drain()
            drain_s = float(time.perf_counter() - t_drain_start)

    out_segments = _verify_and_build_segments(
        int(query_id), result, segments, tiles, renderer
    )
    return {
        "query_id": int(query_id),
        "actions": [int(a) for a in result.actions],
        "segments": out_segments,
        "text_s": text_s,
        "drain_s": drain_s,
        "blocked_verified": blocked_verified,
    }

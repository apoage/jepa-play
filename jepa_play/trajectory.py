"""Reusable recurrent trajectory expression loop.

Connects a policy step function returning a ``StepOutput`` (with ``action``,
``state``, and ``segment_latent``) to an externally owned asynchronous
``jepa_play.expression.ExpressionStream``. No experiment imports, no hidden
state changes, no action selection or forced operations, and no renderer
joins or drains on the text path.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Callable, Collection, Mapping, Protocol, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from jepa_play.expression import ExpressionStream


class StepEnv(Protocol):
    """Minimal environment interface: reset and step only."""

    def reset(self) -> Any: ...

    def step(self, action: int) -> tuple[Any, int, bool]: ...


@dataclass(frozen=True)
class ControlSegment:
    """One emitted segment tied to a single actual policy operation."""

    query_id: int
    segment_index: int
    action: int
    text: str
    outcome_name: str
    is_terminal: bool
    budget_exhausted: bool


@dataclass(frozen=True)
class ControlRunResult:
    """Minimal trajectory record returned after the text loop finishes."""

    query_id: int
    actions: tuple[int, ...]
    segments: tuple[ControlSegment, ...]
    latents: tuple[np.ndarray, ...]
    budget_exhausted: bool
    text_elapsed_s: float


def format_operation_text(
    action_names: Sequence[str],
    action: int,
    budget_exhausted: bool,
) -> str:
    """Format the faithful template segment text for an executed operation."""
    base = f"op={action_names[action]}"
    if budget_exhausted:
        return f"{base} [budget_exhausted]"
    return base


def run_trajectory(
    params: Mapping[str, jax.Array],
    query_id: int,
    env: StepEnv,
    on_segment: Callable[[ControlSegment], None],
    expression_stream: ExpressionStream,
    *,
    step_fn: Callable[[Mapping[str, jax.Array], jax.Array, jax.Array], Any],
    pack_fn: Callable[[Any], Any],
    action_names: Sequence[str],
    outcome_names: Sequence[str],
    terminal_actions: Collection[int],
    max_ops: int,
    validate_params_fn: Callable[[Mapping[str, jax.Array]], Any] | None = None,
) -> ControlRunResult:
    """Run one episode with ``step_fn`` and submit detached latents asynchronously.

    Args:
        params: Parameter mapping containing initial state ``h0``.
        query_id: Caller-supplied identifier attached to every segment and tile.
        env: Environment exposing only ``reset()`` and ``step(action)``.
        on_segment: Explicit callback invoked once per actual operation.
        expression_stream: Externally owned asynchronous ``ExpressionStream``.
            This function never renders, drains, or closes it.
        step_fn: Step function with signature ``(params, packed_obs, state) -> StepOutput``.
        pack_fn: Observation packing function returning an array-like float input.
        action_names: Static sequence of action names indexed by action ID.
        outcome_names: Static sequence of outcome names indexed by outcome ID.
        terminal_actions: Action IDs that terminate normally (not timeout).
        max_ops: Maximum number of operations before flagging budget exhaustion.
        validate_params_fn: Optional validator called with ``params`` before stepping.
    """
    if not isinstance(max_ops, int) or max_ops < 1:
        raise ValueError(f"max_ops must be a positive int, got {max_ops!r}")

    if validate_params_fn is not None:
        validate_params_fn(params)

    t_start = time.perf_counter()

    obs = env.reset()
    state = params["h0"]

    actions: list[int] = []
    segments: list[ControlSegment] = []
    latents: list[np.ndarray] = []
    budget_exhausted = False
    terminal_set = frozenset(terminal_actions)

    for segment_index in range(max_ops):
        packed = jnp.asarray(pack_fn(obs), dtype=jnp.float32)
        out = step_fn(params, packed, state)
        action = int(out.action)
        detached_latent = np.array(
            np.asarray(out.segment_latent, dtype=np.float32), copy=True
        )
        detached_latent.setflags(write=False)

        next_obs, outcome, done = env.step(action)
        is_terminal_action = action in terminal_set
        is_timeout = (done and not is_terminal_action) or (
            not done and segment_index == max_ops - 1
        )
        is_terminal = bool(done or is_timeout)
        if is_timeout:
            budget_exhausted = True

        segment = ControlSegment(
            query_id=int(query_id),
            segment_index=segment_index,
            action=action,
            text=format_operation_text(action_names, action, is_timeout),
            outcome_name=outcome_names[int(outcome)],
            is_terminal=is_terminal,
            budget_exhausted=is_timeout,
        )

        expression_stream.submit(int(query_id), segment_index, detached_latent)
        on_segment(segment)

        actions.append(action)
        segments.append(segment)
        latents.append(detached_latent)

        if done:
            break

        state = out.state
        obs = next_obs

    text_elapsed_s = time.perf_counter() - t_start
    return ControlRunResult(
        query_id=int(query_id),
        actions=tuple(actions),
        segments=tuple(segments),
        latents=tuple(latents),
        budget_exhausted=budget_exhausted,
        text_elapsed_s=text_elapsed_s,
    )

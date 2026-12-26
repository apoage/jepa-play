"""J274-control-expression: Attach ExpressionStream to the recurrent step loop.

Generic CPU runner connecting ``jepa_play.recurrent.step`` to an externally
owned ``jepa_play.expression.ExpressionStream``. The policy alone chooses each
operation; Python executes it, emits a short faithful template segment for that
operation (never answer labels, correctness signals, hidden branch info, or
simulator truth), and submits the detached post-update ``segment_latent`` to
the asynchronous expression queue without rendering, draining, or joining on
the text path.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Callable, Mapping, Protocol

import jax
import jax.numpy as jnp
import numpy as np

from experiments.branch_clock import pack
from experiments.branch_env import (
    ABSTAIN,
    ACTION_NAMES,
    ANSWER,
    MAX_OPS,
    OUTCOME_NAMES,
)
from jepa_play.expression import ExpressionStream
from jepa_play.recurrent import step as recurrent_step
from jepa_play.recurrent import validate_params

OPERATION_TEMPLATES: tuple[str, ...] = tuple(f"op={name}" for name in ACTION_NAMES)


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


def _format_segment_text(action: int, budget_exhausted: bool) -> str:
    base = OPERATION_TEMPLATES[action]
    if budget_exhausted:
        return f"{base} [budget_exhausted]"
    return base


def run_control_expression(
    params: Mapping[str, jax.Array],
    query_id: int,
    env: StepEnv,
    on_segment: Callable[[ControlSegment], None],
    expression_stream: ExpressionStream,
    *,
    max_ops: int = MAX_OPS,
) -> ControlRunResult:
    """Run one episode with ``jepa_play.recurrent.step`` and async expression.

    Args:
        params: Compatible FP32 parameter mapping for ``jepa_play.recurrent.step``.
        query_id: Caller-supplied identifier attached to every segment and tile.
        env: Environment exposing only ``reset()`` and ``step(action)``.
        on_segment: Explicit callback invoked once per actual operation.
        expression_stream: Externally owned asynchronous ``ExpressionStream``.
            This function never renders, drains, or closes it.
        max_ops: Maximum number of operations before flagging budget exhaustion.
    """
    if not isinstance(max_ops, int) or max_ops < 1:
        raise ValueError(f"max_ops must be a positive int, got {max_ops!r}")

    validate_params(params)
    t_start = time.perf_counter()

    obs = env.reset()
    state = params["h0"]

    actions: list[int] = []
    segments: list[ControlSegment] = []
    latents: list[np.ndarray] = []
    budget_exhausted = False

    for segment_index in range(max_ops):
        packed = jnp.asarray(pack(obs), dtype=jnp.float32)
        out = recurrent_step(params, packed, state)
        action = int(out.action)
        detached_latent = np.array(
            np.asarray(out.segment_latent, dtype=np.float32), copy=True
        )
        detached_latent.setflags(write=False)

        next_obs, outcome, done = env.step(action)
        is_answer_or_abstain = action in (ANSWER, ABSTAIN)
        # BranchEnv can impose a tighter budget than the caller.
        is_timeout = (done and not is_answer_or_abstain) or (
            not done and segment_index == max_ops - 1
        )
        is_terminal = bool(done or is_timeout)
        if is_timeout:
            budget_exhausted = True

        segment = ControlSegment(
            query_id=int(query_id),
            segment_index=segment_index,
            action=action,
            text=_format_segment_text(action, is_timeout),
            outcome_name=OUTCOME_NAMES[int(outcome)],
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

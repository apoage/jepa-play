"""J274-control-expression: Attach ExpressionStream to the recurrent step loop.

Thin adapter over ``jepa_play.trajectory.run_trajectory`` connecting
``jepa_play.recurrent.step`` to an externally owned
``jepa_play.expression.ExpressionStream``.
"""

from __future__ import annotations

from typing import Callable, Mapping

import jax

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
from jepa_play.trajectory import (
    ControlRunResult,
    ControlSegment,
    StepEnv,
    run_trajectory,
)

OPERATION_TEMPLATES: tuple[str, ...] = tuple(f"op={name}" for name in ACTION_NAMES)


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
    return run_trajectory(
        params,
        query_id,
        env,
        on_segment,
        expression_stream,
        step_fn=recurrent_step,
        pack_fn=pack,
        action_names=ACTION_NAMES,
        outcome_names=OUTCOME_NAMES,
        terminal_actions=(ANSWER, ABSTAIN),
        max_ops=max_ops,
        validate_params_fn=validate_params,
    )


__all__ = [
    "ControlRunResult",
    "ControlSegment",
    "OPERATION_TEMPLATES",
    "StepEnv",
    "run_control_expression",
]

"""J530 live recurrent evaluation harness for the 7-action controller.

Evaluates a frozen or adapted parameter dict across all 16 binary length-4
worlds in lexicographic order using an injected ``play(bits, price, choose)``
function. The controller owns every live action with no masks, hints, or
corrections.

No scored prices, checkpoints, or task worlds live in this module.
"""

from __future__ import annotations

import itertools
from typing import Any, Callable, Mapping

import jax
import jax.numpy as jnp

from jepa_play import policy_step, recurrent

WORLD_LENGTH: int = 4
ALL_WORLDS: tuple[tuple[int, int, int, int], ...] = tuple(
    itertools.product((0, 1), repeat=WORLD_LENGTH)
)  # 16 binary 4-tuples in lexicographic order


def _validate_h0(params: Mapping[str, jax.Array]) -> jax.Array:
    if "h0" not in params:
        raise ValueError("Missing required parameter 'h0'")
    h0 = jnp.asarray(params["h0"], dtype=jnp.float32)
    if tuple(h0.shape) != (recurrent.STATE_DIM,):
        raise ValueError(
            f"Parameter 'h0' shape {tuple(h0.shape)} != ({recurrent.STATE_DIM},)"
        )
    if not bool(jnp.all(jnp.isfinite(h0))):
        raise ValueError("Parameter 'h0' contains non-finite values")
    return h0


def evaluate(
    params: Mapping[str, jax.Array],
    price: float,
    play: Callable[[tuple[int, int, int, int], float, Callable[[Any], int]], Mapping[str, Any]],
    *,
    reset: bool = False,
    step_fn: Callable[[Mapping[str, jax.Array], jax.Array, jax.Array], recurrent.StepOutput] = policy_step.step,
) -> list[dict[str, Any]]:
    """Evaluate ``params`` across all 16 binary length-4 worlds.

    For each world ``bits`` in lexicographic order, calls
    ``play(bits, price, choose)`` where ``choose(obs)`` is a stateful callback
    initialized at ``params["h0"]`` per episode. When ``reset=True``, the
    recurrent state is reset to ``params["h0"]`` before every action.

    Returns a JSON-safe list of 16 record dicts containing:
    ``bits``, ``price``, ``actions``, ``depth``, ``utility``, ``illegal``.
    """
    h0 = _validate_h0(params)
    price_f = float(price)

    records: list[dict[str, Any]] = []
    for bits in ALL_WORLDS:
        state: jax.Array = h0
        recorded_actions: list[int] = []

        def choose(obs: Any) -> int:
            nonlocal state
            obs_arr = jnp.asarray(obs, dtype=jnp.float32)
            cur_state = h0 if reset else state
            out = step_fn(params, obs_arr, cur_state)
            action = int(out.action)
            state = h0 if reset else out.state
            recorded_actions.append(action)
            return action

        result = play(bits, price_f, choose)
        returned_actions = [int(a) for a in result["actions"]]
        if returned_actions != recorded_actions:
            raise ValueError(
                f"play() returned actions {returned_actions} != callback actions "
                f"{recorded_actions} for bits={bits}"
            )

        records.append(
            {
                "bits": [int(b) for b in bits],
                "price": price_f,
                "actions": returned_actions,
                "depth": int(result["depth"]),
                "utility": float(result["utility"]),
                "illegal": bool(result["illegal"]),
            }
        )

    return records

"""Rising-edge state intervention cell for J634-resume-cell.

Wraps ``experiments.visibility_cell.step`` unchanged and applies a single
post-action correction to the first 32 updated base state entries only when
the trailing visibility bit switches from ``0.0`` to ``1.0``.

All sibling ``experiments.*`` imports are lazy so the cell can be tested with
mocks or real modules independently.
"""

from __future__ import annotations

from typing import Any, Mapping

import jax
import jax.numpy as jnp

from jepa_play import recurrent

BASE_DIM: int = 32
GOAL_START: int = 32
GOAL_END: int = 64
NUM_ACTIONS: int = 7
DESIGN_DIM: int = BASE_DIM + (GOAL_END - GOAL_START) + NUM_ACTIONS + 1  # 72
STATE_MAP_SHAPE: tuple[int, int] = (BASE_DIM, DESIGN_DIM)


def _get_visibility_cell() -> Any:
    from experiments import visibility_cell

    return visibility_cell


def design(
    next_state: jax.Array,
    observation: jax.Array,
    action: jax.Array,
) -> jax.Array:
    """Build float32 ``[..., 72]`` intervention design vector.

    Concatenates:
    - updated base state ``next_state[..., :32]``
    - raw observation goal ``observation[..., 32:64]``
    - ``one_hot(action, 7)``
    - constant ``1.0``
    """
    ns = jnp.asarray(next_state, dtype=jnp.float32)
    obs = jnp.asarray(observation, dtype=jnp.float32)
    act = jnp.asarray(action)

    base = ns[..., :BASE_DIM]
    goal = obs[..., GOAL_START:GOAL_END]
    act_oh = jax.nn.one_hot(act, NUM_ACTIONS, dtype=jnp.float32)
    ones = jnp.ones_like(base[..., :1], dtype=jnp.float32)
    return jnp.concatenate([base, goal, act_oh, ones], axis=-1)


def step(
    bundle: Mapping[str, Any],
    observation: jax.Array,
    state: jax.Array,
    *,
    arm: str = "normal",
) -> recurrent.StepOutput:
    """Single scalar or batched step with rising-edge base-state correction.

    Expects ``bundle`` to provide ``base``, ``params``, ``target``,
    ``read_map`` (per ``visibility_eval``), plus ``state_map`` of shape
    ``(32, 72)``.
    """
    vis_cell = _get_visibility_cell()
    obs = jnp.asarray(observation, dtype=jnp.float32)
    st = jnp.asarray(state, dtype=jnp.float32)
    state_map = jnp.asarray(bundle["state_map"], dtype=jnp.float32)

    out = vis_cell.step(
        bundle["base"],
        bundle["params"],
        bundle["target"],
        bundle["read_map"],
        obs,
        st,
        arm=arm,
    )

    prev_visible = st[..., -1:]
    next_visible = out.state[..., -1:]
    rising = ((prev_visible == 0.0) & (next_visible == 1.0)).astype(jnp.float32)

    feat = design(out.state, obs, out.action)
    delta = feat @ state_map.T
    corrected_base = out.state[..., :BASE_DIM] + rising * delta
    corrected_state = jnp.concatenate(
        [corrected_base, out.state[..., BASE_DIM:]],
        axis=-1,
    )
    segment_latent = jax.lax.stop_gradient(corrected_state)

    return recurrent.StepOutput(
        state=corrected_state,
        logits=out.logits,
        action=out.action,
        margin=out.margin,
        segment_latent=segment_latent,
    )

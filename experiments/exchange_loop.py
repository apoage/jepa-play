"""Plan without simulator calls. A policy and a state update share one loop."""
from functools import partial

import jax
import jax.numpy as jnp

from experiments import exchange_control, role_discrete, role_operator
from jepa_play import predictive


@partial(jax.jit, static_argnames=("mode",))
def plan(operator, head, start, desired, mode="hard"):
    """Return [B,N] commands (-1 after STOP) and [B,N,N,32] post-action states."""
    b, n, _ = start.shape
    goal = predictive.encode(operator, desired)
    z = predictive.encode(operator, start)
    ix = jnp.arange(n)[None, :]

    def tick(carry, _):
        current, ended = carry
        command = exchange_control.select(head, current, goal)
        if mode == "stop":
            command = jnp.zeros_like(command)
        active = ~ended & (command != 0)
        left = (command[:, None] - 1) // n
        right = (command[:, None] - 1) % n
        flags = ((ix == left) | (ix == right)).astype(jnp.float32)
        if mode in ("hard", "stop"):
            proposal = role_discrete.hard_step(operator, current, flags)
        elif mode == "soft":
            proposal = role_operator.step(operator, current, flags)
        elif mode == "freeze":
            proposal = current
        elif mode == "scripted-update":
            source = jnp.where(ix == left, right, jnp.where(ix == right, left, ix))
            proposal = jnp.take_along_axis(current, source[:, :, None], axis=1)
        else:
            raise ValueError(mode)
        updated = jnp.where(active[:, None, None], proposal, current)
        return (updated, ~active), (jnp.where(ended, -1, command), updated)

    _, (actions, states) = jax.lax.scan(tick, (z, jnp.zeros(b, bool)), None, length=n)
    return actions.T, jnp.swapaxes(states, 0, 1)

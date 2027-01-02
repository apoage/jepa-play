"""A4G4 | A4b | build | Can FP32 replay preserve exact joint decisions?

Replacement inference kernels for a future admission, not a change to pinned
v1. Same parameter layout and caller batch interface as a4b_caller:155-158.
"""

import jax
import jax.numpy as jnp

from jepa_play import a4b_policy as policy


def _mean(x, axis):
    # The order of FP32 additions must not depend on either label. Sorting
    # each feature separately is valid for sums, not for individual states.
    if axis == (0, 1):
        x = x.reshape(16, -1)
        axis = 0
    return jnp.sort(x, axis=axis).mean(axis=axis, keepdims=True)


def _tick(params, state, event):
    w, b, _, _ = params
    h = policy.H
    pools = [jnp.broadcast_to(_mean(state, dim), state.shape) for dim in (0, 1, (0, 1))]
    base = policy._dot(jnp.concatenate([event, *pools], -1), w[:-h]) + b
    update, reset, _ = jnp.split(base + policy._dot(state, w[-h:]), 3, axis=-1)
    candidate = jnp.tanh(base[..., 2*h:] +
                         policy._dot(jax.nn.sigmoid(reset) * state, w[-h:, 2*h:]))
    return state + jax.nn.sigmoid(update) * (candidate - state)


def _logits(params, state, final=False):
    _, _, w, b = params
    out = policy._dot(state, w) + b
    slots = _mean(out[..., 0], 0)[0]
    menu = _mean(out[..., 1:], (0, 1))[0]
    return jnp.concatenate((slots, menu[-1:] if final else menu))


def _start(params, scores, online, trusted, arm):
    event = policy._table(scores, online, trusted, arm, 0)
    state = jnp.zeros((2, 8, policy.H), jnp.float32)
    for _ in range(3):
        state = _tick(params, state, event)
    return state, _logits(params, state)


def _receive(params, state, probe, reply):
    question = policy._broadcast(jax.nn.one_hot(probe, 3, dtype=jnp.float32))
    match = jnp.broadcast_to(jax.nn.one_hot(reply, 8, dtype=jnp.float32)[None, :, None], (2, 8, 1))
    event = jnp.concatenate((policy._broadcast([0.] * 9), question, match,
                             policy._broadcast([reply == -1]), policy._phase(1)), -1)
    return _tick(params, state, event)


def _finish(params, state, scores, online, trusted, arm, delay):
    if delay not in (0, 3):
        raise ValueError('expected zero or three blanks')
    blank = jnp.concatenate((policy._broadcast([0.] * 14), policy._phase(2)), -1)
    for _ in range(delay):
        state = _tick(params, state, blank)
    state = _tick(params, state, policy._table(scores, online, trusted, arm, 3))
    return state, _logits(params, state, final=True)


start = jax.jit(jax.vmap(_start, (None, 0, None, None, None)))
receive = jax.jit(jax.vmap(_receive, (None, 0, 0, 0)))
finish = jax.jit(jax.vmap(_finish, (None, 0, 0, None, None, None, None)), static_argnums=6)

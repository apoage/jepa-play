"""A4C | A4b | build L | Can the same controller learn from consequences vs script?

J1714 cell and initialization, three opening ticks. Single-history replay API:
start -> receive -> finish. Only the caller executes actions and contacts service.
Training uses a separate, uniformly sampled intervention, never a policy action.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

H = 12
ARMS = ("P", "S", "T", "prompt-only")
P, S, T, PROMPT = range(4)  # dynamic scalar index: one compiled loss for all arms
SEEDS = (41, 42, 43, 44, 45)
PRICES = (1., 2., 3.)


class Draws(NamedTuple):
    history: np.ndarray
    world: np.ndarray
    mode: np.ndarray
    probe: np.ndarray


def schedule(seed):
    """Replay by seed and next update index. Probe indices are zero-based throughout."""
    if type(seed) is not int or seed not in SEEDS:
        raise ValueError("expected a locked A4b seed")
    rng = np.random.Generator(np.random.PCG64(1714000 + seed))
    return Draws(*(rng.integers(n, size=(2048, 128), dtype=np.int64)
                   for n in (43008, 2, 5, 3)))


def initialize(seed):
    a, b = jax.random.split(jax.random.PRNGKey(seed))
    draw = jax.nn.initializers.glorot_uniform(dtype=jnp.float32)
    return (draw(a, (18 + 4 * H, 3 * H)), jnp.zeros(3 * H, jnp.float32),
            draw(b, (H, 5)), jnp.zeros(5, jnp.float32))


def _broadcast(values):
    return jnp.broadcast_to(jnp.asarray(values, jnp.float32), (2, 8, len(values)))


def _phase(index):
    return _broadcast(jax.nn.one_hot(index, 4, dtype=jnp.float32))


def _table(scores, online, trusted, arm, phase):
    if scores.shape != (2, 4, 8):
        raise ValueError("expected displayed [2,4,8] winners")
    scores = jax.lax.stop_gradient(jnp.asarray(scores, jnp.float32))
    scores = jnp.where(arm == PROMPT, 0., scores)
    public = _broadcast([online, trusted, *PRICES])
    return jnp.concatenate((scores.transpose(0, 2, 1), public,
                            _broadcast([0.] * 5), _phase(phase)), -1)


def _dot(x, w):
    return jnp.matmul(x, w, precision=jax.lax.Precision.HIGHEST)


def tick(params, state, event):
    w, b, _, _ = params
    pools = [jnp.broadcast_to(state.mean(axis=dim, keepdims=True), state.shape)
             for dim in (0, 1, (0, 1))]
    inputs = jnp.concatenate([event, *pools], -1)
    base = _dot(inputs, w[:-H]) + b
    update, reset, _ = jnp.split(base + _dot(state, w[-H:]), 3, axis=-1)
    candidate = jnp.tanh(base[..., 2 * H:] +
                         _dot(jax.nn.sigmoid(reset) * state, w[-H:, 2 * H:]))
    return state + jax.nn.sigmoid(update) * (candidate - state)


def _logits(params, state, final=False):
    _, _, w, b = params
    out = _dot(state, w) + b
    slots = out[..., 0].mean(axis=0)
    menu = out[..., 1:].mean(axis=(0, 1))
    return jnp.concatenate((slots, menu[-1:] if final else menu))


def start(params, scores, online, trusted, arm):
    """Zero initial state. No action mask. Slots 0:8, probes 8:11, refusal 11."""
    event = _table(scores, online, trusted, arm, 0)
    state = jnp.zeros((2, 8, H), jnp.float32)
    for _ in range(3):
        state = tick(params, state, event)
    return state, _logits(params, state)


def receive(params, state, probe, reply):
    """Consume one report (slot 0..7 or missing -1); return intervention point."""
    question = _broadcast(jax.nn.one_hot(probe, 3, dtype=jnp.float32))
    match = jnp.broadcast_to(jax.nn.one_hot(reply, 8, dtype=jnp.float32)[None, :, None],
                             (2, 8, 1))
    event = jnp.concatenate((_broadcast([0.] * 9), question, match,
                             _broadcast([reply == -1]), _phase(1)), -1)
    return tick(params, state, event)


def finish(params, state, scores, online, trusted, arm, delay=3):
    """Post-report state only, no reply echo. Slots 0:8, refusal 8."""
    if delay not in (0, 3):
        raise ValueError("expected zero or three blanks")
    blank = jnp.concatenate((_broadcast([0.] * 14), _phase(2)), -1)
    for _ in range(delay):
        state = tick(params, state, blank)
    state = tick(params, state, _table(scores, online, trusted, arm, 3))
    return state, _logits(params, state, final=True)


def _slots(scores):
    return jax.lax.stop_gradient(scores).argmax(axis=-1)


def information(scores, online, trusted):
    """Prior bits and three gains for two equiprobable deterministic hypotheses.

    Equal replies leave one group of weight 1 with unchanged entropy. Distinct
    replies yield two singleton groups of weight 1/2, each with zero entropy.
    """
    left, right = _slots(scores)
    prior = (left[0] != right[0]).astype(jnp.float32)
    splits = (left[1:] != right[1:]) & online & trusted
    posterior = jnp.where(splits, 0., prior)
    return prior, prior - posterior


def _one_hot(index, size):
    return jax.nn.one_hot(index, size, dtype=jnp.float32)


def opening_targets(scores, online, trusted):
    """Offline [arm,12] distributions; no world, service observation or truth."""
    left, right = _slots(scores)
    prior, gains = information(scores, online, trusted)
    weights = gains / jnp.asarray(PRICES, jnp.float32)
    total = weights.sum()
    mass = weights / jnp.where(total > 0, total, 1.)
    fallback = _one_hot(jnp.where(prior == 0, left[0], 11), 12)
    p = jnp.where(total > 0, jnp.pad(mass, (8, 1)), fallback)

    # J1711 question: first separating offset, independent of entropy weights.
    gap = left != right
    ask = online & trusted & gap[1:].any()
    choice = jnp.where(ask, 8 + gap[1:].argmax(), 11)
    s = _one_hot(jnp.where(gap[0], choice, left[0]), 12)
    top = mass.max()
    soft = jnp.where(s[8:11] > 0, top, (1. - top) / 2.)
    t = jnp.where((gains > 0).sum() > 1, jnp.pad(soft, (8, 1)), s)
    return jnp.stack((p, s, t, s))


def finish_target(scores, trusted, probe, reply):
    """J1711 finish on predicted slots. Empty or inconsistent support refuses."""
    slots = _slots(scores)
    keep = jnp.where(trusted & (reply >= 0), slots[:, 1 + probe] == reply, True)
    supported = (_one_hot(slots[:, 0], 8) * keep[:, None]).any(axis=0)
    return jnp.where(supported.sum() == 1, supported.argmax(), 8)


def objective(params, scores, online, trusted, probe, reply, arm):
    """Batched (total, [opening, finish]); pass arm as a dynamic scalar.

    scores[B,2,4,8] are full winner one-hots even for prompt-only supervision.
    The remaining vectors [B] are flags, sampled probe and its simulated reply.
    Caller must not access offline service. Inert padded rows contribute no
    finish gradient. The opening state itself remains differentiable.
    """
    def row(table, on, trust, q, r):
        targets = opening_targets(table, on, trust)
        state, x = start(params, table, on, trust, arm)
        opening = -(targets[arm] * jax.nn.log_softmax(x)).sum()
        q, r = jnp.where(on, q, 0), jnp.where(on, r, -1)
        label = finish_target(table, trust, q, r)
        post = receive(params, state, q, r)
        _, z = finish(params, post, table, on, trust, arm)
        ending = -jax.nn.log_softmax(z)[label]
        return opening, jnp.where(on, ending, 0.)

    batch = jax.tree.map(jax.lax.stop_gradient, (scores, online, trusted, probe, reply))
    first, last = jax.vmap(row)(*batch)
    terms = jnp.stack((first.mean(), last.sum() / jnp.maximum(1, online.sum())))
    return terms.sum(), terms

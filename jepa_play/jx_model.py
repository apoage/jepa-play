"""JXM | A4b | build | Can one register-trained tree ask from its own forecasts?

The host validates the public boundary, clocks the policy and services requests.
Only the detached display crosses from prediction into control. No fit state or
replay data is needed by either stage. See notes/results/jx-joint-protocol.md.
"""

import hashlib
import json
from functools import partial
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from jepa_play import a3_models as predictor
from jepa_play import a4b_policy as controller

RECIPES = ('J+P', 'J+S', 'J+T', 'J+prompt-only', 'R+P', 'Sh+P', 'D+P')
PAIRS = dict(zip(predictor.SEEDS, controller.SEEDS, strict=True))


def initialize(seed):
    """Use the predictor seed as pair ID; optimizer states live outside this tree."""
    if type(seed) is not int or seed not in PAIRS:
        raise ValueError('expected predictor seed 31..35')
    state = predictor.init(seed)
    return dict(predictor=dict(online=state.online, ema=state.ema),
                policy=controller.initialize(PAIRS[seed]))


def _arms(recipe):
    if type(recipe) is not str or recipe not in RECIPES:
        raise ValueError('unknown joint recipe')
    arm, policy = recipe.split('+')
    return ('S' if arm == 'Sh' else arm), controller.ARMS.index(policy)


class Forecast(NamedTuple):
    final: jax.Array    # [hypothesis, candidate, latent]
    goals: jax.Array    # [goal, latent]
    scores: jax.Array   # [hypothesis, goal, candidate]
    display: jax.Array  # same; all zeros in ambiguous rows, never feed these
    unique: jax.Array   # [hypothesis, goal]


def compare(final, goals, arm):
    """Authored comparison and display, also usable on intervened states."""
    scores = predictor.scores(final, goals, arm)
    top, slots = jax.lax.top_k(scores, 2)
    unique = top[..., 0] - top[..., 1] > 1e-6
    winners = jax.nn.one_hot(slots[..., 0], 8, dtype=jnp.float32)
    display = jax.lax.stop_gradient(jnp.where(unique[..., None], winners, 0.))
    return Forecast(final, goals, scores, display, unique)


@partial(jax.jit, static_argnames=('arm',))
def predict(params, starts, colors, goals, *, arm):
    """Pure JAX kernel for validated arrays (vmap over histories for fitting)."""
    x = jax.nn.one_hot(starts, 8, dtype=jnp.float32)
    final = predictor.rollout(params['online'], x, colors)[..., -1, :]
    book = predictor.goal_book(params['online'], params['ema'], arm)
    return compare(final, book[goals], arm)


def _ids(value, shape, bound):
    if (type(value) is not np.ndarray and not isinstance(value, jax.Array)):
        raise TypeError('expected array')
    if value.dtype != np.int32 or value.shape != shape:
        raise ValueError(f'expected int32 {shape}')
    if not ((value >= 0) & (value < bound)).all():
        raise ValueError('ID outside alphabet')
    return jnp.asarray(value)


def forecast(tree, starts, colors, goals, *, recipe='J+P'):
    """Checked public adapter. Goals are consumed only after clean rollout."""
    arm, _ = _arms(recipe)
    if getattr(colors, 'ndim', None) != 3 or colors.shape[-1] not in (1, 2, 3, 4, 7, 8):
        raise ValueError('unexpected color length')
    return predict(tree['predictor'], _ids(starts, (2, 8), 8),
                   _ids(colors, (2, 8, colors.shape[-1]), 12),
                   _ids(goals, (4,), 8), arm=arm)


def audit(result, arm, *, training=False):
    """Host arithmetic cross-check, not an input to prediction or policy."""
    final, goals, scores, display, unique = map(np.asarray, result)
    if not all(np.isfinite(a).all() for a in (final, goals, scores)):
        raise ValueError('nonfinite forecast')
    x, g = final.astype(np.float64), goals.astype(np.float64)
    ref = 10 * (g @ x.swapaxes(-1, -2)) if arm == 'D' else -np.square(
        g[:, None, :] - x[:, None, :, :]).sum(-1)
    order = np.argsort(ref, axis=-1)
    top = np.take_along_axis(ref, order[..., -2:], axis=-1)
    good = top[..., 1] - top[..., 0] > 1e-6
    expected = np.eye(8)[order[..., -1]] * good[..., None]
    if (not np.allclose(scores, ref, rtol=0, atol=2e-5)
            or not np.array_equal(unique, good) or not np.array_equal(display, expected)):
        raise ValueError('forecast arithmetic disagreement')
    if training and not good.all():
        raise ValueError('ambiguous training display')


class Decision(NamedTuple):
    forecast: Forecast
    opening: tuple | None = None  # (state, logits), likewise ending
    action: int | None = None
    bill: int = 0
    reply: int | None = None
    post: jax.Array | None = None
    ending: tuple | None = None
    finish: int | None = None
    failure: str | None = None


@jax.jit
def _winner(logits):
    top, actions = jax.lax.top_k(logits, 2)
    valid = jnp.isfinite(logits).all() & (top[0] > top[1])
    return jnp.where(valid, actions[0], -1)


_start = jax.jit(controller.start)
_receive = jax.jit(controller.receive)
_finish = jax.jit(controller.finish, static_argnames=('delay',))


def decide(tree, starts, colors, goals, online, trusted, *, service, delay=3, recipe='J+P'):
    """One episode. service(zero_based_probe) -> signed slot or -1.

    None means an inert stage, not refusal. Inspect failure before scoring.
    Only the harness sees the returned trace, never a later policy tick.
    """
    if type(online) is not bool or type(trusted) is not bool:
        raise TypeError('expected public bool flags')
    if type(delay) is not int or delay not in (0, 3):
        raise ValueError('expected zero or three blanks')
    arm, policy = _arms(recipe)
    result = forecast(tree, starts, colors, goals, recipe=recipe)
    audit(result, arm)
    if not result.unique.all():
        return Decision(result, failure='ambiguous')
    params = tree['policy']
    table = (result.display, online, trusted, policy)
    opening = _start(params, *table)
    action = int(_winner(opening[1]))
    if action < 0:
        return Decision(result, opening, failure='invalid opening')
    trace = Decision(result, opening, action)
    if not 8 <= action <= 10:
        return trace
    if not online:
        return trace._replace(failure='offline request')
    probe = action - 8
    trace = trace._replace(bill=int(controller.PRICES[probe]))
    try:
        reply = service(probe)
    except TimeoutError:
        return trace._replace(failure='timeout')
    if not isinstance(reply, (int, np.signedinteger)) or isinstance(reply, bool) or not -1 <= reply <= 7:
        raise ValueError('invalid signed report')
    post = _receive(params, opening[0], probe, int(reply))
    ending = _finish(params, post, *table, delay=delay)
    trace = trace._replace(reply=int(reply), post=post, ending=ending)
    finish = int(_winner(ending[1]))
    if finish < 0:
        return trace._replace(failure='invalid finish')
    return trace._replace(finish=finish)


# Fixed schema: canonical identity line followed by C-order little-endian FP32
# leaves in JAX tree order. No executable serialization or external array refs.
def _header(seed, policy_seed, recipe, manifest_id):
    _arms(recipe)
    if (type(seed) is not int or type(policy_seed) is not int or PAIRS.get(seed) != policy_seed
            or type(manifest_id) is not str or len(manifest_id) != 64
            or any(c not in '0123456789abcdef' for c in manifest_id)):
        raise ValueError('invalid joint identity')
    meta = dict(version=1, seed=seed, policy_seed=policy_seed, recipe=recipe, manifest=manifest_id)
    return (json.dumps(meta, sort_keys=True, separators=(',', ':')) + '\n').encode()


def save_checkpoint(path, tree, seed, policy_seed, recipe, manifest_id):
    """Inference receipt only. Fit step, optimizer and RNG evidence are separate."""
    header = _header(seed, policy_seed, recipe, manifest_id)
    template = initialize(seed)
    if jax.tree.structure(tree) != jax.tree.structure(template):
        raise ValueError('checkpoint structure')
    chunks = [header]
    for leaf, ref in zip(jax.tree.leaves(tree), jax.tree.leaves(template), strict=True):
        a = np.asarray(leaf)
        if a.shape != ref.shape or a.dtype != ref.dtype or not np.isfinite(a).all():
            raise ValueError('invalid checkpoint leaf')
        chunks.append(a.astype('<f4', copy=False).tobytes())
    data = b''.join(chunks)
    with Path(path).open('xb') as f:
        f.write(data)
    return hashlib.sha256(data).hexdigest()


def load_checkpoint(path, seed, policy_seed, recipe, manifest_id, digest):
    header = _header(seed, policy_seed, recipe, manifest_id)
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError('checkpoint digest mismatch')
    template = initialize(seed)
    refs, structure = jax.tree.flatten(template)
    if not data.startswith(header) or len(data) != len(header) + sum(a.nbytes for a in refs):
        raise ValueError('checkpoint identity or length')
    values = np.frombuffer(data, dtype='<f4', offset=len(header))
    if not np.isfinite(values).all():
        raise ValueError('nonfinite checkpoint')
    leaves = []
    for ref in refs:
        leaves.append(jnp.asarray(values[:ref.size].reshape(ref.shape)))
        values = values[ref.size:]
    return jax.tree.unflatten(structure, leaves)

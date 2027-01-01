"""A3M | A3 | build | Is target geometry isolated? See a3-predictive-plan.md.

Only rollout sees model inputs. Batch is a train-only bundle; its two slots
also index the two terminal goals, so the correct choice matrix is diagonal.
"""

import hashlib
import io
from functools import partial
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

ARMS = ("J", "R", "S", "D")
SEEDS = (31, 32, 33, 34, 35)
STEPS = 1500
BATCH = 64
LENGTHS = (1, 2, 3, 4)
ADAM = optax.adam(0.001, b1=0.9, b2=0.999, eps=1e-8)


class State(NamedTuple):
    online: dict
    ema: dict
    opt: tuple


class Batch(NamedTuple):
    x: np.ndarray  # [fork,8] one-hot
    actions: np.ndarray  # [fork,2,length]
    successors: np.ndarray  # [fork,2,length] node IDs after each action


def init(seed):
    if jax.default_backend() != 'cpu':
        raise ValueError('A3 requires JAX CPU')
    enc, bank = jax.random.split(jax.random.key(seed))
    a, b = jax.random.split(enc)
    glorot = jax.nn.initializers.glorot_uniform(dtype=jnp.float32)
    encoder = dict(w1=glorot(a, (8, 32)), b1=jnp.zeros(32, jnp.float32),
                   w2=glorot(b, (32, 32)), b2=jnp.zeros(32, jnp.float32))
    matrices = jax.vmap(lambda k: glorot(k, (32, 32)))(jax.random.split(bank, 12))
    online = dict(encoder=encoder, bank=matrices)
    return State(online, encoder.copy(), ADAM.init(online))


def unit(z):
    return z / jnp.maximum(jnp.linalg.norm(z, axis=-1, keepdims=True), 1e-8)


def encode(e, x):
    h = jax.nn.gelu(jnp.matmul(x, e['w1'], precision='highest') + e['b1'])
    return unit(jnp.matmul(h, e['w2'], precision='highest') + e['b2'])


def rollout(online, x, actions):
    """[...,8] starts and [...,T] colors -> [...,T,32] clean prefix states."""
    if x.shape[:-1] != actions.shape[:-1] or x.shape[-1] != 8:
        raise ValueError('one start per candidate required')
    z = encode(online['encoder'], jnp.asarray(x, jnp.float32))
    states = []
    for t in range(actions.shape[-1]):
        w = online['bank'][actions[..., t]]
        z = unit(jnp.einsum('...i,...ij->...j', z, w, precision='highest'))
        states.append(z)
    return jnp.stack(states, axis=-2)


def goal_book(online, ema, arm):
    nodes = jnp.eye(8, dtype=jnp.float32)
    if arm == 'R':
        return jnp.pad(nodes, ((0, 0), (0, 24)))
    if arm == 'D':
        return encode(online['encoder'], nodes)
    if arm in ('J', 'S'):
        return jax.lax.stop_gradient(encode(ema, nodes))
    raise ValueError(arm)


def scores(final, goals, arm):
    """Higher wins; [...,goal,candidate]. No goal enters rollout."""
    if arm == 'D':
        return 10 * jnp.einsum('...gd,...cd->...gc', goals, final, precision='highest')
    if arm not in ('J', 'R', 'S', 'C'):
        raise ValueError(arm)
    return -jnp.sum((goals[..., :, None, :] - final[..., None, :, :]) ** 2, axis=-1)


def predict_batch(online, batch):
    return rollout(online, jnp.repeat(batch.x[:, None], 2, axis=1), batch.actions)


def loss(online, ema, batch, arm):
    pred = predict_batch(online, batch)
    book = goal_book(online, ema, arm)
    if arm == 'D':
        logits = scores(pred[:, :, -1], book[batch.successors[:, :, -1]], arm)
        objective = optax.softmax_cross_entropy(logits, jnp.eye(2, dtype=jnp.float32)).mean()
    else:
        objective = jnp.square(pred - book[batch.successors]).sum(-1).mean()
    codes = encode(online['encoder'], jnp.eye(8, dtype=jnp.float32))
    penalty = jnp.square(jax.nn.relu(0.1 - codes.std(axis=0))).mean()
    return objective + 0.1 * penalty


@partial(jax.jit, static_argnames=('arm',))
def update(state, batch, arm):
    value, grads = jax.value_and_grad(loss)(state.online, state.ema, batch, arm)
    updates, opt = ADAM.update(grads, state.opt)
    online = optax.apply_updates(state.online, updates)
    ema = jax.tree.map(lambda old, new: 0.99 * old + 0.01 * new,
                       state.ema, online['encoder'])
    result = State(online, ema, opt)
    finite = jnp.all(jnp.stack([jnp.isfinite(a).all() for a in jax.tree.leaves(result)]))
    return result, value, optax.tree.norm(updates), finite


def shuffle(actions, rng):
    shuffled = actions.copy()
    for t in range(actions.shape[2]):
        for slot in range(2):
            shuffled[:, slot, t] = rng.permutation(actions[:, slot, t])
    return shuffled


def batches(panel, seed, arm):
    """One length per update. Yield train batch and changed counts [2,T]."""
    if arm not in ARMS or set(panel) != set(LENGTHS):
        raise ValueError('arm or train lengths')
    rng = np.random.Generator(np.random.PCG64(seed + 1000))
    noise = np.random.Generator(np.random.PCG64(seed + 2000))
    for _ in range(STEPS):
        rows = panel[int(rng.integers(1, 5))]
        idx = rng.integers(len(rows.x), size=BATCH)
        slots = rng.integers(2, size=(BATCH, 1)) ^ np.arange(2)
        ids = idx[:, None], slots
        actions = rows.actions[ids]
        used = shuffle(actions, noise) if arm == 'S' else actions
        yield Batch(rows.x[idx], used, rows.successors[ids]), (used != actions).sum(axis=0)


def geometry(rows):
    """Population statistics, including defined failure values for zero trace."""
    x = np.asarray(rows, np.float64)
    if x.shape != (8, 32) or not np.isfinite(x).all():
        raise ValueError('missing or nonfinite slice')
    centered = x - x.mean(0)
    cov = centered.T @ centered / len(x)
    eig = np.maximum(np.linalg.eigvalsh(cov), 0)
    p = eig[eig > 0] / eig.sum() if eig.sum() else np.array([])
    rank = int((eig > 1e-5 * eig.max()).sum())
    effective = float(np.exp(-p @ np.log(p))) if p.size else 0.0
    variance = float(np.trace(cov) / 32)
    spread = float(np.square(x[:, None] - x).sum() / (8 * 7))
    return dict(rank=rank, effective=effective, variance=variance, spread=spread,
                passed=rank >= 6 and effective >= 4 and variance >= 0.01 and spread >= 0.5)


def validate(panel):
    if set(panel) != set(LENGTHS):
        raise ValueError('missing train length')
    for length, (x, a, y) in panel.items():
        if (not len(x) or x.shape != (len(x), 8) or x.dtype != np.float32
                or not np.isin(x, (0, 1)).all() or not (x.sum(1) == 1).all()
                or a.shape != (len(x), 2, length) or y.shape != a.shape
                or a.dtype.kind not in 'iu' or y.dtype.kind not in 'iu'
                or a.min() < 0 or a.max() >= 12 or y.min() < 0 or y.max() >= 8
                or (a[:, 0, 0] == a[:, 1, 0]).any() or (a[:, 0, 1:] != a[:, 1, 1:]).any()
                or (y[:, 0, -1] == y[:, 1, -1]).any()):
            raise ValueError(f'invalid train rows at length {length}')
    first = panel[1]
    cells = first.x.argmax(1)[:, None] * 12 + first.actions[:, :, 0]
    if np.unique(cells).size != 96:
        raise ValueError('missing start/color cell')


@partial(jax.jit, static_argnames=('arm',))
def _measure(online, ema, batch, arm):
    pred = predict_batch(online, batch)
    goals = goal_book(online, ema, arm)[batch.successors[:, :, -1]]
    s = scores(pred[:, :, -1], goals, arm)
    margins = s[:, 0, 0] - s[:, 0, 1], s[:, 1, 1] - s[:, 1, 0]
    finite = jnp.isfinite(pred).all() & jnp.isfinite(s).all()
    return loss(online, ema, batch, arm), (jnp.minimum(*margins) > 1e-6).sum(), finite


def diagnostics(state, panel, arm):
    """Clean train-only census. Final floors apply to every slice, including S."""
    validate(panel)
    online, ema, _ = state
    slices = {'goal': geometry(goal_book(online, ema, arm))}
    starts = jnp.eye(8, dtype=jnp.float32)
    colors = jnp.arange(12)[:, None, None].repeat(8, axis=1)
    preds = rollout(online, jnp.broadcast_to(starts, (12, 8, 8)), colors)
    for i, rows in enumerate(np.asarray(preds)):
        slices[str(i)] = geometry(rows[:, 0])
    failures = [k for k, v in slices.items() if not v['passed']]
    metrics = {}
    for length, rows in panel.items():
        value, correct, finite = _measure(online, ema, rows, arm)
        if not finite or not np.isfinite(value):
            raise ValueError(f'nonfinite train measure at length {length}')
        accuracy = int(correct) / len(rows.x)
        metrics[str(length)] = dict(loss=float(value), accuracy=accuracy, forks=len(rows.x))
        if arm != 'S' and accuracy < 0.80:
            failures.append(f'choice-{length}')
    return dict(slices=slices, lengths=metrics, failures=failures,
                online_encoder=geometry(encode(online['encoder'], starts)))


def fit(panel, seed, arm, progress=None):
    """One final fit. Callback(step, report) may abort, e.g. for A3F's time cap.

    Caller verifies panel provenance/completeness and seals the entire cohort
    before any held access. This module never opens a split or grants access.
    """
    if seed not in SEEDS or arm not in ARMS:
        raise ValueError('unknown fit')
    initial = state = init(seed)
    history = {'0': dict(diagnostics(state, panel, arm), update_norm=0., finite=True)}
    changes = {str(n): np.zeros((2, n), np.int64) for n in LENGTHS}
    counts = dict.fromkeys(changes, 0)
    for step, (batch, changed) in enumerate(batches(panel, seed, arm), 1):
        state, value, norm, finite = update(state, batch, arm)
        if not bool(finite) or not np.isfinite([float(value), float(norm)]).all():
            raise ValueError(f'nonfinite {arm}/{seed}/{step}')
        key = str(batch.actions.shape[-1])
        changes[key] += changed
        counts[key] += BATCH
        if step in (750, STEPS):
            history[str(step)] = dict(diagnostics(state, panel, arm), update_norm=float(norm),
                                      finite=True, last_batch_loss_before_update=float(value))
        if progress is not None:
            progress(step, history.get(str(step)))
    failures = history[str(STEPS)]['failures'].copy()
    if all(np.array_equal(a, b) for a, b in zip(jax.tree.leaves(initial.online),
                                                jax.tree.leaves(state.online), strict=True)):
        failures.append('unchanged')
    fractions = {k: (v / counts[k]).tolist() for k, v in changes.items() if counts[k]}
    if len(fractions) != len(LENGTHS):
        failures.append('missing sampled length')
    return state, dict(arm=arm, seed=seed, history=history, forks=counts,
                       changed_fractions=fractions, failures=failures)


def _archive(state, arm, seed, manifest_id):
    """manifest_id = readiness.identity(frozen_manifest), supplied by the runner."""
    if (arm not in ARMS or seed not in SEEDS or len(manifest_id) != 64
            or any(c not in '0123456789abcdef' for c in manifest_id)):
        raise ValueError('invalid checkpoint identity')
    arrays = dict(version=1, arm=arm, seed=seed, manifest=manifest_id, step=STEPS)
    for group, tree in zip(State._fields, state, strict=True):
        arrays.update({f'{group}_{i}': a for i, a in enumerate(jax.tree.leaves(tree))})
    return {k: np.asarray(v) for k, v in arrays.items()}


def save_checkpoint(path, state, arm, seed, manifest_id):
    if int(state.opt[0].count) != STEPS:
        raise ValueError('not final')
    arrays = _archive(state, arm, seed, manifest_id)
    if not all(np.isfinite(v).all() for v in arrays.values() if v.dtype.kind == 'f'):
        raise ValueError('nonfinite checkpoint')
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('xb') as f:
        np.savez(f, **arrays)
    tmp.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_checkpoint(path, arm, seed, manifest_id, digest):
    """Require the sealed SHA-256, including EMA and optimizer, before parsing."""
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError('checkpoint digest mismatch')
    template = init(seed)
    expected = _archive(template, arm, seed, manifest_id)
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        if sorted(archive.files) != sorted(expected):
            raise ValueError('checkpoint keys')
        leaves = []
        for k, ref in expected.items():
            v = archive[k]
            if v.dtype != ref.dtype or v.shape != ref.shape:
                raise ValueError(f'checkpoint schema: {k}')
            if '_' not in k:
                if not np.array_equal(v, ref):
                    raise ValueError(f'checkpoint identity: {k}')
            else:
                if not np.isfinite(v).all():
                    raise ValueError(f'nonfinite checkpoint: {k}')
                leaves.append(jnp.asarray(v))
    state = jax.tree.unflatten(jax.tree.structure(template), leaves)
    if int(state.opt[0].count) != STEPS:
        raise ValueError('not final')
    return state

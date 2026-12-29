"""Frozen post-command selector, repeated failures and a goal update."""
from pathlib import Path
import argparse
import json

import jax
import jax.numpy as jnp
import numpy as np

from experiments import exchange_control, exchange_fit, role_discrete, undo_fit
from jepa_play import predictive


def plan(op, head, w, start, first_goal, later_goal, error, dropped, once):
    """The sensor and the new requested state are the only feedback channels."""
    b, n, _ = start.shape
    z = predictive.encode(op, start)
    rows = jnp.arange(b)[:, None]
    slots = jnp.arange(n)[None]
    proj = undo_fit.projection()
    goals = (predictive.encode(op, first_goal), predictive.encode(op, later_goal))

    def step(state, inputs):
        actual, belief, done, used = state
        tick, noise, failure = inputs
        target = jnp.where(tick == 0, goals[0], goals[1])
        cmd = exchange_control.select(head, belief, target)
        active = (~done) & (cmd > 0)
        pair = jnp.stack(jnp.divmod(jnp.where(active, cmd - 1, 0), n), axis=1)
        left, right = pair[:, :1], pair[:, 1:]
        flags = ((slots == left) | (slots == right)).astype(jnp.float32)
        forecast = role_discrete.hard_step(op, belief, flags)
        source = jnp.where(slots == left, right, jnp.where(slots == right, left, slots))
        actual = jnp.where((active & ~failure)[:, None, None], actual[rows, source], actual)

        def sample(h):
            return exchange_control._safe_normalize(h[rows, pair]) @ proj

        evidence = sample(actual) + noise
        margin = undo_fit.margin(w, sample(belief), sample(forecast), evidence)
        undo = active & (margin > 0) & ~(once & used)
        belief = jnp.where((active & ~undo)[:, None, None], forecast, belief)
        trace = jnp.where(done, -1, cmd), undo, jnp.where(active, margin, 0.)
        return (actual, belief, ~active, used | undo), trace

    blank = jnp.zeros(b, bool)
    _, trace = jax.lax.scan(step, (z, z, blank, blank), (jnp.arange(len(error)), error, dropped))
    return tuple(a.T for a in trace)


def grade(tape, undo, n, shift, failures):
    """The simulated mechanism executes commands regardless of the controller's belief."""
    b = len(tape)
    physical = np.tile(np.arange(n), (b, 1))
    stop = np.zeros(b, bool)
    if failures.shape != (n+4,) or tape.shape != (b, n+4) or undo.shape != tape.shape:
        raise ValueError('bad time axis')
    for t, cmd in enumerate(tape.T):
        if not np.array_equal(stop, cmd == -1) or (cmd < -1).any():
            raise ValueError('bad STOP sequence')
        stop |= cmd == 0
        rows = np.flatnonzero(cmd > 0)
        left, right = np.divmod(cmd[rows] - 1, n)
        if not ((left < right) & (right < n)).all() or undo[cmd <= 0, t].any():
            raise ValueError('invalid action')
        if not failures[t]:
            physical[rows, left], physical[rows, right] = physical[rows, right], physical[rows, left]
    goal = np.roll(np.arange(n), -shift)
    good = stop & (physical == goal).all(axis=1)
    missed = (tape > 0) & failures[None, :]
    return dict(correct=int(good.sum()), wrong=int((stop & ~good).sum()), timeout=int((~stop).sum()),
                extra=int((undo & ~missed).sum()), overlooked=int((missed & ~undo).sum()),
                absent=int((failures[None, :] & (tape <= 0)).sum()))


def eligible(record, b):
    for arms in record.values():
        a = arms['learned']
        if (100*a['correct'] < 99*b or a['wrong'] or a['extra'] or a['overlooked']
                or a['absent'] or a['clean_changes']):
            return False
    joint = record['change-fail']
    return all(4*(joint['learned']['correct'] - joint[c]['correct']) >= b
               for c in ('blind', 'fixed', 'once'))


def run(root, bank, out, dev):
    if jax.default_backend() != 'gpu' or len(jax.devices()) != 1:
        raise RuntimeError('one leased GPU required')
    if bank.shape != (32, 32) or not np.isfinite(bank).all():
        raise ValueError('canonical bank required')
    out.mkdir(exist_ok=False, parents=True)
    roll = jax.jit(plan)
    b = 16 if dev else 256
    raw, summary = {}, {}
    for n in (5, 8):
        rng = np.random.default_rng(11 if dev else 947500+n)
        ids = np.stack([rng.choice(32, n, replace=False) for _ in range(b)])
        raw[f'ids-{n}'] = ids
        x = bank[ids]
        initial = np.roll(x, -1, axis=1)
        rng = np.random.default_rng(11 if dev else 947800+n)
        noise = rng.normal(0, .02, (n+4, b, 2, 8)).astype('f4')
        for seed in (11, 12, 13):
            op = exchange_fit.load_operator(root/'ops'/f'jepa-{seed}.npz')
            head = exchange_fit.load_operator(root/'heads'/f'head-{seed}.npz')
            w = exchange_fit.load_operator(root/'undo'/f'learned-{seed}.npz')['w']
            prefix = f'{n}-{seed}'
            record = {}
            first = None
            for update in (False, True):
                for drop in (False, True):
                    case = ('change' if update else 'same') + ('-fail' if drop else '-clean')
                    failures = np.zeros(n+4, bool)
                    failures[[0, 2]] = drop
                    arms = {}
                    for arm, matrix in [('blind', jnp.zeros_like(w)), ('learned', w), ('fixed', w),
                                        ('once', w), ('authored', jnp.eye(8))]:
                        target = np.roll(x, -2, axis=1) if update and arm != 'fixed' else initial
                        trace = roll(op, head, matrix, x, initial, target, noise, failures, arm == 'once')
                        tape, undo, margins = map(np.asarray, trace)
                        if not np.isfinite(margins).all():
                            raise ValueError('nonfinite margin')
                        if first is None:
                            first = tape[:, 0]
                        np.testing.assert_array_equal(tape[:, 0], first)
                        if arm == 'blind':
                            control = tape
                        a = grade(tape, undo, n, 2 if update else 1, failures)
                        a['clean_changes'] = 0 if drop else int((tape != control).any(axis=1).sum())
                        if update:
                            reference = raw[f'{prefix}-{case.replace("change", "same")}-{arm}-tape']
                            changed = tape != reference
                            a['first_difference'] = np.bincount(
                                np.where(changed.any(1), changed.argmax(1)+1, 0), minlength=n+5).tolist()
                        for k, v in zip(('tape', 'undo', 'margin'), (tape, undo, margins), strict=True):
                            raw[f'{prefix}-{case}-{arm}-{k}'] = v
                        arms[arm] = a
                    record[case] = arms
            summary[prefix] = dict(record=record, passed=not dev and eligible(record, b))
        print(n, 'complete', flush=True)
    np.savez_compressed(out/'raw.npz', **raw)
    (out/'scores.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('bank', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--dev', action='store_true')
    args = p.parse_args()
    with jax.default_matmul_precision('highest'):
        run(args.root, np.load(args.bank, allow_pickle=False), args.out, args.dev)

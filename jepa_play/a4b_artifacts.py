"""A4F train-state format and artifact checks shared by fit and admission."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np


def digest(arrays):
    return sha256(b''.join(np.asarray(a).tobytes() for a in arrays)).hexdigest()


def identity(params, draws):
    return dict(values=sum(a.size for a in params), sha256=digest(params),
                sampler_sha256={k: digest([v]) for k, v in draws._asdict().items()})


def encode(key, step, state):
    # Four FP32 leaves each for params, Adam mu and nu. The sampler is a
    # deterministic function of seed and next_draw; no mutable PRNG stream.
    buf = BytesIO()
    np.savez(buf, key=key, count=step, next_draw=step,
             **{f'{name}{i}': a for name, group in zip('pmv', state, strict=True)
                for i, a in enumerate(group)})
    return buf.getvalue()


def decode(data, key, initial):
    with np.load(BytesIO(data), allow_pickle=False) as z:
        names = {f'{name}{i}' for name in 'pmv' for i in range(len(initial))}
        if set(z.files) != names | {'key', 'count', 'next_draw'} or z['key'].item() != key:
            raise ValueError('invalid optimizer checkpoint')
        step = z['count'].item()
        if type(step) is not int or step < 0 or z['next_draw'].item() != step:
            raise ValueError('bad optimizer cursor')
        state = tuple(tuple(z[f'{name}{i}'] for i in range(len(initial))) for name in 'pmv')
        for group in state:
            for a, ref in zip(group, initial, strict=True):
                if a.shape != ref.shape or a.dtype != np.float32 or not np.isfinite(a).all():
                    raise ValueError('invalid optimizer leaf')
        if any((v < 0).any() for v in state[2]) or (step and not any(v.any() for v in state[2])):
            raise ValueError('invalid Adam second moment')
        return step, state


def summary(step, state, loss, terms, gradients):
    arrays = [*gradients, *terms, loss, *state[0], *state[1], *state[2]]
    if not all(np.isfinite(a).all() for a in arrays):
        raise ValueError('nonfinite loss, gradient or Adam state')
    return dict(update=step, loss=float(loss), terms=terms.tolist(),
                grad_max=max(float(np.abs(a).max()) for a in gradients),
                grad_sha256=digest(gradients), state_sha256=[digest(group) for group in state])


def verify(key, record, fit, expected, checked, pin, dry_pin):
    from jepa_play import a4b_policy as p

    def read(item):
        return checked(Path(item['path']), item['sha256'])

    seal = json.loads(read(record))
    _, seed = key.split(':')
    pilot = json.loads(read(seal['pilot']))
    seconds = seal['cpu_seconds']
    if (pilot['pin'] != pin or pilot['dry'] != dry_pin or not 0 < pilot['cpu_seconds']
            or not 0 < seconds or not np.isfinite(seconds)):
        raise ValueError('invalid process timing')
    projected, full = projections(pilot, fit)
    if pilot['projected_cpu_hours'] != projected or pilot['full_cpu_hours'] != full:
        raise ValueError('invalid pilot projection')
    initial = tuple(map(np.asarray, p.initialize(int(seed))))
    if (seal['key'] != key or seal['identity'] != expected or digest(initial) != expected['sha256']
            or seal['admission_sha256'] != pin or seal['dry_sha256'] != dry_pin
            or seal['optimizer'] != seal['checkpoint']):
        raise ValueError(f'unresolved: invalid fit {key}')
    step, state = decode(read(seal['checkpoint']), key, initial)
    cursor = json.loads(read(seal['rng']))
    if (cursor != dict(key=key, next_draw=step, sampler_sha256=expected['sampler_sha256'])
            or step != fit['updates']):
        raise ValueError('not final sampler/checkpoint')
    rows = [json.loads(line) for line in read(seal['log']).splitlines()]
    if (len(rows) != step or [r['update'] for r in rows] != list(range(1, step+1))
            or rows[-1]['state_sha256'] != [digest(group) for group in state]):
        raise ValueError('incomplete log or final seal mismatch')
    losses = np.asarray([r['loss'] for r in rows], dtype=float)
    terms = np.asarray([r['terms'] for r in rows], dtype=float)
    maxima = np.asarray([r['grad_max'] for r in rows], dtype=float)
    proof = json.loads(read(seal['resume']))
    # The producer runs the same final two draws twice: continuously and from
    # the serialized rolling state. Compare all loss, gradient and state hashes.
    exact = (proof['start'] == rows[-3]['state_sha256'] and proof['rows'] == rows[-2:])
    delta = np.sqrt(sum(np.square(a.astype(float)-b).sum() for a, b in zip(state[0], initial)))
    n = fit['loss_window']
    return dict(cpu_hours=max(projected, full), finite_gradients=bool(np.isfinite(maxima).all() and (maxima >= 0).all()),
                finite_losses=bool(np.isfinite(losses).all() and np.isfinite(terms).all()
                                   and terms.shape == (step, 2)
                                   and np.allclose(terms.sum(1), losses, rtol=1e-6)),
                exact_resume=exact, delta_norm=float(delta), last_update=step,
                loss_change=float(losses[-n:].mean() - losses[:n].mean())), seconds, pilot


def projections(sample, fit):
    from jepa_play.a4b_gate import cohort, prior

    warm, steady = sample['cpu_seconds_0_50'], sample['cpu_seconds_50_100']
    previous = sample['previous_cpu_seconds']
    if (sample['updates'] != 100 or sample['cpu_unit'] != 'process'
            or not all(np.isfinite(t) and t > 0 for t in (warm, steady, sample['wall_seconds']))
            or not np.isfinite(previous) or previous < 0
            or sample['cpu_seconds'] - warm != steady):
        raise ValueError('invalid pilot timing')
    # A4FC specifies 30 blocks. Also enforce A3FD's remaining-work rule:
    # A4b has 2048 updates, not A3's 1500. Neither gate can waive the other.
    return tuple((prior(fit) + previous + len(cohort(fit)) * (warm + 2 * steady * blocks)) / 3600
                 for blocks in (30, (fit['updates'] - 50) / 50))

"""A4F | A4b | build | Can the locked four-arm fit enforce admission and recovery?

Run via tools/a4_fits.sh. Only register TRAIN arrays are decoded. The frozen
register supplied winner tables offline; gradients reach only the A4C policy.
"""

import argparse
import fcntl
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import resource
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

from jepa_play import a4b_artifacts as art, a4b_gate as gate, a4b_policy as p
from jepa_play.a4b_caller import check_slots, display, flags


def write(path, value):
    data = value if isinstance(value, bytes) else json.dumps(value, allow_nan=False, sort_keys=True).encode()
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_bytes(data)
    tmp.replace(path)
    return dict(path=str(path.resolve()), sha256=sha256(data).hexdigest())


def load(path):
    return json.loads(path.read_bytes())


def train_arrays(base, spec, fit):
    def read(name):
        key = 'train/' + name + '.npy'
        data = gate.checked(base / spec['panels']['register']['seal'] / key,
                            spec['inputs']['register'][key])
        return np.load(BytesIO(data), allow_pickle=False)

    scores, truth = read('scores'), read('truth')
    check_slots(truth, fit['histories'])
    display(scores)
    if len(scores) != len(truth):
        raise ValueError('incomplete train input')
    return scores, truth


def batch(draws, i, modes, public, scores, truth):
    history, world, mode, probe = (a[i] for a in draws)
    online, trusted = public[mode].T
    reply = np.full_like(probe, -1)
    active = online & (mode != modes.index('missing'))
    source = np.where(mode == modes.index('untrusted-lie'), 1-world, world)
    reply[active] = truth[history[active], source[active], 1+probe[active]]
    return scores[history], online, trusted, probe, reply


def make_update(config):
    adam = optax.scale_by_adam(b1=config['b1'], b2=config['b2'], eps=config['epsilon_outside'],
                               eps_root=config['epsilon_inside'])
    grad = jax.value_and_grad(p.objective, has_aux=True)

    @jax.jit
    def update(state, i, data, arm):
        params, mu, nu = state
        (loss, terms), gradients = grad(params, *data, arm)
        direction, moments = adam.update(gradients, optax.ScaleByAdamState(i, mu, nu))
        params = jax.tree.map(lambda a, d: a - config['lr'] * d, params, direction)
        return (params, moments.mu, moments.nu), loss, terms, gradients

    return update


def cpu_seconds(who):
    usage = resource.getrusage(who)
    return usage.ru_utime + usage.ru_stime


def check_pilot(sample, fit, pins, rule):
    hours = art.projections(sample, fit)
    if (sample['pin'] != pins['pin'] or sample['dry'] != pins['receipt_pin']
            or hours != (sample['projected_cpu_hours'], sample['full_cpu_hours'])
            or not gate.passes(rule, max(hours))):
        raise ValueError('pilot over cap or unpaired')


class Budget:
    """Process lifetime CPU, including waited children, startup and restarts."""

    def __init__(self, out, directory, rule, start, prior=0.):
        self.prior, self.limit = prior, float('inf')
        self.out, self.path, self.rule = out, directory / 'cpu.json', rule
        self.previous = load(self.path)['seconds'] if self.path.exists() else 0.
        reservation = directory / 'reservation.json'
        if reservation.exists():
            attempt = load(reservation)
            if attempt['start'] != start or os.sched_getaffinity(0) != {attempt['cpu']}:
                raise ValueError('wrong lane or attempt')
            self.previous = attempt['previous']
            self.limit = attempt['limit']
        self.start = start

    def charge(self):
        elapsed = (time.monotonic_ns()-self.start)/1e9
        own = cpu_seconds(resource.RUSAGE_SELF)
        children = cpu_seconds(resource.RUSAGE_CHILDREN)
        self.cpu, self.wall = own + children, elapsed
        seconds = self.previous + self.cpu
        write(self.path, dict(seconds=seconds, launch_ns=self.start, wall_seconds=elapsed,
                              self_cpu_seconds=own, children_cpu_seconds=children))
        total = self.prior + sum(load(path)['seconds'] for path in self.out.glob('*/cpu.json'))
        if self.cpu > self.limit or not gate.passes(self.rule, total/3600):
            raise ValueError('actual CPU cap: stop incomplete')
        return seconds


def fit_one(out, arm, seed, start, **pins):
    spec, admission = gate.admit('fit', **pins)
    fit = admission['fit']
    key = f'{arm}:{seed}'
    expected = gate.cohort(fit)[key]
    rule = spec['groups']['G7']['rules']['cpu_hours']
    directory = out / key
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (directory / 'receipt.json').exists() and (directory / 'last.npz').exists():
            raise ValueError('already sealed')
        budget = Budget(out, directory, rule, start, gate.prior(fit))
        try:
            budget.charge()
            return run(directory, budget, spec, fit, key, expected, pins)
        finally:
            budget.charge()


def run(directory, budget, spec, fit, key, expected, pins):
    arm, seed = key.split(':')
    seed = int(seed)
    pilot = directory.parent / 'pilot.json'
    first = key == 'P:41'
    if not first or pilot.exists():
        check_pilot(load(pilot), fit, pins, budget.rule)
    jax.config.update('jax_default_matmul_precision', fit['precision'])
    if jax.default_backend() != 'cpu' or jax.config.x64_enabled or p.H != fit['width']:
        raise ValueError('expected CPU FP32 A4C')
    base = Path(pins.get('granite') or os.environ['A4B_GRANITE'])
    scores, truth = train_arrays(base, spec, fit)
    initial = tuple(map(np.asarray, p.initialize(seed)))
    draws = p.schedule(seed)
    if (art.identity(initial, draws) != expected or expected['values'] != fit['trainable']
            or any(a.shape != (fit['updates'], fit['batch']) for a in draws)):
        raise ValueError('init/sampler mismatch')
    public = np.array([flags(m) for m in fit['modes']])
    update = make_update(fit['adam'])
    end = fit['updates']
    rolling, log = directory / 'recovery.npz', directory / 'updates.jsonl'
    zeros = tuple(map(np.zeros_like, initial))
    cursor, state = 0, (initial, zeros, zeros)
    if rolling.exists():
        cursor, state = art.decode(rolling.read_bytes(), key, initial)
    rows = [json.loads(line) for line in log.read_bytes().splitlines()] if log.exists() else []
    if (not cursor <= len(rows) <= end or cursor > end-2 or
            (cursor and rows[cursor-1]['state_sha256'] != [art.digest(a) for a in state])):
        raise ValueError('damaged recovery point')
    measuring = first and not pilot.exists()
    if measuring:
        # Replay the verified prefix after interruption so both samples belong
        # to one process. The abandoned attempt stays in the reservation ledger.
        cursor, state = 0, (initial, zeros, zeros)

    def advance(i, current):
        data = batch(draws, i, fit['modes'], public, scores, truth)
        new, loss, terms, gradients = jax.device_get(update(current, jnp.int32(i), data, p.ARMS.index(arm)))
        return new, art.summary(i+1, new, loss, terms, gradients)

    with log.open('a') as stream:
        for i in range(cursor, end):
            if (i % 32 == 0 and i < end-2) or i == end-2:
                write(rolling, art.encode(key, i, state))
            state, row = advance(i, state)
            if i < len(rows):
                if rows[i] != row:
                    raise ValueError('recovery trajectory mismatch')
            else:
                stream.write(json.dumps(row, allow_nan=False) + '\n')
                stream.flush()
                rows.append(row)
            budget.charge()
            if measuring and i == 49:
                warm = budget.cpu
            if measuring and i == 99:
                sample = dict(pin=pins['pin'], dry=pins['receipt_pin'], updates=100,
                              cpu_unit='process', cpu_seconds=budget.cpu, wall_seconds=budget.wall,
                              previous_cpu_seconds=budget.previous, cpu_seconds_0_50=warm,
                              cpu_seconds_50_100=budget.cpu-warm)
                sample['projected_cpu_hours'], sample['full_cpu_hours'] = art.projections(sample, fit)
                write(pilot, sample)
                check_pilot(sample, fit, pins, budget.rule)

    # Exercise the actual deserializer and optimizer continuation, not a flag.
    cursor, restored = art.decode(rolling.read_bytes(), key, initial)
    proof = dict(start=[art.digest(a) for a in restored], rows=[])
    for i in range(cursor, end):
        restored, row = advance(i, restored)
        proof['rows'].append(row)
    if proof['rows'] != rows[-2:]:
        raise ValueError('not exactly resumable')
    final = art.encode(key, end, state)
    # A missing final file with an existing commit may only be reconstructed
    # byte-for-byte, never replaced with a new receipt or a new training choice.
    committed = [path for path in directory.glob('prepared.*') if not path.name.endswith('.tmp')]
    if committed:
        source, = committed
        record = json.loads(gate.checked(source, source.suffix[1:]))
        if sha256(final).hexdigest() != record['checkpoint']['sha256']:
            raise ValueError('reconstructed checkpoint differs')
        return write(directory / 'last.npz', final)
    checkpoint = write(directory / 'last.npz', final)
    record = dict(key=key, admission_sha256=pins['pin'], dry_sha256=pins['receipt_pin'],
                  identity=expected, checkpoint=checkpoint, optimizer=checkpoint,
                  log=dict(path=str(log.resolve()), sha256=sha256(log.read_bytes()).hexdigest()),
                  rng=write(directory / 'rng.json', dict(key=key, next_draw=end,
                            sampler_sha256=expected['sampler_sha256'])),
                  resume=write(directory / 'resume.json', proof), cpu_seconds=budget.charge(),
                  pilot=dict(path=str(pilot.resolve()), sha256=sha256(pilot.read_bytes()).hexdigest()))
    # Commit the exact bytes before publishing either half of the receipt pair.
    data = json.dumps(record, allow_nan=False, sort_keys=True).encode()
    prepared = directory / ('prepared.' + sha256(data).hexdigest())
    write(prepared, data)
    receipt = write(directory / 'receipt.json', data)
    write(directory / 'receipt.sha256', (receipt['sha256'] + '  receipt.json\n').encode())
    rolling.unlink()
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--arm', required=True, choices=p.ARMS)
    parser.add_argument('--seed', required=True, type=int, choices=p.SEEDS)
    parser.add_argument('--start-ns', required=True, type=int)
    parser.add_argument('--pin', required=True)
    parser.add_argument('--dry-pin', required=True)
    args = parser.parse_args()
    if (len(os.sched_getaffinity(0)) != 1 or os.getenv('JAX_PLATFORMS') != 'cpu'
            or any(os.getenv(k) != '1' for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'))
            or not (args.out / f'{args.arm}:{args.seed}' / 'reservation.json').exists()
            or not 0 < args.start_ns <= time.monotonic_ns()):
        parser.error('use the pinned one-core launcher')
    result = fit_one(args.out, args.arm, args.seed, args.start_ns, pin=args.pin, receipt_pin=args.dry_pin,
                     receipt=gate.ROOT / 'notes/results/a4b-dry-v1.json')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()

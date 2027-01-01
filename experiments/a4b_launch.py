"""A4FC | A4b | build S | Can four pinned fits enforce a process CPU cap?"""

from concurrent.futures import ThreadPoolExecutor
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

from experiments.a4b_fit import art, check_pilot, cpu_seconds, gate, load, write


def retained(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f'conflicting retained seal: {path}')
    else:
        write(path, data)


def recover(out, key, fit, pins):
    directory = out / key
    receipt, side = directory / 'receipt.json', directory / 'receipt.sha256'
    prepared = [p for p in directory.glob('prepared.*') if not p.name.endswith('.tmp')]
    if not prepared:
        if receipt.exists() or side.exists():
            raise ValueError('uncommitted receipt; cannot infer an independent seal')
        return None
    source, = prepared
    digest = source.suffix[1:]
    data = gate.checked(source, digest)
    checksum = (digest + '  receipt.json\n').encode()
    if side.exists() and side.read_bytes() != checksum:
        raise ValueError('conflicting retained seal')
    ref = dict(path=str(receipt.resolve()), sha256=digest)
    if (out / 'cohort.json').exists() and load(out / 'cohort.json')['records'][key] != ref:
        raise ValueError('conflicting cohort seal')
    # Verify the original final state before restoring any interrupted publication.
    record = json.loads(data)
    for name, file in [('checkpoint', 'last.npz'), ('rng', 'rng.json'), ('resume', 'resume.json'),
                       ('log', 'updates.jsonl'), ('pilot', '../pilot.json')]:
        if record[name]['path'] != str((directory / file).resolve()):
            raise ValueError('foreign artifact')
    if not (directory / 'last.npz').exists():
        gate.checked(directory / 'updates.jsonl', record['log']['sha256'])
        return None
    art.verify(key, dict(ref, path=str(source)), fit, gate.cohort(fit)[key], gate.checked,
               pins['pin'], pins['receipt_pin'])
    if receipt.exists() and receipt.read_bytes() != data:
        stale = receipt.read_bytes()
        retained(directory / ('stale.' + sha256(stale).hexdigest()), stale)
        print('restoring stale receipt from verified final state:', key, flush=True)
        write(receipt, data)
    retained(receipt, data)
    retained(side, checksum)
    (directory / 'recovery.npz').unlink(missing_ok=True)
    return ref


def charged(out):
    # An uncollected process (including a dead supervisor) costs its entire
    # reservation. No subsequent launcher can enter while a child owns the lock.
    costs = {}
    for path in out.glob('*/reservation.json'):
        item = load(path)
        seconds = item['previous'] + item.get('cpu_seconds', item['limit'])
        if ('elapsed' in item or not math.isfinite(seconds) or item['previous'] < 0
                or seconds <= item['previous']):
            raise ValueError('invalid reservation')
        costs[path.parent.name] = seconds
    return costs


def observe(path, lock, command):
    # One fresh observer per child: RUSAGE_CHILDREN belongs to the whole
    # process, so taking deltas in concurrent launcher threads mixes lanes.
    attempt = load(path)
    before = cpu_seconds(resource.RUSAGE_CHILDREN)
    result = subprocess.run(command, pass_fds=(lock,))
    attempt['cpu_seconds'] = cpu_seconds(resource.RUSAGE_CHILDREN) - before
    attempt['wall_seconds'] = (time.monotonic_ns()-attempt['start'])/1e9
    write(path, attempt)
    result.check_returncode()
    if not 0 < attempt['cpu_seconds'] <= attempt['limit']:
        raise ValueError('reservation exceeded or missing charge')


def worker(out, key, cpu, limit, previous, pins, lock):
    directory = out / key
    directory.mkdir(exist_ok=True)
    arm, seed = key.split(':')
    path = directory / 'reservation.json'
    attempt = dict(previous=previous, cpu=cpu, limit=limit, start=time.monotonic_ns())
    write(path, attempt)
    subprocess.run([sys.executable, '-B', '-m', 'experiments.a4b_launch', '--observe', path, str(lock),
                    'prlimit', f'--cpu={int(limit)-1}', '--', 'taskset', '-c', str(cpu),
                    sys.executable, '-B', '-m', 'experiments.a4b_fit', '--out', out,
                    '--arm', arm, '--seed', seed, '--start-ns', str(attempt['start']),
                    '--pin', pins['pin'], '--dry-pin', pins['receipt_pin']], pass_fds=(lock,), check=True)


def seal(out, spec, fit, records, pins):
    gate.readiness(spec, fit, records, pin=pins['pin'], receipt_pin=pins['receipt_pin'])
    costs = charged(out)
    if costs.keys() != records.keys() or not gate.passes(
            spec['groups']['G7']['rules']['cpu_hours'], (gate.prior(fit)+sum(costs.values()))/3600):
        raise ValueError('missing or excessive aggregate charges')
    if any(costs[k] < load(Path(ref['path']))['cpu_seconds'] for k, ref in records.items()):
        raise ValueError('undercharged fit')
    # Paths and clock readings are run-specific, not part of trajectory equality.
    digests = {key: {k: v['sha256'] for k, v in load(Path(ref['path'])).items()
                     if k in ('checkpoint', 'rng', 'log', 'resume')} for key, ref in records.items()}
    data = json.dumps(dict(records=records, digests=digests), sort_keys=True).encode()
    retained(out / 'cohort.json', data)
    retained(out / 'cohort.sha256', (sha256(data).hexdigest() + '  cohort.json\n').encode())
    return digests


def launch(out, **pins):
    spec, admission = gate.admit('fit', **pins)
    fit = admission['fit']
    cpus = fit['cpu_list']
    if (fit['concurrency'] != len(cpus) or len(set(cpus)) != 4 or fit['cores'] != 1
            or fit['precision'] != 'highest' or not set(cpus) <= os.sched_getaffinity(0)):
        raise ValueError('need approved four pinned CPUs')
    rule = spec['groups']['G7']['rules']['cpu_hours']
    cap = rule['threshold'] * 3600 - gate.prior(fit)
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'launcher.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        records = {k: recover(out, k, fit, pins) for k in gate.cohort(fit)}
        pending = [k for k, ref in records.items() if not ref and k != 'P:41']
        waves = [['P:41']] if not records['P:41'] else []
        waves.extend(pending[i:i+4] for i in range(0, len(pending), 4))
        for wave in waves:
            if wave != ['P:41'] or (out / 'pilot.json').exists():
                check_pilot(load(out / 'pilot.json'), fit, pins, rule)
            costs = charged(out)
            # Reserve the entire wave before launching. Never borrow another
            # lane's outstanding CPU. Leave a second for RLIMIT_CPU granularity.
            limit = min(cap // len(records), (cap-sum(costs.values())) // len(wave))
            if limit <= 1:
                raise ValueError('aggregate cap exhausted')
            with ThreadPoolExecutor(len(wave)) as pool:
                futures = [pool.submit(worker, out, k, cpu, limit, costs.get(k, 0), pins, lock.fileno())
                           for k, cpu in zip(wave, cpus)]
                for future in futures:
                    future.result()
            for k in wave:
                records[k] = recover(out, k, fit, pins)
                if not records[k]:
                    raise ValueError('missing final receipt')
        return seal(out, spec, fit, records, pins)


if __name__ == '__main__':
    if sys.argv[1] == '--observe':
        observe(Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4:])
        sys.exit(0)
    launch(Path(sys.argv[1]), pin=os.environ['A4B_PIN'], receipt_pin=os.environ['A4B_DRY_PIN'],
           receipt=gate.ROOT / 'notes/results/a4b-dry-v1.json')

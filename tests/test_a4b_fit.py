"""Synthetic TRAIN only. No real fit or held policy evaluation."""

from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pytest

from experiments import a4b_fit as f, a4b_launch as launcher
from test_a4b_gate import locked, digest


@pytest.fixture
def planted(locked, tmp_path, monkeypatch):
    spec, adm, seal = locked
    fit = adm['fit']
    fit.update(seeds=[41], arms=['P'], histories=8, updates=100, loss_window=10)
    spec['groups']['G7']['rules']['last_update']['threshold'] = 100
    truth = np.zeros((8, 2, 4), np.int8)
    truth[4:, 1, :3] = 1
    for name, a in [('truth', truth), ('scores', np.eye(8, dtype=np.float32)[truth])]:
        key = 'train/' + name + '.npy'
        path = tmp_path / spec['panels']['register']['seal'] / key
        path.parent.mkdir(exist_ok=True)
        np.save(path, a)
        spec['inputs']['register'][key] = digest(path)
    draws = f.p.Draws(*(a[:100].copy() for a in f.p.schedule(41)))
    draws.history[:] %= 8
    monkeypatch.setattr(f.p, 'schedule', lambda seed: draws)
    fit['identities'] = {'41': f.art.identity(f.p.initialize(41), draws)}
    args = seal()
    dry = dict(admission_sha256=args['pin'], setup_cpu_seconds=1., finite=True,
               split=fit['split'], updates=0, identities=fit['identities'], different_targets=4,
               seconds_per_batch={'P': .001}, timing_seed=41, batches_per_arm=fit['dry_batches'])
    dry['projected_cpu_hours'] = f.gate.projection(fit, dry)
    path = tmp_path / 'dry.json'
    args.update(receipt=path, receipt_pin=f.write(path, dry)['sha256'])
    return args


def test_first_update_interlock(planted, tmp_path):
    out = tmp_path / 'blocked'
    dry = f.load(planted['receipt'])
    dry['projected_cpu_hours'] = 4.
    planted['receipt_pin'] = f.write(planted['receipt'], dry)['sha256']
    with pytest.raises(ValueError, match='projection'):
        f.fit_one(out, 'P', 41, time.monotonic_ns(), **planted)
    planted.pop('receipt')
    with pytest.raises(ValueError, match='dry-pass'):
        f.fit_one(out, 'P', 41, time.monotonic_ns(), **planted)
    assert not out.exists()


def test_pilot_stops_cohort(planted, tmp_path, monkeypatch):
    out = tmp_path / 'expensive'
    calls = []
    advance = f.batch
    def costly(draws, i, *args):
        if i == 50:
            clock = f.cpu_seconds
            monkeypatch.setattr(f, 'cpu_seconds', lambda who: clock(who) + (200 if who == f.resource.RUSAGE_SELF else 0))
        return advance(draws, i, *args)

    def tiny(out, key, cpu, limit, previous, pins, lock):
        calls.append(key)
        f.fit_one(out, 'P', 41, time.monotonic_ns(), **pins)

    monkeypatch.setattr(f, 'batch', costly)
    monkeypatch.setattr(os, 'sched_getaffinity', lambda pid: {0, 1, 2, 3})
    monkeypatch.setattr(launcher, 'worker', tiny)
    with pytest.raises(ValueError, match='pilot over cap'):
        launcher.launch(out, **planted)
    sample = f.load(out / 'pilot.json')
    print('stopped at 100:', sample['projected_cpu_hours'], 'hours')
    assert sample['projected_cpu_hours'] > 3
    assert len((out / 'P:41/updates.jsonl').read_text().splitlines()) == 100
    assert not (out / 'P:41/receipt.json').exists()
    with pytest.raises(ValueError, match='pilot over cap'):
        launcher.launch(out, **planted)
    assert calls == ['P:41']


def test_sleeping_fit(tmp_path):
    directory = tmp_path / 'P:41'
    directory.mkdir()
    start = time.monotonic_ns()
    budget = f.Budget(tmp_path, directory, {'op': '<=', 'threshold': 3}, start)
    before = budget.charge()
    path = directory / 'reservation.json'
    f.write(path, dict(start=start, previous=0, limit=10))
    with (tmp_path / 'lock').open('a') as lock:
        launcher.observe(path, lock.fileno(), ['sleep', '0.5'])
    delta = budget.charge() - before
    observed = launcher.charged(tmp_path)['P:41']
    wall = f.load(path)['wall_seconds']
    print('sleep: trainer delta, observer, wall', delta, observed, wall)
    assert wall >= .5 and budget.wall >= .5
    assert 0 < observed <= delta + 1e-5 < .25


def test_projection_with_prior():
    fit = f.load(f.gate.ROOT / f.gate.ADMISSION)['fit']
    fit['prior_cpu_seconds'] = 100
    sample = dict(cpu_unit='process', updates=100, cpu_seconds=17, wall_seconds=300,
                  previous_cpu_seconds=2, cpu_seconds_0_50=12, cpu_seconds_50_100=5)
    short, full = f.art.projections(sample, fit)
    assert short == (102 + 20 * (12 + 2 * 5 * 30)) / 3600
    assert full == (102 + 20 * (12 + 2 * 5 * (2048-50)/50)) / 3600


def test_planted_fit(planted, tmp_path):
    out = tmp_path / 'tiny'
    result = f.fit_one(out, 'P', 41, time.monotonic_ns(), **planted)
    records = {'P:41': result}
    spec, adm = f.gate.admit('score', records=records, **planted)
    pilot = f.load(out / 'pilot.json')
    real = f.load(f.gate.ROOT / f.gate.ADMISSION)['fit']
    print('planted', result, pilot, 'scaled_cpu_hours', f.art.projections(pilot, real))
    assert not (out / 'P:41/recovery.npz').exists()
    with pytest.raises(ValueError, match='already sealed'):
        f.fit_one(out, 'P', 41, time.monotonic_ns(), **planted)
    seal = f.load(Path(result['path']))
    # Re-seal each planted defect: test the artifact parser, not just SHA checks.
    for name, error in [('resume', 'exact_resume'), ('log', 'finite_gradients'),
                        ('log', 'finite_losses'), ('checkpoint', 'optimizer'),
                        ('checkpoint', 'final seal')]:
        data = Path(seal[name]['path']).read_bytes()
        if name == 'resume':
            proof = json.loads(data)
            proof['rows'][0]['grad_sha256'] = 'mismatch'
            data = json.dumps(proof).encode()
        elif name == 'log':
            rows = list(map(json.loads, data.splitlines()))
            rows[0]['grad_max' if error == 'finite_gradients' else 'loss'] = float('inf')
            data = '\n'.join(map(json.dumps, rows)).encode()
        else:
            with np.load(BytesIO(data)) as archive:
                arrays = dict(archive)
            if error == 'optimizer':
                del arrays['m0']
            else:
                arrays['p0'][0, 0] += 1
            buf = BytesIO()
            np.savez(buf, **arrays)
            data = buf.getvalue()
        bad = dict(seal)
        bad[name] = f.write(tmp_path / 'bad', data)
        if name == 'checkpoint':
            bad['optimizer'] = bad[name]
        ref = f.write(tmp_path / 'bad.json', bad)
        with pytest.raises(ValueError, match=error):
            f.gate.admit('score', records={'P:41': ref}, **planted)
    expensive = dict(pilot, cpu_seconds=30, cpu_seconds_0_50=10, cpu_seconds_50_100=20)
    assert not f.gate.passes(spec['groups']['G7']['rules']['cpu_hours'], f.art.projections(expensive, real)[0])


def test_interruption_matches_uninterrupted(planted, tmp_path, monkeypatch):
    def run(folder):
        result = f.fit_one(tmp_path / folder, 'P', 41, time.monotonic_ns(), **planted)
        return f.load(Path(result['path']))

    original = run('continuous')
    advance = f.batch

    def interrupt(draws, i, *args):
        if i == 43:
            raise InterruptedError
        return advance(draws, i, *args)

    with monkeypatch.context() as patch:
        patch.setattr(f, 'batch', interrupt)
        with pytest.raises(InterruptedError):
            run('interrupted')
    resumed = run('interrupted')
    for key in ('checkpoint', 'log', 'resume', 'rng'):
        assert resumed[key]['sha256'] == original[key]['sha256']


def test_pinned_lanes(tmp_path):
    cpus = sorted(os.sched_getaffinity(0))[:2]
    if len(cpus) < 2:
        pytest.skip('two lanes required')
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    roots = [tmp_path / str(cpu) for cpu in cpus]
    jobs = [subprocess.Popen(['taskset', '-c', str(cpu), sys.executable, '-B', '-m', 'pytest',
                              '-q', '-p', 'no:cacheprovider', '--basetemp', str(root),
                              __file__ + '::test_planted_fit'], env=env)
            for cpu, root in zip(cpus, roots)]
    assert [job.wait() for job in jobs] == [0, 0]
    a, b = [next(root.rglob('last.npz')).read_bytes() for root in roots]
    assert a == b


def test_seal_relaunch(planted, tmp_path, monkeypatch):
    calls = []

    def tiny(out, key, cpu, limit, previous, pins, lock):
        calls.append(key)
        start = time.monotonic_ns()
        directory = out / key
        directory.mkdir(exist_ok=True)
        f.write(directory / 'reservation.json', dict(previous=previous, cpu=cpu, limit=limit, start=start))
        with monkeypatch.context() as patch:
            patch.setattr(os, 'sched_getaffinity', lambda pid: {cpu})
            f.fit_one(out, 'P', 41, start, **pins)
        f.write(directory / 'reservation.json', dict(previous=previous, cpu=cpu, limit=limit,
                start=start, cpu_seconds=f.load(directory / 'cpu.json')['seconds']-previous))

    monkeypatch.setattr(os, 'sched_getaffinity', lambda pid: {0, 1, 2, 3})
    monkeypatch.setattr(launcher, 'worker', tiny)
    expected = launcher.launch(tmp_path / 'continuous', **planted)
    out = tmp_path / 'crash'
    with monkeypatch.context() as patch:
        def crash(*args):
            raise InterruptedError
        patch.setattr(launcher, 'seal', crash)
        with pytest.raises(InterruptedError):
            launcher.launch(out, **planted)
    directory = out / 'P:41'
    side = directory / 'receipt.sha256'
    side.unlink()
    assert launcher.launch(out, **planted) == expected
    original = digest(out / 'cohort.json')
    (out / 'cohort.sha256').unlink()
    (directory / 'receipt.json').write_bytes(b'{}')
    assert launcher.launch(out, **planted) == expected
    assert digest(out / 'cohort.json') == original and len(calls) == 2
    assert next(directory.glob('stale.*')).read_bytes() == b'{}'
    (directory / 'last.npz').unlink()
    assert launcher.launch(out, **planted) == expected and len(calls) == 3
    side.write_bytes(b'conflicting seal')
    with pytest.raises(ValueError, match='conflicting retained'):
        launcher.launch(out, **planted)
    assert side.read_bytes() == b'conflicting seal'


def test_outstanding_reservations(tmp_path):
    for i in range(4):
        directory = tmp_path / str(i)
        directory.mkdir()
        f.write(directory / 'reservation.json', dict(previous=10, limit=540))
    assert sum(launcher.charged(tmp_path).values()) == 2200

"""Tiny planted CPU fit: real Adam steps, explicitly planted readiness metrics.

Positive fixture is NOT evidence that the A3 recipe converges. No held inputs.
Process observation is exercised separately against a real strace invocation.
"""

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

import numpy as np
import pytest

from experiments import a3_fit as fit, a3_audit as auditor, a3_cohort as cohort
from experiments.a3_parity import synthetic_panel
from jepa_play import a3_models as models, a3_panels as panels, a3_seal as seal, readiness


def planted_diagnostics(state, panel, arm):
    # Synthetic admission-only fixture. Gradients, optimizer, sampler and archives
    # are real; these metrics intentionally do not claim scientific readiness.
    geometry = models.geometry(np.eye(8, 32))
    return dict(slices={str(k): geometry for k in ('goal', *range(12))},
                lengths={str(n): dict(loss=.1, accuracy=1., forks=len(b.x)) for n, b in panel.items()},
                failures=[], online_encoder=geometry)


def planted_replay_measurement(first, startup=.5, steady=.05):
    """Explicit timer fixture, not a measured production replay."""
    sample = dict(schema='a3-replay-sample-v1', arm='J', seed=31,
                  updates=first['updates'], warmup_updates=first['warmup_updates'],
                  first100=seal.identity(first), warmup_cpu_seconds=startup,
                  steady_cpu_seconds=steady, process_cpu_seconds=startup+steady)
    measured = dict(schema='a3-process-exit-v1', exit_code=0, cores=first['cores'],
                    process_start=120., process_exit=122., wall_seconds=2.,
                    child_cpu_seconds=startup+steady, observer_cpu_seconds=.01,
                    charged_cpu_seconds=startup+steady+.01, cap_cpu_seconds=360)
    return sample, measured


@pytest.fixture
def planted(tmp_path, monkeypatch):
    # This one-seed fixture is intentionally not the frozen production protocol.
    monkeypatch.setattr(seal, 'protocol', lambda: seal.RULE)
    monkeypatch.setattr(models, 'STEPS', 12)
    monkeypatch.setattr(models, 'ARMS', ('S',))
    monkeypatch.setattr(models, 'SEEDS', (31,))
    monkeypatch.setattr(models, 'diagnostics', planted_diagnostics)
    cpu = min(os.sched_getaffinity(0))
    monkeypatch.setattr(os, 'sched_getaffinity', lambda _: {cpu})
    monkeypatch.setattr(fit, 'IMPORT_START', time.monotonic())
    monkeypatch.setattr(auditor, 'MODULE_START', time.monotonic())
    rows = []
    for n, batch in synthetic_panel().items():
        for i in range(len(batch.x)):
            rows.append(dict(length=n, id=i, cases=[dict(starts=[int(batch.x[i].argmax())]*2)],
                             words=[batch.actions[i].tolist()], prefixes=batch.successors[i].tolist()))
    blobs = dict(train=panels.encode(rows), graph=b'[]\n', register=b'[]\n')
    worlds = dict(schema='a3-worlds-v1', config=panels.CONFIG,
                  sources={p: readiness.digest(seal.ROOT / p) for p in panels.SOURCES},
                  worlds={w: dict(sha256=panels.digest(b)) for w, b in blobs.items()},
                  report=dict(counts=dict(train={str(n): dict(accepted=96) for n in models.LENGTHS})))
    source = tmp_path / 'source'
    source.mkdir()
    fit.write(source / 'manifest.json', worlds)
    for w, b in blobs.items():
        (source / f'{w}.json').write_bytes(b)
    # Tiny planted panel protocol; production uses the full independent generator.
    monkeypatch.setattr(panels, 'regenerate', lambda _: blobs)
    directory = tmp_path / 'fits'
    cohort.prepare(source, directory)
    assert not (directory / 'register.json').exists() and not (directory / 'graph.json').exists()
    return directory, source


def observe_planted(directory):
    """Explicit in-process observation fixture, not a real process-isolation claim."""
    lines = []
    folder = fit.train(directory, 'S', 31, lambda row: lines.append(json.dumps(row)))
    (folder / 'updates.jsonl').write_text('\n'.join(lines)+'\n')
    trace = '\n'.join(f'openat(AT_FDCWD, "{directory / p}", O_RDONLY|O_CLOEXEC) = 3'
                      for p in ('freeze.json', 'precommit.json', 'panel-audit.json', 'train.json'))
    (folder / 'opens.trace').write_text(trace)
    first = readiness.read(folder / 'first100.json')
    fit.write(folder / 'launch-clock.json', dict(process_start=first['process_start'], cores=1))
    fit.write(folder / 'observation.json', dict(schema='a3-observation-v1', exit_code=0,
              command=['synthetic in-process fixture'], wall_seconds=.01, cores=1,
              process_start=readiness.read(folder / 'first100.json')['process_start'],
              child_cpu_seconds=.01, cwd=str(Path.cwd()),
              launch_clock=readiness.digest(folder / 'launch-clock.json'),
              read_inventory={str(p): h for p, h in auditor.read_inventory(directory, fit.frozen(directory)).items()},
              trace=readiness.digest(folder / 'opens.trace'), updates=readiness.digest(folder / 'updates.jsonl')))
    return folder


def test_planted_fit_audit_pin_and_checkpoint_tamper(planted, monkeypatch, tmp_path):
    directory, _ = planted
    start = time.perf_counter()
    # Real subprocess observation, with explicitly planted short-fit diagnostics.
    script = tmp_path / 'planted_worker.py'
    script.write_text('import importlib.util\nimport sys\nfrom pathlib import Path\n'
                      f'spec = importlib.util.spec_from_file_location("fixture", {str(Path(__file__).resolve())!r})\n'
                      'fixture = importlib.util.module_from_spec(spec)\nspec.loader.exec_module(fixture)\n'
                      'fixture.models.STEPS = 12\nfixture.models.ARMS = ("S",)\nfixture.models.SEEDS = (31,)\n'
                      'fixture.models.diagnostics = fixture.planted_diagnostics\n'
                      'fixture.seal.protocol = lambda: fixture.seal.RULE\n'
                      'original = fixture.auditor.read_inventory\n'
                      'def inventory(d, m):\n'
                      '    paths = original(d, m)\n'
                      '    for p in (Path(__file__), fixture.seal.ROOT / "experiments/a3_parity.py"):\n'
                      '        paths[p.resolve()] = fixture.readiness.digest(p)\n'
                      '    return paths\n'
                      'fixture.auditor.read_inventory = inventory\n'
                      'if sys.argv[1:2] == ["--fixture-audit"]:\n'
                      '    sys.argv.pop(1)\n'
                      '    fixture.auditor.trainer_command = lambda d,a,s: [sys.executable, "-B", __file__, '
                      '"--directory", str(d), "--arm", a, "--seed", str(s)]\n'
                      '    fixture.auditor.partial_replay_command = lambda d,a,s: [sys.executable, "-B", __file__, '
                      '"--fixture-audit", "--partial-replay", "--directory", str(d), "--arm", a, "--seed", str(s)]\n'
                      '    raise SystemExit(fixture.auditor.main())\n'
                      'fixture.fit.main()\n')
    original = auditor.read_inventory
    def inventory(d, m):
        paths = original(d, m)
        for p in (script, seal.ROOT / 'experiments/a3_parity.py'):
            paths[p.resolve()] = readiness.digest(p)
        return paths
    monkeypatch.setattr(auditor, 'read_inventory', inventory)
    # A worktree package is intentionally not installed into the shared venv.
    monkeypatch.setenv('PYTHONPATH', str(seal.ROOT))
    # Real external process-exit observer around the real supervised tiny fit
    # AND the independent replay. Only fixture code identities are added above.
    process = subprocess.Popen(['taskset', '-c', str(min(os.sched_getaffinity(0))), sys.executable, '-B',
                    str(seal.ROOT / 'experiments/a3_audit.py'), '--measure', str(directory), 'S', '31', '--',
                    sys.executable, '-B', str(script), '--fixture-audit', '--run', '--sentinel',
                    '--directory', str(directory), '--arm', 'S', '--seed', '31'])
    try:
        deadline = time.monotonic()+30
        while not (directory / 'release.ready').exists() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(.01)
        assert (directory / 'release.ready').exists()
        assert not (directory / 'S31/final.npz').exists()  # sentinel is blocked on control pipe
        (directory / 'fan.ready').touch()
        assert process.wait(timeout=30) == 0
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=10)
    folder = directory / 'S31'
    receipt = readiness.read(folder / 'receipt.json')
    assert receipt['verdict'] == 'pass'
    assert receipt['final_step'] == 12
    assert receipt['monitor']['opens.trace'] == readiness.digest(folder / 'opens.trace')
    gate = readiness.read(directory / 'release-gate.json')
    sample = readiness.read(folder / 'replay-sample.json')
    replay_exit = readiness.read(folder / 'replay-process-exit.json')
    assert gate['replay_cpu_seconds'] == replay_exit['charged_cpu_seconds']
    assert sample['updates'] == 12 and sample['first100'] == gate['first100']
    assert gate['projected_replay_cpu_seconds'] == gate['replay_compile_startup_cpu_seconds'] + \
        2 * gate['replay_per_update_cpu_seconds'] * models.STEPS
    assert '../release-gate.json' in receipt['monitor']
    assert seal.release_facts(directory)['release-gate.json'] == readiness.digest(directory / 'release-gate.json')
    for field in ('projected_replay_cpu_seconds', 'projected_fit_cpu_seconds',
                  'projected_total_cpu_seconds', 'replay_compile_startup_cpu_seconds',
                  'replay_per_update_cpu_seconds', 'pin_budget_cpu_seconds', 'audit_cpu_seconds'):
        (directory / 'release-gate.json').write_text(json.dumps(dict(gate, **{field: gate[field]+1})))
        with pytest.raises(ValueError, match='changed release projection'):
            seal.monitor_facts(folder)
    (directory / 'release-gate.json').write_text(json.dumps(gate, sort_keys=True)+'\n')
    # Pin charges the outer process exactly once (including its supervisor).
    with monkeypatch.context() as fixed:
        fixed.setattr(cohort.time, 'process_time', lambda: 7.)
        fixed.setattr(cohort.time, 'monotonic', lambda: cohort.PROCESS_START+2.)
        pin = cohort.pin(directory)
    setup = readiness.read(directory / 'panel-audit.json')
    assert readiness.read(directory / 'cohort-cost.json')['cpu_seconds'] == \
        setup['setup_cpu_seconds'] + setup['prior_cpu_seconds'] + \
        readiness.read(folder / 'process-exit.json')['charged_cpu_seconds'] + 7.
    assert pin['fits'] == {'S31': seal.identity(receipt)}
    assert set(receipt['sources']) >= {'experiments/a3_fit.py', 'experiments/a3_audit.py',
                                     'experiments/a3_cohort.py', 'tools/a3_fits.sh', 'tests/test_a3_fit.py'}
    assert readiness.read(folder / 'process-exit.json')['exit_code'] == 0
    measured = readiness.read(folder / 'process-exit.json')
    first = readiness.read(folder / 'first100.json')
    assert measured['wall_seconds'] >= first['wall_seconds']
    assert measured['charged_cpu_seconds'] == measured['child_cpu_seconds'] + measured['observer_cpu_seconds']
    assert receipt['monitor']['process-exit.json'] == readiness.digest(folder / 'process-exit.json')
    # Admission independently recomputes the CPU decomposition, not wall x cores.
    for changed in (dict(measured, charged_cpu_seconds=measured['charged_cpu_seconds'] + 1),):
        (folder / 'process-exit.json').write_text(json.dumps(changed))
        with pytest.raises(ValueError, match='full process cost or exit'):
            seal.monitor_facts(folder)
    (folder / 'process-exit.json').write_text(json.dumps(measured, sort_keys=True))
    assert auditor.audit(directory, 'S', 31)['verdict'] == receipt['verdict']
    manifest = fit.frozen(directory)
    seal.a3_admission  # trusted pin is still lead-owned
    assert seal.a3_admission.COHORT_ID != seal.identity(pin)
    with pytest.raises(ValueError, match='untrusted cohort'):
        seal.verify_cohort(directory, manifest)
    with (folder / 'final.npz').open('ab') as out:
        out.write(b'tamper')
    with pytest.raises(ValueError, match='changed|mismatch'):
        auditor.audit(directory, 'S', 31)
    assert time.perf_counter()-start < 60
    print('PLANTED_RECEIPT', folder / 'receipt.json', 'AUDIT pass; tampered checkpoint refused')
    print('PLANTED_COST', (folder / 'cost.json').read_text())


def test_foreign_panels_and_register_precommit(planted, tmp_path):
    directory, source = planted
    (source / 'register.json').write_text('["foreign"]')
    with pytest.raises(ValueError, match='foreign register'):
        cohort.prepare(source, tmp_path / 'foreign')
    value = readiness.read(directory / 'precommit.json')
    value['worlds'] = 'f'*64
    (directory / 'precommit.json').write_text(json.dumps(value))
    with pytest.raises(ValueError, match='precommit'):
        fit.train(directory, 'S', 31, lambda _: None)
    assert not (directory / 'S31').exists()


def test_missing_observation_and_forged_update(planted):
    directory, _ = planted
    folder = observe_planted(directory)
    observation = readiness.read(folder / 'observation.json')
    log = folder / 'updates.jsonl'
    rows = log.read_text().splitlines()
    row = json.loads(rows[0])
    row['loss'] += 1
    rows[0] = json.dumps(row)
    log.write_text('\n'.join(rows)+'\n')
    with pytest.raises(ValueError, match='observation'):
        auditor.audit(directory, 'S', 31)
    # Even a consistent observation digest cannot forge a gradient step.
    observation['updates'] = readiness.digest(log)
    (folder / 'observation.json').write_text(json.dumps(observation))
    with pytest.raises(ValueError, match='update replay mismatch'):
        auditor.audit(directory, 'S', 31)
    assert not (folder / 'receipt.json').exists()


def test_partial_replay_rejects_checkpoint_and_update_tamper(planted):
    directory, _ = planted
    folder = observe_planted(directory)
    (folder / 'partial-updates.jsonl').write_bytes((folder / 'updates.jsonl').read_bytes())
    manifest = fit.frozen(directory)
    panel = seal.train_panel(directory, manifest['worlds'])
    checkpoint = (folder / 'partial.npz').read_bytes()
    with np.load(folder / 'partial.npz', allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    # A finite change in an optimizer/EMA/online leaf must fail exact replay.
    arrays['online_0'] = arrays['online_0'] + np.float32(.1)
    with (folder / 'partial.npz').open('wb') as out:
        np.savez(out, **arrays)
    with pytest.raises(ValueError, match='independent partial state mismatch'):
        auditor.replay(folder, manifest, panel, 'S', 31, partial=True)
    (folder / 'partial.npz').write_bytes(checkpoint)
    rows = (folder / 'partial-updates.jsonl').read_text().splitlines()
    row = json.loads(rows[0])
    row['loss'] += 1
    rows[0] = json.dumps(row)
    (folder / 'partial-updates.jsonl').write_text('\n'.join(rows)+'\n')
    with pytest.raises(ValueError, match='independent update replay mismatch'):
        auditor.replay(folder, manifest, panel, 'S', 31, partial=True)
    assert not (folder / 'replay-sample.json').exists()


def test_release_requires_completed_consistent_replay(tmp_path):
    first = dict(process_start=10., trainer_import=11., measured_at=13., wall_seconds=3.,
                 cores=5, updates=100, warmup_updates=50, cpu_seconds=3.,
                 cpu_seconds_0_50=2., cpu_seconds_50_100=1., audit_cpu_seconds=0.,
                 projected_trainer_cpu_seconds=60.)
    sample, measured = planted_replay_measurement(first)
    fit.write(tmp_path / 'panel-audit.json', dict(setup_cpu_seconds=1., prior_cpu_seconds=0.))
    for bad in (dict(measured, exit_code=1), dict(measured, charged_cpu_seconds=.01),
                dict(measured, child_cpu_seconds=.01)):
        with pytest.raises(ValueError, match='independent replay measurement'):
            auditor.release_gate(tmp_path, first, sample, bad, 1.)
    with pytest.raises(ValueError, match='independent replay measurement'):
        auditor.release_gate(tmp_path, first, dict(sample, steady_cpu_seconds=0.), measured, 1.)
    assert not (tmp_path / 'release.ready').exists()


def test_failed_readiness_preserved(planted, monkeypatch):
    directory, _ = planted
    folder = observe_planted(directory)
    report = readiness.read(folder / 'report.json')
    report['history']['12']['failures'] = report['failures'] = ['goal']
    (folder / 'report.json').write_text(json.dumps(report))
    with pytest.raises(ValueError, match='diagnostic'):
        auditor.audit(directory, 'S', 31)
    assert not (folder / 'receipt.json').exists()


def test_audit_and_monitor_do_not_charge_observed_wait_wall(planted):
    directory, _ = planted
    folder = observe_planted(directory)
    observation = readiness.read(folder / 'observation.json')
    observation['wall_seconds'] = 10000.  # planted scheduler wait, not CPU use
    (folder / 'observation.json').write_text(json.dumps(observation))
    assert auditor.audit(directory, 'S', 31)['verdict'] == 'pass'
    cost = readiness.read(folder / 'audit-cost.json')
    assert cost['trainer_cpu_seconds'] == max(
        readiness.read(folder / 'cost.json')['cpu_seconds'], observation['child_cpu_seconds'])
    assert cost['cpu_seconds'] == cost['process_cpu_seconds']
    assert seal.monitor_facts(folder)['audit-cost.json'] == readiness.digest(folder / 'audit-cost.json')


def test_trace_real_process_and_held_refusal(tmp_path):
    directory = tmp_path / 'observed'
    directory.mkdir()
    for name in ('freeze.json', 'precommit.json', 'panel-audit.json', 'train.json', 'register.json'):
        (directory / name).write_text('{}')
    script = tmp_path / 'reader.py'
    script.write_text('from pathlib import Path\nimport sys\n'
                      'for p in sys.argv[1:]:\n    Path(p).read_bytes()\n')
    trace = tmp_path / 'opens.trace'
    command = ['strace', '-f', '-qq', '-yy', '-s', '4096', '-e', 'trace=open,openat,openat2', '-o', str(trace),
               sys.executable, '-B', str(script)]
    permitted = [str(directory / p) for p in ('freeze.json', 'precommit.json', 'panel-audit.json', 'train.json')]
    inventory = {Path(p): readiness.digest(Path(p)) for p in (*permitted, str(script))}
    subprocess.run(command + permitted, check=True)
    assert auditor.trace_reads(trace.read_text(), directory, inventory) == {Path(p).name for p in permitted}
    subprocess.run(command + permitted + [str(directory / 'register.json')], check=True)
    with pytest.raises(ValueError, match='non-whitelisted read: .*register.json'):
        auditor.trace_reads(trace.read_text(), directory, inventory)
    # Renamed held bytes outside staging, including an innocent basename.
    for name in ('foreign-held-copy.json', 'innocent.json'):
        plant = tmp_path / name
        plant.write_text('["synthetic held copy"]')
        subprocess.run(command + permitted + [str(plant)], check=True)
        with pytest.raises(ValueError, match=f'non-whitelisted read: .*{name}'):
            auditor.trace_reads(trace.read_text(), directory, inventory)
        print(f'PLANTED_READ_REFUSED {plant}')


def test_cap_stops_before_checkpoint(planted, monkeypatch):
    directory, _ = planted
    # Timer injection, not a weakened production cap.
    clock = iter([0., *([1000.] * 100)])
    monkeypatch.setattr(fit.time, 'process_time', lambda: next(clock))
    with pytest.raises(ValueError, match='CPU cap'):
        fit.train(directory, 'S', 31, lambda _: None)
    assert (directory / 'S31/failure.json').exists()
    assert not (directory / 'S31/final.npz').exists()


def test_process_start_plants(tmp_path):
    first = dict(process_start=10., trainer_import=11., measured_at=13.,
                 wall_seconds=3., cores=5, updates=100, warmup_updates=50,
                 cpu_seconds=3., cpu_seconds_0_50=2., cpu_seconds_50_100=1., audit_cpu_seconds=0.)
    first['projected_trainer_cpu_seconds'] = 2. + 2 * (models.STEPS-50) / 50
    path = tmp_path / 'first100.json'
    path.write_text(json.dumps(first))
    assert auditor.validate_first100(readiness.read(path), 10.) > 0
    print('PLANTED_FIRST100 accepted start=10 before import=11')
    path.write_text(json.dumps(dict(first, process_start=12.)))
    with pytest.raises(ValueError, match='process-start'):
        auditor.validate_first100(readiness.read(path))
    print('PLANTED_FIRST100 refused start=12 after import=11')
    with pytest.raises(ValueError, match='process-start'):
        auditor.validate_first100(first, 9.)
    with pytest.raises(ValueError, match='projection'):
        auditor.validate_first100(dict(first, projected_trainer_cpu_seconds=1.))


def test_prior_cost_in_release_gate(tmp_path):
    first = dict(process_start=10., trainer_import=11., measured_at=11., wall_seconds=1.,
                 cores=5, updates=100, warmup_updates=50, cpu_seconds=1.,
                 cpu_seconds_0_50=.5, cpu_seconds_50_100=.5, audit_cpu_seconds=0.)
    first['projected_trainer_cpu_seconds'] = .5 + (models.STEPS-50) / 50
    for name, prior in (('pass', 0.), ('fail', 7200.)):
        directory = tmp_path / name
        directory.mkdir()
        fit.write(directory / 'panel-audit.json', dict(setup_cpu_seconds=1., prior_cpu_seconds=prior))
        if name == 'pass':
            assert auditor.release_gate(directory, first, *planted_replay_measurement(first), 1.)['verdict'] == 'pass'
            assert (directory / 'release.ready').exists()
        else:
            with pytest.raises(ValueError, match='projection exceeds cap'):
                auditor.release_gate(directory, first, *planted_replay_measurement(first), 1.)
            assert not (directory / 'release.ready').exists()


def test_steady_projection_ignores_lane_wall_and_charges_audit(tmp_path):
    first = dict(process_start=10., trainer_import=11., measured_at=110., wall_seconds=100.,
                 cores=5, updates=100, warmup_updates=50, cpu_seconds=16.,
                 cpu_seconds_0_50=12., cpu_seconds_50_100=4., audit_cpu_seconds=0.,
                 projected_trainer_cpu_seconds=244.)
    assert auditor.validate_first100(first) == 244.
    assert auditor.validate_first100(dict(first, cores=500)) == 244.
    fit.write(tmp_path / 'panel-audit.json', dict(setup_cpu_seconds=1., prior_cpu_seconds=0.))
    sample, measured = planted_replay_measurement(first)
    gate = auditor.release_gate(tmp_path, first, sample, measured, 3.)
    assert gate['projected_fit_cpu_seconds'] == 250.51
    assert gate['projected_total_cpu_seconds'] == 1. + 20 * 250.51 + .56 + 60.
    assert gate['replay_cpu_seconds'] == .56
    assert gate['replay_compile_startup_cpu_seconds'] == .51
    assert gate['replay_per_update_cpu_seconds'] == .001
    for bad in (dict(first, cpu_seconds_50_100=0.), dict(first, cpu_seconds_0_50=11.)):
        with pytest.raises(ValueError, match='steady-state CPU evidence'):
            auditor.validate_first100(bad)


def test_exit_observer_charges_child_cpu_not_five_core_wall(tmp_path):
    cpus = sorted(os.sched_getaffinity(0))[:5]
    if len(cpus) < 5:
        pytest.skip('requires five granted logical CPUs')
    folder = tmp_path / 'S31'
    folder.mkdir()
    sleeper = tmp_path / 'sleeper.py'
    sleeper.write_text('import time\ntime.sleep(.6)\n')
    fit.write(folder / 'receipt.json', dict(monitor={}))
    result = subprocess.run(['taskset', '-c', ','.join(map(str, cpus)), sys.executable, '-B',
                             str(seal.ROOT / 'experiments/a3_audit.py'), '--measure', str(tmp_path), 'S', '31', '--',
                             sys.executable, '-B', str(sleeper)], check=True)
    measured = readiness.read(folder / 'process-exit.json')
    assert result.returncode == 0 and measured['cores'] == 5
    assert measured['charged_cpu_seconds'] == measured['child_cpu_seconds'] + measured['observer_cpu_seconds']
    assert measured['charged_cpu_seconds'] < measured['wall_seconds'] * measured['cores']


def test_trace_dirfd_cwd_identity_and_checkout_plant(planted, tmp_path):
    directory, _ = planted
    inventory = auditor.read_inventory(directory, fit.frozen(directory))
    trace = '\n'.join(f'openat(7<{directory}>, "{p}", O_RDONLY) = 8'
                      for p in auditor.INPUTS)
    assert auditor.trace_reads(trace, directory, inventory) == set(auditor.INPUTS)
    split = trace + '\n91 openat(AT_FDCWD, "/foreign/innocent.json", <unfinished ...>\n' + \
        '91 <... openat resumed>O_RDONLY) = 8'
    with pytest.raises(ValueError, match='non-whitelisted read: /foreign/innocent.json'):
        auditor.trace_reads(split, directory, inventory)
    with pytest.raises(ValueError, match='unfinished file-open trace'):
        auditor.trace_reads(split.rsplit('\n', 1)[0], directory, inventory)
    with pytest.raises(ValueError, match='unresolved openat dirfd'):
        auditor.trace_reads(trace.replace(f'7<{directory}>', '7'), directory, inventory)
    with pytest.raises(ValueError, match='cwd mutation'):
        auditor.trace_reads('chdir("/etc") = 0\n'+trace, directory, inventory)
    # This path need not exist: a planted successful-open record must be refused.
    path = seal.ROOT / 'innocent.json'
    with pytest.raises(ValueError, match='non-whitelisted read: .*innocent.json'):
        auditor.trace_reads(trace + f'\nopen("{path}", O_RDONLY) = 8', directory, inventory)
    (directory / 'train.json').write_text('changed')
    with pytest.raises(ValueError, match='read identity changed'):
        auditor.trace_reads(trace, directory, inventory)


def test_launcher_twenty_commands_and_four_lanes(tmp_path):
    result = subprocess.run(['bash', str(seal.ROOT / 'tools/a3_fits.sh'), '--dry-run', '--cpus', '0-19',
                             '/sealed/panels', str(tmp_path / 'unused')],
                            capture_output=True, text=True, check=True)
    lines = result.stdout.splitlines()
    assert len(lines) == 20 and not (tmp_path / 'unused').exists()
    lanes, pairs = {}, set()
    for line in lines:
        command = shlex.split(line, comments=True)
        arm, seed = command[command.index('--arm')+1], int(command[command.index('--seed')+1])
        cpus = tuple(map(int, command[2].split(',')))
        lanes.setdefault(arm, set()).add(cpus)
        pairs.add((arm, seed))
        assert '--measure' in command and 'BLAS=1 OMP=1' in line
        assert ('--sentinel' in command) == ((arm, seed) == ('J', 31))
    assert pairs == {(a, s) for a in ('J', 'R', 'S', 'D') for s in range(31, 36)}
    assert len(lanes) == 4 and all(len(v) == 1 for v in lanes.values())
    sets = [set(next(iter(v))) for v in lanes.values()]
    assert all(len(s) == 5 for s in sets) and len(set.union(*sets)) == 20
    for cpus in ('0-18', '0-18,18', 'garbage'):
        refused = subprocess.run(['bash', str(seal.ROOT / 'tools/a3_fits.sh'), '--dry-run', '--cpus', cpus,
                                   '/sealed/panels', str(tmp_path / 'unused')], capture_output=True)
        assert refused.returncode == 2


@pytest.mark.parametrize('overrun', ('trainer', 'replay'))
def test_over_budget_projection_stops_launcher_before_nineteen(tmp_path, overrun):
    cpus = sorted(os.sched_getaffinity(0))[:20]
    if len(cpus) < 20:
        pytest.skip('launcher integration requires twenty granted logical CPUs')
    fake = tmp_path / 'synthetic_launcher.py'
    calls = tmp_path / 'calls.jsonl'
    directory = tmp_path / 'fits'
    # Fake process driver, not a fake successful fit: the real release_gate
    # consumes a deliberately unaffordable first-100 and refuses the shell fan.
    fake.write_text(f'#!{sys.executable}\n'
                    'import json, sys\nfrom pathlib import Path\n'
                    'from experiments import a3_audit as audit\n'
                    f'calls = Path({str(calls)!r})\n'
                    'args = sys.argv[1:]\n'
                    'if "prepare" in args:\n'
                    '    d = Path(args[args.index("--directory")+1]); d.mkdir()\n'
                    '    (d / "panel-audit.json").write_text(json.dumps({"setup_cpu_seconds": 0.}))\n'
                    'elif "--measure" in args:\n'
                    '    i = args.index("--measure"); d = Path(args[i+1])\n'
                    '    with calls.open("a") as out: print(json.dumps(args[i+2:i+4]), file=out)\n'
                    '    first = dict(process_start=10., trainer_import=11., measured_at=110.,\n'
                    '                 wall_seconds=100., cores=5, updates=100, warmup_updates=50,\n'
                    f'                 cpu_seconds={100. if overrun == "trainer" else 16.}, '
                    f'cpu_seconds_0_50={50. if overrun == "trainer" else 12.}, '
                    f'cpu_seconds_50_100={50. if overrun == "trainer" else 4.},\n'
                    f'                 audit_cpu_seconds=0., projected_trainer_cpu_seconds={2950. if overrun == "trainer" else 244.})\n'
                    '    import importlib.util\n'
                    f'    spec = importlib.util.spec_from_file_location("fixture", {str(Path(__file__).resolve())!r})\n'
                    '    fixture = importlib.util.module_from_spec(spec); spec.loader.exec_module(fixture)\n'
                    f'    audit.release_gate(d, first, *fixture.planted_replay_measurement(first, startup={.5 if overrun == "trainer" else 120.}), 1.)\n'
                    'else: raise SystemExit("unexpected launcher action")\n')
    fake.chmod(0o755)
    env = dict(os.environ, PYTHON=str(fake), PYTHONPATH=str(seal.ROOT), A3_PRIOR_CPU_SECONDS='0')
    result = subprocess.run(['bash', str(seal.ROOT / 'tools/a3_fits.sh'), '--cpus', ','.join(map(str, cpus)),
                             '/synthetic/not-read', str(directory)], env=env,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 1 and 'before other 19 fits' in result.stderr
    assert [json.loads(s) for s in calls.read_text().splitlines()] == [['J', '31']]
    gate = readiness.read(directory / 'release-gate.json')
    assert gate['verdict'] == 'fail' and gate['projected_fit_cpu_seconds'] > 360
    if overrun == 'replay':
        assert gate['projected_trainer_cpu_seconds'] == 244. < 360
        assert gate['replay_compile_startup_cpu_seconds'] > 120.
    assert not (directory / 'release.ready').exists()
    print('PLANTED_OVER_BUDGET', gate, 'launched only sentinel J31')

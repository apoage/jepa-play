"""A3F independent supervisor and deterministic train-only replay.

--run observes a separate trainer with strace and owns its stdout log. A later
invocation rechecks those observations, every optimizer update and every final
state leaf. This is reviewed-code evidence, not an adversarial OS sandbox.
"""

import argparse
import ast
from itertools import islice
import json
import os
from pathlib import Path
import re
import resource
import signal
import subprocess
import sys
import time

# This stdlib-only launch mode runs before JAX or any project import. The clock
# belongs to the launcher, immediately before exec, not to the trained module.
MODULE_START = time.monotonic()
if __name__ == '__main__' and sys.argv[1:2] in (['--measure'], ['--measure-replay']):
    # Outer stdlib-only observer measures through the auditor's actual exit,
    # including imports, strace, trainer, replay, diagnostics and receipt reads.
    from hashlib import sha256
    partial = sys.argv[1] == '--measure-replay'
    directory, arm, seed = sys.argv[2:5]
    if sys.argv[5] != '--':
        raise SystemExit('expected -- before measured command')
    env = dict(os.environ, A3_PROCESS_START=str(time.monotonic()))
    start = float(env['A3_PROCESS_START'])
    cores = len(os.sched_getaffinity(0))
    child = subprocess.Popen(sys.argv[6:], env=env, start_new_session=True)
    def terminate(signum, frame):
        os.killpg(child.pid, signal.SIGTERM)
        child.wait()
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    try:
        code = child.wait(timeout=360)  # wall watchdog, not the charged CPU unit
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGTERM)
        child.wait()
        code = 1
    exited = time.monotonic()
    folder = Path(directory) / f'{arm}{seed}'
    receipt = None
    if code == 0 and not partial:
        receipt = json.loads((folder / 'receipt.json').read_text())
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    child_cpu = usage.ru_utime + usage.ru_stime
    observer_cpu = time.process_time()
    measured = dict(schema='a3-process-exit-v1', process_start=start, process_exit=exited,
                    cores=cores, exit_code=code, wall_seconds=exited-start,
                    child_cpu_seconds=child_cpu, observer_cpu_seconds=observer_cpu,
                    charged_cpu_seconds=child_cpu + observer_cpu,
                    cap_cpu_seconds=360, includes='startup through auditor exit plus observer reads')
    if folder.is_dir():
        blob = json.dumps(measured, sort_keys=True).encode()
        name = 'replay-process-exit.json' if partial else 'process-exit.json'
        with (folder / name).open('xb') as out:
            out.write(blob)
        if receipt is not None and measured['charged_cpu_seconds'] <= 360:
            receipt['monitor']['process-exit.json'] = sha256(blob).hexdigest()
            with (folder / 'receipt.json').open('w') as out:
                json.dump(receipt, out, sort_keys=True)
    if measured['charged_cpu_seconds'] > 360:
        print(json.dumps(dict(verdict='fail', reason='full process CPU cap', cost=measured)),
              file=sys.stderr)
        code = 1
    raise SystemExit(code)

if __name__ == '__main__' and sys.argv[1:2] == ['--exec']:
    clock = dict(process_start=time.monotonic(), cores=len(os.sched_getaffinity(0)))
    if os.environ.get('A3_CLOCK_FILE'):
        with open(os.environ['A3_CLOCK_FILE'], 'x') as out:
            json.dump(clock, out)
    os.environ['A3_PROCESS_START'] = str(clock['process_start'])
    os.execvpe(sys.argv[2], sys.argv[2:], os.environ)

import jax
import numpy as np

from jepa_play import a3_models as models, a3_seal as seal, readiness

CAP_SECONDS = 360  # independently enforced frozen A3P per-fit ceiling
COHORT_SECONDS = 120 * 60  # A3P/OR3: stricter than the brief's 3-hour ceiling
INPUTS = ('train.json', 'freeze.json', 'panel-audit.json', 'precommit.json')


def write(path, obj):
    with Path(path).open('x') as out:
        json.dump(obj, out, sort_keys=True, allow_nan=False)
        out.write('\n')


def frozen(directory):
    """Independent staged-input/commit verifier; never imports trainer code."""
    directory = Path(directory)
    manifest = readiness.read(directory / 'freeze.json')
    readiness.require(manifest == seal.freeze(manifest['worlds']), 'stale freeze')
    commit = readiness.read(directory / 'precommit.json')
    panel = readiness.read(directory / 'panel-audit.json')
    expected = dict(schema='a3-precommit-v1', manifest=seal.identity(manifest),
                    worlds=seal.identity(manifest['worlds']), sources=manifest['sources'],
                    fits=[f'{a}{s}' for s in models.SEEDS for a in models.ARMS],
                    cap_cpu_seconds=CAP_SECONDS, inputs=['start', 'colors'], splits=['train'],
                    selection='last only; no DEV selection',
                    panel_audit=readiness.digest(directory / 'panel-audit.json'))
    readiness.require(commit == expected, 'missing or stale precommit')
    readiness.require(panel['verdict'] == 'pass' and panel['worlds'] == seal.identity(manifest['worlds'])
                      and panel['sources'] == manifest['worlds']['sources']
                      and panel['panels'] == {w: v['sha256'] for w, v in
                                             manifest['worlds']['worlds'].items()}, 'panel audit binding')
    readiness.require(readiness.digest(directory / 'train.json') ==
                      manifest['worlds']['worlds']['train']['sha256'], 'train digest')
    return manifest


def read_inventory(directory, manifest):
    """Four data inputs plus exact frozen program/plan/lock bytes, not a repo prefix.

    Source files are the Python application's runtime library. An arbitrary JSON
    under the checkout is NOT library code. Cache bytes are not admitted as code.
    """
    directory = Path(directory).resolve()
    paths = {directory / p: readiness.digest(directory / p) for p in INPUTS}
    for p, digest in {**manifest['sources'], **manifest['worlds']['sources']}.items():
        paths[(seal.ROOT / p).resolve()] = digest
    return paths


def trace_reads(trace, directory, inventory=None, cwd=None):
    """Whitelist ALL successful readable opens (failed probes read no bytes).

    strace -yy resolves openat dirfds. Fixed cwd is recorded by the supervisor;
    any cwd mutation, truncated pathname or unresolved dirfd fails closed.
    """
    directory = Path(directory).resolve()
    if inventory is None:
        inventory = read_inventory(directory, frozen(directory))
    inventory = {Path(p).resolve(): h for p, h in inventory.items()}
    for p, digest in inventory.items():
        readiness.require(readiness.digest(p) == digest, f'read identity changed: {p}')
    runtime = [Path(p).resolve() for p in ('/usr/lib', '/usr/local/lib', '/lib', '/lib64',
               '/proc', '/sys', '/dev', '/etc', sys.prefix, sys.base_prefix)]
    # Do not let a broad system prefix accidentally admit the application tree.
    runtime = [p for p in runtime if p != Path('/') and not seal.ROOT.is_relative_to(p)]
    system_links = {Path(p).resolve() for p in ('/etc/localtime', '/etc/resolv.conf')}
    directories = {p for path in inventory for p in path.parents}
    directories.update(Path(p).resolve() for p in sys.path if p)
    cwd = Path(cwd or Path.cwd()).resolve()
    reads = set()
    pending = {}
    for line in trace.splitlines():
        prefix = re.match(r'^(?:\[pid\s+(\d+)\]\s*|(\d+)\s+)?', line)
        pid = prefix[1] or prefix[2] or 'main'
        line = line[prefix.end():]
        if '<unfinished ...>' in line:
            readiness.require(pid not in pending, 'overlapping unfinished opens')
            pending[pid] = line.replace('<unfinished ...>', '')
            continue
        if 'resumed>' in line:
            readiness.require(pid in pending, 'unmatched resumed open')
            line = pending.pop(pid) + line.split('resumed>', 1)[1]
        readiness.require(not re.search(r'\b(?:fchdir|chdir)\(', line), 'cwd mutation in read trace')
        if not re.search(r'\bopen(?:at2|at)?\(', line):
            continue
        match = re.search(r'"((?:\\.|[^"\\])*)"', line)
        readiness.require(match is not None, 'unparsed file-open trace')
        path = Path(ast.literal_eval('"' + match[1] + '"'))
        flags = line[match.end():]
        if 'O_RDONLY' not in flags and 'O_RDWR' not in flags:
            continue
        if re.search(r'= -1 \w+', flags):
            continue
        readiness.require(re.search(r'\)\s*=\s*\d+', flags) is not None, 'incomplete file-open result')
        readiness.require(not flags.lstrip().startswith('...'), 'truncated file-open path')
        if not path.is_absolute():
            prefix = line[:match.start()]
            fd = re.search(r'openat(?:2)?\(([^,]+),\s*$', prefix)
            base = cwd
            if fd:
                annotated = re.search(r'<(/[^>]*)>', fd[1])
                readiness.require(annotated is not None or fd[1] == 'AT_FDCWD',
                                  f'unresolved openat dirfd: {line}')
                if annotated:
                    base = Path(annotated[1])
            path = base / path
        path = path.resolve()
        permitted = path in inventory or path in system_links or any(path.is_relative_to(p) for p in runtime)
        # Python traverses package directories but may not read arbitrary files there.
        permitted |= 'O_DIRECTORY' in flags and path in directories
        readiness.require(permitted, f'non-whitelisted read: {path}')
        if path.parent == directory and path.name in INPUTS:
            reads.add(path.name)
    readiness.require(not pending, 'unfinished file-open trace')
    readiness.require(reads == set(INPUTS),
                      'missing observed input reads')
    return reads


def validate_first100(first, start=None):
    readiness.require(0 < first['process_start'] <= first['trainer_import'] <= first['measured_at']
                      and (start is None or first['process_start'] == start)
                      and first['wall_seconds'] > 0 and first['cores'] > 0
                      and 0 <= first['measured_at']-first['process_start']-first['wall_seconds'] < .1
                      and first['updates'] == min(100, models.STEPS), 'invalid process-start first-100 evidence')
    warmup = first['warmup_updates']
    readiness.require(warmup == first['updates'] // 2 and warmup > 0
                      and 0 <= first['cpu_seconds_0_50'] <= first['cpu_seconds']
                      and first['cpu_seconds_50_100'] > 0
                      and abs(first['cpu_seconds_0_50'] + first['cpu_seconds_50_100'] -
                              first['cpu_seconds']) < 1e-8
                      and first['audit_cpu_seconds'] == 0., 'invalid steady-state CPU evidence')
    expected = first['cpu_seconds_0_50'] + 2 * first['cpu_seconds_50_100'] * (
        models.STEPS-warmup) / (first['updates']-warmup)
    readiness.require(first['projected_trainer_cpu_seconds'] == expected, 'invalid first-100 projection')
    return expected


def release_gate(directory, first, replay_sample, replay_exit, audit_cpu_seconds):
    """No other process starts until sentinel update 100 passes BOTH frozen caps."""
    readiness.require(0 <= audit_cpu_seconds < CAP_SECONDS, 'invalid measured audit CPU')
    projected_trainer = validate_first100(first)
    replay_cpu, compile_cpu, per_update = seal.replay_projection(first, replay_sample, replay_exit)
    projected_replay = compile_cpu + 2 * per_update * models.STEPS
    projected_fit = projected_trainer + projected_replay + audit_cpu_seconds
    setup = readiness.read(Path(directory) / 'panel-audit.json')
    # Explicit pin reserve: twenty auditor startup/control measurements. Actual
    # pin cost is still enforced at pin; no optimizer replay occurs there.
    pin_budget = 20 * audit_cpu_seconds
    total = (setup['setup_cpu_seconds'] + setup.get('prior_cpu_seconds', 0.) +
             20 * projected_fit + replay_cpu + pin_budget)
    report = dict(schema='a3-release-gate-v2', sentinel=f"{replay_sample['arm']}{replay_sample['seed']}",
                  first100=seal.identity(first), replay_sample=seal.identity(replay_sample),
                  replay_exit=seal.identity(replay_exit), panel_audit=seal.identity(setup),
                  projected_trainer_cpu_seconds=projected_trainer,
                  replay_cpu_seconds=replay_cpu, replay_compile_startup_cpu_seconds=compile_cpu,
                  replay_per_update_cpu_seconds=per_update, projected_replay_cpu_seconds=projected_replay,
                  sample_overhead_cpu_seconds=replay_cpu, pin_budget_cpu_seconds=pin_budget,
                  sentinel_projected_cpu_seconds=projected_fit+replay_cpu,
                  projected_fit_cpu_seconds=projected_fit, audit_cpu_seconds=audit_cpu_seconds,
                  projected_total_cpu_seconds=total,
                  fit_cap_cpu_seconds=CAP_SECONDS, cohort_cap_cpu_seconds=COHORT_SECONDS,
                  requested_ceiling_cpu_seconds=3 * 60 * 60,
                  verdict='pass' if projected_fit+replay_cpu <= CAP_SECONDS and total <= COHORT_SECONDS else 'fail')
    write(Path(directory) / 'release-gate.json', report)
    readiness.require(report['verdict'] == 'pass', f'first-100 cohort projection exceeds cap: {report}')
    (Path(directory) / 'release.ready').touch(exist_ok=False)
    return report


def trainer_command(directory, arm, seed):
    return [sys.executable, '-B', '-m', 'experiments.a3_fit', '--directory', str(directory),
            '--arm', arm, '--seed', str(seed)]


def partial_replay_command(directory, arm, seed):
    return [sys.executable, '-B', '-m', 'experiments.a3_audit', '--partial-replay',
            '--directory', str(directory), '--arm', arm, '--seed', str(seed)]


def measure_partial_replay(directory, arm, seed):
    command = [sys.executable, '-B', str(Path(__file__).resolve()), '--measure-replay',
               str(directory), arm, str(seed), '--', *partial_replay_command(directory, arm, seed)]
    # Keep cancellation attached to the nested observer, which forwards it to
    # its replay process group. Do not leave a cold replay orphaned on refusal.
    proc = subprocess.Popen(command)
    try:
        code = proc.wait(timeout=360)
        readiness.require(code == 0, f'partial replay exit {code}')
    except BaseException:
        if proc.poll() is None:
            proc.terminate()
            proc.wait()
        raise
    fit = directory / f'{arm}{seed}'
    return readiness.read(fit / 'replay-sample.json'), readiness.read(fit / 'replay-process-exit.json')


def supervise(directory, arm, seed, sentinel=False):
    directory = Path(directory).resolve()
    manifest = frozen(directory)
    inventory = read_inventory(directory, manifest)
    key = f'{arm}{seed}'
    readiness.require(not (directory / key).exists(), 'fit already exists')
    trace = directory / f'{key}.trace'
    log = directory / f'{key}.updates'
    readiness.require(not trace.exists() and not log.exists(), 'observation already exists')
    clock_file = directory / f'{key}.clock.json'
    command = ['strace', '-f', '-qq', '-yy', '-s', '4096', '-e',
               'trace=open,openat,openat2,chdir,fchdir', '-o', str(trace), sys.executable,
               '-B', str(Path(__file__).resolve()), '--exec', *trainer_command(directory, arm, seed)]
    start = time.perf_counter()
    child_cpu = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu_start = time.process_time()
    with log.open('x') as out, (directory / f'{key}.stderr').open('x') as err:
        env = dict(os.environ, A3_CLOCK_FILE=str(clock_file),
                   PYTHONPYCACHEPREFIX=str(directory / '.no-bytecode'), A3_WAIT_FOR_FAN='1' if sentinel else '0')
        proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True,
                                env=env, start_new_session=True)
        def terminate(signum, frame):
            raise SystemExit(128 + signum)
        old_handler = signal.signal(signal.SIGTERM, terminate)
        try:
            for step, line in enumerate(proc.stdout, 1):
                out.write(line)
                out.flush()
                row = json.loads(line)
                readiness.require(row['count'] == step, 'live update ordering')
                if sentinel and step == min(100, models.STEPS):
                    first = readiness.read(directory / key / 'first100.json')
                    validate_first100(first, readiness.read(clock_file)['process_start'])
                    fit = directory / key
                    (fit / 'partial-updates.jsonl').write_bytes(log.read_bytes())
                    sample, measured = measure_partial_replay(directory, arm, seed)
                    release_gate(directory, first, sample, measured, time.process_time())
                    while not (directory / 'fan.ready').exists():
                        readiness.require(time.monotonic()-first['process_start'] < CAP_SECONDS,
                                          'cohort fan release timeout')
                        time.sleep(.01)
                    proc.stdin.write('release\n')
                    proc.stdin.flush()
            code = proc.wait()
        except BaseException:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            raise
        finally:
            signal.signal(signal.SIGTERM, old_handler)
    fit = directory / key
    readiness.require(fit.is_dir(), 'trainer never created fit; see stderr')
    trace.rename(fit / 'opens.trace')
    log.rename(fit / 'updates.jsonl')
    (directory / f'{key}.stderr').rename(fit / 'trainer.stderr')
    clock = readiness.read(clock_file)
    clock_file.rename(fit / 'launch-clock.json')
    replay_child_cpu = 0.
    if sentinel:
        replay_child_cpu = readiness.read(fit / 'replay-process-exit.json')['charged_cpu_seconds']
    write(fit / 'observation.json', dict(schema='a3-observation-v1', exit_code=code,
          command=command, wall_seconds=time.monotonic()-clock['process_start'],
          process_start=clock['process_start'], cores=clock['cores'], cwd=str(Path.cwd()),
          read_inventory={str(p): h for p, h in inventory.items()},
          child_cpu_seconds=sum((resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime - child_cpu.ru_utime,
                                 resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime - child_cpu.ru_stime)) - replay_child_cpu,
          replay_sample_cpu_seconds=replay_child_cpu,
          supervisor_cpu_seconds=time.process_time()-cpu_start,
          launch_clock=readiness.digest(fit / 'launch-clock.json'),
          trace=readiness.digest(fit / 'opens.trace'), updates=readiness.digest(fit / 'updates.jsonl')))
    readiness.require(code == 0, f'trainer exit {code}')
    return fit


def replay(fit, manifest, panel, arm, seed, cpu_budget=CAP_SECONDS, *, partial=False):
    """Recalculate rather than accept the trainer's claimed gradient steps."""
    report = readiness.read(fit / ('partial-report.json' if partial else 'report.json'))
    steps = min(100, models.STEPS) if partial else models.STEPS
    cpu_start = time.process_time()
    state = models.init(seed)
    initial = dict(models.diagnostics(state, panel, arm), update_norm=0., finite=True)
    readiness.require(report['history']['0'] == initial, 'initial diagnostics mismatch')
    lines = (fit / ('partial-updates.jsonl' if partial else 'updates.jsonl')).read_text().splitlines()
    readiness.require(len(lines) == steps, 'wrong actual update count')
    warmup_cpu = None
    for step, (line, (batch, _)) in enumerate(zip(lines, islice(models.batches(panel, seed, arm), steps), strict=True), 1):
        before = seal.online_id(state)
        state, value, norm, finite = models.update(state, batch, arm)
        actual = dict(count=step, batch=seal.batch_id(batch), before=before, after=seal.online_id(state),
                      loss=float(value), norm=float(norm), finite=bool(finite))
        readiness.require(json.loads(line) == actual, f'independent update replay mismatch {step}')
        readiness.require(time.process_time()-cpu_start <= cpu_budget, 'independent replay CPU cap')
        if step in (models.STEPS // 2, models.STEPS):
            measured = dict(models.diagnostics(state, panel, arm), finite=True, update_norm=float(norm),
                            last_batch_loss_before_update=float(value))
            readiness.require(report['history'][str(step)] == measured, 'diagnostic replay mismatch')
        if partial and step == steps // 2:
            warmup_cpu = time.process_time()
    if partial:
        steady_cpu = time.process_time() - warmup_cpu
        # Compare every leaf and metadata without weakening the final-only loader.
        arrays = models._archive(state, arm, seed, seal.identity(manifest))
        arrays['step'] = np.asarray(steps)
        with np.load(fit / 'partial.npz', allow_pickle=False) as archive:
            readiness.require(set(archive.files) == set(arrays) and all(
                archive[k].dtype == v.dtype and archive[k].shape == v.shape and
                np.array_equal(archive[k], v) for k, v in arrays.items()) and
                int(state.opt[0].count) == steps, 'independent partial state mismatch')
        write(fit / 'replay-sample.json', dict(schema='a3-replay-sample-v1', arm=arm, seed=seed,
              updates=steps, warmup_updates=steps // 2, warmup_cpu_seconds=warmup_cpu,
              steady_cpu_seconds=steady_cpu, process_cpu_seconds=time.process_time(),
              first100=seal.identity(readiness.read(fit / 'first100.json')),
              checkpoint=readiness.digest(fit / 'partial.npz'),
              partial_report=readiness.digest(fit / 'partial-report.json'),
              updates_sha256=readiness.digest(fit / 'partial-updates.jsonl')))
        return state
    digest = readiness.digest(fit / 'final.npz')
    stored = models.load_checkpoint(fit / 'final.npz', arm, seed, seal.identity(manifest), digest)
    readiness.require(all(np.array_equal(a, b) for a, b in
                      zip(jax.tree.leaves(state), jax.tree.leaves(stored), strict=True)),
                      'independent final state mismatch')
    return stored


def audit(directory, arm, seed):
    start = float(os.environ.get('A3_PROCESS_START', MODULE_START))
    readiness.require(start <= MODULE_START, 'audit process start after import')
    cores = len(os.sched_getaffinity(0))
    directory = Path(directory)
    fit = directory / f'{arm}{seed}'
    # A failed CLI recheck leaves an append-only failure that blocks admission.
    manifest = frozen(directory)
    mid = seal.identity(manifest)
    observation = readiness.read(fit / 'observation.json')
    readiness.require(observation['schema'] == 'a3-observation-v1' and observation['exit_code'] == 0
                      and observation['trace'] == readiness.digest(fit / 'opens.trace')
                      and observation['updates'] == readiness.digest(fit / 'updates.jsonl'),
                      'changed or failed independent observation')
    inventory = read_inventory(directory, manifest)
    readiness.require(observation['read_inventory'] == {str(p): h for p, h in inventory.items()},
                      'changed read inventory')
    trace_reads((fit / 'opens.trace').read_text(), directory, inventory, observation['cwd'])
    panel = seal.train_panel(directory, manifest['worlds'])
    cost = readiness.read(fit / 'cost.json')
    trainer_cpu = max(cost['cpu_seconds'], observation['child_cpu_seconds'])
    readiness.require(trainer_cpu < CAP_SECONDS, 'observed trainer CPU cap')
    state = replay(fit, manifest, panel, arm, seed, CAP_SECONDS-trainer_cpu)
    first = readiness.read(fit / 'first100.json')
    validate_first100(first, observation['process_start'])
    readiness.require(cost['first100'] == first and first['updates'] == min(100, models.STEPS)
                      and 0 < first['cpu_seconds'] <= cost['cpu_seconds']
                      and first['projected_trainer_cpu_seconds'] <= CAP_SECONDS
                      and cost['cap_cpu_seconds'] == CAP_SECONDS
                      and cost['backend'] == 'cpu' and cost['splits'] == ['train']
                      and cost['inputs'] == ['start', 'colors'], 'invalid cost or first-100 evidence')
    evidence = dict(manifest=mid, arm=arm, seed=seed, sources=manifest['sources'],
                    reads={'train.json': manifest['worlds']['worlds']['train']['sha256']},
                    inputs=['start', 'colors'], checkpoint_sha256=readiness.digest(fit / 'final.npz'))
    _write_or_match(fit / 'audit.json', evidence)
    # Recompute all expensive facts before timing, then bind monitor hashes.
    # The outer --measure observer also charges the remaining reads and exit.
    facts = seal.fit_facts(fit, manifest, panel, arm, seed, state, monitor=False)
    wall = time.monotonic()-start
    audit_cpu = time.process_time()
    audit_cost = dict(cpu_seconds=audit_cpu, wall_seconds=wall,
                     process_cpu_seconds=audit_cpu, process_start=start, cores=cores,
                     trainer_cpu_seconds=trainer_cpu, cap_cpu_seconds=CAP_SECONDS,
                     observation=seal.identity(observation), first100=seal.identity(first),
                     cost=seal.identity(cost), replay='all optimizer steps and all final leaves')
    readiness.require(audit_cost['cpu_seconds'] + trainer_cpu <= CAP_SECONDS, 'fit + audit CPU cap')
    cost_path = fit / 'audit-cost.json'
    if cost_path.exists():
        # Preserve original measured data and receipt; charge additional rechecks
        # separately at pin. Never rewrite a historical passing measurement.
        cost_path = fit / f'recheck-cost-{time.monotonic_ns()}.json'
    write(cost_path, audit_cost)
    facts['monitor'] = seal.monitor_facts(fit)
    receipt = dict(kind='a3', fit=fit.name, manifest=mid, sources=manifest['sources'],
                   checkpoint_sha256=evidence['checkpoint_sha256'], verdict='pass', reasons=[], **facts)
    _write_or_match(fit / 'receipt.json', receipt)
    return receipt


def _write_or_match(path, value, stable=True):
    if path.exists():
        if stable:
            readiness.require(readiness.read(path) == value, f'changed {path.name}')
    else:
        write(path, value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', required=True, type=Path)
    parser.add_argument('--arm', choices=models.ARMS, required=True)
    parser.add_argument('--seed', choices=models.SEEDS, type=int, required=True)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--sentinel', action='store_true')
    parser.add_argument('--partial-replay', action='store_true')
    args = parser.parse_args()
    try:
        if args.partial_replay:
            manifest = frozen(args.directory)
            panel = seal.train_panel(args.directory, manifest['worlds'])
            replay(args.directory / f'{args.arm}{args.seed}', manifest, panel,
                   args.arm, args.seed, partial=True)
            return 0
        if args.run:
            supervise(args.directory, args.arm, args.seed, args.sentinel)
        receipt = audit(args.directory, args.arm, args.seed)
        print(json.dumps(dict(verdict='pass', receipt=seal.identity(receipt))))
        return 0
    except Exception as exc:
        print(json.dumps(dict(verdict='fail', reason=str(exc))), file=sys.stderr)
        failure = args.directory / f'{args.arm}{args.seed}' / 'audit-failure.json'
        if failure.parent.is_dir() and not failure.exists():
            write(failure, dict(verdict='fail', reason=str(exc)))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

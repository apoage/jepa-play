"""A3F | A3 | build | Can matched train-only fits be independently admitted?

A3FD | A3 | build | Does admission charge each fit's own process CPU?

One CPU fit; stdout is the supervisor-owned per-update evidence stream.
No held reader, selection, tuning, or receipt writer lives in the trainer.
"""

import argparse
import json
import os
from pathlib import Path
import platform
import resource
import sys
import time

# Captured before numerical imports. Production supplies the launcher's clock;
# in-process synthetic fixtures may use this conservative earlier fallback.
IMPORT_START = time.monotonic()

import jax
import numpy as np

from jepa_play import a3_models as models, a3_seal as seal, readiness

CAP_SECONDS = 120 * 60 / 20  # frozen total CPU cap, shared trainer + replay per fit


def write(path, obj):
    with Path(path).open('x') as out:
        json.dump(obj, out, sort_keys=True, allow_nan=False)
        out.write('\n')


def frozen(directory):
    directory = Path(directory)
    manifest = readiness.read(directory / 'freeze.json')
    readiness.require(manifest == seal.freeze(manifest['worlds']), 'stale freeze')
    commit = readiness.read(directory / 'precommit.json')
    expected = dict(schema='a3-precommit-v1', manifest=seal.identity(manifest),
                    worlds=seal.identity(manifest['worlds']), sources=manifest['sources'],
                    fits=[f'{a}{s}' for s in models.SEEDS for a in models.ARMS],
                    cap_cpu_seconds=CAP_SECONDS, inputs=['start', 'colors'], splits=['train'],
                    selection='last only; no DEV selection',
                    panel_audit=readiness.digest(directory / 'panel-audit.json'))
    readiness.require(commit == expected, 'missing or stale precommit')
    audit = readiness.read(directory / 'panel-audit.json')
    readiness.require(audit['verdict'] == 'pass' and audit['worlds'] == seal.identity(manifest['worlds'])
                      and audit['sources'] == manifest['worlds']['sources']
                      and audit['panels'] == {w: v['sha256'] for w, v in
                                             manifest['worlds']['worlds'].items()}, 'panel audit binding')
    return manifest


def deny_held_reads(event, args):
    """Early cooperative guard; strace independently observes actual opens.

    Not an OS sandbox, and deliberately not advertised as one.
    """
    if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
        path = Path(os.fsdecode(args[0]))
        if path.name in ('graph.json', 'register.json'):
            raise PermissionError('A3 trainer refuses held panel access')


def train(directory, arm, seed, emit):
    start = float(os.environ.get('A3_PROCESS_START', IMPORT_START))
    readiness.require(0 < start <= IMPORT_START, 'process start after trainer import')
    cpu = 0.  # process_time already includes Python startup and all imports
    directory = Path(directory)
    manifest = frozen(directory)
    readiness.require(arm in models.ARMS and seed in models.SEEDS, 'unknown fit')
    fit = directory / f'{arm}{seed}'
    fit.mkdir(exist_ok=False)
    panel = seal.train_panel(directory, manifest['worlds'])
    state = models.init(seed)
    history = {'0': dict(models.diagnostics(state, panel, arm), update_norm=0., finite=True)}
    counts = {str(n): 0 for n in models.LENGTHS}
    changes = {str(n): np.zeros((2, n), np.int64) for n in models.LENGTHS}
    first = None
    warmup_cpu = None
    measured_steps = min(100, models.STEPS)
    warmup_steps = measured_steps // 2
    try:
        for step, (batch, changed) in enumerate(models.batches(panel, seed, arm), 1):
            before = seal.online_id(state)
            state, value, norm, finite = models.update(state, batch, arm)
            row = dict(count=step, batch=seal.batch_id(batch), before=before,
                       after=seal.online_id(state), loss=float(value), norm=float(norm), finite=bool(finite))
            readiness.require(row['finite'] and np.isfinite([row['loss'], row['norm']]).all()
                              and row['norm'] > 0 and row['before'] != row['after'], 'invalid update')
            key = str(batch.actions.shape[-1])
            counts[key] += len(batch.x)
            changes[key] += changed
            if step in (models.STEPS // 2, models.STEPS):
                history[str(step)] = dict(models.diagnostics(state, panel, arm), finite=True,
                                         update_norm=row['norm'], last_batch_loss_before_update=row['loss'])
            elapsed = time.process_time() - cpu
            if step == warmup_steps:
                warmup_cpu = elapsed
            if step == measured_steps:
                # Compile/setup once; x2 only on the remaining steady-state work.
                wall = time.monotonic()-start
                cores = len(os.sched_getaffinity(0))
                steady = elapsed - warmup_cpu
                first = dict(updates=step, cpu_seconds=elapsed, wall_seconds=wall,
                             warmup_updates=warmup_steps, cpu_seconds_0_50=warmup_cpu,
                             cpu_seconds_50_100=steady, audit_cpu_seconds=0.,
                             process_start=start, trainer_import=IMPORT_START, cores=cores,
                             measured_at=time.monotonic(),
                             projected_trainer_cpu_seconds=warmup_cpu +
                             2 * steady * (models.STEPS-warmup_steps) / (step-warmup_steps))
                # Durable partial state for a cold, separate-process audit replay.
                arrays = models._archive(state, arm, seed, seal.identity(manifest))
                arrays['step'] = np.asarray(step)
                with (fit / 'partial.npz').open('xb') as out:
                    np.savez(out, **arrays)
                write(fit / 'partial-report.json', dict(history=history))
                write(fit / 'first100.json', first)
                emit(row)  # supervisor sees update 100 only after evidence is durable
                readiness.require(first['projected_trainer_cpu_seconds'] <= CAP_SECONDS,
                                  'first-100 projection exceeds cap')
                if os.environ.get('A3_WAIT_FOR_FAN') == '1':
                    # Control pipe only, never a fifth data-file input. The
                    # sentinel remains live until the other 19 are co-started.
                    readiness.require(sys.stdin.readline() == 'release\n', 'missing cohort fan release')
            else:
                emit(row)
            readiness.require(elapsed <= CAP_SECONDS / 2, 'trainer CPU cap')
        report = dict(arm=arm, seed=seed, history=history, forks=counts,
                      changed_fractions={k: (v/counts[k]).tolist() for k, v in changes.items()},
                      failures=history[str(models.STEPS)]['failures'])
        write(fit / 'report.json', report)
        # save_checkpoint also reads its output to return a digest. The trainer
        # must remain write-only outside the four inputs; the auditor hashes it.
        arrays = models._archive(state, arm, seed, seal.identity(manifest))
        readiness.require(int(state.opt[0].count) == models.STEPS and all(
            np.isfinite(v).all() for v in arrays.values() if v.dtype.kind == 'f'), 'invalid checkpoint')
        with (fit / 'final.npz').open('xb') as out:
            np.savez(out, **arrays)
    except Exception as exc:
        write(fit / 'failure.json', dict(error=str(exc), stage='trainer'))
        raise
    finally:
        write(fit / 'cost.json', dict(cpu_seconds=time.process_time()-cpu,
              wall_seconds=time.monotonic()-start, process_start=start, trainer_import=IMPORT_START,
              first100=first,
              peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              hardware=platform.machine(), processor=next((line.partition(':')[2].strip()
                  for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),
                  'unknown'), affinity=sorted(os.sched_getaffinity(0)),
              backend=jax.default_backend(), precision='fp32/highest', threads={k: os.environ.get(k) for k in
              ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')},
              online_scalars=sum(a.size for a in jax.tree.leaves(state.online)),
              ema_bytes=sum(a.nbytes for a in jax.tree.leaves(state.ema)),
              optimizer_bytes=sum(a.nbytes for a in jax.tree.leaves(state.opt)),
              cap_cpu_seconds=CAP_SECONDS, inputs=['start', 'colors'], splits=['train']))
    return fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', required=True, type=Path)
    parser.add_argument('--arm', choices=models.ARMS, required=True)
    parser.add_argument('--seed', type=int, choices=models.SEEDS, required=True)
    args = parser.parse_args()
    sys.addaudithook(deny_held_reads)
    train(args.directory, args.arm, args.seed, lambda row: print(json.dumps(row, sort_keys=True), flush=True))


if __name__ == '__main__':
    main()

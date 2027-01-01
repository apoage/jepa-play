"""A3F pre-fit panel audit/register commitment and post-fit cohort identity.

prepare is the only panel reader here, before any fits or scores. pin never
opens a held panel. The lead, not this tool, installs the resulting trusted ID.
"""

import argparse
import os
from pathlib import Path
import shutil
import time

PROCESS_START = float(os.environ.get('A3_PROCESS_START', time.monotonic()))

from experiments.a3_fit import CAP_SECONDS, frozen, write
from jepa_play import a3_models as models, a3_panels as panels, a3_seal as seal, readiness


def prepare(source, directory):
    cpu_start = time.process_time()
    source, directory = Path(source), Path(directory)
    worlds = readiness.read(source / 'manifest.json')
    # Independently implemented register interpreter regenerates every byte.
    blobs = panels.regenerate(worlds)
    for world, blob in blobs.items():
        readiness.require((source / f'{world}.json').read_bytes() == blob, f'foreign {world} panel')
    manifest = seal.freeze(worlds)
    directory.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(source / 'train.json', directory / 'train.json')
    write(directory / 'freeze.json', manifest)
    panel_audit = dict(schema='a3-panel-audit-v1', verdict='pass', worlds=seal.identity(worlds),
                       sources=worlds['sources'], panels={w: panels.digest(b) for w, b in blobs.items()},
                       prior_cpu_seconds=float(os.environ.get('A3_PRIOR_CPU_SECONDS', '0')),
                       setup_cpu_seconds=max(time.process_time(),
                                             (time.monotonic()-PROCESS_START)*len(os.sched_getaffinity(0))),
                       method='independent register regeneration; exact manifest and split bytes')
    write(directory / 'panel-audit.json', panel_audit)
    write(directory / 'precommit.json', dict(schema='a3-precommit-v1', manifest=seal.identity(manifest),
          worlds=seal.identity(worlds), sources=manifest['sources'],
          fits=[f'{a}{s}' for s in models.SEEDS for a in models.ARMS], cap_cpu_seconds=CAP_SECONDS,
          inputs=['start', 'colors'], splits=['train'], selection='last only; no DEV selection',
          panel_audit=readiness.digest(directory / 'panel-audit.json')))
    frozen(directory)
    return manifest


def pin(directory):
    cpu_start = time.process_time()
    directory = Path(directory)
    manifest = frozen(directory)
    readiness.require(not (directory / 'cohort.json').exists(), 'cohort already exists')
    fits, hashes = {}, set()
    setup = readiness.read(directory / 'panel-audit.json')
    total_cpu = setup['setup_cpu_seconds'] + setup['prior_cpu_seconds']
    panel = seal.train_panel(directory, manifest['worlds'])
    for seed in models.SEEDS:
        for arm in models.ARMS:
            fit = directory / f'{arm}{seed}'
            readiness.require(not (fit / 'failure.json').exists() and not (fit / 'audit-failure.json').exists(),
                              'preserved failure blocks cohort')
            receipt = readiness.read(fit / 'receipt.json')
            state = models.load_checkpoint(fit / 'final.npz', arm, seed, seal.identity(manifest),
                                           receipt['checkpoint_sha256'])
            facts = seal.fit_facts(fit, manifest, panel, arm, seed, state)
            readiness.verified_a3_receipt(fit, manifest, seal.identity(receipt), facts)
            measured = readiness.read(fit / 'process-exit.json')
            readiness.require(measured['exit_code'] == 0 and measured['charged_cpu_seconds'] <= CAP_SECONDS,
                              'full process cost or exit')
            # Outer measurement includes supervisor, trainer, strace, partial
            # replay observer and full replay. Charge each exactly once.
            total_cpu += measured['charged_cpu_seconds']
            total_cpu += sum(readiness.read(p)['cpu_seconds'] for p in fit.glob('recheck-cost-*.json'))
            digest = receipt['checkpoint_sha256']
            readiness.require(digest not in hashes, 'reused checkpoint')
            hashes.add(digest)
            fits[fit.name] = seal.identity(receipt)
    cohort = dict(manifest_id=seal.identity(manifest), fits=fits)
    total_cpu += max(time.process_time(), (time.monotonic()-PROCESS_START)*len(os.sched_getaffinity(0)))
    readiness.require(total_cpu <= 120 * 60, 'cohort setup + fits + audits + pin CPU cap')
    write(directory / 'cohort-cost.json', dict(cpu_seconds=total_cpu, cap_cpu_seconds=120 * 60,
          includes=['declared prior review/unit tests', 'panel regeneration', 'observed trainer/import/strace',
                    'supervisor', 'audit replay', 'pin including imports'], excludes=['held scoring']))
    write(directory / 'cohort.json', cohort)
    return cohort


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'pin'))
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--panels', type=Path)
    args = parser.parse_args()
    if args.action == 'prepare':
        parser.error('--panels is required for prepare') if args.panels is None else None
        prior = os.environ.get('A3_PRIOR_CPU_SECONDS')
        if prior is None or not 0 <= float(prior) <= 120 * 60:
            parser.error('A3_PRIOR_CPU_SECONDS must declare review/fixture CPU already spent within the frozen cap')
        value = prepare(args.panels, args.directory)
    else:
        value = pin(args.directory)
    print(seal.identity(value))


if __name__ == '__main__':
    main()

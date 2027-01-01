"""One pinned JX child. Only its parent can account through interpreter exit."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

# notes/results/jx-joint-protocol.md:67,74 (whole project and JXF respectively).
JX_CPU = 22 * 3600
FIT_CPU = 6 * 3600


def check_budget(cpu):
    if not math.isfinite(cpu) or not 0 < cpu <= JX_CPU or cpu > FIT_CPU:
        raise ValueError(f'CPU cap: matrix={cpu:.3f}s JX={JX_CPU}s JXF={FIT_CPU}s')


def charge(path):
    record = json.loads(path.read_text())
    if not (record['cores'] == 1 and 0 < record['wall'] == record['cpu']
            == record['exit'] - record['origin']):
        raise ValueError(f'invalid lane cost: {path}')
    return record['cpu']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('lock', 'fit', 'seal'))
    parser.add_argument('root', type=Path)
    parser.add_argument('--seed', type=int)
    args, rest = parser.parse_known_args()
    root = args.root
    if len(os.sched_getaffinity(0)) != 1:
        parser.error('pin one CPU')
    command = [sys.executable, '-B', '-m', 'experiments.jx_fit', args.action, str(root), *rest]
    if args.action == 'fit':
        command.extend(['--seed', str(args.seed)])
        path = root / str(args.seed) / 'complete.json'
    else:
        path = root / f'{args.action}-cost.json'
    origin = time.monotonic()
    child = subprocess.run(command, env=dict(os.environ, JX_PROCESS_START=str(origin)),
                           stdout=subprocess.PIPE if args.action == 'seal' else None, check=True)
    end = time.monotonic()
    record = dict(origin=origin, exit=end, cores=1, wall=end-origin, cpu=end-origin)
    if args.action == 'seal':
        prior = json.loads((root / 'pre-seal.json').read_text())['cpu']
        record['total_cpu'] = prior + record['cpu']
    with path.open('x') as out:
        json.dump(record, out, allow_nan=False)
    check_budget(record.get('total_cpu', record['cpu']))
    if args.action == 'seal':
        os.link(root / 'pending-cohort.json', root / 'cohort.json')
        sys.stdout.buffer.write(child.stdout)
    elif args.action == 'fit':
        # Do not release the other lanes if actual output/teardown invalidates the estimate.
        check_budget(charge(root / 'lock-cost.json') + record['cpu'] * 5)


if __name__ == '__main__':
    main()

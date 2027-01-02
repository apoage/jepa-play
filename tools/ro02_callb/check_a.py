"""Check the actual A log boundaries and durable finals before admitting B, not P1."""
import json
from pathlib import Path
import re
import sys


def outstanding(run, plan):
    completed = set()
    for name, fits in plan['logs'].items():
        log = (run / (name + '.log')).read_text()
        chunks = [int(s) for s in re.findall(r'^step (\d+) loss ', log, re.M)]
        expected = [s for _, steps in fits for s in range(200, steps + 1, 200)]
        if chunks != expected:
            raise ValueError(f'{name}: incomplete or ambiguous A log; review resumes separately')
        for fit, steps in fits:
            directory = run / 'ckpt/p' / fit
            config = json.loads((directory / 'config.json').read_text())
            if not (config['finished'] is True and config['steps_done'] == config['steps_planned'] == steps
                    and (directory / f'ckpt_{steps:08d}.npz').stat().st_size):
                raise ValueError(f'{fit}: missing final')
            completed.add(fit)
    remaining = [fit for fit in plan['world'] if fit not in completed]
    if remaining != plan['scheduled']:
        raise ValueError('remaining tuples differ from frozen B')
    return remaining


if __name__ == '__main__':
    print('Call B remaining:', *outstanding(Path(sys.argv[1]), json.loads(Path('plan.json').read_text())))

"""Local mixed-stage probes. Never launch a trainer or use a real GPU."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

import pytest

from tools import ro02_mux as mux, ro02_p_plan as p

ROOT = Path(__file__).resolve().parents[1]
MAIN = os.environ.get('JEPA_PLAY_MAIN', str(ROOT))


def task(name='x', **changes):
    row = dict(name=name, device='cpu', inputs={}, deadline_s=20, depends_on=[],
               on_miss='cancel', command='true')
    if 'filler' in changes:
        del row['command']
    return row | changes


def stage(tmp, jobs, budget=None, *options):
    manifest = tmp / 'plan.json'
    manifest.write_text(json.dumps(dict(budget=budget or {'1': 1, 'cpu': 4}, tasks=jobs)))
    return subprocess.run(['bash', 'tools/ro02_stage_p.sh', 'dry', 'B', *options, '--extras', str(manifest)],
                          env=dict(os.environ, JEPA_PLAY_MAIN=MAIN, P_STAGE_ROOT=str(tmp)),
                          cwd=ROOT, capture_output=True, text=True)


@pytest.mark.parametrize('jobs,reason', [
    ([task(inputs={'absent': '0'*64})], 'missing'),
    ([task(inputs={'data': '0'*64})], 'bad sha256'),
    ([task(inputs={'link': '0'*64})], 'symlink'),
    ([task(inputs={'../other': '0'*64})], 'unsafe'),
    ([task(), task()], 'duplicate'), ([task('p-w64-b')], 'duplicate'),
    ([task(depends_on=['missing'])], 'unknown dependency'),
    ([task(depends_on=['y']), task('y', depends_on=['x'])], 'cycle'),
    ([task(command='echo ${a:-bad}')], 'exp launcher'),
    ([task(command='if then')], 'does not parse'),
    ([task(command='true\nx')], 'invalid command'),
    ([task(device='1')], 'budget exceeded'),
    ([task(str(i)) for i in range(5)], 'budget exceeded'),
    ([task(deadline_s=-1)], 'invalid deadline'), ([task(on_miss='run')], 'invalid on_miss'),
])
def test_refuse(tmp_path, jobs, reason, stage_runner):
    (tmp_path / 'data').write_text('input')
    (tmp_path / 'link').symlink_to('data')
    result = stage(tmp_path, jobs)
    assert result.returncode and reason in result.stderr, result.stderr
    assert not (tmp_path / 'dry/stage-B').exists()


def test_bundle(tmp_path, stage_runner):
    data = tmp_path / 'data'
    data.mkdir()
    (data / 'a').write_bytes(b'a')
    (data / 'b').write_bytes(b'b')
    (tmp_path / 'helper').write_bytes(b'a')
    a, b = [hashlib.sha256(x).hexdigest() for x in (b'a', b'b')]
    tree = hashlib.sha256(f'{a}  a\n{b}  b\n'.encode()).hexdigest()
    jobs = [task(inputs={'data': tree, 'helper': a}, command='cmp extras/helper extras/data/a'),
            task('after', depends_on=['p-w64-b-g1', 'x'], inputs={'helper': a}),
            task('sample', filler=True)]
    opts = ('--par', '1', '--gated', '1', '--share')
    assert 'budget exceeded' in stage(tmp_path, jobs, {'1': 1, 'cpu': 3}, *opts).stderr
    result = stage(tmp_path, jobs, {'1': 2, 'cpu': 3}, *opts)
    assert result.returncode == 0, result.stderr
    root = tmp_path / 'dry/stage-B'
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=root, check=True)
    paths = {line.split('  ')[1] for line in (root / 'SHA256SUMS').read_text().splitlines()}
    assert {'./extras/data/a', './extras/data/b', './extras/helper', './extras.json', './DRAIN.sh'} <= paths
    lines = (root / 'tasks.tsv').read_text().splitlines()
    assert lines[0] == p.task_lines('B', 1, 1, True)[0]
    assert '1-1(p-w64-b-g1:1)' in (root / 'GATES.txt').read_text()
    assert len({line.split('\t')[2] for line in lines[2:]}) == len(jobs)
    for line in lines:
        cmd = line.split('\t')[3]
        subprocess.run(['bash', '-n'], input=cmd, text=True, check=True)
        assert not re.search(r'\$\{(?![A-Za-z_][A-Za-z0-9_]*\})', cmd)
    gates = set(re.findall(r'out/\.go-\d+-\d+', '\n'.join(lines)))
    assert set(subprocess.check_output(['./DRAIN.sh'], cwd=root, text=True).splitlines()) == gates == {'out/.go-1-1'}
    assert (root / 'out/.go-1-1').exists()


def test_gate_wait(tmp_path, stage_runner):
    parent = 'p-w64-b-g1'
    jobs = [task('child', depends_on=[parent], command='touch bad'),
            task('extra', command='until [ -f out/.go-2-1 ]; do sleep 30; done && touch ran')]
    result = stage(tmp_path, jobs, {'1': 2, 'cpu': 2}, '--gated', '1', '--gate-wait', '0')
    assert result.returncode == 0, result.stderr
    root = tmp_path / 'dry/stage-B'
    lines = (root / 'tasks.tsv').read_text().splitlines()
    assert len(set(re.findall(r'gate_start=(\d+);', '\n'.join(lines)))) == 1
    cmds = {line.split('\t')[0]: line.split('\t')[3] for line in lines}
    for name in [parent, 'child', 'extra']:
        output = subprocess.check_output(['bash', '-c', cmds[name]], cwd=root, text=True, timeout=3)
        if name == 'child':
            assert f'{parent} not done' in output
        else:
            key = '1-1' if name == parent else '2-1'
            assert output.strip() == f'cancel {name}: gate {key} not opened within 0 min'
        assert (root / f'out/.cancel-{name}').exists()
        assert not (root / f'out/.done-{name}').exists()
    assert not (root / 'bad').exists() and not (root / 'ran').exists()
    opened = tmp_path / 'opened'
    opened.mkdir()
    assert set(subprocess.check_output([root / 'DRAIN.sh'], cwd=opened, text=True).splitlines()) == {
        'out/.go-1-1', 'out/.go-2-1'}
    subprocess.run(['bash', '-c', cmds['extra']], cwd=opened, check=True, timeout=3)
    assert (opened / 'ran').exists() and (opened / 'out/.done-extra').exists()


def test_stage_clock_and_open_parent(tmp_path):
    # Plant an old stage stamp and a harmless P body. No real trainer is run.
    spec = {'budget': {'cpu': 2}, 'tasks': [task('child', depends_on=['parent'])]}
    row = 'parent\tcpu\t.\t' + p.gate_prefix('parent', '1-1', 1, 1) + 'touch ran'
    lines, _ = mux.compile_lines(spec, [row], gate_wait=1, start=1)
    cmd = lines[0].split('\t')[3]
    subprocess.run(['bash', '-c', cmd], cwd=tmp_path, check=True, timeout=3)
    assert (tmp_path / 'out/.cancel-parent').exists() and not (tmp_path / 'ran').exists()
    opened = tmp_path / 'opened'
    (opened / 'out').mkdir(parents=True)
    (opened / 'out/.go-1-1').touch()
    for line in lines:
        subprocess.run(['bash', '-c', line.split('\t')[3]], cwd=opened, check=True, timeout=3)
    assert (opened / 'ran').exists() and (opened / 'out/.done-child').exists()


def commands(*jobs):
    lines, _ = mux.compile_lines({'budget': {'cpu': len(jobs)+1}, 'tasks': list(jobs)},
                                 ['parent\tcpu\t.\texit 7'])
    return {line.split('\t')[0]: ['bash', '-c', line.split('\t')[3]] for line in lines}


def test_failure_fanout(tmp_path):
    cmds = commands(task('held'), task('child', depends_on=['held', 'parent'], command='touch bad'),
                    task('grand', depends_on=['child'], on_miss='fail'), task('independent'),
                    task('broken', command='exit 9'), task('next', depends_on=['broken']))
    for name, code in [('parent', 7), ('child', 0), ('grand', 1), ('independent', 0), ('broken', 9), ('next', 0)]:
        assert subprocess.run(cmds[name], cwd=tmp_path, timeout=4).returncode == code
    assert not (tmp_path / 'bad').exists()
    assert {f.name for f in (tmp_path / 'out').iterdir()} == {
        '.cancel-parent', '.cancel-child', '.cancel-grand', '.done-independent', '.cancel-broken', '.cancel-next'}


def test_admission_and_deadline(tmp_path):
    cmds = commands(task('x'), task('late', depends_on=['x'], deadline_s=1, command='touch bad'),
                    task('leaf', depends_on=['late']), task('ready', depends_on=['x'], command='touch ran'))
    with subprocess.Popen(cmds['ready'], cwd=tmp_path) as waiting:
        for name in ['late', 'leaf']:
            subprocess.run(cmds[name], cwd=tmp_path, check=True, timeout=4)
            assert (tmp_path / f'out/.cancel-{name}').exists()
        assert waiting.poll() is None and not (tmp_path / 'ran').exists()
        subprocess.run(cmds['x'], cwd=tmp_path, check=True)
        assert waiting.wait(timeout=4) == 0
    assert (tmp_path / 'ran').exists() and not (tmp_path / 'bad').exists()


def test_filler(tmp_path):
    fake = tmp_path / 'nvidia-smi'
    fake.write_text('#!/bin/bash\necho sample\n')
    fake.chmod(0o755)
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", RO02_RUN=str(tmp_path))
    cmds = commands(task('f', filler=True), task('stopped', filler=True, depends_on=['parent']))
    subprocess.run(cmds['f'], cwd=tmp_path, env=env, check=True, timeout=4)
    assert (tmp_path / 'f.csv').read_text() == 'sample\n'
    (tmp_path / 'out/.stop-filler').touch()
    subprocess.run(cmds['stopped'], cwd=tmp_path, env=env, check=True, timeout=4)
    assert not (tmp_path / 'stopped.csv').exists()
    assert (tmp_path / 'out/.cancel-stopped').exists()


def test_default_stage_bytes(tmp_path, stage_runner):
    old = tmp_path / 'old.sh'
    old.write_bytes((ROOT / 'tests/fixtures/p-stage-2fda563.sh.txt').read_bytes())
    env = dict(os.environ, JEPA_PLAY_MAIN=MAIN, P_STAGE_ROOT=str(tmp_path))
    for run, script in [('old', old), ('new', ROOT / 'tools/ro02_stage_p.sh')]:
        subprocess.run(['bash', script, run, 'B'], cwd=ROOT, env=env, check=True)
    subprocess.run(['diff', '-qr', tmp_path / 'old/stage-B', tmp_path / 'new/stage-B'], check=True)

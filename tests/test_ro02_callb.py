"""Local-only Call B assembly, including real freeze and schema checks."""
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

from tools import ro02_p_plan as p
from tools.ro02_callb import stage as b
from tools.ro02_callb.check_a import outstanding


MAIN = Path(os.environ.get('JEPA_PLAY_MAIN', p.ROOT))


def specs():
    return b.load(b.HERE / 'bundle.json'), b.load(b.HERE / 'extras.json')


def test_schema():
    schema = b.HERE.parent / 'ro02_extras.schema.json'
    manifest = b.HERE / 'extras.json'
    if shutil.which('jsonschema'):
        subprocess.run(['jsonschema', '-i', manifest, schema], check=True)
    else:
        import jsonschema
        jsonschema.validate(b.load(manifest), b.load(schema))
    b.mux.compile_lines(b.load(manifest), p.task_lines('B'))


def test_exp_guard_and_order():
    bundle, extras = specs()
    rows, _ = b.compile_rows(bundle, extras, 2, 1, 123)
    parsed = [row.split('\t') for row in rows]
    assert [r[0] for r in parsed] == ['p-w64-b', 'd2t-4b', 'format-4b', 'd2t-8b', 'format-8b']
    assert Counter(r[1] for r in parsed) == Counter(extras['budget'])
    assert [j['depends_on'] for j in extras['tasks']] == [[], ['d2t-4b'], ['format-4b'], ['d2t-8b']]
    for _, _, _, cmd in parsed:
        assert '${' not in cmd
        subprocess.run(['bash', '-n'], input=cmd, text=True, check=True)
    cmd = parsed[0][3]
    assert cmd.index('check_a.py') < cmd.index(p.fit_command('pw64', 3)) < cmd.index(p.fit_command('pw64', 4))
    assert cmd.count('--keep-ckpts 1') == cmd.count('--precision bf16') == 2
    assert 'gate_start=123' in parsed[3][3] and '14400' in parsed[3][3]
    assert 'out/.go-0-1' in parsed[3][3]
    assert 'out/.cancel-format-4b' in parsed[3][3]
    assert all(x not in '\n'.join(rows) for x in ('L0', 'W0', 'pw16-', '--split dev', '--split held'))
    with pytest.raises(ValueError, match='par'):
        b.compile_rows(bundle, extras, 1, 1, 123)
    extras['tasks'][0]['command'] = 'echo ${bad:-value}'
    with pytest.raises(ValueError, match='exp launcher'):
        b.compile_rows(bundle, extras, 2, 1, 123)


@pytest.mark.parametrize('lane', ['L', 'W64', 'W16'])
def test_explicit_card(lane):
    bundle, extras = specs()
    del bundle['cards'][lane]
    with pytest.raises(ValueError, match='explicit card'):
        b.compile_rows(bundle, extras, 2, 1, 123)


def test_a_boundary(tmp_path):
    plan = b.world_plan()
    for name, fits in plan['logs'].items():
        log = tmp_path / (name + '.log')
        with log.open('w') as stream:
            for fit, steps in fits:
                d = tmp_path / 'ckpt/p' / fit
                d.mkdir(parents=True)
                (d / 'config.json').write_text(json.dumps(dict(finished=True, steps_done=steps, steps_planned=steps)))
                (d / f'ckpt_{steps:08d}.npz').write_bytes(b'fixture')
                for step in range(200, steps + 1, 200):
                    print(f'step {step} loss 1.0', file=stream)
    assert outstanding(tmp_path, plan) == [p.fit_name('pw64', i) for i in (3, 4)]
    log.write_text(log.read_text().split('step 160000 loss')[0])
    with pytest.raises(ValueError, match='incomplete'):
        outstanding(tmp_path, plan)


def test_dry_and_stage(tmp_path, stage_runner):
    for model in b.MODELS:
        if not (MAIN / '.data/j926/stage' / f'{model}.sha256').exists():
            pytest.skip(f'private Call B manifest not in this checkout: {model}')
    cmd = ['bash', b.HERE / 'stage.sh']
    output = subprocess.check_output([*cmd, '--dry-run'], text=True)
    assert all(s in output for s in ('W16 GPU 2', 'W64 GPU 1', 'L GPU 0', 'exp guard OK'))
    stage = tmp_path / 'stage'
    subprocess.run([*cmd, '--out', stage], check=True)
    assert subprocess.run([*cmd, '--out', stage]).returncode != 0
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=stage, check=True)
    assert not list(stage.rglob('eval.json'))
    assert not list(stage.rglob('smoke.json'))
    for model in b.MODELS:
        t = stage / 'extras' / ('D1C-' + model)
        assert b.load(t / 'disjoint-review.json')['freeze_sha256'] == b.mux.digest(t / 'freeze.json')
        assert b.load(t / 'freeze.json')['manifest_sha256'] == b.mux.digest(stage / 'extras' / (model + '.sha256'))
        assert len(b.load(t / 'prompts-smoke.json')) == 24
    helper = (stage / 'extras/smoke.sh').read_text()
    assert '--split smoke' in helper and '--mode smoke-report' in helper
    assert '--split dev' not in helper and '--split held' not in helper
    assert 'JAX_PLATFORMS=cpu' in helper and 'unset D3_REGISTRY' in helper

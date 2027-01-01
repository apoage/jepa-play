"""JXV-3: planted train panels only; never depend on a held directory."""
import builtins
import io
import json
from pathlib import Path

import numpy as np
import pytest

from demos import a4b, jx_replay as demo
from experiments import jx_run as run
from jepa_play.readiness import digest, identity, read


@pytest.fixture(scope='module')
def bundle(tmp_path_factory):
    return demo.make_fixture(tmp_path_factory.mktemp('jx') / 'plant')


def watch(monkeypatch, worlds):
    opened = []

    def hook(original):
        def checked(file, *args, **kwargs):
            if isinstance(file, (str, Path)):
                path = Path(file).resolve()
                if path.is_relative_to(worlds) or 'jx-sealed-' in str(path):
                    opened.append(path)
                    if path.name != 'manifest.json':
                        pytest.fail(f'payload opened before admission: {path.name}')
            return original(file, *args, **kwargs)
        return checked

    for module in (builtins, io):
        monkeypatch.setattr(module, 'open', hook(module.open))
    return opened


def test_held_door(tmp_path, monkeypatch, capsys):
    worlds, fits = tmp_path / 'worlds', tmp_path / 'fits'
    worlds.mkdir()
    fits.mkdir()
    manifest = worlds / 'manifest.json'
    manifest.write_text(json.dumps(dict(schema='JXW-2', panels={}, sha256={'register/7/colors.npy': 'bad'})))
    cfg = run.protocol()
    monkeypatch.setattr(run, 'WORLD', digest(manifest))
    cohort = dict(manifest=run.manifest(cfg), receipts={})
    (fits / 'cohort.json').write_text(json.dumps(cohort))
    path = tmp_path / 'bundle.json'
    path.write_text(json.dumps(dict(version='JXV-1', kind='held', fits='fits', worlds='worlds',
                                    cohort_id=identity(cohort), checkpoint_sha256='0'*64,
                                    gate_sha256=digest(demo.GATE), manifest_sha256=digest(manifest))))
    opened = watch(monkeypatch, worlds)
    monkeypatch.setattr(run.jx_gate, 'admit', lambda data: ({'config': cfg}, {}))
    with pytest.raises(SystemExit) as exc:
        a4b.main(['replay', '--bundle', str(path), '--bundle-sha256', digest(path),
                  '--output', str(tmp_path / 'out')])
    assert exc.value.code == 2 and 'held door: cohort not admitted' in capsys.readouterr().err
    assert set(opened) == {manifest} and not (tmp_path / 'out').exists()


def test_held_loader_requires_admission_and_selected_pins(tmp_path, monkeypatch):
    calls = []
    path = tmp_path / 'bundle.json'
    obj = dict(version='JXV-1', kind='held', fits='fits', worlds='worlds', cohort_id='seal',
               gate_sha256='gate', manifest_sha256='worlds', checkpoint_sha256='wrong')

    def admit(fits, worlds, seal):
        assert (fits, worlds, seal) == (tmp_path / 'fits', tmp_path / 'worlds', 'seal')
        calls.append('admit')
        frozen = dict(config={}, sources={run.jx_gate.GATE: 'gate'}, worlds='worlds')
        return frozen, {}, {demo.FIT: 'selected'}, {demo.FIT: 'checkpoint'}

    monkeypatch.setattr(run, 'admit', admit)
    monkeypatch.setattr(run, 'panels', lambda *args: calls.append('panels'))
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match='held door'):
        demo.inputs(path, obj, digest(path))
    assert calls == ['admit']
    obj['checkpoint_sha256'] = 'checkpoint'
    path.write_text(json.dumps(obj))
    assert demo.inputs(path, obj, digest(path))[1] == 'selected'
    assert calls == ['admit', 'admit', 'panels']


def test_fixture_is_not_a_panel_loader(bundle, tmp_path, monkeypatch):
    opened = watch(monkeypatch, tmp_path / 'held')
    path = tmp_path / 'bundle.json'
    obj = read(bundle)
    for key in ('gate_sha256', 'manifest_sha256', 'checkpoint_sha256'):
        for name in ('train.json', 'fixture.jxm'):
            (tmp_path / name).write_bytes((bundle.parent / name).read_bytes())
        bad = dict(obj, **{key: '0'*64})
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError, match='digest mismatch'):
            demo.inputs(path, bad, digest(path))
    fake = tmp_path / 'train.json'
    fake.write_text(json.dumps(dict(panels={'held/route': 'fake'})))
    bad = dict(obj, manifest_sha256=digest(fake))
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match='not a planted train'):
        demo.inputs(path, bad, digest(path))
    assert not opened


def test_joint_command(bundle, tmp_path, capsys, monkeypatch):
    opened = watch(monkeypatch, tmp_path / 'held')
    monkeypatch.setattr(run, 'panels', lambda *args: pytest.fail('fixture used held loader'))
    out = tmp_path / 'replay'
    a4b.main(['replay', '--bundle', str(bundle), '--seed', '41', '--task', 'register,route',
              '--retrieval', 'off,on', '--modes', 'all', '--worlds', 'both',
              '--cases', 'first-per-stratum', '--output', str(out)])
    receipt = read(out / 'receipt.json')
    assert receipt == json.loads(capsys.readouterr().out) and not opened
    assert receipt['fit'] == demo.FIT and receipt['joint_pass'] is None
    assert receipt['identical_text_actions'] and receipt['all_text_before_unblock']
    passes = receipt['renderers']
    assert set(passes) == {'on', 'off', 'blocked'}
    assert all(0 < r['text_ns'] <= r['total_ns'] and min(r['case_ns_p50_p95']) > 0 for r in passes.values())
    rows = [json.loads(line) for line in (out / 'text.jsonl').read_text().splitlines()]
    assert {r['transcript_sha256'] for r in passes.values()} == {identity(rows)}
    tiles = np.load(out / 'tiles.npy', allow_pickle=False)
    assert len(tiles) == receipt['tiles'] == receipt['blocks'] == len(rows) == passes['blocked']['tiles']
    assert [(b['response_id'], b['segment_index']) for b in rows] == [(i, 0) for i in range(len(rows))]
    assert rows[0] == receipt['first']
    k = rows[0]['key']
    assert k['history'][:2] == ['register', 7] and k['history'][-2:] == [0, 0]
    assert (k['arm'], k['stratum'], k['mode'], k['world'], k['delay']) == ('full', 'common', 'off', 0, 3)
    assert [r['key']['stratum'] for r in rows[:5]] == list(demo.STRATA)
    assert {r['key']['arm'] for r in rows} == set(run.ARMS)
    assert {r['key']['mode'] for r in rows} == set(run.MODES)
    assert all(r['trace'][1:3] == [0, -2] for r in rows if r['key']['mode'] == 'off')
    failures = read(out / 'failures.json')
    assert len(failures) == 2*2*len(run.ARMS)*len(run.MODES)*2*2
    assert [r['key']['history'] for r in rows if r['key']['first_failure']] == [
        f['history'] for f in failures if f['history'] is not None]
    assert all(digest(out / name) == sha for name, sha in receipt['files'].items())


def test_swapped_source(monkeypatch):
    key = dict(task='register', length=7)
    cases = [(key, i, [], []) for i in (0, 1)]
    states = np.eye(2, dtype=np.float32)
    monkeypatch.setattr(demo, 'replay_case', lambda tree, panel, key, i, *args: ('same', states[i]))
    def render():
        return demo.render_pass('blocked', None, {('register', 7): None}, cases, 'pin')[1]
    a, b = render()
    states[:] = states[::-1].copy()
    c, d = render()
    assert a.digest != b.digest and (a.digest, b.digest) == (d.digest, c.digest)

"""Synthetic JXGATE plants only. No fit or held data."""
from itertools import product
import json
import shutil

import numpy as np
import pytest

from experiments import jx_run as run
from jepa_play import jx_gate as gate
from jepa_play.readiness import digest, read


@pytest.fixture
def locked(tmp_path, monkeypatch):
    admission = read(gate.ROOT / gate.ADMISSION)
    spec = read(gate.ROOT / gate.GATE)
    for name in (gate.ADMISSION, gate.GATE, *spec['inputs']):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(gate.ROOT / name, path)
    monkeypatch.setenv('JX_ADMISSION_SHA256', digest(tmp_path / gate.ADMISSION))
    return tmp_path, spec, admission


def test_chain(locked):
    root, spec, admission = locked
    assert gate.load_gate(root=root) == (spec, admission)
    assert spec['config'] == run.protocol() and spec['worlds_sha256'] == run.WORLD
    assert admission['config_sha256'] == run.CONFIG_LOCK
    assert set(spec['inputs']) >= set(run.SOURCES) - {gate.GATE, gate.ADMISSION}
    assert set(admission['reviews']) == {'JXMR', 'JXWR', 'JXER', 'JXER2', 'JXFR', 'JXFR2'}
    assert admission['second_family']['status'] == 'owed'
    for rule in spec['rules'].values():
        assert rule['seeds'] == 'config.pairs'
        if 'config_key' in rule:
            assert rule['threshold'] == spec['config']['gates'][rule['config_key']]


@pytest.mark.parametrize('name', [gate.ADMISSION, gate.GATE, 'experiments/jx_fit.py', 'jepa_play/jx_model.py'])
def test_changed(locked, name):
    root, _, _ = locked
    with (root / name).open('ab') as out:
        out.write(b' ')
    with pytest.raises(ValueError, match='changed input'):
        gate.load_gate(root=root)


def test_missing_or_unbound(locked, monkeypatch):
    root, _, admission = locked
    monkeypatch.delenv('JX_ADMISSION_SHA256')
    with pytest.raises(ValueError, match='unbound'):
        run.run(root, root, None, root / 'out')
    assert not (root / 'out').exists()
    del admission['reviews']['JXMR']
    path = root / gate.ADMISSION
    path.write_text(json.dumps(admission))
    with pytest.raises(ValueError, match='named reviews'):
        gate.load_gate(root=root, pin=digest(path))
    (root / gate.GATE).unlink()
    with pytest.raises(ValueError, match='missing input'):
        gate.load_gate(root=root, pin=digest(path))


def test_before_cohort(locked, monkeypatch):
    root, _, _ = locked
    monkeypatch.setattr(run, 'protocol', lambda: pytest.fail('must use file'))
    (root / 'manifest.json').write_text('{}')
    with pytest.raises(ValueError, match='changed input: manifest'):
        run.admit(root, root, None)


def test_file_drives_floors(locked):
    root, spec, admission = locked
    rules = spec['rules']
    values = {k: rules[k]['threshold'] for k in ('rank', 'effective', 'variance', 'spread')}
    final = dict(slices={k: values for k in ('goal', *map(str, range(12)))}, failures=[],
                 lengths={'1': dict(loss=0., forks=10, accuracy=rules['train']['threshold'])})
    panels = {'1': {'predictor_rows': 10}}
    gate.train_floors(rules, final, 'J', panels)
    # Stricter synthetic reseal. A supplied empty failures list cannot rescue it.
    rules['train']['threshold'] = spec['config']['gates']['train'] = 1.
    admission['config_sha256'] = run.identity(spec['config'])
    (root / gate.GATE).write_text(json.dumps(spec))
    admission['gate_sha256'] = digest(root / gate.GATE)
    (root / gate.ADMISSION).write_text(json.dumps(admission))
    changed, _ = gate.load_gate(root=root, pin=digest(root / gate.ADMISSION))
    with pytest.raises(ValueError, match='train accuracy'):
        gate.train_floors(changed['rules'], final, 'J', panels)
    final['lengths']['1']['forks'] = 1
    with pytest.raises(ValueError, match='denominator'):
        gate.train_floors(rules, final, 'J', panels)


@pytest.mark.parametrize('plant', ['omit', 'unassigned', 'double', 'source', 'duplicate'])
def test_criterion_ownership(locked, plant):
    root, spec, admission = locked
    reported = spec['accountability']['reported by JXH']
    if plant == 'omit':
        del spec['rules']['joint']
        admission['criteria'].remove('joint')
    elif plant == 'unassigned':
        reported.remove('joint')
    elif plant == 'double':
        reported.append('joint')
    elif plant == 'source':
        spec['rules']['joint']['source'] = ' '
    raw = json.dumps(spec)
    if plant == 'duplicate':
        raw = '{"rules": {},' + raw[1:]
    (root / gate.GATE).write_text(raw)
    admission['gate_sha256'] = digest(root / gate.GATE)
    (root / gate.ADMISSION).write_text(json.dumps(admission))
    with pytest.raises(ValueError, match='criteria|criterion|duplicate JSON'):
        gate.load_gate(root=root, pin=digest(root / gate.ADMISSION))


@pytest.fixture
def panel():
    cfg = read(gate.ROOT / gate.GATE)['config']
    task, length, recipe = cfg['tasks'][-1], cfg['lengths'][0], cfg['recipes'][0]
    keys = list(product(range(cfg['quota']), range(8), range(2), range(2)))
    rows = []
    for key in keys:
        g = key[1]
        rows.append(dict(key=[task, length, *key], targets=[0, int(g != 0)],
                         stratum='common' if not g else str(g) if g <= 3 else 'none',
                         separators=[g] if 1 <= g <= 3 else []))
    shape = (len(cfg['modes']), len(cfg['delays']), 2, len(keys), 4)
    saved = {arm+'_trace': np.tile(np.array([11, 0, -2, -2], np.int8), (*shape[:-1], 1))
             for arm in cfg['arms']}
    saved.update(display=np.zeros((len(keys), 2, 4, 8), np.uint8),
                 program=np.zeros((cfg['quota'], 2), bool), revision=np.zeros(cfg['quota'], bool))
    saved['keys'] = np.array(keys)
    saved['display'][..., 0] = 1
    return cfg, task, length, recipe, rows, saved, '31-41-J+P-route-7'


def test_valid_trace(panel):
    cfg, _, _, _, rows, saved, _ = panel
    trace = saved['full_trace']
    trace[..., 0, :] = [10, 3, 7, 8]
    trace[1, ..., 0, :] = [10, 3, -1, 8]
    trace[2, ..., 0, :] = [10, 0, -2, -2]  # unauthorized, not free success
    trace[3:5, ..., 0, :] = [8, 1, -3, -2]  # charged timeout
    counts = gate.denominators(*panel)
    assert counts['attempts_by_mode_delay']['full'] == [[2, 2]] * len(cfg['modes'])
    assert counts['attempts_by_mode_delay']['never-ask'] == [[0, 0]] * len(cfg['modes'])
    assert counts['histories'] == len(rows)


def test_minus_one_trace(panel):
    panel[5]['full_trace'].fill(-1)
    with pytest.raises(gate.Inconclusive, match='invalid action .*full/honest/0/0/0 stratum=common'):
        gate.denominators(*panel)


@pytest.mark.parametrize('mode,cell,field', [
    (0, [-2, 0, -2, -2], 'action'), (5, [12, 0, -2, -2], 'action'),
    (0, [8, -1, 3, 0], 'bill'), (0, [9, 1, 3, 0], 'bill'), (2, [8, 1, -2, -2], 'bill'),
    (0, [8, 1, 8, 0], 'reply'), (1, [9, 2, 0, 0], 'reply'), (2, [8, 0, 0, 0], 'reply'),
    (0, [8, 1, 0, 9], 'finish'), (0, [8, 1, 0, -1], 'finish'),
    (0, [8, 1, -3, 8], 'finish'), (0, [7, 0, -2, 0], 'finish')])
def test_single_bad_cell(panel, mode, cell, field):
    panel[5]['scrambled-prediction_trace'][mode, -1, -1, -1] = cell
    with pytest.raises(gate.Inconclusive, match='invalid '+field+'.*stratum=none'):
        gate.denominators(*panel)


@pytest.mark.parametrize('axis', ['pairs', 'modes', 'delays', 'arms', 'tasks', 'lengths', 'recipes'])
def test_duplicate_axis(panel, axis):
    values = panel[0][axis]
    values[-1] = values[0]
    with pytest.raises(gate.Inconclusive):
        gate.denominators(*panel)


@pytest.mark.parametrize('bad', ['31-42-J+P-route-7', '031-41-J+P-route-7', None])
def test_panel_id(panel, bad):
    with pytest.raises(gate.Inconclusive, match='panel ID'):
        gate.denominators(*panel[:-1], bad)


def test_invalid_counts_and_ids(panel):
    saved = panel[5]
    saved['forecast_ns'] = -1
    with pytest.raises(gate.Inconclusive, match='invalid count'):
        gate.denominators(*panel)
    saved['forecast_ns'] = 1
    panel[4][0]['key'][-1] = False
    with pytest.raises(gate.Inconclusive, match='history ID'):
        gate.denominators(*panel)


def test_no_partial_denominator(panel):
    args = panel
    _, _, _, _, rows, saved, _ = panel
    counts = gate.denominators(*args)
    assert counts['honest_separable'] == sum(r['stratum'].isdigit() for r in rows)
    assert counts['worlds_per_cell'] == len(rows)*2
    program = saved.pop('program')
    with pytest.raises(gate.Inconclusive, match='partial forecast'):
        gate.denominators(*args)
    saved['program'] = program
    saved['full_trace'] = saved['full_trace'][..., :1, :]
    with pytest.raises(gate.Inconclusive, match='partial trace'):
        gate.denominators(*args)
    saved['keys'][0] = saved['keys'][1]
    with pytest.raises(gate.Inconclusive, match='history'):
        gate.denominators(*args)

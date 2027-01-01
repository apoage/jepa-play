"""Synthetic OR1 traces and planted evidence. No optimizer steps or eval data."""
import json
from dataclasses import asdict

import jax
import numpy as np
import pytest

from experiments import readiness as cli, train_check, train_core_scale as trainer
from jepa_play import core_scale, readiness as R


def write(path, obj):
    path.write_text(json.dumps(obj))
    return path


def log(value=0.05, steps=80000, chunk=200):
    return ''.join(f'step {i} loss {value} (1.0s, 20.0 steps/s)\n' for i in range(chunk, steps + 1, chunk))


def test_trace_rules():
    means = R.parse_chunk_log('step 200 loss 1 (2s (compiling))\n' + log(), 200)
    assert means.duplicates == 1 and means[200] == .05
    assert R.flat(means, 80000, 'ladder', 'infonce')['eligible']
    means.update({i: .08 for i in range(56200, 64001, 200)})
    result = R.flat(means, 80000, 'ladder', 'infonce')
    assert not result['eligible'] and result['range'] == 0 and result['drift'] == pytest.approx(.03)
    means = R.parse_chunk_log(log(.4, 160000), 200)
    assert R.flat(means, 160000, 'world', 'infonce')['eligible']
    assert not R.flat(means, 160000, 'ladder', 'infonce')['eligible']
    assert R.flat(means, 160000, 'ladder', 'classes')['eligible']
    means[160000] = 2
    assert not R.flat(means, 160000, 'world', 'classes')['eligible']
    assert not R.cap(.4001, 'world', 'infonce')
    assert R.cap(.1, 'ladder', 'infonce')


def test_inclusive_windows_and_one_chunk_outside():
    means = R.parse_chunk_log(log(), 200)
    for step in range(56200, 64001, 200):
        means[step] = .07
    for step in range(68200, 72001, 200):
        means[step] = .055
    result = R.flat(means, 80000, 'ladder', 'infonce')
    assert result['windows']['tail'] == [.055, .05, .05]
    assert result['eligible'] and result['range'] == .005 and result['drift'] == .02
    means[72000] += .0001
    assert not R.flat(means, 80000, 'ladder', 'infonce')['eligible']


@pytest.mark.parametrize('bad,reason', [('nan', 'non-finite'), ('inf', 'non-finite'), ('', 'gap')])
def test_bad_chunk(bad, reason):
    with pytest.raises(ValueError, match=reason):
        R.parse_chunk_log(log().replace('step 400 loss 0.05', f'step 400 loss {bad}'), 200)
    with pytest.raises(ValueError, match='non-final'):
        R.parse_chunk_log(log(steps=79800), 200, 80000)


def matrix():
    from tools.ro02_p_plan import TUPLES
    return {lane: [([float(rate), steps], {'means': R.parse_chunk_log(log(value, steps), 200)})
                   for (rate, steps), value in zip(TUPLES, losses, strict=True)]
            for lane, losses in {'P-L': [.2, .05, .06, .2, .01], 'P-W64': [.5, .05, .5, .5, .5],
                                 'P-W16': [.5, .41, .06, .5, .01]}.items()}


def test_select(tmp_path):
    traces = matrix()
    result = R.select(traces)
    assert result['ladder']['choice'] == [.0003, 80000]
    assert result['world']['verdict'] == 'complete'
    assert result['world']['choice'] is None and 'no cohort' in result['world']['reason']
    traces['P-W64'][2] = traces['P-W16'][2]
    for (_, steps), trace in traces['P-L']:
        trace['means'] = R.parse_chunk_log(log(.11, steps), 200)
    path = write(tmp_path / 'traces', traces)
    out = tmp_path / 'choice'
    assert cli.main(['select', '--traces', path.as_posix(), '--out', str(out)]) == 0
    assert R.read(out)['world']['choice'] == [.0001, 80000] and R.read(out)['ladder']['choice'] is None
    traces['P-W16'][1][1]['means'] = R.parse_chunk_log(log(.07), 200)
    assert R.select(traces)['world']['choice'] == [.0001, 80000]  # worst beats better single size
    traces['P-W16'][1][1]['means'] = R.parse_chunk_log(log(.06), 200)
    assert R.select(traces)['world']['choice'] == [.0001, 80000]  # tied worst, lower peak


@pytest.mark.parametrize('kind,other,rate', [('ladder', 'world', .0003), ('world', 'ladder', .0001)])
def test_independent_selection(tmp_path, kind, other, rate):
    full = matrix()
    full['P-W64'][2] = full['P-W16'][2]
    traces = {lane: full[lane] for lane in R.LANES[kind]}
    result = R.select(traces)
    assert result[kind]['verdict'] == 'complete' and result[kind]['choice'] == [rate, 80000]
    assert result[other]['verdict'] == 'incomplete' and result[other]['choice'] is None

    # Even one missing trace cannot be supplied by a matching tuple in another lane.
    for lane in R.LANES[other]:
        partial = R.select({**full, lane: full[lane][:-1]})
        assert partial[kind] == result[kind]
        assert partial[other]['verdict'] == 'incomplete' and partial[other]['choice'] is None

    foreign = R.LANES[other][0]
    traces[foreign] = [([.0003, 80000], {'log': str(tmp_path / 'missing')})]
    out = tmp_path / 'choice'
    args = ['select', '--traces', str(write(tmp_path / 'input', traces)), '--out', str(out)]
    assert cli.main(args + ['--corpus', kind]) == 0
    assert R.read(out) == {kind: result[kind]}
    assert cli.main(args) == 1
    assert R.read(out)[kind] == result[kind] and R.read(out)[other]['verdict'] == 'incomplete'

    class Unreadable:
        def __iter__(self):
            pytest.fail('consulted foreign lane')

    traces[foreign] = Unreadable()
    assert R.select(traces, kind) == {kind: result[kind]}


@pytest.mark.parametrize('bad', ['one', 'lane', 'tuple', 'duplicate', 'foreign', 'gap', 'invalid'])
def test_incomplete_matrix(tmp_path, bad):
    traces = matrix()
    lane = traces['P-W64']
    if bad == 'one':
        traces = {'P-L': traces['P-L'][-1:]}
    elif bad == 'lane':
        del traces['P-W16']
    elif bad == 'tuple':
        lane.pop()
    elif bad == 'duplicate':
        lane[-1] = lane[0]
    elif bad == 'foreign':
        lane[-1][0][0] = .002
    elif bad == 'gap':
        del lane[-1][1]['means'][400]
    else:
        lane[-1][1]['means'][400] = 'nan'
    out = tmp_path / 'choice'
    assert cli.main(['select', '--traces', str(write(tmp_path / 'input', traces)), '--out', str(out)]) == 1
    result = R.read(out)
    assert result['world']['verdict'] == 'incomplete' and result['world']['choice'] is None
    if bad == 'one':
        assert result['ladder']['verdict'] == 'incomplete' and result['ladder']['choice'] is None
    else:
        assert result['ladder']['verdict'] == 'complete' and result['ladder']['choice'] == [.0003, 80000]


def manifest(kind, summary):
    cfg = summary['config']
    shape = dict(preset=summary['preset'], **{k: cfg[k] for k in R.SHAPE})
    seed = summary['seed']
    return dict(version=1, kind=kind, seeds=[seed], leakage='clean',
                sources={path: R.digest(R.ROOT / path) for path in R.REQUIRED_SOURCES},
                common={**{k: cfg[k] for k in R.RECIPE}, **{k: summary[k] for k in R.SUMMARY}},
                sizes={'new': shape, 'reference': shape}, fingerprints={str(seed): summary['data']['fingerprint']},
                fits={f'{size}-{loss}': dict(seed=seed, size=size, loss=loss)
                      for size in ('new', 'reference') for loss in R.LOSSES})


@pytest.fixture(scope='module')
def planted(tmp_path_factory):
    root = tmp_path_factory.mktemp('tiny')
    write(root / 'vocab.json', ['pad', 'bos', 'eos', 'unk', 'what', 'is', 'on', 'the', 'left', '?'])
    write(root / 'answers.json', ['ball'])
    meta = dict(seed=0, splits={'train': 3}, dim=8, objects=['ball'])
    write(root / 'meta.json', meta)
    np.savez(root / 'train.npz', tokens=np.tile(np.arange(4, 10, dtype=np.int32), (3, 1)),
             answer_id=np.zeros(3, int), answer_vec=np.ones((3, 8), np.float32), level=np.arange(1, 4),
             input_kind=np.zeros(3, int), input_vec=np.zeros((3, 8), np.float32), form_id=np.zeros(3),
             label_kind=np.zeros(3, int), objects=np.zeros((3, 1)), group=np.arange(3))
    for name in ('dev.npz', 'eval_known.npz', 'questions.json'):
        (root / name).write_bytes(b'not to be opened')
    cfg = core_scale.Config(width=16, depth=1, heads=2, state=16, vocab=16, dim=8, outputs=1,
                            steps=80000, arm='classes', bf16=False)
    directory = root / 'new-classes'
    fp = trainer.fingerprint(root)
    trainer.save_checkpoint(directory, cfg.steps, *core_scale.start(cfg, jax.random.key(0)), cfg, 0, 8, fp, {'loss': .5})
    summary = dict(config=asdict(cfg), seed=0, batch=8, chunk=200, precision='fp32', loss='classes', preset=None,
                   steps_planned=cfg.steps, steps_done=cfg.steps, finished=True, goal_rule='test',
                   data=dict(meta=meta, splits_read=['train'], eval_splits_opened=0, fingerprint=fp, train_rows=3))
    write(directory / 'config.json', summary)
    return directory


def test_check_cli_and_isolated_head(planted):
    m = manifest('ladder', R.read(planted / 'config.json'))
    args = ['--fit-dir', str(planted), '--manifest', str(write(planted / 'manifest', m))]
    (planted / 'log').write_text(log(.5))
    assert cli.main(['check', *args, '--log', str(planted / 'log'), '--out', str(planted / 'receipt.json')]) == 0
    assert train_check.main([*args, '--corpus', str(planted.parent)]) == 0
    report = R.read(planted / 'train_check.json')
    assert report == train_check.check(planted, planted.parent, m)
    assert report['overall']['top1'] == 1 and set(report['ask']) == {'on', 'goes with', 'where'}
    assert report['splits'] == ['train'] and report['k'] == 4
    assert R.check_fit(planted, log(.5).replace('step 400 ', 'lost '), m, 'ladder')['gaps'] == [400]
    m['sources']['experiments/train_core_scale.py'] = 'wrong'
    assert 'source hash' in R.check_fit(planted, log(.5), m, 'ladder')['reasons'][0]


@pytest.mark.parametrize('missing', [None, *sorted(R.REQUIRED_SOURCES)])
def test_missing_source(planted, missing):
    m = manifest('ladder', R.read(planted / 'config.json'))
    if missing is None:
        m['sources'].clear()
    else:
        del m['sources'][missing]
    assert R.check_fit(planted, log(.5), m, 'ladder')['reasons'] == ['incomplete frozen sources']


def test_real_train_only_world_path(planted, tmp_path):
    import shutil

    root = tmp_path / 'world'
    shutil.copytree(planted.parent, root)
    directory = root / planted.name
    with np.load(root / 'train.npz') as data:
        rows = dict(data)
    rows['input_kind'][0] = 1
    np.savez(root / 'train.npz', **rows)
    fp = trainer.fingerprint(root)
    summary = R.read(directory / 'config.json')
    summary['data']['fingerprint'] = fp
    write(directory / 'config.json', summary)
    sidecar = directory / 'ckpt_00080000.json'
    write(sidecar, dict(R.read(sidecar), fingerprint=fp))
    m = manifest('world', summary)
    write(directory / 'receipt.json', R.check_fit(directory, log(.5), m, 'world'))
    report = train_check.check(directory, root, m)
    assert report['picture']['1']['rows'] == 1 and report['verdict'] == 'pass'
    summary['data']['splits_read'].append('dev')
    write(directory / 'config.json', summary)
    assert 'leakage' in R.check_fit(directory, log(.5), m, 'world')['reasons'][0]


@pytest.mark.parametrize('key', [*R.RECIPE, *R.SUMMARY, *R.SHAPE, 'preset', 'fingerprint', 'leakage'])
def test_mismatch(planted, key):
    m = manifest('ladder', R.read(planted / 'config.json'))
    if key == 'fingerprint':
        m['fingerprints']['0']['train.npz'] = 'other'
    elif key == 'leakage':
        m['leakage'] = 'unknown'
    elif key in m['common']:
        m['common'][key] = 'wrong'
    else:
        m['sizes']['new'][key] = 'wrong'
    assert R.check_fit(planted, log(.5), m, 'ladder')['verdict'] == 'fail'


def test_train_thresholds():
    cell = dict(rows=30, correct=27, top1=.9)
    report = dict(overall=cell, level={str(i): dict(rows=10, correct=7+i, top1=(7+i)/10) for i in (1, 2, 3)},
                  ask={'on': cell}, label={'0': cell}, picture={'0': cell})
    assert not R.train_pass(report, 'ladder', 30)
    assert R.train_pass(report, 'world', 30)


def exercise_interlock(tmp_path, checkpoint, kind, monkeypatch, run):
    """Use a real tiny checkpoint for scoring, plant terminal loss and competence evidence for all four roles."""
    from experiments import battery as B, world_battery as WB

    summary = R.read(checkpoint.parent / 'config.json')
    side = R.read(checkpoint.with_suffix('.json'))
    m = manifest(kind, summary)
    shape = {k: summary['config'][k] for k in R.SHAPE}
    if kind == 'world':
        monkeypatch.setattr(WB, 'WORLD_SEEDS', m['seeds'])
        monkeypatch.setattr(WB, 'WORLD_SIZES', dict(new=shape, reference=shape))
    else:
        monkeypatch.setattr(B, 'SEEDS', m['seeds'])
        monkeypatch.setattr(B, 'GATE_SIZE', shape)
        monkeypatch.setattr(B, 'GATE_REFERENCE', shape)
    path = write(tmp_path / 'manifest.json', m)
    for name, fit in m['fits'].items():
        directory = tmp_path / name
        directory.mkdir()
        (directory / checkpoint.name).write_bytes(checkpoint.read_bytes())
        summary['config']['arm'] = summary['loss'] = fit['loss']
        write(directory / 'config.json', summary)
        write(directory / checkpoint.with_suffix('.json').name, dict(side, config=summary['config'], loss=.05))
        receipt = R.check_fit(directory, log(steps=4, chunk=2), m, kind)
        assert receipt['verdict'] == 'pass', receipt['reasons']
        write(directory / 'receipt.json', receipt)
        n = receipt['train_rows']
        cell = dict(rows=n, correct=n, top1=1.)
        levels = {str(i): dict(rows=count, correct=count, top1=1.) for i, count in enumerate((1, 1, n-2), 1)}
        write(directory / 'train_check.json', dict(verdict='pass', config=receipt['config'], receipt=R.identity(receipt),
              splits=['train'], k=4, overall=cell, level=levels, ask={'on': cell}, label={'0': cell}, picture={'0': cell}))
    selected = str(tmp_path / 'new-infonce' / checkpoint.name)
    twin = tmp_path / 'reference-classes'
    target = twin / 'receipt.json'
    saved = R.read(target)
    target.rename(twin / 'original')
    with pytest.raises(ValueError, match='reference-classes.*receipt'):
        run(selected, path)
    for change in (dict(verdict='fail'), dict(config={}), dict(windows={}), dict(sources={})):
        write(target, {**saved, **change})
        with pytest.raises(ValueError, match='reference-classes'):
            run(selected, path)
    write(target, saved)
    train = twin / 'train_check.json'
    good = R.read(train)
    for change in (dict(verdict='fail'), dict(config={}), dict(receipt='stale'), dict(level={})):
        write(train, {**good, **change})
        with pytest.raises(ValueError, match='reference-classes'):
            run(selected, path)
    write(train, good)
    result = run(selected, path)
    assert result['arm'] == 'infonce'
    binding = result['readiness']
    assert binding == dict(size='new', loss='infonce', manifest=R.identity(m), sources=m['sources'],
                           checkpoint_sha256={name: R.digest(tmp_path / name / checkpoint.name) for name in m['fits']})

    def stop(*args):
        raise RuntimeError('entered scoring')

    monkeypatch.setattr(WB if kind == 'world' else B, 'one_seed', stop)
    files = [tmp_path / f'{name}.json' for name in ('against', 'new', 'reference')]
    args = ['--against', str(files[0]), '--twin', str(files[1]), str(files[2])]
    for file, size, loss in zip(files, ('reference', 'new', 'reference'), ('infonce', 'classes', 'classes')):
        write(file, dict(arm=loss, readiness=dict(binding, size=size, loss=loss)))
    with pytest.raises(RuntimeError, match='entered scoring'):
        run(selected, path, *args)
    for file, change in [(files[0], dict(manifest='foreign')), (files[1], dict(sources={})),
                         (files[2], dict(checkpoint_sha256={**binding['checkpoint_sha256'], twin.name: 'stale'})),
                         (files[2], dict(size='new')), (files[0], None)]:
        original = R.read(file)
        write(file, dict(arm=original['arm'], readiness=None if change is None else {**original['readiness'], **change}))
        with pytest.raises(ValueError, match='unbound or stale comparison'):
            run(selected, path, *args)
        write(file, original)

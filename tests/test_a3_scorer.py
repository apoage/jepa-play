"""Synthetic scorer fixtures only. No generator, fit, or held access."""

from copy import deepcopy
import json
from threading import Event
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest

from experiments import a3_replay as cli
from jepa_play import a3_panels, readiness
from jepa_play import a3_models as models, a3_scorer as s, a3_seal as seal
from jepa_play.expression import ExpressionStream, LatentVisualRenderer, tile_digest


def graph():
    return [dict(id=i, length=5, edit=2,
                 words=[[[a, 2, b, 4, 5] for a in range(2)] for b in (3, 6)],
                 cases=[dict(starts=[x, x], ends=[[2+i, 4+i], [4+i, 2+i]])
                        for x in range(n)]) for i, n in enumerate((2, 1))]


def register():
    return [dict(id=i, length=7, edit=0, words=[[[a] * 7] for a in (0, 1)],
                 cases=[dict(starts=list(range(8)), ends=[np.roll(np.arange(8), j+i).tolist()
                                                           for j in (0, 1)])]) for i in range(2)]


def oracle(panel):
    book = np.eye(8, 32, dtype=np.float32)
    return book[[c['ends'] for _, _, c in s.layout(panel)]], book


def test_frozen_plan(tmp_path, monkeypatch):
    assert s.protocol() == dict(tie=1e-6, floor=.80, delta=.05, critical=2.776445,
                                seeds=(31, 32, 33, 34, 35), families=128, rank=6,
                                effective=4, variance=.01, spread=.5,
                                lengths={'graph': (5, 6), 'register': (7, 8)})
    altered = tmp_path / 'plan.md'
    altered.write_bytes((s.ROOT / s.PLAN).read_bytes() + b' ')
    monkeypatch.setattr(s, 'PLAN', altered)
    with pytest.raises(ValueError, match='freeze changed'):
        s.protocol()


def checked(panel, table):
    return s.replay(panel, table, digest=s.identity(table))


@pytest.mark.parametrize('panel', [graph(), register()])
def test_oracle_and_interventions(panel):
    z, book = oracle(panel)
    saved = s.table(panel, z, book, 'J')
    r = s.replay(panel, json.loads(json.dumps(saved)), digest=s.identity(saved))
    assert r['terminal'] == 1 and all(r['revision']) and r['rates']['changed']['rate'] == 1
    assert r['rates']['noncopy']['rate'] == 1
    assert len(saved['rows']) == z.shape[0] * z.shape[2] * 4
    for mode in s.MODES:
        alt = s.intervene(panel, z, mode)
        changed = s.table(panel, alt, book, 'J')
        assert saved['sha256'] != changed['sha256']
        result = checked(panel, changed)
        assert not any(result['program'])
        if mode == 'mean':
            assert result['ties'] == len(saved['rows'])
    assert saved == s.table(panel, z, book, 'J')
    cues = s.controls(panel, [0] * 8)
    assert not any(any(checked(panel, t)['revision']) for t in cues.values())
    for arm in ('J', 'R', 'C', 'D', 'S'):
        entries = s.evaluate(panel, None if arm == 'C' else models.init(31), arm)
        for name, entry in entries.items():
            checked(panel, entry)
            if name != arm:
                assert entry['restored'] == entries[arm]['sha256']


def test_donor_ordinal_and_revision_conjunction():
    panel = graph()
    z, book = oracle(panel)
    z[1, 0] = z[1, 0, ::-1]
    np.testing.assert_array_equal(s.intervene(panel, z, 'scramble'), z[[2, 2, 0]])
    z[2, 1] = z[2, 1, ::-1]
    r = checked(panel, s.table(panel, z, book, 'R'))
    assert r['program'] == [False, True] and r['revision'] == [False, False]


def test_missing_extra_duplicate_stale_nonfinite(tmp_path):
    panel = graph()
    z, book = oracle(panel)
    t = s.table(panel, z, book, 'J')
    path = tmp_path / 'table.json'
    path.write_text(json.dumps(t))
    digest = s.identity(t)
    assert s.replay_file(panel, path, digest=digest) == checked(panel, t)
    path.write_text(json.dumps(dict(t, rows=t['rows'][::-1])))
    with pytest.raises(ValueError, match='digest'):
        s.replay_file(panel, path, digest=digest)
    with pytest.raises(ValueError, match='digest'):
        s.replay(panel, dict(t, sha256='0'*64), digest=s.identity(t))
    rows = t['rows']
    for bad in (rows[:-1], rows + [rows[0]], rows + [((99,), [], 0)],
                [(rows[0][0], rows[0][1], -1)] + rows[1:]):
        with pytest.raises(ValueError):
            checked(panel, dict(t, rows=bad))
    z[0, 1, 0, 0] = np.nan
    with pytest.raises(ValueError):
        s.table(panel, z, book, 'J')
    assert s.choose([[0, 0], [1e-6, 0], [0, 1.01e-6]]).tolist() == [-1, -1, 1]


def test_bounds_and_intersection():
    assert s.contrast([.05]*5)['passed']
    assert not s.contrast([.049]*5)['passed']
    wide = s.contrast([0., 0., 0., 0., 1.])
    assert wide['lower'] == pytest.approx(.2 - 2.776445 * .2) and not wide['passed']
    with pytest.raises(ValueError):
        s.contrast([.5]*4)
    names = 'J R S D C slot color J_reverse J_scramble J_mean R_reverse R_scramble R_mean'.split()

    def cell(n):
        flags = [i < n for i in range(128)]
        return dict(panel='same', program=flags.copy(), revision=flags)

    reports = {n: {seed: {k: cell(103 if k == 'J' else 0) for k in names}
                   for seed in models.SEEDS} for n in (5, 6)}
    assert s.gate('graph', reports)['passed']
    transfer = {n: deepcopy(reports[n-2]) for n in (7, 8)}
    for row in transfer.values():
        for fit in row.values():
            fit['goal'] = fit.pop('slot')
            del fit['color']
    assert s.intersection(reports, transfer)['passed']
    reports[6][31]['J']['revision'][0] = False
    assert not s.gate('graph', reports)['passed']
    for row in reports.values():
        for fit in row.values():
            fit['R'] = fit['J']
    assert s.gate('graph', reports)['raw_practical_tie']
    result = s.intersection(reports, transfer)
    assert not result['passed'] and not result['raw_practical_tie']
    del reports[5][31]['S']
    with pytest.raises(ValueError):
        s.gate('graph', reports)


@pytest.fixture
def sealed(tmp_path, monkeypatch):
    # Synthetic short trace and planted diagnostics; no gradient steps or real panels.
    monkeypatch.setattr(models, 'STEPS', 32)
    # This fixture plants a cohort, not an independently observed real training run.
    monkeypatch.setattr(seal, 'monitor_facts', lambda _: {'synthetic': True})
    monkeypatch.setattr(seal, 'TRAINER', 'tests/test_a3_scorer.py')
    rows = [dict(length=n, id=i, cases=[dict(starts=[i//12]*2)],
                 words=[[[a]+[0]*(n-1) for a in (i%12, (i+1)%12)]],
                 prefixes=[[0]*n, [1]*n]) for n in models.LENGTHS for i in range(96)]
    splits = {'train': rows}
    for w, make in [('graph', graph), ('register', register)]:
        splits[w] = [dict(make()[i % 2], length=n, id=i) for n in s.LENGTHS[w] for i in range(128)]
    for w, data in splits.items():
        (tmp_path / f'{w}.json').write_text(json.dumps(data))
    worlds = dict(schema='a3-worlds-v1', config=a3_panels.CONFIG,
                  sources={p: readiness.digest(s.ROOT / p) for p in a3_panels.SOURCES},
                  worlds={w: dict(sha256=readiness.digest(tmp_path / f'{w}.json')) for w in splits},
                  report=dict(cues=dict(majority=[0]*8),
                              counts=dict(train={str(n): dict(accepted=96) for n in models.LENGTHS})))
    manifest = seal.freeze(worlds)
    mid = s.identity(manifest)
    (tmp_path / 'freeze.json').write_text(json.dumps(manifest))
    panel = seal.train_panel(tmp_path, worlds)
    slice_ = dict(passed=True, rank=7, effective=6, variance=.02, spread=.8)
    h = dict(finite=True, failures=[], update_norm=1., last_batch_loss_before_update=.1,
             lengths={str(i): dict(loss=.1, accuracy=.9, forks=96) for i in models.LENGTHS},
             slices={str(i): dict(slice_) for i in ('goal', *range(12))})
    monkeypatch.setattr(models, 'diagnostics', lambda *_: h)
    fits = {}
    for arm in models.ARMS:
        for seed in models.SEEDS:
            fit = tmp_path / f'{arm}{seed}'
            fit.mkdir()
            # Admission-only fixture; monitor_facts is explicitly mocked above.
            (fit / 'process-exit.json').write_text('{"fixture": "synthetic exit evidence"}')
            initial = models.init(seed)
            state = initial._replace(online=dict(initial.online, bank=initial.online['bank'] + .01),
                                     opt=(initial.opt[0]._replace(count=np.int32(32)), *initial.opt[1:]))
            digest = models.save_checkpoint(fit / 'final.npz', state, arm, seed, mid)
            counts = {str(n): 0 for n in models.LENGTHS}
            changes = {str(n): np.zeros((2, n)) for n in models.LENGTHS}
            before = seal.online_id(initial)
            with (fit / 'updates.jsonl').open('w') as log:
                for step, (batch, changed) in enumerate(models.batches(panel, seed, arm), 1):
                    key = str(batch.actions.shape[-1])
                    counts[key] += len(batch.x)
                    changes[key] += changed
                    after = seal.online_id(state) if step == 32 else s.identity(step)
                    print(json.dumps(dict(count=step, finite=True, norm=1., loss=.1, before=before,
                                          after=after, batch=seal.batch_id(batch))), file=log)
                    before = after
            report = dict(arm=arm, seed=seed, failures=[], forks=counts,
                          changed_fractions={k: (v/counts[k]).tolist() for k, v in changes.items()},
                          history={'0': dict(h, update_norm=0.), '16': h, '32': h})
            (fit / 'report.json').write_text(json.dumps(report))
            audit = dict(manifest=mid, arm=arm, seed=seed, sources=manifest['sources'],
                         reads={'train.json': worlds['worlds']['train']['sha256']},
                         inputs=['start', 'colors'], checkpoint_sha256=digest)
            (fit / 'audit.json').write_text(json.dumps(audit))
            receipt = dict(kind='a3', fit=fit.name, manifest=mid, sources=manifest['sources'],
                           checkpoint_sha256=digest, verdict='pass', reasons=[],
                           **seal.fit_facts(fit, manifest, panel, arm, seed, state))
            (fit / 'receipt.json').write_text(json.dumps(receipt))
            fits[fit.name] = s.identity(receipt)
    cohort = dict(manifest_id=mid, fits=fits)
    (tmp_path / 'cohort.json').write_text(json.dumps(cohort))
    monkeypatch.setattr(seal.a3_admission, 'COHORT_ID', s.identity(cohort))
    return SimpleNamespace(manifest=tmp_path / 'freeze.json', checkpoint=tmp_path / 'J31/final.npz',
                           world='both', family=0, edit=True)


def test_stream():
    panel = graph()
    state = models.init(31)
    items = list(cli.blocks('graph', panel[0], state, 'a'*64, True))
    render = LatentVisualRenderer(64).render
    expected = [tile_digest(render(z)) for _, z in items]
    entered, release = Event(), Event()

    def blocked(z):
        assert not z.flags.writeable
        entered.set()
        assert release.wait(5)
        return render(z)

    def run(fn, data=items, samples=None):
        entered.clear()
        release.clear()
        lines, times = [], []
        stream = ExpressionStream(fn) if fn else None
        start = perf_counter()

        def write(line):
            lines.append(line)
            times.append(perf_counter() - start)

        try:
            cli.emit(7, data, stream, write)
            if fn == blocked:
                assert entered.wait(1) and not stream.results() and len(lines) == len(items)
        finally:
            if fn == blocked:
                release.set()
        drain = perf_counter()
        tiles = stream.close() if stream else []
        if samples is not None:
            samples.append((times[0], times[-1], perf_counter() - drain))
        if stream:
            assert [(t.query_id, t.segment_index) for t in tiles] == [(7, i) for i in range(len(items))]
        return lines, [t.digest for t in tiles]

    text, _ = run(None)
    assert run(render) == run(blocked) == (text, expected)
    assert any('edited' in t for t in text) and all('truth=' in t for t in text)
    swapped = [(t, z) for (t, _), (_, z) in zip(items, reversed(items))]
    assert run(render, swapped) == (text, expected[::-1])
    assert expected != expected[::-1]
    for mode, fn in [('off', None), ('on', render), ('blocked', blocked)]:
        samples = []
        for i in range(110):
            assert run(fn, samples=samples if i >= 10 else None)[0] == text
        stats = np.percentile(np.asarray(samples)*1e6, [50, 95], axis=0)
        assert np.isfinite(stats).all() and (stats[:, 1] >= stats[:, 0]).all()
        print(mode, 'p50/p95 us first,last,drain', stats.round(2).tolist())


def commit_synthetic(sealed):
    directory = sealed.manifest.parent
    manifest = readiness.read(sealed.manifest)
    return seal._commit(directory, manifest, seal.verify_cohort(directory, manifest))


def test_cli_both_synthetic(sealed, monkeypatch, capsys):
    commitment = commit_synthetic(sealed)
    body = dict(commitment)
    assert body.pop('digest') == s.identity(body)
    assert body['cohort'] == seal.a3_admission.COHORT_ID
    assert body['gate'] == s.PLAN and body['gate_sha256'] == readiness.digest(s.ROOT / s.PLAN)
    assert body['worlds'] == list(cli.WORLDS) and body['created_ns'] > 0
    path = sealed.manifest.parent / 'held/commitment.json'
    foreign = dict(body, cohort='0'*64)
    path.write_text(json.dumps(dict(foreign, digest=s.identity(foreign))))
    with pytest.raises(ValueError, match='changed held commitment'):
        seal.authorize(sealed.manifest, sealed.checkpoint, 'J', 31, ['graph'])
    path.write_text(json.dumps(commitment))
    digest = readiness.digest(sealed.checkpoint)
    monkeypatch.setattr('sys.argv', ['a3_replay', '--manifest', str(sealed.manifest), '--checkpoint',
                                     str(sealed.checkpoint), '--world', 'both', '--family', '0', '--edit'])
    assert cli.main() == 0
    out, err = capsys.readouterr()
    tiles = [json.loads(line) for line in err.splitlines()]
    assert len(tiles) == 48
    for line, tile in zip(out.splitlines(), tiles, strict=True):
        assert line.startswith(f"[{tile['response']}:{tile['segment']}]") and digest in line
        assert tile_digest(np.asarray(tile['rgb'], dtype=np.uint8)) == tile['digest']
    assert readiness.read(path.with_name('reveal.json')) == {'commitment': commitment['digest']}
    assert cli.main() == 1
    out, _ = capsys.readouterr()
    assert out.count('refused') == 2 and 'truth=' not in out


@pytest.mark.parametrize('stage_case', ['missing', 'stale', 'admission'])
def test_refusals(sealed, tmp_path, monkeypatch, stage_case):
    render = LatentVisualRenderer(64).render
    reads = []
    original = seal._read_world

    def track(*args):
        reads.append(args[-1])
        return original(*args)

    monkeypatch.setattr(seal, '_read_world', track)

    def refuse(stage):
        reads.clear()
        entered, release = Event(), Event()
        lines = []

        def blocked(z):
            assert not z.flags.writeable
            entered.set()
            assert release.wait(5)
            return render(z)

        with ExpressionStream(blocked) as stream:
            try:
                assert cli.respond(sealed, stream, lines.append) == 1
                assert entered.wait(1) and not stream.results() and len(lines) == 2
            finally:
                release.set()
        assert reads == (['graph', 'register'] if stage == 'register' else [])
        for i, (line, tile) in enumerate(zip(lines, stream.results(), strict=True)):
            assert line.startswith(f'[{i}:0] {cli.WORLDS[i]} refused at {stage} (')
            assert 'truth' not in line and 'scores' not in line
            assert (tile.query_id, tile.segment_index) == (i, 0)
            expected = np.zeros(64, np.float32)
            expected[[cli.STAGES.index(stage), len(cli.STAGES)+i]] = 1
            assert tile.digest == tile_digest(render(expected))

    def plant(name, data, stage='cohort'):
        path = tmp_path / name
        old = path.read_bytes()
        if data is None:
            path.unlink()
        else:
            path.write_bytes(data)
        try:
            refuse(stage)
        finally:
            path.write_bytes(old)

    if stage_case != 'admission':
        commit_synthetic(sealed)
        plant('register.json', None if stage_case == 'missing' else b'stale', 'register')
        refuse('checkpoint')  # failure still consumed the opening
        return

    plant('cohort.json', b'{"isolation_passed":true,"fits":{}}')
    stale = readiness.read(sealed.manifest)
    stale['sources'][seal.TRAINER] = '0'*64
    plant('freeze.json', json.dumps(stale).encode())
    plant('train.json', b'changed')
    plant('J31/final.npz', b'invalid digest')
    plant('D35/final.npz', b'stale sibling')
    plant('R31/receipt.json', None)
    plant('J32/receipt.json', (tmp_path / 'J31/receipt.json').read_bytes())
    failed = dict(readiness.read(tmp_path / 'J31/receipt.json'), verdict='fail')
    cohort = readiness.read(tmp_path / 'cohort.json')
    with monkeypatch.context() as patch:
        patch.setattr(seal.a3_admission, 'COHORT_ID', None)
        refuse('cohort')
    cohort['fits']['J31'] = s.identity(failed)
    with monkeypatch.context() as patch:
        patch.setattr(seal.a3_admission, 'COHORT_ID', s.identity(cohort))
        old = (tmp_path / 'cohort.json').read_bytes()
        try:
            (tmp_path / 'cohort.json').write_text(json.dumps(cohort))
            plant('J31/receipt.json', json.dumps(failed).encode())
        finally:
            (tmp_path / 'cohort.json').write_bytes(old)
    plant('J31/audit.json', b'{}')
    plant('J31/updates.jsonl', None)
    log = (tmp_path / 'J31/updates.jsonl').read_bytes()
    plant('J31/updates.jsonl', log.split(b'\n', 1)[1])
    plant('J31/updates.jsonl', log.replace(b'"count": 2,', b'"count": 1,'))
    plant('J31/updates.jsonl', log.replace(b'"batch": "', b'"batch": "bad', 1))
    report = readiness.read(tmp_path / 'S35/report.json')
    report['history']['32']['slices']['11']['rank'] = 1
    plant('S35/report.json', json.dumps(report).encode())
    report = readiness.read(tmp_path / 'J31/report.json')
    report['history']['32']['update_norm'] = 0
    plant('J31/report.json', json.dumps(report).encode())
    refuse('checkpoint')  # otherwise valid, but no commitment
    assert not (tmp_path / 'held').exists()
    commit_synthetic(sealed)
    sealed.checkpoint = tmp_path / 'R31/final.npz'
    refuse('checkpoint')
    sealed.family = -1
    refuse('selection')

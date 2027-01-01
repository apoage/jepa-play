"""Planted wiring only: no fit, held panel, or admission to a real run."""
import itertools
import json
from threading import Event

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import jx_run as run
from jepa_play import jx_model as model
from jepa_play.expression import ExpressionStream
from jepa_play.jx_gate import Inconclusive, denominators, readiness
from jepa_play.readiness import digest, identity, read


def dump(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True))


def test_frozen(tmp_path, monkeypatch):
    cfg = run.protocol()
    assert cfg['pairs'] == [[i, i+10] for i in range(31, 36)]
    assert len(list(run.fits(cfg))) == 35
    assert cfg['adam'] == [.001, .9, .999, 1e-8] and cfg['ema'] == .99
    assert cfg['updates'] == [[1500, 64], [2048, 128]]
    assert cfg['delays'] == [0, 3] and cfg['lengths'] == [7, 8]
    assert cfg['bootstrap_seed'] == 1714099 and cfg['resamples'] == 10000
    assert cfg['percentile_method'] == 'linear' and cfg['percentiles'] == [2.5, 97.5]
    assert cfg['predictor_offsets'] == [1000, 2000] and cfg['replay_seed'] == 41
    assert cfg['gates']['forecast'] == .80 and cfg['gates']['advantage'] == .05
    assert cfg['gates']['lower_exclusive'] == [0, 0]
    assert all(cfg['gates'][k] == .95 for k in ('strict', 'retention', 'exchange'))
    assert cfg['gates']['common'] == cfg['gates']['erase'] == 1
    path = tmp_path / 'changed.md'
    path.write_bytes(run.NOTE.read_bytes().replace(b'1,500', b'1,501'))
    with pytest.raises(ValueError, match='drift'):
        run.protocol(path)
    monkeypatch.setattr(run, 'GATE', path)
    with pytest.raises(ValueError, match='OR3 gate drift'):
        run.protocol()


@pytest.mark.parametrize('name', ['MODES', 'ARMS', 'TASKS', 'RETRIEVAL', 'MODE_FLAGS',
                                  'RESAMPLES', 'PERCENTILE'])
def test_runner_drift_before_cohort(name, monkeypatch, tmp_path):
    cfg = run.protocol()
    monkeypatch.setattr(run.jx_gate, 'admit', lambda worlds: ({'config': cfg}, {}))
    value = getattr(run, name)
    if isinstance(value, tuple):
        bad = (*value[:-1], 'wrong')
    elif isinstance(value, dict):
        bad = dict(value, covert='on/trusted/actual')
    else:
        bad = 9999 if name == 'RESAMPLES' else 'nearest'
    monkeypatch.setattr(run, name, bad)
    with pytest.raises(ValueError, match='runner protocol drift'):
        run.admit(tmp_path, tmp_path, None)


@pytest.mark.parametrize('bad', ['answer', 'best_probe', 'uncertainty', 'goals', 'solver', 'world'])
def test_no_host_advice(bad):
    payload = dict(starts=np.zeros((2, 8), np.int32), colors=np.zeros((2, 8, 7), np.int32))
    with pytest.raises(TypeError, match=bad):
        run.forecast(None, {**payload, bad: True}, 0, 'J+P')


def test_numeric_parser_drift(monkeypatch):
    original = run.scorecard
    monkeypatch.setattr(run, 'scorecard', lambda note: dict(original(note), strict=.94))
    with pytest.raises(ValueError, match='parsed protocol drift'):
        run.protocol()


@pytest.fixture
def planted(tmp_path, monkeypatch):
    worlds, root = tmp_path / 'worlds', tmp_path / 'fits'
    root.mkdir()
    rng = np.random.default_rng(42)
    for task in run.TASKS:
        directory = worlds / task / '7'
        directory.mkdir(parents=True)
        colors = rng.integers(12, size=(2, 2, 8, 7), dtype=np.int32)
        if task == 'register':
            colors[:] = colors[:, :, :1]
        np.save(directory / 'colors.npy', colors)
        rows = [dict(key=[task, 7, *k], stratum='1', separators=[1], targets=[0, 1])
                for k in itertools.product(range(2), range(8), range(2), range(2))]
        dump(directory / 'histories.json', rows)
        np.save(directory / 'service.npy', np.tile(np.array([[0, 2, 3], [1, 2, 3]], np.int32),
                                                (len(rows), 1, 1)))
    files = {str(f.relative_to(worlds)): digest(f) for f in worlds.rglob('*') if f.is_file()}
    dump(worlds / 'manifest.json', dict(schema='JXW-2', sha256=files,
                                        panels={'train/1': {'histories': 32, 'strata': {'1': 32}}}))
    frozen = run.manifest()
    frozen['worlds'] = digest(worlds / 'manifest.json')
    cfg = frozen['config']
    cfg.update(pairs=cfg['pairs'][:1], recipes=['J+P'], lengths=[7], quota=2,
               updates=[[2, 1], [2, 1]], window=1)
    # This intentionally single-stratum, two-update fixture cannot be admitted
    # as a real cohort. The production locks and recount have separate plants.
    monkeypatch.setattr(run, 'manifest', lambda config: frozen)
    monkeypatch.setattr(run.jx_gate, 'admit', lambda worlds: ({'config': cfg}, {}))
    monkeypatch.setattr(run.jx_gate, 'readiness', lambda *args: None)
    monkeypatch.setattr(run.jx_gate, 'denominators', lambda *args: {})
    monkeypatch.setattr(run, 'protocol', lambda: pytest.fail('reparsed thresholds during replay'))
    name, seed, partner, recipe = next(run.fits(cfg))
    directory = root / name
    directory.mkdir()
    tree = model.initialize(seed)
    tree['predictor']['online']['bank'] = tree['predictor']['online']['bank'].at[0, 0, 0].add(.01)
    tree['policy'] = (*tree['policy'][:-1], jnp.array([0., 10., 0., 0., 5.]))
    sha = model.save_checkpoint(directory / 'final.jxm', tree, seed, partner, recipe, frozen['worlds'])
    dump(directory / 'updates.json', {k: [[1, 2., .1], [2, 1., .2]] for k in ('predictor', 'policy')})
    np.savez(directory / 'resume.npz', fixture=True)
    leaves = {k: run.leaf_hash(v) for k, v in tree.items()}
    dump(directory / 'diagnostics.json', dict(predictor_sha256=leaves['predictor'],
                                              predictor={'history': {'2': {'failures': []}}}))
    evidence = {k: digest(directory / k) for k in ('updates.json', 'resume.npz', 'diagnostics.json')}
    candidate = dict(kind='jx', fit=name, manifest=identity(frozen), sources=frozen['sources'],
                     checkpoint_sha256=sha, seed=seed, policy_seed=partner, recipe=recipe,
                     schedule=run.schedule_hash(cfg, partner, 32), leaves=leaves, evidence=evidence,
                     verdict='pending', reasons=['external review required'])
    dump(directory / 'candidate.json', candidate)
    dump(directory / 'review.json', dict(candidate_id=identity(candidate), blind=True, register_only=True,
                                         provenance=True, timing=True, geometry=True, train_accuracy=True,
                                         isolation=True, distinct_targets=True, schedule=True, resumable=True,
                                         last_only=True))
    receipt = dict(candidate, evidence=run.evidence(directory, cfg), verdict='pass', reasons=[])
    dump(directory / 'receipt.json', receipt)
    cohort = dict(manifest=frozen, receipts={name: identity(receipt)})
    dump(root / 'cohort.json', cohort)
    return root, worlds, identity(cohort), tmp_path / 'out'


def test_review_booleans_cannot_replace_artifacts(planted, monkeypatch):
    root, worlds, seal, out = planted
    frozen = run.manifest(None)
    spec = dict(config=frozen['config'], worlds_sha256=frozen['worlds'],
                inputs=read(run.ROOT / run.jx_gate.GATE)['inputs'])
    admission = dict(gate_sha256=frozen['sources'][run.jx_gate.GATE])
    monkeypatch.setattr(run.jx_gate, 'admit', lambda worlds: (spec, admission))
    monkeypatch.setattr(run.jx_gate, 'readiness', readiness)
    monkeypatch.setattr(run, 'panels', lambda *args: pytest.fail('held door opened'))
    with pytest.raises(FileNotFoundError, match='lock-cost.json'):
        run.run(root, worlds, seal, out)
    assert not out.exists()


def test_incomplete_strata_do_not_get_receipt(planted, monkeypatch):
    monkeypatch.setattr(run.jx_gate, 'denominators', denominators)
    with pytest.raises(Inconclusive, match='empty stratum'):
        run.run(*planted)
    assert not (planted[-1] / 'receipt.json').exists()


def test_replay(planted):
    root, worlds, seal, out = planted
    receipt = run.run(*planted)
    assert receipt == read(out / 'receipt.json')
    assert receipt['joint_pass'] is None and receipt['verdict'] == 'replayed'
    assert all(digest(out / name) == sha for name, sha in receipt['files'].items())
    assert receipt['cohort'] == seal and receipt['worlds'] == digest(worlds / 'manifest.json')
    blocks = read(out / 'blocks.json')
    assert receipt['blocks'] == len(blocks) == len(np.load(out / 'tiles.npy')) == 192
    assert [b['response_id'] for b in blocks] == list(range(len(blocks)))
    for task in run.TASKS:
        key = '31-41-J+P-'+task+'-7'
        with np.load(out / (key+'.npz')) as z:
            for arm in run.ARMS:
                t = z[arm+'_trace']
                assert t.shape == (6, 2, 2, 64, 4)
                assert (t[2, ..., 1] == 0).all() and (t[2, ..., 2] == -2).all()
                costs = receipt['costs'][key][arm+'_trace']
                assert t[..., 1].sum() == costs['credits']
                assert np.count_nonzero(t[..., 1]) == costs['bills']
                assert (3-t[..., 1]).sum() == costs['unused']
                for i, d in enumerate(('0', '3')):
                    b = t[:5, i, ..., 1]
                    assert costs['contract_by_delay'][d] == dict(episodes=b.size, bills=np.count_nonzero(b),
                                                                credits=b.sum(), unused=(3-b).sum())
                t[0, 0, 0, 0, 1] += 1
                with pytest.raises(ValueError, match='bill mismatch'):
                    run.spend(t, receipt['config'])
                assert (z[arm+'_batch_ns'] > 0).all()
            assert (z['never-ask_trace'][..., 1] == 0).all()
            assert (z['always-ask_trace'][1, ..., 2] == -1).all()
            assert (z['full_trace'][0, ..., 1] == 1).all()
            assert (z['full_trace'][0, ..., 3] == 8).all()
            assert (z['full_score'][1, ..., 1]).all()
            assert not z['full_score'][0, ..., 1].any()
            np.testing.assert_array_equal(z['full_pairs'], z['full_score'][..., :2].all(2))
            np.testing.assert_array_equal(z['revision'], z['program'].all(1))


def test_timeout_and_offline():
    calls = []

    def timeout(*args):
        calls.append(args)
        raise TimeoutError

    display = np.eye(8, dtype=np.float32)[np.zeros((2, 2, 4), dtype=int)]
    args = (None, display, np.array([True, False]), 0, 'always-ask')
    off, _ = run.episode(*args, 'off', 1, 3, timeout)
    assert not calls and not off[:, 1].any()
    timed, _ = run.episode(*args, 'honest', 1, 3, timeout)
    assert calls == [(0, 1, 'honest', 1)]
    assert timed.tolist() == [[8, 1, -3, -2], [-2, 0, -2, -2]]


def test_after_replay_interlock(planted, monkeypatch):
    root, worlds, seal, out = planted
    original = run.evaluate

    def tamper(*args):
        result = original(*args)
        (worlds / 'route/7/service.npy').write_bytes(b'stale')
        return result

    monkeypatch.setattr(run, 'evaluate', tamper)
    with pytest.raises(ValueError, match='stale world bytes'):
        run.run(root, worlds, seal, out)
    assert not (out / 'receipt.json').exists()


@pytest.mark.parametrize('fault', ['digest', 'partner', 'loss', 'cohort'])
def test_fail_before_held(planted, monkeypatch, fault):
    root, worlds, seal, out = planted
    directory = root / '31-41-J+P'
    if fault == 'digest':
        with (directory / 'final.jxm').open('ab') as f:
            f.write(b'x')
    elif fault == 'partner':
        path = directory / 'receipt.json'
        dump(path, dict(read(path), policy_seed=42))
    elif fault == 'loss':
        path = directory / 'updates.json'
        dump(path, dict(read(path), policy=[[1, 1., 1.], [2, 1., 1.]]))
    else:
        seal = '0'*64
    monkeypatch.setattr(run, 'panels', lambda *args: pytest.fail('held door opened'))
    with pytest.raises(ValueError, match='stale|identity|loss gate|cohort'):
        run.run(root, worlds, seal, out)
    assert not out.exists()


def test_renderer_parity(planted):
    root, worlds, seal, _ = planted
    frozen, data, trees, _ = run.admit(root, worlds, seal)
    cfg = frozen['config']
    panels = run.panels(worlds, data, cfg)

    def replay(stream):
        blocks, traces, times = [], {}, []
        for key, panel in panels.items():
            arrays = run.evaluate(trees['31-41-J+P'], 'J+P', panel, cfg, str(key), stream, blocks)
            for arm in cfg['arms']:
                traces[key, arm] = arrays[arm+'_trace'].tobytes()
                times.extend(arrays[arm+'_delivery_ns'].ravel())
        assert len(times) == len(blocks) == 192 and min(times) > 0
        print('delivery ns median/p95', np.percentile(times, [50, 95]))
        return blocks, traces

    gate = Event()

    def blocked(x):
        assert gate.wait(30)
        return run.render(x)

    with run.jax.default_matmul_precision('highest'):
        expected = replay(None)
        with ExpressionStream(run.render) as live:
            assert replay(live) == expected
        with ExpressionStream(blocked) as stalled:
            try:
                assert replay(stalled) == expected and not stalled.results()
            finally:
                gate.set()
    for stream in (live, stalled):
        assert [t.query_id for t in stream.results()] == list(range(len(expected[0])))
    for a, b in zip(live.results(), stalled.results(), strict=True):
        np.testing.assert_array_equal(a.rgb, b.rgb)


def test_blocked_renderer():
    gate = Event()
    def blocked(x):
        assert gate.wait(5)
        return run.render(x)
    blocks = []
    latent = np.arange(8, dtype=np.float32)
    with ExpressionStream(blocked) as stream:
        try:
            run.emit(stream, blocks.append, 0, 'fixture', [11, 0, -2, -2], latent)
            assert len(blocks) == 1 and not stream.results()
        finally:
            gate.set()
    np.testing.assert_array_equal(stream.results()[0].rgb, run.render(latent))

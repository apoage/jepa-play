"""A3G: planted forecasts on synthetic A3E receipts, never real fits or panels."""

import ast
import json
from threading import Event

import numpy as np
import pytest

from experiments import a3_score as cli
from jepa_play import a3_scorer as scorer, a3_seal as seal, readiness
from jepa_play.expression import LatentVisualRenderer
from jepa_play.expression_live import ExpressionStream
from test_a3_scorer import oracle, sealed


def test_freeze_and_pin(tmp_path, monkeypatch):
    assert {'experiments/a3_score.py', 'tests/test_a3_score.py'} <= set(seal.SOURCES)
    source = seal._prefit_admission((seal.ROOT / 'jepa_play/a3_admission.py').read_bytes())
    assert b'COHORT_ID = None' in source
    pinned = source.replace(b'COHORT_ID = None', b"COHORT_ID = '" + b'a'*64 + b"'")
    assert seal._prefit_admission(pinned) == source
    assert seal._prefit_admission(pinned + b' ') != source
    rule = scorer.protocol()
    assert (rule['critical'], rule['floor'], rule['delta']) == (2.776445, .8, .05)
    assert [rule[k] for k in ('rank', 'effective', 'variance', 'spread')] == [6, 4, .01, .5]
    altered = tmp_path / 'plan.md'
    altered.write_bytes((scorer.ROOT / scorer.PLAN).read_bytes().replace(b'2.776445', b'2.776444'))
    monkeypatch.setattr(scorer, 'PLAN', altered)
    lines = []
    assert cli.respond(tmp_path, None, lines.append) == 1
    assert 'freeze changed' in lines[0]


def test_only_joint_reader():
    calls = []
    for folder in ('jepa_play', 'experiments'):
        for path in (seal.ROOT / folder).glob('a3_*.py'):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and ast.unparse(node.func).split('.')[-1] == '_read_world':
                    owner, = [f.name for f in ast.walk(tree) if isinstance(f, ast.FunctionDef)
                              and node in ast.walk(f)]
                    calls.append((path.name, owner))
    assert calls == [('a3_seal.py', '_reveal')]


def test_joint_pass(sealed, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, 'RESULTS', tmp_path)
    reads, seen = [], []
    original = seal._read_world

    def read(directory, worlds, world):
        assert set(readiness.read(directory / 'held/commitment.json')['lengths']) == {'graph', 'register'}
        reads.append(world)
        return original(directory, worlds, world)

    def plant(panel, state, arm):
        assert reads == ['graph', 'register']
        z, book = oracle(panel)
        if arm != 'C':
            seen.append((panel[0]['length'], id(state)))
        return (z if arm == 'J' else np.zeros_like(z)), book

    monkeypatch.setattr(seal, '_read_world', read)
    monkeypatch.setattr(scorer, 'predict', plant)
    entered, release = Event(), Event()
    render = LatentVisualRenderer(64).render

    def blocked(z):
        assert not z.flags.writeable
        entered.set()
        assert release.wait(5)
        return render(z)

    lines = []
    with ExpressionStream(blocked) as stream:
        try:
            assert cli.respond(tmp_path, stream, lines.append) == 0, lines[:1]
            assert entered.wait(1) and not stream.results()
        finally:
            release.set()
    assert len(lines) == 29
    for i, (line, tile) in enumerate(zip(lines, stream.results(), strict=True)):
        assert line.startswith(f'[0:{i}] ') and (tile.query_id, tile.segment_index) == (0, i)
    assert len(seen) == 80 and len({key for _, key in seen}) == 20
    assert all([key for n, key in seen if n == length] == [key for n, key in seen if n == 5]
               for length in (6, 7, 8))
    report, = tmp_path.glob('a3-held-*.md')
    ledger = readiness.read(tmp_path / 'held/ledger.json')
    assert scorer.identity(ledger) in report.read_text()
    assert ledger['gate']['passed'] and not ledger['gate']['raw_practical_tie']
    for w, result in ledger['gate']['worlds'].items():
        assert len(result['cells']) == 4
        for cell in result['cells'].values():
            assert cell['rates']['J'] == [1]*5
            assert cell['contrasts']['R']['lower'] == 1
            assert set(cell['contrasts']) == {'R', 'D', 'S', 'C', 'J_reverse', 'J_scramble',
                                              'J_mean', *(['goal'] if w == 'register' else ['slot', 'color'])}
    tables = ledger['tables']
    assert tables['graph-5-31-J_reverse.json']['restored'] == tables['graph-5-31-J.json']['prediction']
    with pytest.raises(ValueError, match='already opened'):
        seal.authorize_score(tmp_path)
    with pytest.raises(ValueError, match='already opened'):
        seal.authorize(sealed.manifest, sealed.checkpoint, 'J', 31, ['graph'])
    assert reads == ['graph', 'register']


def test_planted_refusals(sealed, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, 'RESULTS', tmp_path)
    reads = []
    original = seal._read_world

    def read(*args):
        reads.append(args[-1])
        return original(*args)

    monkeypatch.setattr(seal, '_read_world', read)

    def refuse(path, value, reason):
        old = path.read_bytes()
        path.write_bytes(value)
        lines = []
        try:
            with ExpressionStream(LatentVisualRenderer(64).render) as stream:
                assert cli.respond(tmp_path, stream, lines.append) == 1
            assert len(lines) == len(stream.results()) == 1
            assert reason in lines[0] and 'truth' not in lines[0]
            assert not list(tmp_path.glob('a3-held-*.md'))
        finally:
            path.write_bytes(old)

    refuse(tmp_path / 'cohort.json', b'{}', 'untrusted cohort')
    refuse(tmp_path / 'D35/final.npz', b'tampered', 'checkpoint digest mismatch')
    for key, metric in [('J31', 'variance'), ('S35', 'effective')]:
        path = tmp_path / key / 'report.json'
        report = readiness.read(path)
        cell = report['history'][str(seal.models.STEPS)]['slices']['11']
        assert cell['passed'] is True
        cell[metric] = scorer.RULE[metric] - .001
        refuse(path, json.dumps(report).encode(), f'collapsed {key}/11')
    assert not reads and not (tmp_path / 'held').exists()
    refuse(tmp_path / 'register.json', b'tampered', 'panel digest mismatch')
    assert reads == ['graph', 'register'] and (tmp_path / 'held/commitment.json').exists()
    assert not (tmp_path / 'held/ledger.json').exists()

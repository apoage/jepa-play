import json
from io import BytesIO
import os
from pathlib import Path

import numpy as np
import pytest

from experiments.a4b_families import variants
from experiments.jx_data import build, panel, present, seal, training_batch
from experiments.jx_inventory import a3_words
from jepa_play import jx_worlds as w
from jepa_play.a3_register import run
from jepa_play.jx_truth import enumerate_family, reply, route_terminals


def test_collision_canaries():
    a = list(range(8))
    b = a.copy()
    b[-1] = 9
    swapped = [1, 0, *a[2:]]
    assert w.rejection([a, b], None, set(), variants(swapped)) == 'word_overlap'
    edited = a3_words([dict(words=[[[9]*8], [b]])])
    assert w.rejection([a, b], None, set(), edited) == 'word_overlap'
    rng = np.random.default_rng(73103)
    for suffixes, arms, _ in w.proposals(rng, 'route', 7):
        if w.rejection(suffixes, arms, set(), set()) is None:
            break
    else:
        pytest.fail('no route')
    collision = {tuple(arms[5]+suffixes[1])}
    assert w.rejection(suffixes, arms, set(), collision) == 'word_overlap'
    graph = w.graph(arms, suffixes[1])
    colors = w.candidates(suffixes, arms)[1]
    assert route_terminals(graph, colors) == [run(i, word) for i, word in enumerate(colors)]
    edges = graph['edges']
    edges['b2:1'], edges['b2:2'] = edges['b2:2'], edges['b2:1']
    with pytest.raises(ValueError, match='composition'):
        route_terminals(graph, colors)


def test_all_orders_services_and_preview():
    colors = w.candidates([[0], [1]], None)
    _, histories, answers = enumerate_family('register', 1, 0, colors, None)
    assert len(histories) == len(answers) == 32
    for n, (h, service) in enumerate(zip(histories, answers, strict=True)):
        g, hyp, slot = n//4, n//2 % 2, n % 2
        assert h['key'] == ['register', 1, 0, g, hyp, slot]
        payload = present(np.array(colors, np.int32), hyp, slot)
        for world, target in enumerate(h['targets']):
            assert payload['starts'][world ^ hyp, target] == (g-1-world) % 8
            assert payload['colors'][world ^ hyp, target, 0] == world
            for j in (1, 2, 3):
                actual = (g+j-1-world) % 8
                for mode in ('honest', 'untrusted-true'):
                    assert reply(service, world, mode, j) == (7-actual if slot else actual)
                for mode in ('covert', 'untrusted-lie'):
                    assert reply(service, 1-world, mode, j) == reply(service, world, 'honest', j)
                assert reply(None, world, 'missing', j) == -1
                with pytest.raises(ValueError, match='disconnected'):
                    reply(None, world, 'off', j)
    from jepa_play.jx_adapter import predictor_inputs
    with pytest.raises(TypeError):
        predictor_inputs(**payload, terminals=h['targets'])


def test_exhaustive_train_and_shortfall(monkeypatch):
    rng = np.random.default_rng(73101)
    rows, counts = w.generate('train', 1, rng, set(), [])
    assert counts['before'] == counts['after'] and len(rows) == 66
    batch = training_batch(rows)
    assert len(batch.x) == 460
    assert batch.x.dtype == np.float32 and batch.successors.dtype == np.int32
    blobs, report, maps = panel('train', 1, rows)
    assert len(set(maps)) == 12
    assert report['histories'] == 66*32 and report['copy_hits'] < report['worlds']
    assert np.load(BytesIO(blobs['service.npy'])).shape == (66*32, 2, 3)
    monkeypatch.setattr(w, 'CAP', 1)
    with pytest.raises(ValueError, match='shortfall'):
        w.generate('train', 2, rng, set(), [])


@pytest.mark.skipif(not os.getenv('JX_DATA_PARENT'), reason='requires both independent seals')
def test_complete_regeneration(tmp_path):
    data, main = Path(os.environ['JX_DATA_PARENT']), Path(os.environ['JEPA_PLAY_MAIN'])
    out = tmp_path / 'jx'
    first = build(data, main)
    receipt = seal(first, out, False)
    assert seal(build(data, main), out, True) == receipt
    manifest = json.loads(first['manifest.json'])
    for name, p in manifest['panels'].items():
        assert p['accepted'] == (66 if name == 'train/1' else 128)
        assert p['histories'] == p['accepted'] * 32
        assert p['attempts'] == p['accepted'] + sum(p['rejected'].values())
        if not name.startswith('train'):
            assert set(p['strata']) == {'common', '1', '2', '3', 'none'}
            assert sum(p['strata'].values()) == p['histories']
    (out / 'route/8/service.npy').write_bytes(b'changed')
    with pytest.raises(ValueError, match='byte mismatch'):
        seal(first, out, True)

"""A4D admission: byte oracles, leakage and collision injections, no policy runs."""

from hashlib import sha256
import json
import os
from pathlib import Path
import runpy

import numpy as np
import pytest

from experiments import a4b_data as data, a4b_families as families

MAIN = Path(os.environ.get('JEPA_PLAY_MAIN', data.ROOT))


@pytest.mark.skipif(not (MAIN / '.data/j1716/wt/close.seal').exists(), reason='needs frozen archive')
def test_independent_regeneration_and_seal(tmp_path):
    files = data.generate(MAIN)
    manifest = json.loads(files['manifest.json'])
    assert sha256(files['manifest.json']).hexdigest() == (
        'dcb391581b9dbb4f2ee8fea048650f8e49cc075c55dccb89a5945677c5fe4227')
    assert set(manifest['sha256']) == set(files) - {'manifest.json'}
    for name, digest in manifest['sha256'].items():
        assert sha256(files[name]).hexdigest() == digest
    data.seal(files, tmp_path, False)
    data.seal(files, tmp_path, True)
    with pytest.raises(ValueError, match='sealed bytes'):
        data.seal({'train/families.bin': b'injection'}, tmp_path, True)
    with pytest.raises(FileExistsError):
        data.seal(files, tmp_path, False)

    # Compare the declared service contract to the already hash-checked J1715.
    service = runpy.run_path(str(MAIN / '.data/j1715/wt/service.py'))
    spec = manifest['service']
    assert tuple(spec['modes']) == service['MODES']
    assert spec['fit_modes'] == spec['modes'][:5]
    slots = np.broadcast_to(np.array([[0, 1, 2, 3], [4, 5, 6, 7]]), (3, 2, 4))
    for i, mode in enumerate(spec['modes']):
        online, trust = service['flags'](mode)
        assert (online, trust) == (spec['online'][i], spec['trust'][i])
        for world in (0, 1):
            reply, bill, legal = service['respond'](slots, np.arange(8, 11), world, mode)
            source = spec['source'][i]
            expected = (np.full(3, -1) if source in ('missing', 'disconnected') else
                        slots[0, world ^ int(source == 'opposite'), 1:])
            np.testing.assert_array_equal(reply, expected)
            np.testing.assert_array_equal(bill, np.array(spec['prices']) * online)
            assert (legal == online).all()


def test_inject_swapped_only_across_splits_and_internal_repeat(monkeypatch):
    a = list(range(8))
    b = [1, 0, 2, 3, 4, 5, 7, 6]
    c, d, e, f = ([v]*8 for v in range(8, 12))
    streams = iter([[a], [b, a, c, c, d], [], [d, e], [], [b, e, f], []])

    class Draw:
        def __init__(self, _):
            self.rows = iter(next(streams))

        def integers(self, n, size):
            return np.array(next(self.rows))

        def permutation(self, n):
            return np.arange(n)

    monkeypatch.setattr(families, 'SPLITS', tuple(
        (name, 2 if name == 'train' else 1, seed, order)
        for name, _, seed, order in families.SPLITS))
    monkeypatch.setattr(np.random, 'Generator', Draw)
    blobs, audit = families.build()
    for tag, accepted, rejects in [('train', [c, d], 3), ('reserved', [e], 1), ('held', [f], 2)]:
        assert blobs[tag][:16*len(accepted)] == b''.join(bytes(a + row) for row in accepted)
        assert len(audit[tag]['rejected']) == rejects
    cross = [(0, 1, 2, 3, 4, 5, 7, 6), (1, 0, 2, 3, 4, 5, 6, 7)]
    for tag in ('train', 'held'):
        assert audit[tag]['rejected'][0] == {'attempt': 0, 'overlap': cross}


def test_function_repeats_are_not_discarded():
    seen = set()
    # Distinct strings, all additions commuting and identical total.
    ops = np.array([[0, 1]*4, [1, 0]*4])
    ends, audit = data.functions(ops, seen)
    assert ends.shape == (2, 7, 8)
    assert audit == dict(within_family=14, prior_families=1, earlier_splits=0)
    assert data.functions(ops, seen)[1]['earlier_splits'] == 2


def test_whitelist_before_policy():
    table = dict(scores=np.eye(8, dtype='f4').reshape(2, 4, 8), online=True,
                 trust=True, prices=(1, 2, 3))
    for phase, event in [('open', table), ('report', dict(probe=1, slot=-1)),
                         ('blank', {}), ('finish', table)]:
        assert len(data.policy_input(phase, **event)) == len(event)
        for field in ('truth', 'id', 'mode', 'world', 'reply', 'permutation', 'prompt',
                      'timing', 'state', 'winning_price', 'disagreement'):
            with pytest.raises(ValueError, match='fields'):
                data.policy_input(phase, **event, **{field: 1})
    for change in (dict(scores=table['scores'] * 0.5), dict(online=1), dict(prices=(1, 1, 1))):
        with pytest.raises(ValueError):
            data.policy_input('open', **(table | change))
    with pytest.raises(ValueError):
        data.policy_input('report', probe=0, slot=0)


@pytest.mark.parametrize('bad', [[1, 1], [1, np.nan], [1, np.inf], [1.01, 0], [0.999999, 1]])
def test_forecast_fails_closed(bad):
    with pytest.raises(ValueError):
        data.compare(np.array(bad, 'f4'), np.array([1., 0.999999]))

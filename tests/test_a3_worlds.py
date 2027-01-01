"""A3 environment, panel seals and predictor boundary."""

from collections import Counter
from itertools import combinations
import json

import numpy as np
import pytest

from jepa_play.a3_panels import (CONFIG, build, encode, generate, graph_cases, graph_step,
                                 load_panel, queries, regenerate)
from jepa_play.a3_register import run, step
from jepa_play.a3_worlds import (audit_inputs, graph_adjacency, predictor_inputs,
                                 query_inputs)


def test_graph_edges_match_independent_interpreter():
    edges = graph_adjacency()
    assert edges.shape == (12, 8)
    for color in range(12):
        assert sorted(edges[color].tolist()) == list(range(8))
        for start in range(8):
            assert edges[color, start] == step(start, color)


def test_graph_compositions_match_independent_interpreter():
    edges = graph_adjacency()
    for start in range(8):
        for a in range(12):
            for b in range(12):
                assert edges[b, edges[a, start]] == run(start, (a, b))


def test_predictor_boundary_and_order():
    a = predictor_inputs([2, 2], [[0, 3], [1, 3]])
    b = predictor_inputs([2, 2], [[1, 3], [0, 3]])
    assert set(a) == {'start', 'colors'}
    for key in a:
        np.testing.assert_array_equal(a[key][::-1], b[key])
    np.testing.assert_array_equal(a['start'][0], np.eye(8)[2])
    assert a['colors'].dtype == np.int32


def test_invalid_predictor_inputs():
    for starts, programs in [([8], [[1]]), ([0], [[12]]), ([0.0], [[1]]),
                             ([0], [[True]]), ([0, 1], [[1]])]:
        with pytest.raises(ValueError):
            predictor_inputs(starts, programs)


@pytest.fixture(scope='module')
def sealed():
    manifest, blobs = build(CONFIG)
    return manifest, {name: json.loads(data) for name, data in blobs.items()}


def test_manifest_alone_recreates_bytes_and_detects_drift(sealed, tmp_path):
    manifest, panels = sealed
    replay = regenerate(json.loads(encode(manifest)))
    assert replay == {name: encode(rows) for name, rows in panels.items()}
    (tmp_path / 'manifest.json').write_bytes(encode(manifest))
    train = tmp_path / 'train.json'
    train.write_bytes(replay['train'])
    assert load_panel(tmp_path, 'train') == panels['train']  # no held files
    train.write_bytes(replay['train'] + b' ')
    with pytest.raises(ValueError, match='digest'):
        load_panel(tmp_path, 'train')
    changed = json.loads(encode(manifest))
    changed['worlds']['graph']['sha256'] = '0' * 64
    with pytest.raises(ValueError, match='regeneration'):
        regenerate(changed)
    with pytest.raises(ValueError, match='shortfall'):
        generate(dict(CONFIG, cap=1))
    with pytest.raises(ValueError, match='held shortfall'):
        generate(dict(CONFIG, cap=1, lengths=dict(CONFIG['lengths'], train=[1])))


def test_training_exhaustive_and_prefixes(sealed):
    train = sealed[1]['train']
    expected = {(x, a, b) for x in range(8) for a, b in combinations(range(12), 2)
                if step(x, a) != step(x, b)}
    keys = set()
    for f in train:
        a, b = f['words'][0]
        x, y = f['cases'][0]['starts']
        assert x == y and a[0] < b[0] and a[1:] == b[1:]
        assert len(a) == f['length']
        keys.add((x, a[0], b[0], *a[1:]))
        assert f['prefixes'] == [[run(x, w[:i]) for i in range(1, len(w) + 1)] for w in (a, b)]
        assert run(x, a) != run(x, b)
    assert len(keys) == len(train)
    assert {k for k in keys if len(k) == 3} == expected
    assert Counter(f['length'] for f in train) == {1: len(expected), 2: 512, 3: 512, 4: 512}


def test_quotas_dedup_and_rejection_ledger(sealed):
    manifest, panels = sealed
    report = manifest['report']
    assert report['cues']['complete'] == dict(slot=0, color=0, copy=0)
    votes = Counter((path[-1], word[0]) for f in panels['train']
                    for path, word in zip(f['prefixes'], f['words'][0]))
    assert report['cues']['majority'] == [int(votes[g, 1] > votes[g, 0]) for g in range(8)]
    used = set()
    perms = {}
    for split, lengths in [('train', [1, 2, 3, 4]), ('graph', [5, 6]), ('register', [7, 8])]:
        rows = panels[split]
        assert sorted(set(f['length'] for f in rows)) == lengths
        perms[split] = set()
        for length in lengths:
            cell = report['counts'][split][str(length)]
            ids = [f['id'] for f in rows if f['length'] == length]
            assert ids == list(range(cell['accepted']))
            assert cell['attempts'] == len(ids) + sum(cell['rejected'].values()) <= 100_000
            if split != 'train':
                assert len(ids) == 128
        for f in rows:
            if split != 'train':
                old, new = f['words']
                assert len(old) == len(new) == (2 if split == 'graph' else 1)
                for a, b in zip(old, new):
                    assert [i for i in range(len(a)) if a[i] != b[i]] == [f['edit']]
            for version in f['words']:
                for w in version:
                    assert len(w) == f['length']
                    if split != 'train':
                        assert tuple(w) not in used
                    used.add(tuple(w))
                    perms[split].add(tuple(run(x, w) for x in range(8)))
    assert report['shared_permutations'] == {f'{a}:{b}': len(perms[a] & perms[b])
                                             for a, b in combinations(perms, 2)}


def test_graph_all_and_only_qualifying_starts(sealed):
    for f in sealed[1]['graph']:
        for a, b in f['words']:
            assert (a[0], b[0]) == (0, 1) and a[1:] == b[1:]
        qualifying = []
        for x in range(8):
            (a, b), (c, d) = [[run(x, w) for w in pair] for pair in f['words']]
            if x not in (a, b, c, d) and (a == d or b == c):
                qualifying.append([x, x])
        assert [c['starts'] for c in f['cases']] == qualifying
        for v in (0, 1):
            assert any(a['ends'][v][0] == b['ends'][v][1]
                       for a in f['cases'] for b in f['cases'] if a is not b)


def test_queries_goals_orders_and_isolation(sealed):
    for split, rows in sealed[1].items():
        n = 8 if split == 'register' else 2
        versions = 1 if split == 'train' else 2
        for f in rows:
            seen = {}
            for q in queries(f):
                i, v, g, order = (q[k] for k in ('case', 'version', 'goal_id', 'order'))
                assert (i, v, g, order) not in seen
                seen[i, v, g, order] = q
                case = f['cases'][i]
                assert q['starts'] == case['starts'][::1 - 2 * order]
                if n == 8:
                    assert case['starts'] == list(range(8)) and len(f['cases']) == 1
                    assert q['programs'] == f['words'][v] * 8
                else:
                    assert q['programs'] == f['words'][v][::1 - 2 * order]
                assert q['terminals'] == [run(x, w) for x, w in zip(q['starts'], q['programs'])]
                assert sorted(q['terminals']) == sorted(set(q['terminals']))
                assert q['terminals'][q['winner']] == g and np.array_equal(q['goal'], np.eye(8)[g])
                clean = query_inputs(q)
                audit_inputs(q, clean)
                dirty = dict(q, goal=None, goal_id=-1, winner=-1, terminals=None, flip=None,
                             length=None, family=None, case=None, version=None, order=None, tag=1)
                audit_inputs(q, query_inputs(dirty))
                if order:
                    first = seen[i, v, g, 0]
                    assert q['winner'] == n - 1 - first['winner']
                    audit_inputs(first, {k: a[::-1] for k, a in clean.items()})
            assert len(seen) == len(f['cases']) * versions * n * 2
            for i, case in enumerate(f['cases']):
                for v in range(versions):
                    goals = case['ends'][v]
                    assert len(goals) == n
                    for order in (0, 1):
                        group = [seen[i, v, g, order] for g in goals]
                        assert sorted(q['winner'] for q in group) == list(range(n))
                        for q in group[1:]:
                            audit_inputs(group[0], query_inputs(q))
                if versions == 2:
                    common = set(case['ends'][0]) & set(case['ends'][1])
                    flips = sorted(g for g in common if seen[i, 0, g, 0]['winner'] != seen[i, 1, g, 0]['winner'])
                    assert case['flips'] == flips and len(flips) >= (2 if n == 8 else 1)


def test_double_flip_and_leakage_canaries():
    words = [[[0, 7], [1, 7]], [[0, 6], [1, 6]]]
    case = next(c for c in graph_cases(graph_step, words) if c['starts'] == [7, 7])
    assert case['flips'] == [0, 1]
    rows = list(queries(dict(id=0, length=2, words=words, cases=[case])))
    assert len(rows) == 8 and all(q['flip'] for q in rows)
    q = rows[0]
    with pytest.raises(ValueError, match='fields'):
        audit_inputs(q, dict(query_inputs(q), winner_tag=np.array([1, 0])))
    leak = query_inputs(q)
    leak['start'][:] = np.eye(8)[q['terminals']]
    with pytest.raises(ValueError, match='contaminated'):
        audit_inputs(q, leak)

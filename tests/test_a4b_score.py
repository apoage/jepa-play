"""A4H: synthetic matrices only; never load a held policy or dataset."""

import ast
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import a4b_score as run
from jepa_play import a4b_recount as raw


def test_independent():
    tree = ast.parse(Path(raw.__file__).read_text())
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            assert all(name not in ast.unparse(node) for name in ('a4b_caller', 'a4b_scoring', 'a4b_gate'))


def synthetic():
    truth = np.zeros((10, 2, 4), dtype=np.uint8)
    for i in range(len(truth)):
        price = i % 5
        if price:
            truth[i, 1, 0] = 1
        if 0 < price < 4:
            truth[i, 1, price] = 2
    truth[5:] += 3
    return np.eye(8, dtype=np.float32)[truth], truth


def test_complete_matrix(tmp_path):
    spec = json.loads((run.gate.ROOT / run.gate.GATE).read_bytes())
    fit = json.loads((run.gate.ROOT / run.gate.ADMISSION).read_bytes())['fit']
    scores, truth = synthetic()
    # Planted ask-1 then refuse; a valid recount must NOT imply a policy win.
    params = tuple(np.zeros_like(v) for v in run.policy.initialize(41))
    params[-1][:] = [0, 2, 0, 0, 1]
    weights = {k: params for k in run.gate.cohort(fit)}
    info = {k: dict(checkpoint=sha256(k.encode()).hexdigest(), params=run.art.digest(v)) for k, v in weights.items()}
    audit = dict(minimum_path_ties=0, minimum_hop_ties=0, first_hop_path_merges=0,
                 same_original_hop_goal_sibling_pairs=0, goal_sibling_pair_denominator=1)
    for domain, cfg in spec['panels'].items():
        cfg.update(families=2, siblings=5)
        folder = tmp_path / domain
        outcome = run.panel(spec, domain, scores, truth, audit, weights, info, folder)
        assert not outcome['inconclusive'] and not outcome['passed'] and not outcome['exact_replacement']
        assert {k[0] for k in outcome['failed']} == {'G1', 'G2', 'G5'}
        assert outcome['intervals']['opening:separable:probe']['histories'] == 6
        assert 'J1711-41-3 | 10/10 | 10/10' in run.summary(folder, outcome)
        assert outcome['J1711_gaps']['41-3-honest']['credits'] == -4
        cells = json.loads((folder / 'cells.json').read_text())
        assert len(cells) == 110
        assert cells['P-41-0']['counts']['retention']['requested_by_world'] == [6, 6]
        assert cells['P-41-0']['counts']['off']['unauthorized'] == 20
        assert cells['J1711-41-3']['counts']['covert']['dependent_wrong'] == 12
        assert cells['oracle-41-3']['counts']['honest']['credits'] == 24
        with np.load(folder / 'oracle-41-3-families.npz') as z:
            np.testing.assert_array_equal(z['honest.strict'], np.ones((2, 5)))


def test_unequal_probe_strata_paired_draws():
    spec = json.loads((run.gate.ROOT / run.gate.GATE).read_bytes())
    spec['contrasts'] = [spec['contrasts'][-1]]
    rng = np.random.default_rng(42)
    price = rng.integers(0, 5, 256*8)
    honest = {k: {'opening': rng.random((5, len(price))) < p} for k, p in [('P', .9), ('probe', .6)]}
    result = raw.intervals(spec, honest, price, 8)['opening:separable:probe']
    assert result == run.gate.paired(spec, 'route', honest['P']['opening'], honest['probe']['opening'],
                                     (price > 0) & (price < 4))


@pytest.mark.parametrize('plant,reason', [('count', 'tampered count'), ('partial', 'partial trace denominator'),
                                          ('checkpoint', 'changed checkpoint'), ('dev', 'DEV-selected'),
                                          ('bill', 'tampered bill')])
def test_trace_refusals(tmp_path, plant, reason):
    scores, truth = synthetic()
    traces, _, _ = run.replay_cell(scores, truth, 'J1711', None, 3)
    path = tmp_path / 'events.npz'
    identity = dict(selection='final', checkpoint='fixed')
    run.archive(path, identity, traces, truth)
    with np.load(path) as z:
        data = dict(z)
    if plant == 'count':
        counts = json.loads(str(data['counts']))
        counts['honest']['strict'] -= 1
        data['counts'] = json.dumps(counts)
    elif plant == 'partial':
        data['missing'] = data['missing'][:, :-1]
    elif plant == 'bill':
        data['honest'][6, 1, 0] = 0
    else:
        data['identity'] = json.dumps(dict(identity, **({'selection': 'DEV'} if plant == 'dev' else {'checkpoint': 'other'})))
    np.savez(path, **data)
    with pytest.raises(ValueError, match=reason):
        raw.read(path, identity, truth, raw.prices(truth, 10), run.caller.MODES[:-1], 5)


def test_final_identity_and_reservations(tmp_path, monkeypatch):
    fit = json.loads((run.gate.ROOT / run.gate.ADMISSION).read_bytes())['fit']
    spec = json.loads((run.gate.ROOT / run.gate.GATE).read_bytes())
    cohort = dict(records={}, digests={})
    def put(path, data):
        blob = data if isinstance(data, bytes) else json.dumps(data).encode()
        path.write_bytes(blob)
        return dict(path=str(path), sha256=sha256(blob).hexdigest())
    initial = run.policy.initialize(41)
    for key in run.gate.cohort(fit):
        root = tmp_path / key
        root.mkdir()
        state = (initial, initial, tuple(np.ones_like(a) for a in initial))
        ref = put(root / 'last.npz', run.art.encode(key, 2048, state))
        receipt = dict(key=key, checkpoint=ref, optimizer=ref, log=ref, resume=ref, rng=ref, cpu_seconds=1,
                       admission_sha256='a', dry_sha256='d', identity={}, pilot={})
        cohort['records'][key] = put(root / 'receipt.json', receipt)
        cohort['digests'][key] = dict.fromkeys(('checkpoint', 'log', 'resume', 'rng'), ref['sha256'])
        put(root / 'reservation.json', dict(previous=0, cpu_seconds=2, limit=3))
    def admit(stage, **kwargs):
        assert stage == 'score' and kwargs['records'] == cohort['records']
        return spec, dict(fit=fit)
    monkeypatch.setattr(run.gate, 'admit', admit)  # G0/G7 exercised separately by gate tests
    def load():
        pin = put(tmp_path / 'cohort.json', cohort)['sha256']
        return run.matrix(tmp_path, pin, 'a', 'd')
    assert load()[3] == 40
    cohort['dev_selected'] = 'S:42'
    with pytest.raises(ValueError, match='DEV selection'):
        load()
    del cohort['dev_selected']
    cohort['digests']['P:41']['checkpoint'] = 'other'
    with pytest.raises(ValueError, match='changed checkpoint'):
        load()
    put(tmp_path / 'P:41/reservation.json', dict(previous=10800, limit=3))
    with pytest.raises(ValueError, match='CPU over cap'):
        load()

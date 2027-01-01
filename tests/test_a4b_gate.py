"""A4GATE synthetic evidence only. No fitted or held policies."""

from hashlib import sha256
from dataclasses import replace
import json

import numpy as np
import pytest

from jepa_play import a4b_gate as g, a4b_scoring, a4b_caller


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def test_frozen_sources_and_a4r_inventory():
    admission = json.loads((g.ROOT / g.ADMISSION).read_bytes())
    gate = json.loads(g.checked(g.ROOT / g.GATE, admission['gate_sha256']))
    for path, pin in gate['inputs']['source'].items():
        g.checked(g.ROOT / path, pin)
    plan = (g.ROOT / gate['plan']).read_text().splitlines()
    inventory = [
        (13, 5, 'gate_pin sealed_panels source_and_test_pins'),
        (25, 47, 'immediate_common unauthorized timeout unsupported needless strict strict_price retained swapped erased_refused'),
        (26, 48, 'strict_seed strict_lower opening_seed opening_lower probe_opening_seed probe_opening_lower identical_strict_decisions_and_bills'),
        (27, 49, 'complete_pairs common_indices_no_selection raw_counts_by_family_price_and_mode'),
        (28, 50, 'whitelist_only twin_tensor_and_action_hashes joint_slot_hypothesis_equivariance identical_prefix_logits counterbalanced_correct truth_injection_rejected swapped_only_collision_rejected changed_tensors independent_raw_recount'),
        (29, 37, 'max_calls max_credits honest_delta aggregate_contract_delta full_ledger spend_frontier'),
        (30, 56, 'identical_frozen_checkpoint_no_adjustment complete_unpooled_panel covert_counts_separate hypothetical_solver_disclosed_and_charged'),
        (31, 70, 'cpu_hours timed_train_only_no_update matching_init_and_schedule exact_resume finite_gradients finite_losses delta_norm loss_change last_update all_final_checkpoints_sealed_before_dev_or_held'),
    ]
    for i, (review_line, line, names) in enumerate(inventory):
        group = gate['groups'][f'G{i}']
        assert (group['A4R'], group['source']) == (review_line, line)
        assert set(names.split()) <= group['rules'].keys()
        for rule in group['rules'].values():
            assert plan[rule['source'] - 1] and rule['op'] in g.OPS
            assert rule['threshold'] is not None and rule['arms'] and rule['denominator']
            assert gate['axes'][rule['seeds']] == admission['fit']['seeds']
    assert gate['axes']['mode'] == admission['fit']['modes']
    assert gate['groups']['G7']['rules']['last_update']['threshold'] == admission['fit']['updates']


@pytest.fixture
def locked(tmp_path):
    # Synthetic roots so CI does not need access to Granite or review handbacks.
    gate = json.loads((g.ROOT / g.GATE).read_bytes())
    adm = json.loads((g.ROOT / g.ADMISSION).read_bytes())
    for domain, panel in gate['panels'].items():
        panel.update(families=2, siblings=10)
        (tmp_path / panel['seal']).mkdir()
    gate['bootstrap']['draws'] = 100
    (tmp_path / 'orch/handbacks').mkdir(parents=True)
    (tmp_path / g.GATE).parent.mkdir(parents=True)
    for scope, base in [('source', tmp_path), ('reviews', tmp_path / 'orch/handbacks'),
                        *((d, tmp_path / p['seal']) for d, p in gate['panels'].items())]:
        item = base / 'bound'
        item.write_bytes(b'original')
        if scope == 'reviews':
            for name in g.REVIEWS:
                (base / name).write_bytes(item.read_bytes())
                adm['reviews'][name] = digest(item)
        else:
            gate['inputs'][scope] = {item.name: digest(item)}
        if scope == 'source':
            for name in ('jepa_play/expression.py', 'demos/register_v0.py', 'jepa_play/a4b_policy.py', gate['plan']):
                (base / name).parent.mkdir(exist_ok=True)
                (base / name).write_bytes(item.read_bytes())
                gate['inputs'][scope][name] = digest(item)
        if scope in gate['panels']:
            manifest = base / 'manifest.json'
            manifest.write_text(json.dumps({'archive': {'bound': digest(item)}}))
            gate['inputs'][scope][manifest.name] = digest(manifest)

    def seal():
        (tmp_path / g.GATE).write_text(json.dumps(gate))
        adm['gate_sha256'] = digest(tmp_path / g.GATE)
        (tmp_path / g.ADMISSION).write_text(json.dumps(adm))
        return dict(pin=digest(tmp_path / g.ADMISSION), root=tmp_path, main=tmp_path, granite=tmp_path)

    return gate, adm, seal


def test_binding(locked, tmp_path):
    from experiments.a4b_fit import fit_one

    gate, _, seal = locked
    args = seal()
    assert g.load_gate(**args)[0] == gate
    for path in [g.ADMISSION, g.GATE, 'bound', 'orch/handbacks/A4ER2.md',
                 'jepa_play/expression.py', 'demos/register_v0.py', 'jepa_play/a4b_policy.py',
                 *(p['seal'] + '/bound' for p in gate['panels'].values())]:
        item = tmp_path / path
        saved = item.read_bytes()
        item.write_bytes(saved + b' ')
        with pytest.raises(ValueError, match='changed'):
            g.load_gate(**args)
        with pytest.raises(ValueError, match='changed'):
            fit_one(tmp_path / 'blocked', 'P', 41, 0, **args)
        assert not (tmp_path / 'blocked').exists()
        item.write_bytes(saved)
    (tmp_path / g.GATE).unlink()
    with pytest.raises(ValueError, match='missing'):
        g.load_gate(**args)
    del gate['inputs']['route']['manifest.json']
    with pytest.raises(ValueError, match='incomplete'):
        g.load_gate(**seal())


@pytest.mark.parametrize('name', sorted(g.REVIEWS))
def test_omitted_named_review(locked, name, tmp_path):
    from experiments.a4b_fit import fit_one

    _, adm, seal = locked
    del adm['reviews'][name]
    with pytest.raises(ValueError, match='seven'):
        g.load_gate(**seal())
    with pytest.raises(ValueError, match='seven'):
        fit_one(tmp_path / 'blocked', 'P', 41, 0, **seal())
    assert not (tmp_path / 'blocked').exists()


def test_receipt_and_readiness(locked, tmp_path):
    gate, adm, seal = locked
    args = seal()
    with pytest.raises(ValueError, match='dry-pass'):
        g.admit('fit', **args)
    fit = adm['fit']
    receipt = dict(admission_sha256=args['pin'], setup_cpu_seconds=1., finite=True,
                   split=fit['split'], updates=0, identities=fit['identities'], different_targets=1,
                   seconds_per_batch=dict.fromkeys(fit['arms'], .001),
                   timing_seed=fit['seeds'][-1], batches_per_arm=fit['dry_batches'])
    path = tmp_path / 'receipt'

    def pin():
        receipt['projected_cpu_hours'] = g.projection(fit, receipt)
        path.write_text(json.dumps(receipt))
        args.update(receipt=path, receipt_pin=digest(path))

    pin()
    assert g.admit('fit', **args) == (gate, adm)
    with pytest.raises(ValueError, match='incomplete cohort'):
        g.admit('score', **args)
    item = dict(path=str(path), sha256=digest(path))
    records = {k: dict(identity=v, update=fit['updates'], next_draw=fit['updates'],
                       losses=list(reversed(range(fit['updates']))), finite_gradients=True,
                       delta_norm=.1, exact_resume=True, **dict.fromkeys(fit['artifacts'], item))
               for k, v in g.cohort(fit).items()}
    with pytest.raises((KeyError, ValueError)):
        g.admit('score', records=records, **args)
    receipt['seconds_per_batch']['S'] = 1.
    pin()
    with pytest.raises(ValueError, match='over cap'):
        g.admit('fit', **args)
    receipt['updates'] = 1
    with pytest.raises(ValueError, match='invalid dry'):
        pin()


def synthetic(gate, domain):
    truth = np.zeros((20, 2, 4), np.int8)
    truth[4:, 1, 0] = 1
    truth[4:10, 1, 2] = 1
    truth[10:18, 1, 3] = 1
    traces = {}
    for mode in ('honest', 'covert'):
        trace = a4b_caller.replay(np.eye(8, dtype=np.float32)[truth], truth, mode, 'J1711')
        for arm in gate['axes']['arm']:
            for seed in gate['axes']['seed']:
                for delay in gate['axes']['delay']:
                    policy = 'P' if arm in ('full', 'probe', 'sham') else arm
                    traces[arm, seed, delay, mode] = replace(trace, arm=policy, delay=delay)
    evidence = {}
    for key, rule in g.required(gate, domain):
        n = dict(histories=20, worlds=40, families=2, seeds=5).get(rule['denominator'], 20)
        if key[1] == 'immediate_common':
            n = 4
        if key[1] == 'strict_price':
            n = {2: 6, 3: 8}[key[-1]]
        if key[1] in ('retained', 'swapped', 'erased_refused', 'restore_comparison_and_storage'):
            n = 14
        if key[1] == 'counterbalanced_correct':
            n = 64
        if key[1] == 'aggregate_contract_delta':
            n = 200
        value = rule['threshold']
        if rule['kind'] == 'rate':
            value = n if value or rule['op'] == '>' else 0
            if rule['op'] == '<=':
                value = 0
        if rule['kind'] == 'ledger':
            value = dict.fromkeys(gate['ledger'], 0)
        if rule['kind'] == 'stress':
            value, n = 0, 40 if key[-1] == 'all' else 28
        evidence[key] = value, n
    honest = {a: {m: np.full((5, 20), a == 'P') for m in ['strict', 'opening']}
              for a in gate['axes']['arm']}
    honest.update(delay=3, seeds=gate['axes']['seed'])
    return dict(evidence=evidence, honest=honest, truth=truth, traces=traces)


def test_partial_strata_refused(locked):
    gate, _, _ = locked
    panel = synthetic(gate, 'route')
    keys = [('G1', 'retained', 41, 0), ('G1', 'swapped', 42, 3),
            ('G1', 'immediate_common', 41, 3, 'off'),
            ('G1', 'strict_price', 41, 0, 'honest', 2),
            ('G1', 'strict_price', 43, 3, 'missing', 3),
            ('G1', 'erased_refused', 41, 3, 0), ('G1', 'erased_refused', 41, 3, 1)]
    for key in keys:
        panel['evidence'][key] = 1, 1
    result = g.evaluate(gate, 'route', **panel)
    assert not result['passed'] and set(result['inconclusive']) == set(keys)
    truth = panel['truth']
    trace = a4b_caller.replay(np.eye(8, dtype=np.float32)[truth], truth, 'honest', 'never')
    panel['traces']['P', 41, 3, 'honest'] = replace(trace, arm='P')
    eligible, count = g.strata(gate, 'route', truth, panel['traces'])
    assert eligible.sum() == 14
    assert count(keys[-1], gate['groups']['G1']['rules']['erased_refused']['denominator']) == 0


def test_decision_follows_resealed_file_and_no_pooling(locked):
    gate, _, seal = locked
    args = seal()
    panels = {d: synthetic(gate, d) for d in gate['panels']}
    key = ('G1', 'strict', 41, 0, 'missing')
    panels['route']['evidence'][key] = 19, 20
    assert g.acceptance(g.load_gate(**args)[0], panels)['preference']
    gate['groups']['G1']['rules']['strict']['threshold'] = 1
    changed, _ = g.load_gate(**seal())
    result = g.acceptance(changed, panels)
    assert not result['preference'] and result['panels']['register']['passed']
    assert result['panels']['route']['failed'] == [key]
    panels['route']['evidence'][key] = 0, 0
    assert g.acceptance(changed, panels)['panels']['route']['inconclusive'] == [key]
    panels['register']['honest']['probe']['opening'][0] = True
    assert ('G2', 'probe_opening_seed', 'probe', 41) in g.evaluate(
        changed, 'register', **panels['register'])['failed']


def test_bootstrap_matches_audited_recount():
    gate = json.loads((g.ROOT / g.GATE).read_bytes())
    gate['panels']['route'].update(families=4, siblings=3)
    rng = np.random.default_rng(42)
    a, b = rng.random((2, 5, 12)) > .5
    mask = np.arange(12) % 4 != 0
    actual = g.paired(gate, 'route', a, b, mask)
    seeds = gate['axes']['seed']
    ref = a4b_scoring.paired_interval(dict(zip(seeds, a)), dict(zip(seeds, b)),
                                      np.repeat(np.arange(4), 3), mask)
    for key, value in actual.items():
        np.testing.assert_allclose(value, ref[key])
    with pytest.raises(ValueError, match='empty'):
        g.paired(gate, 'route', a, b, ~np.ones_like(mask))

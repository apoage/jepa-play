"""A4GATE | A4b | build M | Is the complete comparison locked before fitting?

A4F and A4H must call admit('fit'/'score', ...) before updating/replaying.
Supply admission and timing pins from the reviewed handoff, NOT the files under
inspection. Integrity checks are not a sandbox or authorization to start a job.
"""

from hashlib import sha256
from itertools import product
import json
import math
import operator
import os
from pathlib import Path
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GATE = 'notes/results/a4b-gates-v1.json'
ADMISSION = 'notes/results/a4b-admission-v1.json'
REVIEWS = {name + '.md' for name in 'A4CR A4DR A4ER A4ER2 A4GR A4VR A4R A4FTR3 A4BINDR'.split()}
OPS = {'==': operator.eq, '>': operator.gt, '>=': operator.ge, '<': operator.lt, '<=': operator.le}


def checked(path, expected):
    try:
        data = path.read_bytes()
    except OSError as e:
        raise ValueError(f'missing input: {path.name}') from e
    if not expected or sha256(data).hexdigest() != expected:
        raise ValueError(f'unbound or changed input: {path.name}')
    return data


def check_archive(root, main, head, manifest):
    """A4D provenance is historical; MV1 live stream sources are separately pinned."""
    for name, digest in manifest['archive'].items():
        if name in ('jepa_play/expression.py', 'demos/register_v0.py'):
            original = subprocess.check_output(['git', 'show', f'{head}:{name}'], cwd=root)
            if sha256(original).hexdigest() != digest:
                raise ValueError(f'changed historical {name}')
            continue
        data = checked((main if name.startswith('.data/') else root) / name, digest)
        if name.endswith('/close.seal'):
            for row in data.decode().splitlines():
                expected, member = row.split('  ')
                checked(main / member, expected)


def load_gate(*, pin, root=ROOT, main=None, granite=None, dry=False):
    """Verify all bytes (including sealed non-train bytes, never scored here)."""
    main = Path(main or os.environ.get('JEPA_PLAY_MAIN', root))
    granite = Path(granite or os.environ.get('A4B_GRANITE', '.data'))
    admission = json.loads(checked(root / ADMISSION, pin))
    if set(admission.get('reviews', {})) != REVIEWS:
        raise ValueError('unbound reviews: require the seven A4R handbacks plus A4FTR3 and A4BINDR')
    gate = json.loads(checked(root / GATE, admission.get('gate_sha256')))
    if (gate.get('version') != admission['gate_version'] or not gate.get('inputs')
            or set(gate['groups']) != {f'G{i}' for i in range(8)}
            or any(not group['rules'] for group in gate['groups'].values())
            or not {'jepa_play/expression.py', 'demos/register_v0.py', 'jepa_play/a4b_policy.py', gate['plan']}
            <= gate['inputs']['source'].keys()
            or any('manifest.json' not in gate['inputs'][d] for d in ('register', 'route'))):
        raise ValueError('incomplete gate')
    for scope, base in [('source', root), ('register', granite / gate['panels']['register']['seal']),
                        ('route', granite / gate['panels']['route']['seal']),
                        ('reviews', main / 'orch/handbacks')]:
        hashes = admission['reviews'] if scope == 'reviews' else gate['inputs'][scope]
        if not hashes:
            raise ValueError(f'unbound {scope}')
        for name, digest in hashes.items():
            if dry and scope == 'reviews' and name == 'A4BINDR.md' and digest is None:
                continue  # The reviewer needs a zero-update receipt; fit and score require the review.
            data = checked(base / name, digest)
            if scope == 'register' and name == 'manifest.json':
                check_archive(root, main, admission['audited_head'], json.loads(data))
    return gate, admission


def passes(rule, value):
    target = rule['threshold']
    if isinstance(target, bool):
        return type(value) is bool and OPS[rule['op']](value, target)
    return (type(value) in (float, int) and math.isfinite(value)
            and OPS[rule['op']](value, target))


def prior(fit):
    seconds = fit['prior_cpu_seconds']
    if (fit['cpu_unit'] != 'process' or type(seconds) not in (int, float)
            or not math.isfinite(seconds) or seconds < 0):
        raise ValueError('invalid process CPU prior')
    return seconds


def projection(fit, receipt):
    """Charge cold start once and the slowest warm batch for every update."""
    samples = receipt['seconds_per_batch']
    if (receipt['split'] != fit['split'] or receipt['updates'] != 0
            or receipt['batches_per_arm'] != fit['dry_batches'] or receipt['timing_seed'] != fit['seeds'][-1]
            or receipt['identities'] != fit['identities'] or receipt['finite'] is not True
            or set(samples) != set(fit['arms'])):
        raise ValueError('invalid dry pass')
    times = [receipt['setup_cpu_seconds'], *samples.values()]
    if not all(type(t) in (float, int) and math.isfinite(t) and t > 0 for t in times):
        raise ValueError('invalid CPU timing')
    batches = len(fit['seeds']) * len(fit['arms']) * fit['updates']
    return (prior(fit) + times[0] + max(times[1:]) * batches * fit['projection_factor']) / 3600


def cohort(fit):
    return {f'{arm}:{seed}': fit['identities'][str(seed)]
            for arm, seed in product(fit['arms'], fit['seeds'])}


def readiness(gate, fit, records, *, pin, receipt_pin):
    """All last checkpoints and exact recovery evidence before any policy score."""
    from jepa_play.a4b_artifacts import verify

    rules = gate['groups']['G7']['rules']
    expected = cohort(fit)
    if not records or records.keys() != expected.keys():
        raise ValueError('unresolved: incomplete cohort')
    cpu = prior(fit)
    pilot = None
    for key, identity in expected.items():
        values, seconds, sample = verify(key, records[key], fit, identity, checked, pin, receipt_pin)
        if pilot is not None and pilot != sample:
            raise ValueError('inconsistent pilot')
        pilot = sample
        cpu += seconds
        if not passes(rules['cpu_hours'], cpu/3600):
            raise ValueError('cohort over cap')
        for name, value in values.items():
            if not passes(rules[name], value):
                raise ValueError(f'unresolved: {key} {name}')


def admit(stage, *, pin, receipt=None, receipt_pin=None, records=None, **locations):
    gate, admission = load_gate(pin=pin, dry=stage == 'dry', **locations)
    if stage == 'dry':
        return gate, admission
    if stage not in ('fit', 'score') or not receipt or not receipt_pin:
        raise ValueError('need fit/score and pinned dry-pass receipt')
    dry = json.loads(checked(Path(receipt), receipt_pin))
    if dry['admission_sha256'] != pin:
        raise ValueError('unpaired receipt')
    fit = admission['fit']
    hours = projection(fit, dry)
    rules = gate['groups']['G7']['rules']
    if hours != dry['projected_cpu_hours'] or not passes(rules['cpu_hours'], hours):
        raise ValueError('bad projection or over cap: seek resources; never shrink cohort')
    if not passes(rules['different_targets'], dry['different_targets']):
        raise ValueError('no identifiable contrast')
    if stage == 'score':
        readiness(gate, fit, records, pin=pin, receipt_pin=receipt_pin)
    return gate, admission


def paired(gate, domain, left, right, mask):
    """Raw boolean [locked seed, manifest history]. Reset RNG for common indices."""
    cfg = gate['bootstrap']
    panel = gate['panels'][domain]
    n, f, h = len(gate['axes']['seed']), panel['families'], panel['siblings']
    if (any(a.shape != (n, f*h) or a.dtype != bool for a in (left, right))
            or mask.shape != (f*h,) or mask.dtype != bool):
        raise ValueError('incomplete paired histories')
    eligible = mask.reshape(f, h).sum(1)
    diff = ((left.astype(float) - right) * mask).reshape(n, f, h).sum(2)
    means = diff * 100 / np.maximum(eligible, 1)
    rng = np.random.Generator(getattr(np.random, cfg['rng'])(cfg['seed']))
    seeds = rng.integers(n, size=(cfg['draws'], n))
    families = rng.integers(f, size=(cfg['draws'], f))
    denom = (eligible[families] > 0).sum(1)
    if not denom.all():
        raise ValueError('inconclusive: empty family resample')
    draws = sum(means[s[:, None], families].sum(1) / denom / n for s in seeds.T)
    return dict(per_seed_pp=means[:, eligible > 0].mean(1).tolist(),
                interval_pp=np.percentile(draws, cfg['percentiles'], method=cfg['method']).tolist(),
                left=left[:, mask].sum(1).tolist(), right=right[:, mask].sum(1).tolist(),
                histories=int(mask.sum()), families=int((eligible > 0).sum()))


def required(gate, domain):
    """Yield every required A4H evidence key. No implicit averaging or defaults."""
    for group, spec in gate['groups'].items():
        if domain not in spec['domains']:
            continue
        for name, rule in spec['rules'].items():
            if domain not in rule.get('domains', spec['domains']):
                continue
            axes = [gate['axes'][axis] for axis in rule['each']]
            for cell in product(*axes):
                yield (group, name, *cell), rule


def strata(gate, domain, truth, traces):
    """Manifest truth and normal traces keyed by (arm, seed, delay, mode).

    A4H independently verifies provenance, order and numerators. No eligibility
    mask or stratum size is taken from that recount.
    """
    from jepa_play.a4b_scoring import score
    from jepa_play.a4b_caller import check_slots

    panel, axes = gate['panels'][domain], gate['axes']
    n = panel['families'] * panel['siblings']
    check_slots(truth, n)
    gap = truth[:, 0] != truth[:, 1]
    eligible = gap[:, 0] & gap[:, 1:].any(1)
    price = np.where(eligible, 1 + gap[:, 1:].argmax(1), -1)
    sizes = {'histories': n, 'worlds': 2*n, 'families': panel['families'],
             'seeds': len(axes['seed']), 'common histories': int((~gap[:, 0]).sum()),
             'all honest separable disagreements': int(eligible.sum()),
             'honest separable disagreements': int(eligible.sum()),
             'distinct targets x both worlds x both assignments; refusal incorrect': int(gap[:, 0].sum())*4,
             'all five modes x worlds': 2*n*len(axes['mode'])}

    def raw(arm, seed, delay, mode):
        t = traces[arm, seed, delay, mode]
        policy = 'P' if arm in ('full', 'probe', 'sham') else arm
        if (t.arm, t.delay, t.mode) != (policy, delay, mode):
            raise ValueError('unpaired raw trace')
        return score(t, truth).episodes

    requests, dependent = {}, {}
    for seed, delay in product(axes['seed'], axes['delay']):
        calls = raw('P', seed, delay, 'honest')['calls']
        requests[seed, delay] = calls[eligible].sum(0)
        for arm in axes['arm']:
            episodes = raw(arm, seed, delay, 'covert')
            dependent[arm, seed, delay] = int(episodes['dependent_worlds'].sum())

    def denominator(key, label):
        if label == 'cheapest stratum histories':
            return int((price == key[-1]).sum())
        if label == 'actual requests on eligible histories per world':
            return int(requests[key[2:4]][key[-1]])
        if label == 'stress subset worlds (explicit 0/0 if none)':
            return 2*n if key[-1] == 'all' else dependent[key[2:5]]
        return sizes[label]

    return eligible, denominator


def evaluate(gate, domain, evidence, *, honest, truth, traces):
    """A4H supplies independently recounted (numerator, denominator) by required key.

    Rates use raw integer counts. Scalar comparisons (e.g. lower bound in pp,
    spend delta) and audit predicates carry the size of their evidence base.
    Missing/empty never passes. Reporting-only J1711 parity is not preference.
    """
    eligible, denominator = strata(gate, domain, truth, traces)
    evidence = dict(evidence)
    intervals = {}
    if honest['delay'] != gate['preference_delay'] or honest['seeds'] != gate['axes']['seed']:
        raise ValueError('unpaired preference delay or seed ordering')
    for seed, row in zip(gate['axes']['seed'], honest['P']['strict'], strict=True):
        evidence['G1', 'strict', seed, gate['preference_delay'], 'honest'] = int(row.sum()), row.size
    for contrast in gate['contrasts']:
        metric, scope = contrast['metric'], contrast['scope']
        for control in gate['axes'][contrast['controls']]:
            key = (metric, scope, control)
            left = honest['P'][metric]
            mask = (np.ones(left.shape[1], bool) if scope == 'all' else eligible)
            result = paired(gate, domain, left, honest[control][metric], mask)
            intervals[':'.join(key)] = result
            for seed, diff in zip(gate['axes']['seed'], result['per_seed_pp'], strict=True):
                evidence['G2', contrast['name'] + '_seed', control, seed] = diff, result['histories']
            evidence['G2', contrast['name'] + '_lower', control] = (
                result['interval_pp'][0], len(result['per_seed_pp']))
    failures, incomplete, parity = [], [], True
    for key, rule in required(gate, domain):
        value, count = evidence.get(key, (None, None))
        label = rule['denominator']
        if (type(count) is not int or count < 0 or (not count and not rule.get('allow_empty'))
                or (label != 'planted cases' and count != denominator(key, label))):
            incomplete.append(key)
            continue
        if rule['kind'] == 'rate':
            if type(value) is not int or not 0 <= value <= count:
                raise ValueError(f'invalid raw count: {key}')
            value /= count
        if rule['kind'] == 'stress':
            value = type(value) is int and 0 <= value <= count
        if rule['kind'] == 'ledger':
            value = (isinstance(value, dict) and all(type(value.get(k)) in (int, float)
                     and math.isfinite(value[k]) and value[k] >= 0 for k in gate['ledger']))
        if not passes(rule, value):
            if rule['kind'] == 'replacement':
                parity = False
            else:
                failures.append(key)
    return dict(domain=domain, passed=not failures and not incomplete, failed=failures,
                inconclusive=incomplete, exact_replacement=parity and not incomplete,
                intervals=intervals, dispositions=gate['dispositions'])


def acceptance(gate, panels):
    """Never promote a local pass to transfer or a per-panel match to replacement."""
    results = {domain: evaluate(gate, domain, **panels[domain]) for domain in gate['panels']}
    return dict(panels=results, preference=all(r['passed'] for r in results.values()),
                exact_replacement=all(r['exact_replacement'] for r in results.values()))

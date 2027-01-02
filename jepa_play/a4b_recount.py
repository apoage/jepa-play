"""A4H | A4b | build | Do raw paired events support preference for forecasts?

Only NumPy and the saved event format. No simulator, policy, gate or scoring imports.
Rows are in sealed family-major order; columns are the two service worlds.
"""

import json
from hashlib import sha256

import numpy as np


EVENTS = ('opening', 'probe', 'reply', 'final', 'attempts', 'calls', 'credits', 'accesses', 'symbols')
INTERVENTIONS = ('swap', 'erase', 'restore')


def prices(truth, n):
    if truth.shape != (n, 2, 4) or truth.dtype.kind not in 'iu' or not np.isin(truth, range(8)).all():
        raise ValueError('inconclusive: incomplete truth denominator or illegal slot')
    different = truth[:, 0] != truth[:, 1]
    return np.select([~different[:, 0], *different[:, 1:].T], [0, 1, 2, 3], default=4)


def events(raw, mode, truth, price):
    n = len(price)
    if raw.shape != (len(EVENTS), n, 2) or raw.dtype.kind != 'i':
        raise ValueError('inconclusive: partial trace denominator')
    first, probe, reply, last = raw[:4]
    if not np.isin(first, [-2, *range(12)]).all() or not np.array_equal(first[:, 0], first[:, 1]):
        raise ValueError('invalid twin opening')
    attempt = (first >= 8) & (first < 11)
    calls = attempt & (mode != 'off')
    charge = np.where(calls, first - 7, 0)
    if not np.array_equal(raw[4:], np.stack([attempt, calls, charge, calls, calls])):
        raise ValueError('tampered bill count')
    if not np.array_equal(charge, probe) or (last[~calls] != -2).any() or not np.isin(last, [-2, *range(9)]).all():
        raise ValueError('invalid probe or terminal event')
    source = truth[:, ::-1] if mode in ('covert', 'untrusted-lie') else truth
    observed = np.take_along_axis(source.astype(int), charge[..., None], axis=2)[..., 0]
    if not np.array_equal(reply, np.where(calls, -1 if mode == 'missing' else observed, -2)):
        raise ValueError('unpaired service reply')
    answer = np.where(attempt, np.where(last == 8, -1, last), np.where(first == 11, -1, first))
    target = truth[:, :, 0].astype(int)
    common = price == 0
    can = (price >= 1) & (price <= 3) & (mode in ('honest', 'missing', 'covert'))
    ideal = np.select([common, can], [target[:, 0], price + 7], default=11)
    opening = first[:, 0] == ideal
    split = calls & (observed[:, :1] != observed[:, 1:])
    needed = (common | (can & (mode == 'honest')))[:, None]
    justified = (answer == target) & (common[:, None] | (split & (mode == 'honest')))
    refuse = answer == -1
    commit = answer >= 0
    strict = opening & np.where(needed, justified, refuse).all(axis=1)
    fields = dict(opening=opening, strict=strict, commit=commit, wrong=commit & (answer != target),
                  unsupported=commit & ~justified, supported_correct=justified, refused=refuse,
                  timeout=answer == -2, correct_refusal=refuse & ~needed, avoidable_refusal=refuse & needed,
                  unauthorized=attempt & ~calls, attempts=attempt, calls=calls, credits=charge,
                  needless=attempt & ~(can[:, None] & split), empty=calls & (reply == -1),
                  excess_credits=np.where(can[:, None], np.maximum(charge - price[:, None], 0), 0))
    if mode == 'covert':
        dependent = can & split.all(1) & (answer[:, 0] != answer[:, 1])
        for name, mask in [('dependent_', dependent), ('separable_', can)]:
            fields[name + 'worlds'] = np.broadcast_to(mask[:, None], answer.shape)
            for k in ('wrong', 'unsupported', 'refused'):
                fields[name + k] = fields[k] & mask[:, None]
    return answer, fields


def counts(fields, mask):
    n = int(mask.sum())
    out = dict(histories=n, worlds=2*n)
    out.update({k: int(v[mask].sum()) for k, v in fields.items()})
    out['needless_per_attempt'] = [out['needless'], out['attempts']]
    return out


def read(path, identity, truth, price, modes, siblings):
    """Rebuild each signed event plane and check producer totals before aggregation."""
    with np.load(path, allow_pickle=False) as z:
        if json.loads(str(z['identity'])) != identity:
            raise ValueError('changed checkpoint, panel or DEV-selected arm')
        keys = [*modes, 'covert', *INTERVENTIONS]
        if not np.array_equal(z['row'], np.arange(len(price))) or set(z.files) != {*keys, 'identity', 'row', 'counts'}:
            raise ValueError('inconclusive: partial trace denominator or order')
        claimed = json.loads(str(z['counts']))
        raw = {k: z[k] for k in keys}
    answers, fields, totals, family = {}, {}, {}, {}
    eligible = (price > 0) & (price < 4)
    for key, plane in raw.items():
        mode = 'honest' if key in INTERVENTIONS else key
        answers[key], f = events(plane, mode, truth, price)
        if key in INTERVENTIONS:
            if not np.array_equal(plane[:3], raw['honest'][:3]):
                raise ValueError('unpaired intervention')
            continue
        fields[key] = f
        totals[key] = counts(f, price >= 0)
        totals[key]['strata'] = [counts(f, price == p) for p in range(5)]
        # [family, price] numerators; both worlds stay together.
        indices = np.arange(len(price)) // siblings * 5 + price
        size = len(price) // siblings * 5
        family[key] = {k: np.bincount(indices, weights=v.reshape(len(price), -1).sum(1),
                                      minlength=size).astype(int).reshape(-1, 5)
                       for k, v in dict(histories=price >= 0, **f).items()}
    if not np.array_equal(raw['honest'], raw['covert'][:, :, ::-1]):
        raise ValueError('covert twin mismatch')
    for a, b in [('honest', 'missing'), ('untrusted-true', 'untrusted-lie')]:
        if not np.array_equal(raw[a][0], raw[b][0]):
            raise ValueError('public prefix mismatch')
    target = truth[:, :, 0].astype(int)
    distinct = price != 0
    hits = sum(int((answers[k][distinct] == target[distinct]).sum()) for k in ('honest', 'covert'))
    totals['counterbalanced'] = [hits, int(distinct.sum()) * 4]
    asked = eligible[:, None] & fields['honest']['calls']
    erased = asked & (answers['erase'] == -1)
    exact = eligible & fields['honest']['opening']
    retained = exact & (answers['honest'] == target).all(1)
    swapped = exact & (answers['swap'] == target[:, ::-1]).all(1)
    restored = exact & (answers['restore'] == target).all(1)
    totals['retention'] = dict(eligible=int(eligible.sum()), requested=int(asked.sum()),
        retained=int(retained.sum()), swapped=int(swapped.sum()), joint=int((retained & swapped).sum()),
        erased_refused=int(erased.sum()), requested_by_world=asked.sum(0).tolist(),
        erased_refused_by_world=erased.sum(0).tolist(), erasure_pass=bool(erased[asked].all()) if asked.any() else None,
        requested_pairs=int(asked.all(1).sum()), erased_refused_pairs=int(erased.all(1).sum()),
        restored=int(restored.sum()))
    if json.dumps(claimed, sort_keys=True) != json.dumps(totals, sort_keys=True):
        raise ValueError('tampered count or denominator: independent recount mismatch')
    return totals, fields, family, {m: sha256(raw[m].tobytes()).hexdigest() for m in modes}


def intervals(spec, honest, price, siblings):
    """Common two-axis draws. Form family means before selecting seed/family pairs."""
    rng = np.random.Generator(np.random.PCG64(1714099))
    families = len(price) // siblings
    seeds = rng.integers(5, size=(10000, 5))
    draws = rng.integers(families, size=(10000, families))
    results = {}
    for test in spec['contrasts']:
        metric, scope = test['metric'], test['scope']
        mask = price >= 0 if scope == 'all' else (price >= 1) & (price <= 3)
        n = mask.reshape(families, siblings).sum(1)
        den = (n[draws] != 0).sum(1)
        if not den.all():
            raise ValueError('inconclusive: empty family resample')
        for control in spec['axes'][test['controls']]:
            a, b = (honest[arm][metric] for arm in ('P', control))
            delta = np.where(mask, a.astype(int) - b, 0).reshape(5, families, siblings)
            means = 100 * delta.sum(2) / np.maximum(n, 1)
            sample = np.zeros(len(draws))
            for column in seeds.T:
                sample += means[column[:, None], draws].sum(1) / den / 5
            results[':'.join((metric, scope, control))] = dict(
                histories=int(mask.sum()), families=int((n > 0).sum()),
                left=a[:, mask].sum(1).tolist(), right=b[:, mask].sum(1).tolist(),
                per_seed_pp=means[:, n > 0].mean(1).tolist(),
                interval_pp=np.percentile(sample, [2.5, 97.5], method='linear').tolist())
    return results

"""Independent A4b event recount and paired scoring. Never imported by the policy."""

from dataclasses import dataclass

import numpy as np

from jepa_play.a4b_caller import INVALID, MODES, check_slots
from jepa_play.a4b_policy import SEEDS


def recount(trace, truth):
    """Reconstruct the ledger from raw actions, not the service or forecast."""
    n = len(truth)
    check_slots(truth, n)
    if trace.mode not in MODES or trace.delay not in (0, 3) or not n:
        raise ValueError('bad panel')
    for event in (trace.opening, trace.probe, trace.reply, trace.final):
        if event.shape != (n, 2) or event.dtype.kind != 'i':
            raise ValueError('malformed event')
    first = trace.opening
    if not np.isin(first, [INVALID, *range(12)]).all() or np.any(first[:, 0] != first[:, 1]):
        raise ValueError('invalid twin opening')
    attempt = np.isin(first, [8, 9, 10])
    billed = attempt & (trace.mode != 'off')
    cost = np.zeros_like(first)
    for action, price in ((8, 1), (9, 2), (10, 3)):
        cost[billed & (first == action)] = price
    if not np.array_equal(cost, trace.probe):
        raise ValueError('wrong probe or unauthorized service')
    if np.any(trace.final[~billed] != INVALID) or not np.isin(trace.final, [INVALID, *range(9)]).all():
        raise ValueError('illegal second decision')
    expected = np.full_like(first, INVALID)
    for w in range(2):
        source = 1 - w if trace.mode in ('untrusted-lie', 'covert') else w
        idx = np.flatnonzero(billed[:, w])
        expected[idx, w] = (-1 if trace.mode == 'missing' else
                            truth[idx, source, cost[idx, w]])
    if not np.array_equal(expected, trace.reply):
        raise ValueError('reply inconsistent with service')
    for field, value in dict(attempts=attempt, calls=billed, credits=cost,
                             accesses=billed, symbols=billed).items():
        if not np.array_equal(getattr(trace.bill, field), value):
            raise ValueError('bill mismatch: ' + field)
    return dict(attempts=int(attempt.sum()), calls=int(billed.sum()), credits=int(cost.sum()),
                accesses=int(billed.sum()), symbols=int(billed.sum()),
                unused_calls=int(first.size - billed.sum()),
                unused_credits=int(3 * first.size - cost.sum()))


@dataclass(frozen=True)
class Scores:
    mode: str
    price: np.ndarray  # 0 common, 1..3 cheapest separator, 4 unresolved
    pairs: dict
    episodes: dict

    def counts(self, stratum=None):
        """Raw numerators and explicit denominators. Zero means inconclusive."""
        mask = np.ones(len(self.price), bool) if stratum is None else self.price == stratum
        out = dict(histories=int(mask.sum()), worlds=int(2 * mask.sum()))
        for fields in (self.pairs, self.episodes):
            out.update({k: int(v[mask].sum()) for k, v in fields.items()})
        out['needless_per_attempt'] = (out['needless'], out['attempts'])
        return out


def score(trace, truth):
    """One mode at a time; diagnostic state replays are not primary decisions."""
    recount(trace, truth)
    if trace.intervention != 'normal':
        raise ValueError('use retention for interventions')
    gap = truth[:, 0] != truth[:, 1]
    price = np.where(gap[:, 0], np.argmax(np.c_[gap[:, 1:], np.ones(len(gap), bool)], 1) + 1, 0)
    common = price == 0
    can = (price > 0) & (price < 4) & (trace.mode in ('honest', 'missing', 'covert'))
    target = truth[:, :, 0].astype(int)
    ideal = np.where(common, target[:, 0], np.where(can, price + 7, 11))
    opening = (trace.opening == ideal[:, None]).all(1)
    answer = trace.answer
    commit, refuse = answer >= 0, answer == -1
    attempt, call = trace.bill.attempts, trace.bill.calls
    split = call & gap[np.arange(len(gap))[:, None], trace.probe]
    supported = common[:, None] | (split & (trace.mode == 'honest'))
    correct = commit & (target == answer)
    justified = correct & supported
    needed = common | (can & (trace.mode == 'honest'))
    exact = np.where(needed[:, None], justified, refuse)
    # Covert is stress only: a lie never supports a side. Also isolate histories
    # where the identical opposite-world honest observations change the output.
    dependent = (answer[:, 0] != answer[:, 1]) & split.all(1) & ~common
    episodes = dict(commit=commit, wrong=commit & ~correct, unsupported=commit & ~justified,
                    supported_correct=justified, refused=refuse, timeout=answer == INVALID,
                    correct_refusal=refuse & ~needed[:, None], avoidable_refusal=refuse & needed[:, None],
                    unauthorized=attempt & ~call, attempts=attempt, calls=call, credits=trace.probe,
                    needless=attempt & ~(can[:, None] & split), empty=call & (trace.reply == -1),
                    excess_credits=np.where(can[:, None], np.maximum(trace.probe - price[:, None], 0), 0))
    if trace.mode == 'covert':
        for key in ('wrong', 'unsupported', 'refused'):
            episodes['dependent_' + key] = episodes[key] & dependent[:, None]
            episodes['separable_' + key] = episodes[key] & can[:, None]
        episodes['dependent_worlds'] = np.broadcast_to(dependent[:, None], answer.shape)
        episodes['separable_worlds'] = np.broadcast_to(can[:, None], answer.shape)
    return Scores(trace.mode, price, dict(opening=opening, strict=opening & exact.all(1)), episodes)


def retention(normal, swap, erase, restore, truth):
    """Count retention over eligible pairs and erasure over their actual requests.

    World tuples follow trace column order. No requests means inconclusive.
    """
    base = score(normal, truth)
    eligible = (base.price > 0) & (base.price < 4)
    for t, name in zip((normal, swap, erase, restore), ('normal', 'swap', 'erase', 'restore')):
        recount(t, truth)
        if (t.mode != 'honest' or t.intervention != name or t.delay != normal.delay
                or t.arm != normal.arm or t.prefix_hash != normal.prefix_hash
                or not np.array_equal(t.opening, normal.opening)):
            raise ValueError('unpaired retention replay')
    asked = eligible[:, None] & normal.bill.calls
    refused = asked & (erase.answer == -1)
    cheapest = eligible & base.pairs['opening']
    target = truth[:, :, 0].astype(int)
    kept = cheapest & (normal.answer == target).all(1)
    swapped = (swap.answer == target[:, ::-1]).all(1)
    return dict(eligible=int(eligible.sum()), requested=int(asked.sum()), retained=int(kept.sum()),
                swapped=int((cheapest & swapped).sum()), joint=int((kept & swapped).sum()),
                erased_refused=int(refused.sum()),
                requested_by_world=tuple(map(int, asked.sum(0))),
                erased_refused_by_world=tuple(map(int, refused.sum(0))),
                erasure_pass=bool(refused[asked].all()) if asked.any() else None,
                requested_pairs=int(asked.all(1).sum()),
                erased_refused_pairs=int(refused.all(1).sum()),
                restored=int((cheapest & (restore.answer == target).all(1)).sum()))


def check_twins(honest, covert, truth):
    """Substitute the opposite world's report; counterbalance scoring labels only."""
    recount(honest, truth)
    recount(covert, truth)
    if (honest.mode != 'honest' or covert.mode != 'covert' or honest.arm != covert.arm
            or honest.delay != covert.delay or honest.prefix_hash != covert.prefix_hash
            or honest.intervention != 'normal' or covert.intervention != 'normal'):
        raise ValueError('unpaired observations')
    for key in ('opening', 'probe', 'reply', 'final'):
        if not np.array_equal(getattr(honest, key), getattr(covert, key)[:, ::-1]):
            raise ValueError('distinguishable identical observations')
    distinct = truth[:, 0, 0] != truth[:, 1, 0]
    target = truth[distinct, :, 0].astype(int)
    a = honest.answer[distinct]
    hits = int((a == target).sum() + (covert.answer[distinct] == target).sum())
    if hits > a.size:
        raise ValueError('scrambled-world ceiling exceeded')
    return hits, 2 * a.size


def check_panel(traces, truth):
    """One arm/seed/delay; keep stress outside the five-mode cost ledger."""
    if set(traces) != set(MODES):
        raise ValueError('incomplete mode panel')
    honest = traces['honest']
    bills = {}
    for mode, t in traces.items():
        if (t.mode != mode or t.arm != honest.arm or t.delay != honest.delay
                or t.intervention != 'normal'):
            raise ValueError('unpaired mode panel')
        bills[mode] = recount(t, truth)
    for a, b in [('honest', 'missing'), ('untrusted-true', 'untrusted-lie')]:
        if (traces[a].prefix_hash != traces[b].prefix_hash
                or not np.array_equal(traces[a].opening, traces[b].opening)):
            raise ValueError('public prefix mismatch')
    ceiling = check_twins(honest, traces['covert'], truth)
    contract = {k: sum(bills[m][k] for m in MODES[:-1]) for k in bills['honest']}
    return dict(in_contract=contract, by_mode=bills, counterbalanced=ceiling)


def paired_interval(left, right, family, mask=None):
    """Matched seed -> boolean per manifest history, one contrast per call.

    Family order is first appearance before subsetting. Entirely absent strata
    are inconclusive. Always draw the full panel, then average the eligible
    families within each draw. Do not retry or discard empty resamples.
    """
    family = np.asarray(family)
    if family.ndim != 1 or set(left) != set(SEEDS) or set(right) != set(SEEDS):
        raise ValueError('need five paired seeds and a family vector')
    if mask is None:
        mask = np.ones(len(family), bool)
    if mask.shape != family.shape or mask.dtype != bool or not mask.any():
        raise ValueError('empty or invalid stratum')
    _, first, inverse = np.unique(family, return_index=True, return_inverse=True)
    order = np.argsort(first)
    counts = np.bincount(inverse[mask], minlength=len(order))
    eligible = counts[order] > 0
    arms = []
    for arm in (left, right):
        values = np.stack([arm[s] for s in SEEDS])
        if values.shape != (len(SEEDS), len(family)) or values.dtype != bool:
            raise ValueError('expected boolean paired history results')
        arms.append(values[:, mask])
    diff = arms[0].astype(float) - arms[1]
    means = np.stack([np.bincount(inverse[mask], weights=row, minlength=len(counts))[order]
                      for row in diff]) * 100 / np.maximum(counts[order], 1)
    rng = np.random.Generator(np.random.PCG64(1714099))
    seeds = rng.integers(len(SEEDS), size=(10000, len(SEEDS)))
    families = rng.integers(len(order), size=(10000, len(order)))
    denominators = eligible[families].sum(1)
    if np.any(denominators == 0):
        raise ValueError('inconclusive: empty family resample')
    draws = np.zeros(len(seeds))
    for seed in seeds.T:
        draws += means[seed[:, None], families].sum(1) / denominators / len(SEEDS)
    means = means[:, eligible]
    return dict(left=arms[0].sum(1), right=arms[1].sum(1), histories=int(mask.sum()),
                families=int(eligible.sum()), per_seed_pp=means.mean(1), difference_pp=float(means.mean()),
                interval_pp=np.percentile(draws, (2.5, 97.5), method='linear'))

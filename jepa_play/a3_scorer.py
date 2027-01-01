"""A3E | A3 | build | Can a broken forecast fail?

One sealed length at a time, A3W family order. Host only; no environment
execution. Pure table operations also accept small synthetic test panels.
"""

from collections import defaultdict
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
import re
from statistics import mean, stdev

import numpy as np

from . import a3_models as models
from .a3_worlds import predictor_inputs

ROOT = Path(__file__).resolve().parents[1]
PLAN = 'notes/results/a3-predictive-plan.md'


def protocol():
    data = (ROOT / PLAN).read_bytes()
    if sha256(data).hexdigest() != '3a7e3367c87d6f0229628728c94ca9c98c82d10fae6d82dc27f3aa9201c71670':
        raise ValueError('A3P freeze changed')
    text = data.decode()

    def number(prefix):
        return float(re.search(prefix + r'(\d+(?:\.\d+)?(?:e−\d+)?)', text)[1].replace('−', '-'))

    seeds = tuple(map(int, re.search(r'initialization seeds ([\d,]+)', text)[1].split(',')))
    if seeds != models.SEEDS:
        raise ValueError('seed mismatch')
    lengths = {}
    counts = set()
    for world in ('graph', 'register'):
        match = re.search(rf'Held {world}: lengths (\d+) and (\d+), (\d+)', text)
        lengths[world] = (int(match[1]), int(match[2]))
        counts.add(int(match[3]))
    families, = counts
    return dict(tie=number('Ties within '), floor=number('require J ≥'),
                delta=number('mean paired advantage ≥'), critical=number('mean ± '),
                seeds=seeds, rank=number('rank ≥'), effective=number('effective rank ≥'),
                variance=number('mean variance ≥'), spread=number('spread ≥'),
                families=families, lengths=lengths)


RULE = protocol()
LENGTHS = RULE['lengths']
MODES = ('reverse', 'scramble', 'mean')


def identity(obj):
    """I1 readiness.identity convention."""
    return sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def layout(panel):
    """Canonical case axis. IDs reset within length; graph starts sorted."""
    length = panel[0]['length']
    result = []
    for i, f in enumerate(panel):
        cases = f['cases']
        xs = [c['starts'][0] for c in cases]
        if (f['length'] != length or f['id'] != i or not cases or xs != sorted(set(xs))):
            raise ValueError('mixed, incomplete or unordered families')
        for j, c in enumerate(cases):
            if len(c['ends']) != 2 or any(len(set(e)) != len(c['starts']) for e in c['ends']):
                raise ValueError('invalid versions or goals')
            result.append((f, j, c))
    return result


def predict(panel, state, arm):
    """[case,version,canonical candidate,coordinate]; only starts and words cross."""
    starts, words = [], []
    for f, _, c in layout(panel):
        for version in f['words']:
            starts.extend(c['starts'])
            words.extend(version if len(version) == 2 else version * len(c['starts']))
    inputs = predictor_inputs(starts, words)
    width = len(panel[0]['cases'][0]['starts'])
    if arm == 'C':
        book = np.eye(8, 32, dtype=np.float32)
        z = book[starts]
    else:
        z = np.asarray(models.rollout(state.online, inputs['start'], inputs['colors']))
        if not np.isfinite(z).all():
            raise ValueError('nonfinite trajectory')
        z = z[:, -1]
        book = np.asarray(models.goal_book(state.online, state.ema, arm))
    return z.reshape(-1, 2, width, 32), book


def intervene(panel, z, mode):
    if mode == 'reverse':
        return z[:, :, ::-1].copy()
    if mode == 'mean':
        return np.broadcast_to(z.mean(axis=2, keepdims=True), z.shape).copy()
    if mode != 'scramble' or len(panel) < 2:
        raise ValueError('need a distinct donor family')
    counts = [len(f['cases']) for f in panel]
    offsets = np.cumsum([0] + counts)
    # Recipient i takes donor i+1, wrapping within the length.
    return z[[offsets[d] + j % counts[d] for i, n in enumerate(counts)
              for d in [(i + 1) % len(panel)] for j in range(n)]]


def choose(scores):
    a = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError('nonfinite score')
    best = a.argmax(axis=-1)
    top = np.sort(a, axis=-1)
    return np.where(top[..., -1] - top[..., -2] > RULE['tie'], best, -1)


def queries(panel):
    for k, (f, j, case) in enumerate(layout(panel)):
        for v, ends in enumerate(case['ends']):
            for g in sorted(ends):
                for order, stride in enumerate((1, -1)):
                    key = (f['length'], f['id'], j, v, g, order)
                    yield key, k, stride, ends[::stride].index(g), case, f['edit']


def table(panel, z, book, arm):
    width = len(panel[0]['cases'][0]['starts'])
    if (z.shape != (len(layout(panel)), 2, width, 32) or book.shape != (8, 32)
            or not np.isfinite(z).all() or not np.isfinite(book).all()):
        raise ValueError('invalid predictions or book')
    scores = np.asarray(models.scores(z, book, arm))
    slots = [choose(scores), choose(scores[..., ::-1])]
    nearest = choose(-np.square(z[..., None, :] - book).sum(axis=-1))
    rows = []
    for key, k, stride, _, _, _ in queries(panel):
        _, _, _, v, g, order = key
        rows.append((key, scores[k, v, g, ::stride].tolist(), int(slots[order][k, v, g])))
    return dict(panel=identity(panel), rows=rows, nearest=nearest.tolist(),
                sha256=sha256(z.tobytes()).hexdigest())


def replay_file(panel, path, *, digest):
    """Held runners pass the independently retained table identity, not a sidecar."""
    return replay(panel, json.loads(Path(path).read_bytes()), digest=digest)


def replay(panel, saved, *, digest):
    """Independent scalar decision replay; JSON roundtrippable tables, no row weighting."""
    if saved['panel'] != identity(panel) or digest != identity(saved):
        raise ValueError('table or panel digest mismatch')
    rows = {tuple(key): (s, slot) for key, s, slot in saved['rows']}
    if len(rows) != len(saved['rows']):
        raise ValueError('duplicate rows')
    passed = [[True, True] for f in panel]
    stats = defaultdict(list)
    ties = 0
    for key, _, stride, truth, c, edit in queries(panel):
        if key not in rows:
            raise ValueError('missing row')
        s, slot = rows.pop(key)
        _, i, _, v, g, _ = key
        if len(s) != len(c['starts']) or not np.isfinite(s).all():
            raise ValueError('invalid scores')
        best, second = sorted(s, reverse=True)[:2]
        if slot != (s.index(best) if best - second > RULE['tie'] else -1):
            raise ValueError('decision replay mismatch')
        ties += slot == -1
        ok = slot == truth
        passed[i][v] &= ok
        other = c['ends'][1-v]
        change = 'new_or_removed' if g not in other else (
            'changed' if other.index(g) != c['ends'][v].index(g) else 'unchanged')
        for label in ('all', change, f'edit_{edit}', 'edited' if v else 'original'):
            stats[label].append(ok)
        if c['starts'][::stride][truth] != g:
            stats['noncopy'].append(ok)
    if rows:
        raise ValueError('extra rows')
    truth = np.asarray([c['ends'] for _, _, c in layout(panel)])
    nearest = saved['nearest']
    terminal = None
    if nearest is not None:
        ids = np.asarray(nearest)
        if ids.shape != truth.shape or ids.dtype.kind not in 'iu' or not ((ids >= -1) & (ids < 8)).all():
            raise ValueError('invalid terminal diagnostic')
        terminal = float((ids == truth).mean())
    return dict(panel=identity(panel), program=[a for a, _ in passed],
                revision=[a and b for a, b in passed], ties=ties, terminal=terminal,
                rates={k: dict(n=len(v), rate=mean(v)) for k, v in stats.items()})


def controls(panel, majority=None):
    graph = panel[0]['length'] in LENGTHS['graph']
    if graph and (majority is None or len(majority) != 8 or not set(majority) <= {0, 1}):
        raise ValueError('need sealed train majority')
    rules = {'slot': [], 'color': []} if graph else {'goal': []}
    for key, _, stride, _, c, _ in queries(panel):
        g = key[4]
        choices = (dict(slot=g % 2, color=[0, 1][::stride].index(majority[g])) if graph
                   else dict(goal=c['starts'][::stride].index(g)))
        for name, slot in choices.items():
            rules[name].append((key, [int(i == slot) for i in range(len(c['starts']))], slot))
    return {name: dict(panel=identity(panel), rows=rows, nearest=None) for name, rows in rules.items()}


def evaluate(panel, state, arm):
    """Return persistable tables. Re-score restored native inputs after each intervention."""
    z, book = predict(panel, state, arm)
    native = table(panel, z, book, arm)
    result = {arm: native}
    if arm in ('J', 'R'):
        for mode in MODES:
            altered = intervene(panel, z, mode)
            entry = table(panel, altered, book, arm)
            if mode == 'mean' and any(slot != -1 for _, _, slot in entry['rows']):
                raise ValueError('mean failed to tie')
            altered[...] = z
            restored = table(panel, altered, book, arm)
            if restored != native:
                raise ValueError('restoration mismatch')
            entry['restored'] = restored['sha256']
            result[f'{arm}_{mode}'] = entry
    return result


def contrast(diffs):
    if len(diffs) != len(RULE['seeds']) or not np.isfinite(diffs).all():
        raise ValueError('incomplete paired comparison')
    avg = mean(diffs)
    radius = RULE['critical'] * stdev(diffs) / sqrt(len(diffs))
    return dict(differences=diffs, mean=avg, lower=avg-radius, upper=avg+radius,
                passed=avg >= RULE['delta'] and avg-radius > 0)


def gate(world, reports):
    """reports[length][seed][name] = replay(...). Separate graph and transfer gates."""
    seeds = RULE['seeds']
    cues = ['slot', 'color'] if world == 'graph' else ['goal']
    rivals = ['R', 'S', 'D', 'C', *cues, *['J_' + m for m in MODES]]
    names = {'J', *rivals, *['R_' + m for m in MODES]}
    if set(reports) != set(LENGTHS[world]):
        raise ValueError('missing or extra length')
    ledger = {}
    tie = True
    for length, fits in reports.items():
        if set(fits) != set(seeds) or any(set(row) != names for row in fits.values()):
            raise ValueError('incomplete cells')
        if len({cell['panel'] for row in fits.values() for cell in row.values()}) != 1:
            raise ValueError('unpaired panels')
        for endpoint in ('program', 'revision'):
            rates = {}
            for name in sorted(names):
                flags = np.asarray([fits[s][name][endpoint] for s in seeds])
                if flags.shape != (len(seeds), RULE['families']) or flags.dtype.kind != 'b':
                    raise ValueError('incomplete families')
                rates[name] = flags.mean(axis=1).tolist()
            comparisons = {name: contrast([a-b for a, b in zip(rates['J'], rates[name])])
                           for name in rivals}
            raw = comparisons['R']
            tie &= raw['lower'] >= -RULE['delta'] and raw['upper'] <= RULE['delta']
            passed = min(rates['J']) >= RULE['floor'] and all(c['passed'] for c in comparisons.values())
            ledger[f'{length}/{endpoint}'] = dict(rates=rates, contrasts=comparisons, passed=passed)
    return dict(seeds=seeds, cells=ledger, raw_practical_tie=tie,
                passed=all(cell['passed'] for cell in ledger.values()))


def intersection(graph, register):
    worlds = {w: gate(w, reports) for w, reports in [('graph', graph), ('register', register)]}
    return dict(worlds=worlds, passed=all(r['passed'] for r in worlds.values()),
                raw_practical_tie=all(r['raw_practical_tie'] for r in worlds.values()))

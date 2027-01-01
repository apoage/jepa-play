"""JXGATE | A4b | build | Is joint replay bound before either held read?

Set JX_ADMISSION_SHA256 from the independent reviewed hand-back, never by
hashing the candidate at launch. Integrity is not launch authorization. JXH
owns the independent recount, interventions and cross-seed verdict.
"""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
import operator
import os
from pathlib import Path
import platform

import jax
import numpy as np
import optax

from jepa_play.readiness import identity, read, require
from tools.jx_lane import charge, check_budget

ROOT = Path(__file__).resolve().parents[1]
GATE = 'notes/results/jx-gates-v1.json'
ADMISSION = 'notes/results/jx-admission-v1.json'
CONFIG_LOCK = '6d76d754c95910e6ff5cd356d8d18d6f71dec1e01b20ec5675eefe54648eba80'
REVIEWS = {'JXMR', 'JXWR', 'JXER', 'JXER2', 'JXFR', 'JXFR2'}
FIT_FILES = ('experiments/jx_fit.py', 'tools/jx_fits.sh', 'tools/jx_lane.py', 'tests/test_jx_fit.py')
OPS = {'>=': operator.ge, '>': operator.gt, '<=': operator.le, '<': operator.lt, '==': operator.eq}


def checked(path, expected):
    require(path.is_file(), f'missing input: {path.name}')
    raw = path.read_bytes()
    require(expected and sha256(raw).hexdigest() == expected, f'unbound or changed input: {path.name}')
    return raw


def unique_fields(items):
    fields = dict(items)
    require(len(fields) == len(items), 'duplicate JSON key')
    return fields


def load_gate(*, pin=None, root=ROOT, main=None):
    main = Path(main or os.environ.get('JEPA_PLAY_MAIN', root))
    if pin is None:
        pin = os.environ.get('JX_ADMISSION_SHA256')
    admission = json.loads(checked(root / ADMISSION, pin), object_pairs_hook=unique_fields)
    gate = json.loads(checked(root / GATE, admission.get('gate_sha256')), object_pairs_hook=unique_fields)
    require(admission['version'] == 'jx-admission-v1' and
            gate['version'] == admission['gate_version'] == 'jx-gates-v1', 'gate version')
    require(set(admission['reviews']) == REVIEWS, 'named reviews')
    for name, sha in admission['reviews'].items():
        checked(main / 'orch/handbacks' / (name+'.md'), sha)
    checked(main / 'orch/handbacks/OR3-saturated-plan.md', gate['or3_sha256'])
    cfg = gate['config']
    require(identity(cfg) == admission['config_sha256'] and
            admission['fit'] == {k: cfg[k] for k in ('pairs', 'recipes', 'updates', 'adam', 'ema',
                'schedule', 'predictor_offsets', 'window', 'train', 'selection', 'precision', 'train_lengths')},
            'unbound fit configuration')
    required = {'jepa_play/jx_model.py', 'jepa_play/jx_gate.py', 'experiments/jx_run.py',
                'experiments/jx_data.py', 'notes/results/jx-joint-protocol.md', *FIT_FILES,
                *(f'tests/test_jx_{k}.py' for k in ('gate', 'run', 'model', 'adapter', 'truth', 'data'))}
    require(required <= gate['inputs'].keys(), 'unbound sources')
    for name, sha in gate['inputs'].items():
        checked(root / name, sha)
    owners = gate.get('accountability', {})
    floors = 'evaluated by jx_gate.train_floors'
    require(set(owners) == {floors, 'reported by JXH'} and
            set(owners[floors]) == {'rank', 'effective', 'variance', 'spread', 'train'}, 'criterion owner')
    assigned = owners[floors] + owners['reported by JXH']
    require(len(assigned) == len(gate['rules']) == len(admission['criteria']) == 73 and
            set(assigned) == set(gate['rules']) == set(admission['criteria']), 'missing criteria')
    for rule in gate['rules'].values():
        require(isinstance(rule.get('source'), str) and rule['source'].strip() and
                all(rule.get(k) for k in ('op', 'denominator', 'arms', 'strata', 'seeds'))
                and rule.get('threshold') is not None, 'incomplete criterion')
        if 'config_key' in rule:
            require(rule['threshold'] == cfg['gates'][rule['config_key']], 'threshold drift')
    return gate, admission


def admit(worlds):
    """File lock before cohort inspection. No held payload reads here."""
    gate, admission = load_gate()
    checked(worlds / 'manifest.json', gate['worlds_sha256'])
    return gate, admission


def passes(rule, value):
    return (type(value) in (float, int) and np.isfinite(value)
            and OPS[rule['op']](value, rule['threshold']))


def train_floors(rules, final, arm, panels):
    require(set(final['slices']) == {'goal', *map(str, range(12))}, 'geometry coverage')
    for row in final['slices'].values():
        for field in ('rank', 'effective', 'variance', 'spread'):
            require(passes(rules[field], row[field]), 'geometry: '+field)
    require(set(final['lengths']) == set(panels), 'train lengths')
    for length, metrics in final['lengths'].items():
        require(metrics['forks'] == panels[length]['predictor_rows'] and np.isfinite(metrics['loss'])
                and 0 <= metrics['accuracy'] <= 1, 'train denominator')
        if arm != 'S':
            require(passes(rules['train'], metrics['accuracy']), 'train accuracy')


def readiness(root, frozen, data, gate, admission):
    """Supplement JXE's sealed receipts/logs with JXF artifacts, not flags."""
    from experiments import jx_fit
    from jepa_play import jx_model

    cfg = gate['config']
    require(frozen['worlds'] == gate['worlds_sha256'] and frozen['config'] == cfg
            and frozen['sources'][GATE] == admission['gate_sha256'], 'stale gate binding')
    lock = identity(dict(manifest=frozen, fit_sources={p: gate['inputs'][p] for p in FIT_FILES},
                         python=platform.python_version(), numpy=np.__version__, jax=jax.__version__,
                         optax=optax.__version__))
    panels = {k.split('/')[1]: v for k, v in data['panels'].items() if k.startswith('train/')}
    strata = sum((Counter(p['strata']) for p in panels.values()), Counter())
    startup = charge(root / 'lock-cost.json')
    prior = startup + sum(charge(root / str(s) / 'complete.json') for s, _ in cfg['pairs'])
    total = prior + charge(root / 'seal-cost.json')
    require(total == read(root / 'seal-cost.json')['total_cpu'], 'seal charge')
    check_budget(total)
    for seed, partner in cfg['pairs']:
        initial = jx_model.initialize(seed)
        paired = set()
        check_budget(read(root / str(seed) / 'first100.json')['projected_matrix_cpu'])
        for recipe in cfg['recipes']:
            directory = root / f'{seed}-{partner}-{recipe}'
            candidate = read(directory / 'candidate.json')
            tree, _ = jx_fit.restore(directory, frozen, candidate, read(directory / 'review.json')['candidate_id'])
            info = read(directory / 'diagnostics.json')
            arm, _ = jx_model._arms(recipe)
            pred = info['predictor']
            require(info['lock'] == lock and info['shared_predictor'] == arm and
                    pred['initial'] == jx_fit.leaf_hash(initial['predictor']['online']) !=
                    jx_fit.leaf_hash(tree['predictor']['online']) and
                    info['policy']['initial'] == jx_fit.leaf_hash(initial['policy']), 'fit initialization/lock')
            paired.add(pred['paired_rows'])
            check_budget(startup + len(cfg['pairs']) * info['projected_seed_cpu'])
            contrast = info['contrast']
            require({k: v['histories'] for k, v in contrast.items()} == dict(strata) and
                    all(0 <= v['different'] <= v['histories'] for v in contrast.values()) and
                    any(v['different'] for v in contrast.values()), 'P/S contrast')
            train_floors(gate['rules'], pred['history'][str(cfg['updates'][0][0])], arm, panels)
        require(len(paired) == 1 and all(paired), 'predictor schedules')


class Inconclusive(ValueError):
    """Never turn an incomplete cell into a smaller successful sample."""


def trace_attempts(trace, cfg, arm, rows, panel_id):
    shape = (len(cfg['modes']), len(cfg['delays']), 2, len(rows), 4)
    if trace.shape != shape or trace.dtype.kind != 'i':
        raise Inconclusive(f'inconclusive: partial trace {panel_id}/{arm}')
    action, bill, reply, finish = np.moveaxis(trace, -1, 0)
    attempt = (action >= 8) & (action <= 10)
    modes = np.array(cfg['modes'])[:, None, None, None]
    served = attempt & (modes != 'off')
    # Off attempts are still unauthorized attempts. Timeouts still cost a slot.
    answered = served & (reply != -3)
    valid_reply = np.where(modes == 'missing', reply == -1, (reply >= 0) & (reply < 8))
    for field, valid in (
            ('action', (action >= 0) & (action <= 11)),
            ('bill', bill == np.where(served, action - 7, 0)),
            ('reply', np.where(served, (reply == -3) | valid_reply, reply == -2)),
            ('finish', np.where(answered, (finish >= 0) & (finish <= 8), finish == -2))):
        if not valid.all():
            m, d, w, h = np.unravel_index(valid.argmin(), valid.shape)
            raise Inconclusive(f'inconclusive: invalid {field} {panel_id}/{arm}/'
                               f'{cfg["modes"][m]}/{cfg["delays"][d]}/{w}/{h} stratum={rows[h]["stratum"]}')
    return attempt.sum(axis=(-1, -2)).tolist()


def denominators(cfg, task, length, recipe, rows, saved, panel_id=None):
    """Recount one saved JXE panel against the sealed truth, not score arrays."""
    try:
        return _recount(cfg, task, length, recipe, rows, saved, panel_id)
    except Inconclusive:
        raise
    except (KeyError, IndexError, TypeError, AttributeError, ValueError, OSError) as exc:
        raise Inconclusive(f'inconclusive: malformed panel {panel_id}: {exc}') from exc


def _recount(cfg, task, length, recipe, rows, saved, panel_id):
    if type(cfg['quota']) is not int or not 0 < cfg['quota'] <= 128:
        raise Inconclusive('inconclusive: invalid family count')
    keys = list(product(range(cfg['quota']), range(8), range(2), range(2)))
    arms = cfg['arms'] if recipe == cfg['recipes'][0] else cfg['arms'][:1]
    fields = list(saved)
    allowed = {'keys', 'display', 'program', 'revision', 'forecast_ns'}
    allowed.update(a+'_'+k for a in arms for k in ('trace', 'score', 'pairs', 'batch_ns', 'delivery_ns'))
    if (type(task) is not str or type(length) is not int or type(recipe) is not str
            or task not in cfg['tasks'] or length not in cfg['lengths'] or recipe not in cfg['recipes']
            or len(fields) != len(set(fields)) or set(fields) - allowed or saved['keys'].dtype.kind not in 'iu'
            or not np.array_equal(saved['keys'], keys) or len(rows) != len(keys)
            or {k for k in fields if k.endswith('_trace')} != {a+'_trace' for a in arms}):
        raise Inconclusive('inconclusive: partial or mismatched history/arm keys')
    for field, shape in (('display', (len(keys), 2, 4, 8)), ('program', (cfg['quota'], 2)),
                         ('revision', (cfg['quota'],))):
        if field not in saved or saved[field].shape != shape:
            raise Inconclusive('inconclusive: partial forecast '+field)
    strata = Counter()
    for row, key in zip(rows, keys, strict=True):
        if row['key'] != [task, length, *key] or any(type(i) is not int for i in row['key'][1:]):
            raise Inconclusive('inconclusive: invalid history ID')
        a, b = row['targets']
        sep = row['separators']
        if (any(type(i) is not int or not 0 <= i < 8 for i in (a, b))
                or any(type(i) is not int or i not in (1, 2, 3) for i in sep)
                or sorted(set(sep)) != sep):
            raise Inconclusive('inconclusive: invalid truth domain')
        group = 'common' if a == b else str(min(row['separators'], default='none'))
        if group != row['stratum']:
            raise Inconclusive('inconclusive: inconsistent truth')
        strata[group] += 1
    prices = list(map(str, cfg['prices']))
    if set(strata) != {'common', 'none', *prices}:
        raise Inconclusive('inconclusive: empty stratum')
    # Bind ordered axes, seed pairs, prices and quota independently of the caller.
    if identity(cfg) != CONFIG_LOCK:
        raise Inconclusive('inconclusive: invalid frozen replay configuration')
    if panel_id not in {f'{s}-{p}-{recipe}-{task}-{length}' for s, p in cfg['pairs']}:
        raise Inconclusive('inconclusive: invalid seed pair or panel ID')
    for field in fields:
        if field.endswith('_ns'):
            value = np.asarray(saved[field])
            shape = () if field == 'forecast_ns' else (len(cfg['modes']), len(cfg['delays']), 2)
            if value.shape != shape or value.dtype.kind not in 'iu' or (value < 0).any():
                raise Inconclusive('inconclusive: invalid count '+field)
    attempts = {}
    for arm in arms:
        attempts[arm] = trace_attempts(saved[arm+'_trace'], cfg, arm, rows, panel_id)
    return dict(families=cfg['quota'], histories=len(keys), worlds_per_cell=2*len(keys),
                strata=dict(strata), honest_separable=sum(strata[p] for p in prices),
                attempts_by_mode_delay=attempts)

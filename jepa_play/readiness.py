"""OR1 training adequacy, not a scientific gate. No evaluation split is opened here.

Manifest v1: kind, seeds, common (rate, steps, batch, chunk, thinking, dropout,
temperature, weight_decay, precision, goal_rule), sizes (new/reference -> preset,
width, depth, heads, state), fingerprints (string seed -> trainer fingerprint),
sources (repo-relative file -> SHA256), leakage: clean, fits (sibling directory
name -> seed, size, loss). Preset none is JSON null as in trainer summaries.
"""
import hashlib
import json
import math
import re
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAPS = {'ladder': 0.10, 'world': 0.40}
LANES = {'ladder': ('P-L',), 'world': ('P-W16', 'P-W64')}
P_TUPLES = frozenset({(.001, 160000), (.0003, 80000), (.0001, 80000),
                      (.0003, 160000), (.0001, 160000)})
REQUIRED_SOURCES = frozenset({'experiments/train_core_scale.py', 'jepa_play/core_scale.py',
                              'jepa_play/readiness.py', 'experiments/battery.py', 'experiments/world_battery.py'})
LOSSES = ('infonce', 'classes')
SHAPE = ('width', 'depth', 'heads', 'state')
RECIPE = ('rate', 'steps', 'thinking', 'dropout', 'temperature', 'weight_decay')
SUMMARY = ('batch', 'chunk', 'precision', 'goal_rule')


class Chunks(dict):
    duplicates = 0


class Gap(ValueError):
    def __init__(self, missing):
        self.missing = missing
        super().__init__(f'gap: {len(missing)} missing chunks, first at {missing[0]}')


def parse_chunk_log(text, chunk, steps=None):
    """One fit's log. Only the caller with a frozen budget can detect a short tail."""
    if type(chunk) is not int or chunk <= 0:
        raise ValueError('invalid chunk')
    means = Chunks()
    for line in text.splitlines():
        match = re.fullmatch(r'\s*step\s+(\d+)\s+loss\s+(\S+)(?:\s+\(.*\))?\s*', line)
        if not match:
            continue  # unrelated output or torn line
        end, loss = int(match[1]), float(match[2])
        if not math.isfinite(loss) or loss < 0:
            raise ValueError(f'non-finite or negative loss at {end}')
        if not end or end % chunk:
            raise ValueError(f'incomplete chunk at {end}')
        means.duplicates += int(end in means)
        means[end] = loss
    if not means or (steps is not None and (end != steps or max(means) != steps)):
        raise ValueError('non-final chunk log')
    missing = sorted(set(range(chunk, max(means) + 1, chunk)) - means.keys())
    if missing:
        raise Gap(missing)
    return means


def flat_windows(means, steps):
    """Chunks denote (previous end, end]. Split their weight at window boundaries."""
    if not means or max(means) != steps or min(means) <= 0:
        raise ValueError('non-final chunk log')
    chunk = min(means)
    if set(means) != set(range(chunk, steps + 1, chunk)):
        raise ValueError('gap or irregular chunks')
    if not all(math.isfinite(x) and x >= 0 for x in means.values()):
        raise ValueError('non-finite or negative loss')

    def window(a, b):
        # Percent-step units keep the intersection lengths integral.
        def weight(end):
            return max(0, min(b * steps, 100 * end) - max(a * steps, 100 * (end - chunk)))
        total = sum(weight(end) * Decimal(str(value)) for end, value in means.items() if weight(end))
        return float(total / ((b - a) * steps))

    return {'tail': [window(i, i + 5) for i in (85, 90, 95)],
            '70-80': window(70, 80), '90-100': window(90, 100)}


def cap(final_mean, kind, loss):
    if kind not in CAPS or loss not in LOSSES:
        raise ValueError('unknown corpus or loss')
    return loss == 'classes' or final_mean <= CAPS[kind]


def flat(means, steps, kind, loss):
    windows = flat_windows(means, steps)
    # Compare in decimal: an inclusive 0.005 boundary must not depend on float subtraction.
    tail = [Decimal(str(x)) for x in windows['tail']]
    early, final = (Decimal(str(windows[key])) for key in ('70-80', '90-100'))
    spread, drift = max(tail) - min(tail), abs(early - final)
    reasons = []
    for name, value, limit in [('range', spread, max(Decimal('0.005'), Decimal('0.03') * sum(tail) / 3)),
                               ('drift', drift, max(Decimal('0.02'), Decimal('0.10') * early))]:
        if value > limit:
            reasons.append(f'{name} {value:g} > {limit:g}')
    if not cap(windows['90-100'], kind, loss):
        reasons.append(f'InfoNCE cap: {final:g} > {CAPS[kind]}')
    return dict(range=float(spread), drift=float(drift), eligible=not reasons, reasons=reasons, windows=windows)


def _trace(trace, rate, steps, kind, lane):
    require(trace.get('chunk', 200) == 200, 'wrong chunk')
    require(('log' in trace) != ('means' in trace), 'expected one trace')
    if 'verdict' in trace:
        c = trace['config']
        preset = 's16m' if lane == 'P-W16' else 's64m'
        if (trace['kind'] != kind or trace['gaps'] or trace['final_step'] != steps or c['chunk'] != 200 or
                (c['rate'], c['steps'], c['loss'], c['preset'], c['seed']) !=
                (rate, steps, 'infonce', preset, 0 if kind == 'ladder' else 101)):
            raise ValueError('invalid P receipt')
    if 'log' in trace:
        means = parse_chunk_log(Path(trace['log']).read_text(), trace.get('chunk', 200), steps)
    else:
        means = {int(k): float(v) for k, v in trace['means'].items()}
        require(min(means) == 200 and len(means) == len(trace['means']), 'wrong chunk or duplicate step')
    result = flat(means, steps, kind, 'infonce')
    if 'verdict' in trace:
        # A complete fit can fail flatness/cap, but not any other receipt check.
        require(trace['verdict'] == ('pass' if result['eligible'] else 'fail') and
                all(trace[key] == value for key, value in result.items()), 'invalid P receipt verdict')
    return result['windows']['90-100'] if result['eligible'] else None


def _select_corpus(traces, kind):
    lanes = LANES[kind]
    scores = {}
    try:
        for lane in lanes:
            scores[lane] = {}
            for (rate, steps), trace in traces[lane]:
                require(type(steps) is int and (rate, steps) in P_TUPLES and (rate, steps) not in scores[lane],
                        'duplicate or unknown P tuple')
                scores[lane][rate, steps] = _trace(trace, rate, steps, kind, lane)
            require(scores[lane].keys() == P_TUPLES, 'missing P tuple')
    except ERRORS as e:
        return dict(verdict='incomplete', choice=None, reason=f'{lane}: {e}')
    candidates = []
    for rate, steps in P_TUPLES:
        values = [scores[lane][rate, steps] for lane in lanes]
        if None not in values:
            candidates.append((steps, max(values), rate))
    if not candidates:
        return dict(verdict='complete', choice=None, reason='no cohort: no eligible common tuple')
    steps, worst, rate = min(candidates)
    return dict(verdict='complete', choice=[rate, steps], worst=worst, reason=None)


def select(traces, corpus=None):
    """Decide independently from each requested corpus's lanes of (tuple, trace) pairs."""
    return {kind: _select_corpus(traces, kind) for kind in (LANES if corpus is None else (corpus,))}


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def identity(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _facts(directory, manifest, kind):
    name = directory.name
    require(manifest['version'] == 1 and manifest['kind'] == kind and kind in CAPS, 'manifest version/kind')
    require(manifest['leakage'] == 'clean', 'leakage not clean')
    require(isinstance(manifest['sources'], dict) and REQUIRED_SOURCES <= manifest['sources'].keys(),
            'incomplete frozen sources')
    for path, expected in manifest['sources'].items():
        require((ROOT / path).resolve().is_relative_to(ROOT), f'not a repository source: {path}')
        require(digest(ROOT / path) == expected, f'source hash mismatch: {path}')
    fit = manifest['fits'][name]
    seed, loss = fit['seed'], fit['loss']
    require(seed in manifest['seeds'] and loss in LOSSES, 'seed or loss')
    shape, recipe = manifest['sizes'][fit['size']], manifest['common']
    fp = manifest['fingerprints'][str(seed)]
    require(set(fp) == {'train.npz', 'meta.json', 'vocab.json', 'answers.json'}, 'train fingerprint')
    summary = read(directory / 'config.json')
    data, cfg = summary['data'], summary['config']
    require(data['splits_read'] == ['train'] and data['eval_splits_opened'] == 0, 'leakage: not train only')
    require(data['fingerprint'] == fp and data['meta']['seed'] == seed, 'corpus fingerprint or seed')
    require(data['train_rows'] == data['meta']['splits']['train'] > 0, 'train rows')
    require(recipe['precision'] in ('bf16', 'fp32') and recipe['thinking'] == 4, 'precision or K')
    expected = {key: recipe[key] for key in SUMMARY}
    expected.update(seed=seed, loss=loss, preset=shape['preset'])
    model = {key: recipe[key] for key in RECIPE}
    model.update({key: shape[key] for key in SHAPE})
    model.update(arm=loss, bf16=recipe['precision'] == 'bf16')
    for actual, frozen in ((summary, expected), (cfg, model)):
        for key, value in frozen.items():
            require(actual[key] == value, f'{key} mismatch')
    steps = recipe['steps']
    require(summary['finished'] is True and summary['steps_done'] == summary['steps_planned'] == steps,
            'non-final summary')
    checkpoint = directory / f'ckpt_{steps:08d}.npz'
    side = read(checkpoint.with_suffix('.json'))
    for key, value in dict(step=steps, seed=seed, batch=recipe['batch'], config=cfg, fingerprint=fp).items():
        require(side[key] == value, f'sidecar {key} mismatch')
    require(math.isfinite(side['loss']), 'non-finite sidecar loss')
    return dict(fit=name, kind=kind, manifest=identity(manifest), sources=dict(manifest['sources']), final_step=steps,
                config={**cfg, **expected, 'fingerprint': fp}, train_rows=data['train_rows'],
                terminal_loss=side['loss'], checkpoint=checkpoint.name), checkpoint


ERRORS = (ValueError, KeyError, TypeError, OSError, AttributeError, OverflowError)


def check_fit(fit_dir, log_text, manifest, corpus_kind):
    directory = Path(fit_dir)
    result = dict(fit=directory.name, verdict='fail', reasons=[], windows={}, final_step=None,
                  config={}, duplicates=0, gaps=[])
    try:
        facts, checkpoint = _facts(directory, manifest, corpus_kind)
        result.update(facts)
        cfg = facts['config']
        means = parse_chunk_log(log_text, cfg['chunk'], cfg['steps'])
        result.update(duplicates=means.duplicates, means={str(k): v for k, v in means.items()}, chunk=cfg['chunk'])
        result.update(flat(means, cfg['steps'], corpus_kind, cfg['loss']))
        require(means[cfg['steps']] == float(f"{facts['terminal_loss']:.4f}"), 'final log/sidecar loss mismatch')
        result['checkpoint_sha256'] = digest(checkpoint)
    except Gap as e:
        result['gaps'] = e.missing
        result['reasons'].append(str(e))
    except ERRORS as e:
        result['reasons'].append(str(e))
    result['eligible'] = not result['reasons']
    result['verdict'] = 'fail' if result['reasons'] else 'pass'
    return result


def verified_receipt(directory, manifest, kind):
    receipt = read(directory / 'receipt.json')
    require(receipt['verdict'] == 'pass' and not receipt['reasons'], f"receipt failed: {receipt.get('reasons')}")
    facts, checkpoint = _facts(directory, manifest, kind)
    for key, value in facts.items():
        require(receipt[key] == value, f'receipt {key} mismatch')
    require(receipt['checkpoint_sha256'] == digest(checkpoint), 'checkpoint hash mismatch')
    cfg = facts['config']
    means = {int(k): v for k, v in receipt['means'].items()}
    require(not receipt['gaps'] and receipt['duplicates'] >= 0 and min(means) == cfg['chunk'] == receipt['chunk'],
            'incomplete chunk evidence')
    require(means[cfg['steps']] == float(f"{facts['terminal_loss']:.4f}"), 'final loss mismatch')
    result = flat(means, cfg['steps'], kind, cfg['loss'])
    require(result['eligible'] and all(receipt[k] == v for k, v in result.items()), 'flat receipt mismatch')
    return receipt


def train_pass(report, kind, rows):
    def counts(cell):
        n, right = cell['rows'], cell['correct']
        require(type(n) is int and type(right) is int and 0 <= right <= n and n > 0, 'invalid counts')
        require(cell['top1'] == right / n, 'inconsistent top-1')
        return n, right

    total = counts(report['overall'])
    require(total[0] == rows, 'partial train check')
    for key in ('level', 'label', 'ask', 'picture'):
        cells = [counts(c) for c in report[key].values()]
        require(tuple(map(sum, zip(*cells))) == total, f'incomplete {key} breakdown')
    if kind == 'ladder':
        require(set(report['level']) == {'1', '2', '3'}, 'missing ladder level')
        return all(10 * c['correct'] >= 9 * c['rows'] for c in report['level'].values())
    return 10 * total[1] >= 9 * rows


def preflight(path, kind, ckpt, corpus, seeds, arm, k, required_seeds, sizes, comparisons=()):
    """Check every arm and seed, including siblings not scored by this invocation."""
    from experiments.train_core_scale import fingerprint

    name = ckpt
    try:
        manifest = read(Path(path))
        require(k == 4 and list(seeds) == manifest['seeds'] == required_seeds, 'K or seed cohort mismatch')
        for size, shape in sizes.items():
            require(all(manifest['sizes'][size][key] == shape[key] for key in SHAPE), f'{size} shape mismatch')
        fits = manifest['fits']
        expected = {(s, size, loss) for s in seeds for size in sizes for loss in LOSSES}
        found = {(f['seed'], f['size'], f['loss']) for f in fits.values()}
        require(expected == found and len(fits) == len(found), 'incomplete or duplicate cohort')
        root = Path(ckpt.format(s=seeds[0])).parent.parent
        selected = set()
        for seed in seeds:
            target = Path(ckpt.format(s=seed))
            name = target.parent.name
            fit = fits[name]
            require(fit['seed'] == seed and target == root / name / f"ckpt_{manifest['common']['steps']:08d}.npz",
                    'not the frozen final checkpoint')
            require(arm is None or arm == fit['loss'], 'wrong arm')
            selected.add((fit['size'], fit['loss']))
            require(len(selected) == 1, 'mixed battery arms')
            require(fingerprint(corpus.format(s=seed)) == manifest['fingerprints'][str(seed)], 'wrong corpus')
        checkpoints = {}
        for name in fits:
            require(Path(name).name == name and name not in ('', '..'), 'invalid fit directory')
            directory = root / name
            receipt = verified_receipt(directory, manifest, kind)
            checkpoints[name] = receipt['checkpoint_sha256']
            report = read(directory / 'train_check.json')
            require(report['verdict'] == 'pass' and report['receipt'] == identity(receipt) and
                    report['config'] == receipt['config'] and report['splits'] == ['train'] and report['k'] == 4 and
                    train_pass(report, kind, receipt['train_rows']), 'failed or mismatched train check')
        size, loss = selected.pop()
        binding = dict(manifest=identity(manifest), sources=manifest['sources'], checkpoint_sha256=checkpoints,
                       size=size, loss=loss)
        for role, expected_loss, battery in comparisons:
            require((size, loss) == ('new', 'infonce'), 'comparison requires new infonce')
            require(isinstance(battery, dict) and battery.get('arm') == expected_loss and
                    battery.get('readiness') == dict(binding, size=role, loss=expected_loss),
                    f'unbound or stale comparison: {role} {expected_loss}')
        return binding
    except ERRORS as e:
        raise ValueError(f'{name}: readiness refused: {e}') from e


def verified_a3_receipt(directory, manifest, expected_id, facts):
    """A3 uses exact per-update logs and train geometry, not OR1's loss windows.

    facts are independently rebuilt by the A3 guard, never from receipt fields.
    """
    receipt = read(directory / 'receipt.json')
    require(identity(receipt) == expected_id, 'unsealed receipt')
    expected = dict(kind='a3', fit=directory.name, manifest=identity(manifest),
                    sources=manifest['sources'], checkpoint_sha256=digest(directory / 'final.npz'),
                    verdict='pass', reasons=[], **facts)
    require(identity(receipt) == identity(expected), 'failed or stale A3 receipt')
    return receipt


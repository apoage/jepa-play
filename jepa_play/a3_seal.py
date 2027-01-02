"""A3E held door. Freeze before fit; A3F supplies a separate sealed cohort.

The trusted input is the reviewed frozen manifest plus the lead's A3F receipt,
not a digest inferred from a user-selected checkpoint. No panel reads at freeze.
"""

from hashlib import sha256
import json
from pathlib import Path
import re
import time

import jax
import numpy as np

from . import a3_admission, a3_models as models, readiness
from .a3_panels import CONFIG
from .a3_scorer import LENGTHS, PLAN, ROOT, RULE, identity, layout, protocol
from .readiness import require

TRAINER = 'experiments/a3_fit.py'  # A3F must land before the real freeze

SOURCES = (PLAN, 'uv.lock', 'jepa_play/a3_models.py', 'jepa_play/a3_scorer.py',
           'jepa_play/a3_seal.py', 'jepa_play/expression.py', 'jepa_play/expression_live.py',
           'experiments/a3_replay.py', 'experiments/a3_score.py', 'tests/test_a3_score.py',
           'tests/test_a3_models.py', 'tests/test_a3_scorer.py', 'jepa_play/readiness.py',
           'tests/test_readiness.py', 'experiments/a3_audit.py', 'experiments/a3_cohort.py',
           'tools/a3_fits.sh', 'tests/test_a3_fit.py', 'pyproject.toml',
           'jepa_play/__init__.py', 'jepa_play/a3_admission.py')


def freeze(worlds):
    """Pass A3W manifest object; write result beside its split JSON files."""
    protocol()
    if (worlds['schema'] != 'a3-worlds-v1' or worlds['config'] != CONFIG
            or worlds['config']['families'] != RULE['families']
            or any(worlds['config']['lengths'][w] != list(ls) for w, ls in LENGTHS.items())
            or set(worlds['worlds']) != {'train', *LENGTHS}):
        raise ValueError('world protocol mismatch')
    expected = {PLAN, 'uv.lock', 'jepa_play/a3_panels.py', 'jepa_play/a3_worlds.py',
                'jepa_play/a3_register.py', 'tests/test_a3_worlds.py', 'tests/test_a3_register.py'}
    if set(worlds['sources']) != expected:
        raise ValueError('world source inventory')
    for path, digest in worlds['sources'].items():
        if sha256((ROOT / path).read_bytes()).hexdigest() != digest:
            raise ValueError('world source mismatch')
    sources = {p: readiness.digest(ROOT / p) for p in (*SOURCES, TRAINER)}
    pin = 'jepa_play/a3_admission.py'
    sources[pin] = sha256(_prefit_admission((ROOT / pin).read_bytes())).hexdigest()
    return dict(worlds=worlds, sources=sources, seeds=list(models.SEEDS), arms=list(models.ARMS),
                steps=models.STEPS, batch=models.BATCH)


def _check_report(key, r, panel):
    arm = r['arm']
    require(key == f"{arm}{r['seed']}" and r['history']['0']['update_norm'] == 0, 'wrong fit')
    for step in (0, models.STEPS // 2, models.STEPS):
        h = r['history'][str(step)]
        if h['finite'] is not True or not np.isfinite(h['update_norm']):
            raise ValueError(f'nonfinite fit {key}')
        for i in ('goal', *map(str, range(12))):
            cell = h['slices'][i]
            meets = all(cell[k] >= RULE[k] for k in ('rank', 'effective', 'variance', 'spread'))
            if step == models.STEPS and (not meets or cell['passed'] is not True):
                raise ValueError(f'collapsed {key}/{i}')
        for length in models.LENGTHS:
            m = h['lengths'][str(length)]
            if (m['forks'] != len(panel[length].x) or not np.isfinite(m['loss']) or not 0 <= m['accuracy'] <= 1
                    or (step == models.STEPS and arm != 'S' and m['accuracy'] < RULE['floor'])):
                raise ValueError(f'train choice {key}/{length}')
    require(h['failures'] == r['failures'] == [], f'failed fit {key}')


def train_panel(directory, worlds):
    data = (directory / 'train.json').read_bytes()
    require(sha256(data).hexdigest() == worlds['worlds']['train']['sha256'], 'train digest')
    rows = json.loads(data)
    panel = {}
    for n in models.LENGTHS:
        group = [f for f in rows if f['length'] == n]
        count = worlds['report']['counts']['train'][str(n)]['accepted']
        require([f['id'] for f in group] == list(range(count)), 'train coverage')
        panel[n] = models.Batch(
            np.eye(8, dtype=np.float32)[[f['cases'][0]['starts'][0] for f in group]],
            np.asarray([f['words'][0] for f in group], np.int32),
            np.asarray([f['prefixes'] for f in group], np.int32))
    require(sum(len(b.x) for b in panel.values()) == len(rows), 'extra train rows')
    models.validate(panel)
    return panel


def batch_id(batch):
    return sha256(b''.join(a.tobytes() for a in batch)).hexdigest()


def online_id(state):
    return sha256(b''.join(np.asarray(a).tobytes() for a in jax.tree.leaves(state.online))).hexdigest()


def replay_projection(first, sample, measured):
    """Cold replay sample: charge all exit/observer overhead to compile/startup."""
    require(sample['schema'] == 'a3-replay-sample-v1'
            and sample['updates'] == first['updates'] == min(100, models.STEPS)
            and sample['warmup_updates'] == first['warmup_updates']
            and sample['first100'] == identity(first)
            and measured['schema'] == 'a3-process-exit-v1' and measured['exit_code'] == 0
            and measured['cores'] == first['cores']
            and measured['process_start'] < measured['process_exit']
            and measured['wall_seconds'] == measured['process_exit']-measured['process_start']
            and measured['charged_cpu_seconds'] == measured['child_cpu_seconds'] + measured['observer_cpu_seconds']
            and measured['observer_cpu_seconds'] >= 0
            and 0 < sample['warmup_cpu_seconds']
            and 0 < sample['steady_cpu_seconds']
            and sample['warmup_cpu_seconds'] + sample['steady_cpu_seconds'] <= sample['process_cpu_seconds']
            <= measured['child_cpu_seconds'] <= measured['charged_cpu_seconds'] <= measured['cap_cpu_seconds'] == 360,
            'invalid independent replay measurement')
    cpu = measured['charged_cpu_seconds']
    return cpu, cpu-sample['steady_cpu_seconds'], sample['steady_cpu_seconds'] / (
        sample['updates']-sample['warmup_updates'])


def release_facts(directory):
    """Independently recompute, bind and enforce every pre-fan projection term."""
    gate = readiness.read(directory / 'release-gate.json')
    key = gate['sentinel']
    require(key in {f'{a}{s}' for a in models.ARMS for s in models.SEEDS}, 'release sentinel')
    fit = directory / key
    first = readiness.read(fit / 'first100.json')
    sample = readiness.read(fit / 'replay-sample.json')
    measured = readiness.read(fit / 'replay-process-exit.json')
    setup = readiness.read(directory / 'panel-audit.json')
    cpu, compile_cpu, per_update = replay_projection(first, sample, measured)
    warmup = first['warmup_updates']
    require(warmup == first['updates'] // 2 and warmup > 0
            and first['cpu_seconds_0_50'] >= 0 and first['cpu_seconds_50_100'] > 0
            and abs(first['cpu_seconds_0_50'] + first['cpu_seconds_50_100'] - first['cpu_seconds']) < 1e-8
            and first['audit_cpu_seconds'] == 0.
            and 0 < first['process_start'] <= first['trainer_import'] <= first['measured_at']
            and first['wall_seconds'] > 0
            and 0 <= first['measured_at']-first['process_start']-first['wall_seconds'] < .1
            and first['measured_at'] <= measured['process_start'], 'changed sentinel CPU evidence')
    trainer = first['cpu_seconds_0_50'] + 2 * first['cpu_seconds_50_100'] * (
        models.STEPS-first['warmup_updates']) / (first['updates']-first['warmup_updates'])
    replay = compile_cpu + 2 * per_update * models.STEPS
    audit = gate['audit_cpu_seconds']
    projected = trainer + replay + audit
    pin_budget = 20 * audit
    total = setup['setup_cpu_seconds'] + setup['prior_cpu_seconds'] + 20 * projected + cpu + pin_budget
    expected = dict(schema='a3-release-gate-v2', sentinel=key, first100=identity(first),
                    replay_sample=identity(sample), replay_exit=identity(measured), panel_audit=identity(setup),
                    projected_trainer_cpu_seconds=trainer, replay_cpu_seconds=cpu,
                    replay_compile_startup_cpu_seconds=compile_cpu, replay_per_update_cpu_seconds=per_update,
                    projected_replay_cpu_seconds=replay, sample_overhead_cpu_seconds=cpu,
                    pin_budget_cpu_seconds=pin_budget, projected_fit_cpu_seconds=projected,
                    sentinel_projected_cpu_seconds=projected+cpu, audit_cpu_seconds=audit,
                    projected_total_cpu_seconds=total, fit_cap_cpu_seconds=360, cohort_cap_cpu_seconds=7200,
                    requested_ceiling_cpu_seconds=10800, verdict='pass')
    require(gate == expected and first['projected_trainer_cpu_seconds'] == trainer
            and 0 <= audit < 360 and projected+cpu <= 360 and total <= 7200
            and setup['setup_cpu_seconds'] >= 0 and setup['prior_cpu_seconds'] >= 0
            and sample['arm'] + str(sample['seed']) == key
            and sample['checkpoint'] == readiness.digest(fit / 'partial.npz')
            and sample['partial_report'] == readiness.digest(fit / 'partial-report.json')
            and sample['updates_sha256'] == readiness.digest(fit / 'partial-updates.jsonl')
            and (fit / 'partial-updates.jsonl').read_bytes() ==
            b''.join((fit / 'updates.jsonl').read_bytes().splitlines(keepends=True)[:first['updates']]),
            'changed release projection or replay binding')
    return {str(p): readiness.digest(directory / p) for p in
            ('release-gate.json', f'{key}/replay-sample.json', f'{key}/replay-process-exit.json',
             f'{key}/partial.npz', f'{key}/partial-report.json', f'{key}/partial-updates.jsonl')}


def monitor_facts(directory):
    """Bind independent process observation and measured budget into admission."""
    observation = readiness.read(directory / 'observation.json')
    cost = readiness.read(directory / 'cost.json')
    first = readiness.read(directory / 'first100.json')
    audit_cost = readiness.read(directory / 'audit-cost.json')
    require(observation['schema'] == 'a3-observation-v1' and observation['exit_code'] == 0
            and observation['trace'] == readiness.digest(directory / 'opens.trace')
            and observation['updates'] == readiness.digest(directory / 'updates.jsonl'), 'changed observation')
    clock = readiness.read(directory / 'launch-clock.json')
    require(observation['launch_clock'] == readiness.digest(directory / 'launch-clock.json')
            and observation['process_start'] == clock['process_start'] == first['process_start']
            and observation['cores'] == clock['cores'] == first['cores']
            and 0 < first['process_start'] <= first['trainer_import'] <= first['measured_at']
            and cost['process_start'] == first['process_start']
            and cost['trainer_import'] == first['trainer_import'], 'changed process-start evidence')
    warmup = first['warmup_updates']
    require(first['updates'] == min(100, models.STEPS) and warmup == first['updates'] // 2
            and warmup > 0 and first['cpu_seconds_50_100'] > 0
            and first['cpu_seconds_0_50'] >= 0 and first['audit_cpu_seconds'] == 0.
            and abs(first['cpu_seconds_0_50'] + first['cpu_seconds_50_100'] - first['cpu_seconds']) < 1e-8
            and first['projected_trainer_cpu_seconds'] == first['cpu_seconds_0_50'] +
            2 * first['cpu_seconds_50_100'] * (models.STEPS-warmup) / (first['updates']-warmup),
            'changed steady-state CPU projection')
    require(audit_cost['observation'] == identity(observation) and audit_cost['first100'] == identity(first)
            and audit_cost['cost'] == identity(cost) and cost['first100'] == first
            and audit_cost['trainer_cpu_seconds'] >= cost['cpu_seconds']
            and audit_cost['trainer_cpu_seconds'] >= observation['child_cpu_seconds'] >= 0
            and audit_cost['cpu_seconds'] == audit_cost['process_cpu_seconds'] >= 0
            and audit_cost['cpu_seconds'] + audit_cost['trainer_cpu_seconds'] <= cost['cap_cpu_seconds'] == 360
            and first['projected_trainer_cpu_seconds'] <= 360, 'changed cost or over cap')
    require(not (directory / 'failure.json').exists() and not (directory / 'audit-failure.json').exists(),
            'preserved failure')
    paths = ['observation.json', 'launch-clock.json', 'opens.trace', 'first100.json', 'cost.json', 'audit-cost.json',
             '../precommit.json', '../panel-audit.json']
    release = {}
    if (directory.parent / 'release-gate.json').exists():
        release = {'../' + p: h for p, h in release_facts(directory.parent).items()}
    if (directory / 'process-exit.json').exists():
        measured = readiness.read(directory / 'process-exit.json')
        require(measured['schema'] == 'a3-process-exit-v1' and measured['exit_code'] == 0
                and measured['process_start'] < measured['process_exit']
                and measured['process_start'] <= first['process_start']
                and measured['cores'] == first['cores']
                and measured['wall_seconds'] == measured['process_exit']-measured['process_start']
                and measured['charged_cpu_seconds'] == measured['child_cpu_seconds'] + measured['observer_cpu_seconds']
                and measured['child_cpu_seconds'] >= observation['child_cpu_seconds']
                and measured['child_cpu_seconds'] >= audit_cost['trainer_cpu_seconds'] + audit_cost['cpu_seconds'] +
                observation.get('replay_sample_cpu_seconds', 0.)
                and measured['observer_cpu_seconds'] >= 0
                and measured['charged_cpu_seconds'] <= measured['cap_cpu_seconds'] == 360,
                'full process cost or exit')
        require(bool(release), 'missing release projection')
        paths.append('process-exit.json')
    return {**{p: readiness.digest(directory / p) for p in paths}, **release}


def fit_facts(directory, manifest, panel, arm, seed, state, *, monitor=True):
    """Rebuild receipt evidence from trainer output and a separate read audit."""
    report = readiness.read(directory / 'report.json')
    _check_report(directory.name, report, panel)
    audit = readiness.read(directory / 'audit.json')
    expected = dict(manifest=identity(manifest), arm=arm, seed=seed, sources=manifest['sources'],
                    reads={'train.json': manifest['worlds']['worlds']['train']['sha256']},
                    inputs=['start', 'colors'], checkpoint_sha256=readiness.digest(directory / 'final.npz'))
    require(identity(audit) == identity(expected), 'isolation or fit provenance')
    raw = (directory / 'updates.jsonl').read_bytes()
    lines = raw.splitlines()
    require(len(lines) == models.STEPS, 'wrong actual update count')
    counts = {str(n): 0 for n in models.LENGTHS}
    changes = {str(n): np.zeros((2, n), np.int64) for n in models.LENGTHS}
    initial = previous = online_id(models.init(seed))
    for step, (line, (batch, changed)) in enumerate(zip(lines, models.batches(panel, seed, arm), strict=True), 1):
        row = json.loads(line)
        require(type(row['count']) is int and row['count'] == step and row['finite'] is True
                and row['batch'] == batch_id(batch) and row['before'] == previous
                and re.fullmatch('[0-9a-f]{64}', row['after']) and row['after'] != previous
                and np.isfinite([row['loss'], row['norm']]).all() and row['norm'] > 0,
                f'invalid update {directory.name}/{step}')
        previous = row['after']
        key = str(batch.actions.shape[-1])
        counts[key] += len(batch.x)
        changes[key] += changed
        if step in (models.STEPS // 2, models.STEPS):
            h = report['history'][str(step)]
            require((h['update_norm'], h['last_batch_loss_before_update']) == (row['norm'], row['loss']),
                    'update/report mismatch')
    require(previous == online_id(state) != initial and int(state.opt[0].count) == step,
            'unchanged or unrelated fit')
    require(all(counts.values()) and counts == report['forks'] and report['changed_fractions'] ==
            {k: (v / counts[k]).tolist() for k, v in changes.items()}, 'sampler mismatch')
    measured = models.diagnostics(state, panel, arm)
    require(not measured['failures'] and all(h[k] == v for k, v in measured.items()),
            f'final train replay failed {directory.name}: {measured["failures"]}')
    return dict(report=identity(report), audit=identity(audit), updates=sha256(raw).hexdigest(),
                final_step=step, online=previous, monitor=monitor_facts(directory) if monitor else {})


def _prefit_admission(data):
    # The trainer's open inventory must include the exact unpinned module.
    # Only the lead's post-fit literal may differ when rechecking that inventory.
    return re.sub(rb'''(?m)^COHORT_ID = (['"])[0-9a-f]{64}\1$''', b'COHORT_ID = None', data)


def verify_cohort(directory, manifest, *, states=None):
    require(identity(manifest) == identity(freeze(manifest['worlds'])), 'stale freeze')
    cohort = readiness.read(directory / 'cohort.json')
    require(identity(cohort) == a3_admission.COHORT_ID, 'untrusted cohort')
    mid = identity(manifest)
    keys = {f'{a}{s}': (a, s) for a in models.ARMS for s in models.SEEDS}
    require(set(cohort) == {'manifest_id', 'fits'} and cohort['manifest_id'] == mid
            and cohort['fits'].keys() == keys.keys(), 'missing or stale readiness')
    panel = train_panel(directory, manifest['worlds'])
    hashes = {}
    for key, (arm, seed) in keys.items():
        fit = directory / key
        require((fit / 'process-exit.json').is_file(), 'missing full process exit cost')
        archive = fit / 'final.npz'
        receipt = readiness.read(fit / 'receipt.json')
        require(identity(receipt) == cohort['fits'][key], 'unsealed receipt')
        hashes[key] = receipt['checkpoint_sha256']
        state = models.load_checkpoint(archive, arm, seed, mid, hashes[key])
        facts = fit_facts(fit, manifest, panel, arm, seed, state)
        receipt = readiness.verified_a3_receipt(fit, manifest, cohort['fits'][key], facts)
        require(receipt['checkpoint_sha256'] == hashes[key], 'changed checkpoint')
        if states is not None:
            states[key] = state
    require(len(set(hashes.values())) == len(keys), 'reused checkpoint')
    return hashes


def _commitment(manifest, hashes, created_ns):
    body = dict(manifest=identity(manifest), cohort=a3_admission.COHORT_ID,
                gate=PLAN, gate_sha256=manifest['sources'][PLAN], created_ns=created_ns,
                checkpoints=hashes, worlds=list(LENGTHS), lengths=LENGTHS)
    return dict(body, digest=identity(body))


def _commit(directory, manifest, hashes):
    """Reserve both panels once after scorer admission."""
    output = directory / 'held'
    try:
        output.mkdir(mode=0o700)
    except FileExistsError:
        raise ValueError('held already opened') from None
    commitment = _commitment(manifest, hashes, time.time_ns())
    with (output / 'commitment.json').open('x') as file:
        json.dump(commitment, file, sort_keys=True)
    return commitment


def _reveal(directory, manifest, hashes, *, issued=None, progress=None):
    """Consume the joint commitment before the first byte, even on failure."""
    output = directory / 'held'
    path = output / 'commitment.json'
    require(path.is_file(), 'missing held commitment')
    commitment = readiness.read(path)
    created = commitment['created_ns']
    expected = _commitment(manifest, hashes, created)
    require(type(created) is int and created > 0 and identity(commitment) == identity(expected)
            and (issued is None or issued == expected), 'changed held commitment')
    try:
        with (output / 'reveal.json').open('x') as file:
            json.dump(dict(commitment=commitment['digest']), file)
    except FileExistsError:
        raise ValueError('held already opened') from None
    panels = {}
    for w in LENGTHS:
        if progress:
            progress(w)
        panels[w] = _read_world(directory, manifest['worlds'], w)
    return panels


def authorize_score(directory):
    """Consume one joint opening per staged cohort, even on a later failure."""
    manifest = readiness.read(directory / 'freeze.json')
    states = {}
    hashes = verify_cohort(directory, manifest, states=states)
    commitment = _commit(directory, manifest, hashes)
    output = directory / 'held'
    panels = _reveal(directory, manifest, hashes, issued=commitment)
    return output, commitment, states, panels, manifest['worlds']['report']['cues']['majority']


def authorize(path, checkpoint, arm, seed, requested, progress=None):
    """Replay may consume an outstanding joint commitment, never issue one."""
    path = Path(path)
    require(path.name == 'freeze.json', 'wrong manifest')
    manifest = readiness.read(path)
    require(requested and set(requested) <= LENGTHS.keys(), 'unknown panel')
    if progress:
        progress('cohort')
    states = {}
    hashes = verify_cohort(path.parent, manifest, states=states)
    if progress:
        progress('checkpoint')
    require(Path(checkpoint) == path.parent / f'{arm}{seed}' / 'final.npz', 'wrong checkpoint')
    key = f'{arm}{seed}'
    state, digest = states[key], hashes[key]
    panels = _reveal(path.parent, manifest, hashes, progress=progress)
    return state, digest, {w: panels[w] for w in requested}


def _read_world(directory, worlds, world):
    data = (Path(directory) / (world + '.json')).read_bytes()
    if sha256(data).hexdigest() != worlds['worlds'][world]['sha256']:
        raise ValueError('panel digest mismatch')
    families = json.loads(data)
    expected = [(n, i) for n in LENGTHS[world] for i in range(RULE['families'])]
    if [(f['length'], f['id']) for f in families] != expected:
        raise ValueError('incomplete panel')
    panels = {n: [f for f in families if f['length'] == n] for n in LENGTHS[world]}
    for panel in panels.values():
        layout(panel)
    return panels

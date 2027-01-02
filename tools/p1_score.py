"""G9 P1-SCORE: frozen train-log decisions, not checkpoint or battery admission.

Pass one or more returned out/ trees (A, then A+B). Include <fit>.log or
unmodified default task logs alongside fit-configs/<fit>.json. Also accepts
production_stage's <sentinel>/config.json and <sentinel>.log for a later
four-arm flatness audit. No evaluation data or checkpoint is loaded.
"""
import argparse
from dataclasses import asdict
from datetime import date
import hashlib
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jepa_play import core_scale, readiness as R
from tools import production_stage as stage, ro02_p_plan as p

# OR1-director-plan.md:31,54,56; notes/results/p-diagnostic-plan.md:7,9,13,15.
# R.parse_chunk_log, R.flat and R.select own ALL window, cap and ranking rules.
COMMON = dict(batch=128, chunk=200, precision='bf16', thinking=4, dropout=.1,
              temperature=.1, weight_decay=.05)
LANES = {'P-L': 'pl', 'P-W16': 'pw16', 'P-W64': 'pw64'}
TUPLES = [(float(rate), steps) for rate, steps in p.TUPLES]
NODES = {'ladder': 'L0', 'world': 'W0'}  # OR4-midnight-plan.md:45,47,53


def name_for(lane, index):
    return p.fit_name(LANES[lane], index)


def one(paths, description):
    R.require(len(paths) == 1, f'{description}: expected one, found {len(paths)}')
    return paths[0]


def logs(roots):
    """Only split the frozen serial queues, never infer identities by loss."""
    found = {}
    for root in roots:
        for path in root.rglob('*.log'):
            found.setdefault(path.stem, []).append(path)
    for tasks in p.QUEUES.values():
        for task, _, queue in tasks:
            if task not in found:
                continue
            names = [p.fit_name(*fit) for fit in queue]
            try:
                text = one(found[task], task).read_text()
                # Trainer:255,282; a resumption continues after a saved step.
                parts = re.split(r'(?m)(?=^step 200 loss )', text)
                R.require(len(parts) == len(queue) + 1 and not re.search(
                    r'(?m)^step |^resumed from |NaN or infinity in the loss', parts[0]),
                    'ambiguous task boundaries')
                for name, part in zip(names, parts[1:], strict=True):
                    found.setdefault(name, []).append(part)
            except R.ERRORS as exc:
                for name in names:
                    found.setdefault(name, []).append(ValueError(f'{task}: {exc}'))
    return found


def curve(text, name, resumed, steps, kind, loss):
    # OR1:56; experiments/train_core_scale.py:255,277-282. A rewind needs
    # an actual resume marker; never stitch a short rerun onto a previous fit.
    chunk = COMMON['chunk']
    previous, last_resume = 0, None
    for line in text.splitlines():
        line = line.strip()
        R.require('NaN or infinity in the loss' not in line, 'non-finite trainer loss')
        if line.startswith('resumed from '):
            match = re.fullmatch(r'resumed from (.+) at step (\d+)', line)
            R.require(match and Path(match[1]).parent.name == name, 'wrong resume identity')
            last_resume = int(match[2])
            R.require(0 < last_resume <= previous < steps and last_resume % chunk == 0,
                      'invalid resume step')
            previous = last_resume
        elif line.startswith('step '):
            match = re.fullmatch(r'step\s+(\d+)\s+loss\s+\S+(?:\s+\(.*\))?', line)
            R.require(match and int(match[1]) == previous + chunk, f'gap or restart after {previous}')
            previous += chunk
    R.require(last_resume == resumed, 'resume summary mismatch')
    means = R.parse_chunk_log(text, chunk, steps)
    return dict(**R.flat(means, steps, kind, loss), duplicates=means.duplicates,
                means=means, gaps=[], final_step=steps, chunk=chunk)


def fit(roots, files, name, kind, pair, shape, loss='infonce', goal=p.GOAL_RULE):
    rate, steps = pair
    seed = stage.cohort(kind)[0][0]
    configs = [path for root in roots for path in root.rglob(
        f'fit-configs/{name}.json' if goal == p.GOAL_RULE else f'{name}/config.json')]
    path = one(configs, 'config')
    summary = stage.load(path)
    data = summary['data']
    fp = data['fingerprint']
    # ro02_p_plan.py:19-23,68-72; production_stage.py:99; trainer:312.
    corpus = p.LANES['pl' if kind == 'ladder' else 'pw64'][1]
    if kind == 'ladder' and goal != p.GOAL_RULE:
        corpus = 'extras/' + corpus
    R.require(data['corpus'] == corpus and summary['compute'] == {'core': 'bf16', 'losses': 'fp32'},
              'wrong corpus or compute')
    R.require(set(fp) == set(stage.FILES) and all(re.fullmatch('[a-f0-9]{64}', h)
              for h in fp.values()), 'invalid fingerprint')
    R.require(data['splits_read'] == ['train'] and data['eval_splits_opened'] == 0 and
              data['meta']['seed'] == seed and data['train_rows'] == data['meta']['splits']['train'] > 0,
              'train-only corpus/seed mismatch')
    expected = dict(seed=seed, preset=shape['preset'], loss=loss, goal_rule=goal,
                    **{k: COMMON[k] for k in ('batch', 'chunk', 'precision')})
    for key, value in expected.items():
        R.require(summary[key] == value, f'{key} mismatch')
    R.require(summary['finished'] is True and summary['steps_done'] == summary['steps_planned'] == steps
              and summary['checkpoints'][-1:] == [f'ckpt_{steps:08d}.npz'], 'non-final summary')
    # Match trainer build_config:123-135, including default slots and preset shape.
    dim = data['meta']['dim']
    cfg = asdict(core_scale.Config(**{k: shape[k] for k in R.SHAPE}, arm=loss, dim=dim,
                 outputs=data['answers'] if loss == 'classes' else dim, rate=rate, steps=steps,
                 bf16=True, **{k: COMMON[k] for k in R.RECIPE if k in COMMON}))
    R.require(summary['config'] == cfg, 'model config mismatch')
    source = one(files.get(name, []), 'log')
    if isinstance(source, ValueError):
        raise source
    text = source.read_text() if isinstance(source, Path) else source
    result = curve(text, name, summary['resumed_from_step'], steps, kind, loss)
    return dict(**result, fit=name, kind=kind, config=dict(**cfg, **expected, fingerprint=fp),
                log_sha256=hashlib.sha256(text.encode()).hexdigest(), config_sha256=R.digest(path),
                verdict='pass' if result['eligible'] else 'fail')


def rejected(reason):
    return dict(eligible=False, reasons=[str(reason)], verdict='invalid', windows=None,
                range=None, drift=None, final_tenth=None)


def audit_sentinels(roots, files, kind, choice, fingerprint):
    # OR1:16,45,58; OR3:127. These follow selection, never fill a P cell.
    node = NODES[kind]
    seeds, sizes = stage.cohort(kind)
    arms = {}
    gate = stage.gate(node, stage.NOTES / f'production-{node.lower()}-template.md')
    goal = f'G9 {node} production v1; train only; final K4; gate.md sha256 {hashlib.sha256(gate).hexdigest()}'
    for size, shape in sizes.items():
        for loss in R.LOSSES:
            name = f'{node}-{size}-{loss}-s{seeds[0]}'
            try:
                trace = fit(roots, files, name, kind, choice, shape, loss, goal)
                R.require(trace['config']['fingerprint'] == fingerprint, 'sentinel fingerprint mismatch')
                trace.pop('means')
                trace['final_tenth'] = trace['windows']['90-100']
                arms[name] = trace
            except R.ERRORS as exc:
                arms[name] = rejected(exc)
    return dict(arms=arms, all_flat=all(a['eligible'] for a in arms.values()))


def score(roots):
    p.verify_freeze()
    R.require(set(TUPLES) == R.P_TUPLES, 'P tuple drift')
    files = logs(roots)
    traces, fits, details = {}, {}, {}
    for kind, lanes in R.LANES.items():
        missing, fingerprints = [], set()
        for lane in lanes:
            traces[lane] = []
            preset = p.LANES[LANES[lane]][0]
            shape = dict(preset=preset, **core_scale.PRESETS[preset])
            for i, pair in enumerate(TUPLES):
                name = name_for(lane, i)
                try:
                    trace = fit(roots, files, name, kind, pair, shape)
                    fingerprints.add(R.identity(trace['config']['fingerprint']))
                    traces[lane].append([list(pair), trace])
                    fits[name] = {k: v for k, v in trace.items() if k not in ('means', 'config')}
                    fits[name]['final_tenth'] = trace['windows']['90-100']
                except R.ERRORS as exc:
                    missing.append(name)
                    fits[name] = rejected(exc)
        if len(fingerprints) > 1:
            for lane in lanes:
                for _, trace in traces[lane]:
                    missing.append(trace['fit'])
                    fits[trace['fit']].update(eligible=False, reasons=['inconsistent train fingerprint'],
                                              verdict='invalid')
                traces[lane] = []
        ranked = []
        for i, (rate, steps) in enumerate(TUPLES):
            cells = [fits[name_for(lane, i)] for lane in lanes]
            if all(c['eligible'] for c in cells):
                ranked.append(dict(rate=rate, steps=steps, worst=max(c['final_tenth'] for c in cells)))
        ranked.sort(key=lambda c: (c['steps'], c['worst'], c['rate']))
        decision = R.select(traces, kind)[kind]
        choice = decision['choice']
        block = None
        sentinels = None
        if choice:
            R.require(choice == [ranked[0]['rate'], ranked[0]['steps']], 'ranking drift')
            # core_scale.py:218; production_stage.py:152-156 supplies the distinct production goal.
            block = dict(**COMMON, rate=choice[0], steps=choice[1], warmup=choice[1] // 20)
            fp = traces[lanes[0]][0][1]['config']['fingerprint']
            sentinels = audit_sentinels(roots, files, kind, choice, fp)
        details[kind] = dict(missing_or_invalid=missing, ordered_eligible=ranked,
                             choice=choice or ('undecided' if missing else 'no cohort'),
                             node=NODES[kind], config=block, config_sha256=R.identity(block) if block else None,
                             sentinels=sentinels)
    return dict(**R.select(traces), fits=fits, P1L=details['ladder'], P1W=details['world'],
                plan_sha256=p.NOTE_SHA256, sources=p.SOURCE_HASHES), traces


def markdown(report):
    lines = ['# G9 P1 — training diagnostics only', '',
             'The harness fixed corpus, seed, rows, targets, K and schedule. No evaluation or promotion.',
             'Stage provenance, readable finals, review and train-only top-1 remain separate gates.', '']
    for key in ('P1L', 'P1W'):
        row = report[key]
        lines.append(f"- {key} → {row['node']}: {row['choice']}; missing/invalid: "
                     + (', '.join(row['missing_or_invalid']) or 'none'))
        if row['sentinels']:
            lines.append(f"  - Four fresh arms flat: {row['sentinels']['all_flat']}")
    lines += ['', '| Fit | Last three 5% means | Range | Drift | Final tenth | Result |',
              '|---|---|---|---|---|---|']
    for name, fit_row in report['fits'].items():
        tail = (fit_row['windows'] or {}).get('tail', '-')
        reason = '; '.join(fit_row['reasons']) or 'eligible'
        lines.append(f"| {name} | {tail} | {fit_row['range']} | {fit_row['drift']} | "
                     f"{fit_row['final_tenth']} | {reason} |")
    return '\n'.join(lines) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('roots', type=Path, nargs='+')
    parser.add_argument('--out', type=Path, default=stage.NOTES)
    parser.add_argument('--date', type=date.fromisoformat, default=date.today())
    args = parser.parse_args(argv)
    if not all(root.is_dir() for root in args.roots):
        parser.error('expected returned results directories')
    report, traces = score(args.roots)
    args.out.mkdir(parents=True, exist_ok=True)
    outputs = {args.out / f'p-traces-{args.date}.json': stage.encode(traces),
               args.out / f'p-decisions-{args.date}.md': markdown(report).encode(),
               args.out / f'p-decisions-{args.date}.json': stage.encode(report)}
    if any(path.exists() for path in outputs):
        parser.error('refusing to overwrite results; use a new --out directory')
    for path, data in outputs.items():
        with path.open('xb') as stream:
            stream.write(data)
        print(path)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

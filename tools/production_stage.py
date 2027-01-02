"""Prepare G9 sentinel QMUX extras locally. Never launch, score or choose a default tuple.

--dry-run emits deliberately disabled rows. For a reviewed freeze give --decision
(experiments.readiness select output), --traces (its inputs), --evidence (JSON
with kind, leakage='clean', fingerprints by seed as in readiness v1, review_sha256
and leakage_sha256 for the reviewed P provenance and cohort leakage reports),
--device, --deadline-s (whole dependency allowance), and a new --out directory.
L0 also needs --corpus pointing at seed0. Mix with default P call B only, or use
ro02_mux.py with an empty tasks.tsv. Review the exact bundle before opening gates.
"""
import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shlex
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jepa_play import readiness as R
from tools import ro02_mux as mux, ro02_p_plan as p

NOTES = p.NOTE.parent
# Pin the complete prose too: deleting a qualifier must fail just like a missing number.
FREEZE = {
    'L0': ('ladder', 'battery-plan.md',
           '5da7d9be234c1a0ce40acc4729e7d8234f7c3c0659b73eac58bf15a68a1fcd87',
           '6e7c4d9bcea353f60fc2efcfecf4ee8a59d954e29cd1e6e3eeedf9d4771d72a6'),
    'W0': ('world', 'world-plan.md',
           '1556355eb90ea18c36752c55b165dedfed370ef9abaa04979a43281bcda134bc',
           '81b4a82419cf610ed52ca432a0851814bba30ab42bebd2eb6c5b9b7208328f32'),
}
FILES = ('meta.json', 'vocab.json', 'answers.json', 'train.npz')
SOURCES = R.REQUIRED_SOURCES | {'experiments/readiness.py', 'experiments/train_check.py'}


def encode(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def load(path):
    return json.loads(path.read_bytes(), object_pairs_hook=mux.unique)


def gate(node, template):
    p.verify_freeze()
    _, plan, expected, parent = FREEZE[node]
    text, base = template.read_bytes(), (NOTES / plan).read_bytes()
    for data, sha in ((text, expected), (base, parent)):
        R.require(hashlib.sha256(data).hexdigest() == sha, 'frozen template or gate drift')
    return text + b'\n## Inherited ordered gate (budget superseded above)\n\n' + base


def cohort(kind):
    # Use the actual battery constants without loading JAX on the staging host.
    ladder = kind == 'ladder'
    source = 'battery' if ladder else 'world_battery'
    tree = ast.parse((p.ROOT / f'experiments/{source}.py').read_text())
    values = {t.id: stmt.value for stmt in tree.body if isinstance(stmt, ast.Assign)
              for t in stmt.targets if isinstance(t, ast.Name)}
    seeds = ast.literal_eval(values['SEEDS' if ladder else 'WORLD_SEEDS'])
    sizes = ({role: ast.literal_eval(values[key]) for role, key in
              [('new', 'GATE_SIZE'), ('reference', 'GATE_REFERENCE')]} if ladder
             else ast.literal_eval(values['WORLD_SIZES']))
    sizes['new']['preset'] = 's64m'
    sizes['reference']['preset'] = None if ladder else 's16m'
    return seeds, sizes


def admitted(args, kind, seeds):
    decision = load(args.decision)[kind]
    traces = load(args.traces)
    evidence = load(args.evidence)
    fp = evidence['fingerprints']
    R.require(evidence['kind'] == kind and evidence['leakage'] == 'clean'
              and set(fp) == set(map(str, seeds)), 'wrong cohort or leakage evidence')
    hashes = [evidence['review_sha256'], evidence['leakage_sha256']]
    for row in fp.values():
        R.require(set(row) == set(FILES), 'train fingerprint files')
        hashes.extend(row.values())
    R.require(all(re.fullmatch('[a-f0-9]{64}', h) for h in hashes), 'invalid evidence hash')
    for lane in R.LANES[kind]:
        for _, trace in traces[lane]:
            R.require('verdict' in trace and 'means' in trace and
                      trace['config']['fingerprint'] == fp[str(seeds[0])], 'need matching P receipts')
    R.require(decision == R.select(traces, kind)[kind] and decision['verdict'] == 'complete'
              and decision['choice'] is not None, 'incomplete, ineligible or mismatched P decision')
    return decision['choice'], dict(fingerprints=fp, leakage='clean',
        review_sha256=evidence['review_sha256'], leakage_sha256=evidence['leakage_sha256'],
        decision_sha256=R.digest(args.decision), traces_sha256=R.digest(args.traces))


def tasks(node, manifest, inputs, device, deadline, dry):
    kind, common = manifest['kind'], manifest['common']
    seed = manifest['seeds'][0]
    corpus = 'extras/corpus/seed0' if kind == 'ladder' else p.LANES['pw64'][1]
    readme = f'kentino (lukas hermes orchestrators) · G9 {node} production sentinel · delete only with owner approval'
    prefix = ('exit 1; ' if dry else '') + (
        '. /media/docker/work/jepa-play/env/env.sh; export XLA_PYTHON_CLIENT_PREALLOCATE=false; '
        f'printf "%s\\n" {shlex.quote(readme)} > "$RO02_RUN/README-{node}"; '
        f'[ -f "$RO02_RUN/README" ] || cp "$RO02_RUN/README-{node}" "$RO02_RUN/README"; '
        'sha256sum -c extras/production/checksums; ')
    jobs = []
    for name, fit in manifest['fits'].items():
        if fit['seed'] != seed:
            continue
        directory = f'"$RO02_RUN/ckpt/production/{name}"'
        shape = manifest['sizes'][fit['size']]
        preset = shape['preset'] or f"none --width {shape['width']} --depth {shape['depth']} --heads {shape['heads']}"
        # Only the first admission needs a marker. Subsequent fits require the prior CPU veto to pass.
        opening = '' if jobs else p.gate_prefix(name, f'{device}-1', 0, 240)
        command = (opening + prefix + '[ "$(df --output=avail -B1 /media/docker | tail -n 1)" -ge 424000000000 ]; '
                   f'mkdir -p "$RO02_RUN/ckpt/production"; mkdir {directory}; '
                   f'"$JEPA_MAIN" -m experiments.train_core_scale --corpus {corpus} --preset {preset} '
                   f'--loss {fit["loss"]} --seed {seed} --batch {common["batch"]} --chunk {common["chunk"]} '
                   f'--thinking {common["thinking"]} --precision {common["precision"]} --dropout {common["dropout"]} '
                   f'--temperature {common["temperature"]} --weight-decay {common["weight_decay"]} '
                   f'--ckpt-minutes 10 --keep-ckpts 1 --rate {common["rate"]} --steps {common["steps"]} '
                   f'--ckpt-dir {directory} --goal-rule {shlex.quote(common["goal_rule"])} --fresh; '
                   f'mkdir -p out/{name}; cp {directory}/config.json out/{name}/')
        jobs.append(dict(name=name, device=device, inputs=inputs if not jobs else {},
                         depends_on=[jobs[-1]['name']] if jobs else [], command=command,
                         deadline_s=deadline, on_miss='fail'))
        flags = f'--manifest extras/production/manifest.json --fit-dir {directory}'
        # Return failed evidence too, without turning a failed veto into a done marker.
        check = (prefix + 'export JAX_PLATFORMS=cpu; rc=0; '
                 f'"$JEPA_MAIN" -m experiments.readiness check {flags} --log "$RO02_RUN/{name}.log" '
                 f'--out {directory}/receipt.json || rc=$?; cp {directory}/receipt.json out/{name}/; '
                 f'[ "$rc" -eq 0 ] || exit "$rc"; '
                 f'"$JEPA_MAIN" -m experiments.train_check {flags} --corpus {corpus} || rc=$?; '
                 f'cp {directory}/train_check.json out/{name}/; exit "$rc"')
        jobs.append(dict(name=name + '-check', device='cpu', inputs={}, depends_on=[name],
                         command=check, deadline_s=deadline, on_miss='fail'))
    budget = Counter(job['device'] for job in jobs)
    budget.update(str(dev) for _, dev, _ in p.QUEUES['B'])
    return dict(budget=dict(budget), tasks=jobs)


def build(args):
    node = args.node
    kind = FREEZE[node][0]
    text = gate(node, args.template or NOTES / f'production-{node.lower()}-template.md')
    gate_hash = hashlib.sha256(text).hexdigest()
    seeds, sizes = cohort(kind)
    if args.dry_run:
        rate, steps = 'PENDING_RATE', 'PENDING_STEPS'
        facts = dict(fingerprints={}, leakage='pending')
    else:
        (rate, steps), facts = admitted(args, kind, seeds)
    # Common recipe: p-diagnostic-plan.md Execution; production goal distinct from P.
    common = dict(rate=rate, steps=steps, batch=128, chunk=200, thinking=4, precision='bf16',
                  dropout=0.1, temperature=0.1, weight_decay=0.05,
                  goal_rule=f'G9 {node} production v1; train only; final K4; gate.md sha256 {gate_hash}')
    fits = {f'{node}-{size}-{loss}-s{s}': dict(seed=s, size=size, loss=loss)
            for s in seeds for size in sizes for loss in R.LOSSES}
    sources = {path: R.digest(p.ROOT / path) for path in sorted(SOURCES)}
    manifest = dict(version=1, kind=kind, seeds=seeds, sizes=sizes, common=common, fits=fits,
                    sources=sources, gate_sha256=gate_hash, p_plan_sha256=p.NOTE_SHA256,
                    sentinel_device=args.device, **facts)
    payload = {'production/gate.md': text, 'production/manifest.json': encode(manifest)}
    inputs = {path: hashlib.sha256(data).hexdigest() for path, data in payload.items()}
    checks = {**sources, **{'extras/' + path: sha for path, sha in inputs.items()}}
    if not args.dry_run:
        corpus = 'extras/corpus/seed0' if kind == 'ladder' else p.LANES['pw64'][1]
        for file, sha in facts['fingerprints'][str(seeds[0])].items():
            checks[f'{corpus}/{file}'] = sha
            if kind == 'ladder':
                inputs[f'corpus/seed0/{file}'] = sha
    payload['production/checksums'] = ''.join(f'{h}  {k}\n' for k, h in sorted(checks.items())).encode()
    inputs['production/checksums'] = hashlib.sha256(payload['production/checksums']).hexdigest()
    spec = tasks(node, manifest, inputs, args.device, args.deadline_s, args.dry_run)
    lines, _ = mux.compile_lines(spec, [], gate_wait=args.gate_wait)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        if kind == 'ladder' and not args.dry_run:
            dest = args.out / 'corpus/seed0'
            dest.mkdir(parents=True)
            for file in FILES:
                shutil.copyfile(args.corpus / file, dest / file)
                R.require(R.digest(dest / file) == inputs[f'corpus/seed0/{file}'], 'ladder fingerprint mismatch')
        (args.out / 'production').mkdir()
        for path, data in payload.items():
            (args.out / path).write_bytes(data)
        (args.out / 'extras.json').write_bytes(encode(spec))
    print('DRY RUN ONLY' if args.dry_run else 'REVIEW REQUIRED', 'manifest identity', R.identity(manifest))
    print('SHA256', json.dumps(inputs, sort_keys=True), 'extras.json', hashlib.sha256(encode(spec)).hexdigest())
    print('\n'.join(lines))
    print(encode(spec).decode(), end='')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('node', choices=FREEZE)
    parser.add_argument('--dry-run', action='store_true')
    for key in ('template', 'out', 'decision', 'traces', 'evidence', 'corpus'):
        parser.add_argument('--' + key, type=Path)
    parser.add_argument('--device')
    parser.add_argument('--deadline-s', type=int)
    parser.add_argument('--gate-wait', type=int, default=240)
    args = parser.parse_args(argv)
    if args.dry_run:
        args.device = args.device or '0'
        if args.deadline_s is None:
            args.deadline_s = args.gate_wait * 60
    elif not (args.out and args.decision and args.traces and args.evidence and args.device
              and args.deadline_s and (args.node == 'W0' or args.corpus)):
        parser.error('need decision, traces, evidence, device, deadline-s, out and L0 corpus')
    try:
        R.require(re.fullmatch('0|[1-9][0-9]*', args.device), 'invalid GPU')
        R.require(0 <= args.gate_wait <= 2147483647, 'invalid gate wait')
        build(args)
    except R.ERRORS as error:
        parser.error(f'REFUSED: {error}')


if __name__ == '__main__':
    main()

"""Compile the pinned Call B locally, never execute a task."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from experiments import d3_multistep_screen as screen
from tools import ro02_mux as mux, ro02_p_plan as p
from tools.ro02_mux import require

HERE = Path(__file__).resolve().parent
MODELS = ('Qwen3-4B-Instruct-2507', 'Qwen3-8B')


def load(path):
    return json.loads(path.read_bytes(), object_pairs_hook=mux.unique)


def world_plan():
    logs = {name: [(p.fit_name(lane, i), p.TUPLES[i][1]) for lane, i in queue]
            for name, _, queue in p.QUEUES['A'] if queue[0][0] != 'pl'}
    return dict(logs=logs, world=[p.fit_name(lane, i) for lane in ('pw16', 'pw64')
                                  for i in range(len(p.TUPLES))], scheduled=p.fit_list('B'))


def compile_rows(bundle, extras, par, gated, start):
    require(bundle.get('cards') == {'L': '0', 'W64': '1', 'W16': '2'}, 'explicit card required for each lane')
    require((par, gated) == (bundle['par'], bundle['gated']) == (2, 1), 'expected --par 2 --gated 1')
    require(extras['budget'] == {'0': 2, '1': 1, '2': 0, 'cpu': 2}, 'unexpected device budget')
    require([j.get('device') for j in extras['tasks']] == ['0', 'cpu', '0', 'cpu'], 'explicit card required')
    # The two planner slots are work partitions, NOT permission to run two trainers.
    slots = p.task_lines('B', par=par, gated=gated, start=start)
    require(len(slots) == 2 and all(row.split('\t')[1:3] == ['1', 'ckpt/p'] and
            p.fit_command('pw64', i) in row for i, row in enumerate(slots, 3)), 'unexpected P matrix')
    serial, = p.task_lines('B')
    name, dev, ckpt, cmd = serial.split('\t')
    check = ('[ "$CUDA_DEVICE_ORDER" = PCI_BUS_ID ] && [ "$CUDA_VISIBLE_DEVICES" = 1 ] && '
             '. /media/docker/work/jepa-play/env/env.sh && "$JEPA_MAIN" -B check_a.py "$RO02_RUN" && ')
    rows, inputs = mux.compile_lines(extras, ['\t'.join((name, dev, ckpt, check + cmd))],
                                     bundle['gate_wait_minutes'], start)
    for row in rows:
        _, _, _, cmd = row.split('\t')
        require('${' not in cmd, 'exp launcher expansion')
        subprocess.run(['bash', '-n'], input=cmd, text=True, check=True)
    return rows, inputs


def materialize(base, main):
    shutil.copyfile(HERE / 'smoke.sh', base / 'smoke.sh')
    for model in MODELS:
        manifest = base / (model + '.sha256')
        shutil.copyfile(main / '.data/j926/stage' / manifest.name, manifest)
        dest = base / ('D1C-' + model)
        # Reproduce D1C locally; never depend on an expiring worker scratch tree.
        local = base / model
        subprocess.run([sys.executable, '-B', '-m', 'experiments.d3_multistep_screen',
                        '--mode', 'transport', '--model', model, '--manifest', manifest,
                        '--protocol', 'v2.3', '--seed', '877002', '--output', local],
                       check=True, stdout=subprocess.DEVNULL)
        dest.mkdir()
        for file in ['freeze.json', 'transport.json', 'disjoint.json', 'prompts.json',
                     'prompts-smoke.json', 'prompts-dev.json', 'prompts-held.json']:
            shutil.copyfile(local / file, dest / file)
        proof = screen.DISJOINT.parent if model == MODELS[0] else screen.DISJOINT.parent / model
        shutil.copyfile(proof / 'disjoint-review.json', dest / 'disjoint-review.json')
        reasons = screen.admit_generation(dest / 'freeze.json', dest, model, 'smoke', None,
                                          screen.prefixes(load(dest / 'prompts.json')))
        require(not reasons, '; '.join(reasons))


def build(stage, main, par, gated):
    p.verify_freeze()
    bundle = load(HERE / 'bundle.json')
    require(mux.digest(HERE / 'extras.json') == bundle['extras_sha256'], 'extras changed')
    extras = load(HERE / 'extras.json')
    start = int(time.time())
    rows, inputs = compile_rows(bundle, extras, par, gated, start)
    with tempfile.TemporaryDirectory() as tmp:
        materialize(Path(tmp), main)
        mux.stage_inputs(Path(tmp), stage / 'extras', inputs)
    sources = bundle['sources'] | p.SOURCE_HASHES | {
        k.replace('.', '/') + '.py': h for k, h in screen.code_hashes().items()}
    for rel, expected in sources.items():
        target = stage / rel
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile((main if rel.startswith('orch/') else p.ROOT) / rel, target)
        require(mux.digest(target) == expected, f'source changed: {rel}')
    for name in ['extras.json', 'bundle.json', 'remote.sh', 'check_a.py']:
        shutil.copyfile(HERE / name, stage / name)
    require(mux.digest(stage / 'extras.json') == bundle['extras_sha256'], 'staged extras changed')
    (stage / 'README').write_text('JEPA-play project owner · Call B D2T format smoke and P-W64 training diagnostics · delete only with owner approval after retrieval\n')
    (stage / 'git-head.txt').write_bytes(subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD']))
    (stage / 'plan.json').write_text(json.dumps(world_plan(), indent=2) + '\n')
    (stage / 'tasks.tsv').write_text('\n'.join(rows) + '\n')
    (stage / 'GATES.txt').write_text(f'out/.go-0-1 only after 4B CPU review; 240 min from epoch {start}\n')
    for script in stage.rglob('*.sh'):
        subprocess.run(['bash', '-n', script], check=True)
    sums = ''.join(f'{mux.digest(f)}  {f.relative_to(stage)}\n' for f in sorted(stage.rglob('*')) if f.is_file())
    (stage / 'SHA256SUMS').write_text(sums)
    subprocess.run(['sha256sum', '--quiet', '-c', 'SHA256SUMS'], cwd=stage, check=True)
    print('W64 GPU 1: verify A world logs; T4 then T5 serial. W16 GPU 2: T1–T5 assigned A; idle, no replay.')
    print('L GPU 0: 4B → CPU → review gate → 8B → CPU. L0/W0 after P1 only.')
    print(*rows, sep='\n')
    print('exp guard OK; SHA256SUMS', mux.digest(stage / 'SHA256SUMS'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--par', type=int, required=True)
    parser.add_argument('--gated', type=int, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--dry-run', action='store_true')
    mode.add_argument('--out', type=Path)
    args = parser.parse_args()
    dest = args.out.absolute() if args.out else None
    if dest and dest.exists():
        parser.error('stage exists')
    with tempfile.TemporaryDirectory(dir=dest.parent if dest else None) as tmp:
        stage = Path(tmp) / 'stage'
        stage.mkdir()
        build(stage, Path(os.environ['JEPA_PLAY_MAIN']), args.par, args.gated)
        if dest:
            stage.rename(dest)


if __name__ == '__main__':
    main()

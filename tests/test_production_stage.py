"""Local-only production freezes. All choices below are synthetic fixtures."""
import json
import os
from pathlib import Path
import subprocess

import pytest

from jepa_play import readiness as R
from tools import production_stage as stage, ro02_mux as mux, ro02_p_plan as p


@pytest.mark.parametrize('node', ['L0', 'W0'])
def test_frozen_sources(node, tmp_path):
    template = stage.NOTES / f'production-{node.lower()}-template.md'
    text = template.read_text()
    plan = p.NOTE.read_text()
    flat = next(line for line in plan.splitlines() if line.startswith('OR1 operational'))
    assert flat in text
    assert 'batch 128, chunk 200, thinking 4, BF16 compute, FP32 masters and losses, dropout 0.1, temperature 0.1, weight decay 0.05, checkpoint every 10 minutes, keep one.' in text
    for number in ('0.005', '0.03', '0.02', '0.10', '0.40', '90%', '128'):
        bad = tmp_path / 'missing.md'
        bad.write_text(text.replace(number, ''))
        with pytest.raises(ValueError, match='drift'):
            stage.gate(node, bad)
    # The private hand-back isn't distributed with public checkouts.
    main = Path(os.environ.get('JEPA_PLAY_MAIN', Path(__file__).resolve().parents[1]))
    relative = 'orch/handbacks/OR1-director-plan.md'
    director = main / relative
    if not director.exists():
        pytest.skip(f'private operational file not in this checkout: {relative}')
    lines = director.read_text().splitlines()
    assert flat in lines
    assert next(row for row in lines if row.startswith('All production seeds')) in text
    if node == 'L0':
        assert '--preset none --width 128 --depth 4 --heads 4' in lines[15]


@pytest.mark.parametrize('node,seed,count', [('L0', 0, 20), ('W0', 101, 12)])
def test_preview(node, seed, count, tmp_path, capsys):
    out = tmp_path / node
    stage.main([node, '--dry-run', '--out', str(out), '--gate-wait', '7'])
    stdout = capsys.readouterr().out
    spec = stage.load(out / 'extras.json')
    assert stdout.endswith(stage.encode(spec).decode())
    manifest = stage.load(out / 'production/manifest.json')
    assert len(manifest['fits']) == count and manifest['leakage'] == 'pending'
    assert R.identity(manifest) in stdout and R.digest(out / 'extras.json') in stdout
    assert manifest['gate_sha256'] == R.digest(out / 'production/gate.md')
    assert manifest['gate_sha256'] in manifest['common']['goal_rule']
    rows = [line.split('\t') for line in stdout.splitlines() if '\t' in line]
    assert len(rows) == 8 and ' -ge 420 ]' in rows[0][3]
    assert 'out/.go-0-1' in rows[0][3]
    for i, (name, device, _, command) in enumerate(rows):
        assert '${' not in command and 'exit 1; . /media/docker' in command
        assert 'README' in command and f'out/.done-{name}' in command
        assert subprocess.run(['bash', '-n'], input=command, text=True).returncode == 0
        if i:
            assert f'out/.done-{rows[i-1][0]}' in command and f'out/.cancel-{rows[i-1][0]}' in command
        if i % 2:
            assert device == 'cpu' and 'experiments.readiness check' in command
            assert 'experiments.train_check' in command and 'train_check.json' in command
        else:
            fit = manifest['fits'][name]
            for flag in ('--seed ' + str(seed), '--batch 128 --chunk 200 --thinking 4',
                         '--precision bf16 --dropout 0.1 --temperature 0.1 --weight-decay 0.05',
                         '--keep-ckpts 1', '--fresh', '--rate PENDING_RATE --steps PENDING_STEPS',
                         '--loss ' + fit['loss'], '-m experiments.train_core_scale', '--goal-rule',
                         'extras/corpus/seed0' if seed == 0 else p.LANES['pw64'][1]):
                assert flag in command
            ref = 'none --width 128 --depth 4 --heads 4' if seed == 0 else 's16m'
            assert '--preset ' + ('s64m' if fit['size'] == 'new' else ref) in command


def fixture(kind, tmp_path):
    seeds, _ = stage.cohort(kind)
    corpus = tmp_path / 'corpus'
    corpus.mkdir()
    for file in stage.FILES:
        (corpus / file).write_text(file)
    fp = {file: R.digest(corpus / file) for file in stage.FILES}
    evidence = dict(kind=kind, fingerprints={str(s): fp for s in seeds}, leakage='clean',
                    review_sha256=fp['meta.json'], leakage_sha256=fp['answers.json'])
    traces = {}
    for lane in R.LANES[kind]:
        traces[lane] = []
        for rate, steps in R.P_TUPLES:
            means = dict.fromkeys(range(200, steps + 1, 200), 0.05)
            cfg = dict(rate=rate, steps=steps, loss='infonce', seed=seeds[0], fingerprint=fp,
                       preset='s16m' if lane == 'P-W16' else 's64m', chunk=200)
            receipt = dict(config=cfg, kind=kind, gaps=[], final_step=steps, means=means,
                           verdict='pass', **R.flat(means, steps, kind, 'infonce'))
            traces[lane].append([[rate, steps], receipt])
    return traces, evidence, corpus


@pytest.mark.parametrize('node', ['L0', 'W0'])
def test_review_bundle(node, tmp_path):
    kind = stage.FREEZE[node][0]
    traces, evidence, corpus = fixture(kind, tmp_path)
    out = tmp_path / 'bundle'
    args = [node, '--device', '2', '--deadline-s', '9000', '--corpus', str(corpus), '--out', str(out)]
    for key, obj in [('decision', R.select(traces, kind)), ('traces', traces), ('evidence', evidence)]:
        path = tmp_path / key
        path.write_text(json.dumps(obj))
        args.extend(['--' + key, str(path)])
    stage.main(args)
    spec = stage.load(out / 'extras.json')
    lines, inputs = mux.compile_lines(spec, p.task_lines('B'))
    mux.stage_inputs(out, tmp_path / 'mixed/extras', inputs)
    assert len(lines) == 9 and all('--rate 0.0001 --steps 80000' in line for line in lines[1::2])
    assert all(R.digest(out / rel) == sha for rel, sha in inputs.items())
    manifest = stage.load(out / 'production/manifest.json')
    assert manifest['fingerprints'] == evidence['fingerprints']
    assert manifest['sources'].keys() >= R.REQUIRED_SOURCES
    assert manifest['seeds'] == ([0, 1, 2, 3, 4] if node == 'L0' else [101, 102, 103])
    assert sum(path.startswith('corpus/') for path in inputs) == (4 if node == 'L0' else 0)
    args[args.index(str(out))] = str(tmp_path / 'refused')
    traces[R.LANES[kind][-1]].pop()
    (tmp_path / 'traces').write_text(json.dumps(traces))
    with pytest.raises(SystemExit) as exc:
        stage.main(args)
    assert exc.value.code == 2 and not (tmp_path / 'refused').exists()

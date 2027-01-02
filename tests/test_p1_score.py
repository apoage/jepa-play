"""Synthetic P logs only. No training, checkpoints or held data."""
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace

import pytest

from jepa_play import core_scale, readiness as R
from tools import p1_score as s, production_stage as stage, ro02_p_plan as p


def log(value=.05, steps=80000):
    return ''.join(f'step {i} loss {value} (8.6s, 22.9 steps/s)\n' for i in range(200, steps+1, 200))


def evaluate(text, kind='ladder', loss='infonce', resumed=None):
    return s.curve(text, 'fit', resumed, 80000, kind, loss)


def window(start, end, value, base=.05):
    return ''.join(f'step {i} loss {value if start*800 < i <= end*800 else base}\n'
                   for i in range(200, 80001, 200))


def test_director_constants():
    p.verify_freeze()
    plan = p.NOTE.read_text().splitlines()
    if 'JEPA_PLAY_MAIN' in os.environ:
        lines = (Path(os.environ['JEPA_PLAY_MAIN']) / 'orch/handbacks/OR1-director-plan.md').read_text().splitlines()
        assert (lines[53], lines[55]) == (plan[6], plan[8])
    rule = plan[8]
    assert '200-step chunk' in rule and 'last three disjoint 5%' in rule
    assert '70–80% − mean at 90–100%' in rule
    assert 'shortest first, then lowest worst final-window mean across required presets, then lower peak' in rule
    assert list(map(float, re.findall(r'0\.\d+', rule))) == [.005, .03, .02, .10, .10, .40]
    assert R.CAPS == dict(ladder=.10, world=.40)
    assert [(float(r), int(n)) for r, _, n in re.findall(r'\((0\.\d+),(\d+),(\d+)\)', plan[6])] == s.TUPLES
    # OR1:56, both sides of each absolute and relative threshold.
    for a, b, base, edge, kind in [(85, 90, .05, .055, 'ladder'), (70, 80, .05, .07, 'ladder'),
                                  (85, 90, .33, .34, 'world'), (70, 80, .27, .30, 'world')]:
        assert evaluate(window(a, b, edge, base), kind)['eligible']
        assert not evaluate(window(a, b, edge+.0001, base), kind)['eligible']


def test_curves():
    flat = evaluate(log(.1))
    assert flat['eligible'] and flat['windows']['tail'] == [.1]*3
    assert not evaluate(log(.1001))['eligible']
    assert evaluate(log(.4), 'world')['eligible']
    assert not evaluate(log(.4001), 'world')['eligible']
    assert evaluate(log(2), loss='classes')['eligible']
    rising = evaluate(window(95, 100, .06))
    assert not rising['eligible'] and rising['reasons'][0].startswith('range')
    drifting = evaluate(window(70, 80, .08))
    assert not drifting['eligible'] and drifting['range'] == 0 and drifting['drift'] == .03
    assert not evaluate(window(70, 80, .02))['eligible']
    with pytest.raises(ValueError, match='non-final'):
        evaluate(log(steps=79800))
    with pytest.raises(ValueError, match='gap'):
        evaluate(log().split('\n', 1)[1])
    with pytest.raises(ValueError, match='non-finite'):
        evaluate(log().replace('0.05', 'nan', 1))


def test_resume():
    prefix = log(.9, 400) + 'resumed from ckpt/p/fit/ckpt_00000200.npz at step 200\n'
    text = prefix + log().split('\n', 1)[1]
    result = evaluate(text, resumed=200)
    assert result['duplicates'] == 1 and result['means'][400] == .05
    with pytest.raises(ValueError, match='resume'):
        evaluate(text.replace('/fit/', '/other/'), resumed=200)
    with pytest.raises(ValueError, match='restart'):
        evaluate(log() + log())


FP = {k: 'a'*64 for k in stage.FILES}


def plant(root, name, pair, seed, shape, value, loss='infonce', goal=p.GOAL_RULE):
    rate, steps = pair
    corpus = p.LANES['pw64' if seed else 'pl'][1]
    if not seed and goal != p.GOAL_RULE:
        corpus = 'extras/' + corpus
    cfg = core_scale.Config(**{k: shape[k] for k in R.SHAPE}, arm=loss, steps=steps,
                            rate=rate, dim=32, outputs=32 if loss == 'infonce' else 8)
    summary = dict(config=asdict(cfg), seed=seed, preset=shape['preset'], loss=loss,
                   precision='bf16', goal_rule=goal, batch=128, chunk=200, resumed_from_step=None,
                   steps_done=steps, steps_planned=steps, finished=True, checkpoints=[f'ckpt_{steps:08d}.npz'],
                   compute=dict(core='bf16', losses='fp32'),
                   data=dict(corpus=corpus, meta=dict(seed=seed, dim=32, splits={'train': 10}), answers=8,
                             fingerprint=FP, train_rows=10, splits_read=['train'], eval_splits_opened=0))
    path = root / (f'fit-configs/{name}.json' if goal == p.GOAL_RULE else f'{name}/config.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary))
    return log(value, steps)


def matrix(root, call, values, grouped=False):
    for task, _, queue in p.QUEUES[call]:
        parts = []
        for lane, i in queue:
            name = p.fit_name(lane, i)
            preset, _, seed = p.LANES[lane]
            shape = dict(preset=preset, **core_scale.PRESETS[preset])
            text = plant(root, name, s.TUPLES[i], seed, shape, values[lane][i])
            if grouped:
                parts.append(text)
            else:
                (root / f'{name}.log').write_text(text)
        if grouped:
            (root / f'{task}.log').write_text('usage: train_core_scale.py\n' + ''.join(parts))


VALUES = dict(pl=[.01, .06, .06, .01, .01], pw16=[.01, .08, .01, .2, .5], pw64=[.01, .02, .09, .5, .2])


def test_cli_and_stage(tmp_path):
    a, b = tmp_path / 'A', tmp_path / 'B'
    matrix(a, 'A', VALUES, grouped=True)
    assert s.main([str(a), '--out', str(tmp_path), '--date', '2027-01-02']) == 0
    path = tmp_path / 'p-decisions-2027-01-02.json'
    report = stage.load(path)
    assert report['P1L']['choice'] == [.0001, 80000]  # shorter, then lower peak
    assert report['P1W']['choice'] == 'undecided'
    assert report['P1W']['missing_or_invalid'] == p.fit_list('B')
    assert 'undecided' in path.with_suffix('.md').read_text()
    seeds = stage.cohort('ladder')[0]
    evidence = tmp_path / 'evidence.json'
    evidence.write_text(json.dumps(dict(kind='ladder', leakage='clean', review_sha256='a'*64,
                                        leakage_sha256='b'*64, fingerprints={str(i): FP for i in seeds})))
    args = SimpleNamespace(decision=path, traces=tmp_path / 'p-traces-2027-01-02.json', evidence=evidence)
    assert stage.admitted(args, 'ladder', seeds)[0] == report['P1L']['choice']
    matrix(b, 'B', VALUES)
    full, _ = s.score([a, b])
    assert full['P1W']['choice'] == [.0003, 80000]  # lower worst, not lower best
    assert [r['worst'] for r in full['P1W']['ordered_eligible']] == [.08, .09, .01]
    assert not full['P1L']['sentinels']['all_flat']
    seeds, sizes = stage.cohort('ladder')
    gate = stage.gate('L0', stage.NOTES / 'production-l0-template.md')
    goal = f'G9 L0 production v1; train only; final K4; gate.md sha256 {hashlib.sha256(gate).hexdigest()}'
    for size, shape in sizes.items():
        for loss in R.LOSSES:
            name = f'L0-{size}-{loss}-s0'
            (a / f'{name}.log').write_text(plant(a, name, full['P1L']['choice'], 0, shape,
                                               .1 if loss == 'infonce' else 2, loss, goal))
    assert s.score([a])[0]['P1L']['sentinels']['all_flat']
    (a / 'L0-reference-classes-s0.log').write_text(window(95, 100, .2))
    assert not s.score([a])[0]['P1L']['sentinels']['all_flat']


def test_refusals(tmp_path):
    matrix(tmp_path, 'A', dict(VALUES, pl=[.2]*5))
    assert s.score([tmp_path])[0]['P1L']['choice'] == 'no cohort'
    name = p.fit_name('pl', 0)
    path = tmp_path / 'fit-configs' / f'{name}.json'
    original = stage.load(path)
    for change in (dict(seed=1), dict(finished=False), dict(goal_rule='other'),
                   dict(data=dict(original['data'], splits_read=['train', 'dev'])),
                   dict(data=dict(original['data'], fingerprint=dict.fromkeys(FP, 'c'*64)))):
        path.write_text(json.dumps(dict(original, **change)))
        report, traces = s.score([tmp_path])
        assert report['P1L']['choice'] == 'undecided'
        assert name in report['P1L']['missing_or_invalid']
        assert R.select(traces)['ladder']['verdict'] == 'incomplete'

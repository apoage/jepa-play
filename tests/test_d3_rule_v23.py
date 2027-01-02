"""Prospective planted cases only. Never reinterpret an old donor reply."""
from dataclasses import asdict, replace
import json
from unittest.mock import Mock

import pytest

from experiments import d3_exposure, d3_multistep_screen as screen, d3_rule_v23 as rule


@pytest.fixture(scope='module')
def jobs():
    return screen.build_jobs(877002, 'v2.3')


def test_controls_and_overshoot_count(jobs):
    rows = list(map(asdict, jobs))
    perfect = screen.run_scripted(jobs, 'perfect')
    broken = screen.run_scripted(jobs, 'broken')

    def score(replies):
        return screen.score_replies(rows, replies, 'planted', 'v2.3')

    assert score(perfect)['d3']['passed']
    assert not score(broken)['d3']['dev_reached']
    assert score([p if j.arm == 'free' else b for j, p, b in zip(jobs, perfect, broken)])['d3']['passed']
    for domain in screen.DOMAINS:
        assert not score([b if j.arm == 'free' and j.domain == domain else p
                          for j, p, b in zip(jobs, perfect, broken)])['d3']['dev_reached']
    # Recreate the count, not the actual historical replies.
    chain = [p for j, p in zip(jobs, perfect) if j.domain == 'chains' and j.split == 'held' and j.arm == 'free']
    for p in chain[:14]:
        p['text'] += ' ' + p['prefix']
    for p in chain[45:]:
        p['stop'] = 'cap'
    report = score(perfect)
    cell = report['arms']['free']['chains']['held']
    assert (cell['exact'], cell['hit_cap'], cell['kinds']['unlinked_overshoot']) == (31, 3, 14)
    assert not report['d3']['passed']


@pytest.mark.parametrize('split,misses,passed', [
    ('dev', [0, 4], True), ('dev', [0, 1, 2], False),
    ('held', [0, 4], True), ('held', [0, 1, 2], False), ('held', [0, 4, 8], False),
])
def test_free_thresholds(jobs, split, misses, passed):
    replies = screen.run_scripted(jobs, 'perfect')
    sums = [r for j, r in zip(jobs, replies) if j.domain == 'sums' and j.arm == 'free' and j.split == split]
    for i in misses:
        sums[i]['stop'] = 'cap'
    report = screen.score_replies(list(map(asdict, jobs)), replies, 'planted', 'v2.3')
    assert report['arms']['free']['sums'][split]['gate_passed'] is passed
    assert report['d3']['passed'] is passed


def test_each_member(jobs):
    for j in jobs:
        text = ' '.join(j.expected)
        assert rule.grade(text, j)['verdict']
        assert rule.grade(text, j, 'cap')['kind'] == 'cap'
        assert not rule.grade(' '.join(j.expected[1:]), j)['verdict']
        assert not rule.grade(text + ' ' + j.expected[-1], j)['verdict']
        assert not rule.grade(' '.join([j.expected[-1], *j.expected[1:]]), j)['verdict']
        if j.domain == 'chains':
            assert j.prompt.count(rule.STOP) == 1
            table = dict(screen.CHAIN_LINE.findall(j.prompt))
            assert rule.grade(j.prefix + ' ' + text, j)['verdict']
            edges = '\n'.join(f'{a} leads to {b}' for a, b in zip([j.prefix, *j.expected], j.expected))
            assert rule.grade(edges, j)['verdict']
            assert not rule.grade('invented ' + text, j)['verdict']
            assert not rule.grade(j.expected[0] + ' ' + text, j)['verdict']
            assert rule.grade(text + ' alien', j)['kind'] == 'unlinked_overshoot'
            linked = replace(j, prompt=j.prompt + f'\n- {j.expected[-1]} leads to alien')
            assert rule.grade(text + ' alien', linked)['kind'] == 'linked_overshoot'
            for null in screen.table_readings(table, j.prefix) + [' '.join(j.pool), ' '.join(j.pool[::-1])]:
                assert not rule.grade(null, j)['verdict']
        else:
            assert rule.STOP not in j.prompt
            table = dict(line.split('=') for line in j.prompt.splitlines() if len(line) == 3 and '=' in line)
            word = screen.SUM_WORD.search(j.prompt)[1]
            lookups = '\n'.join(f'{c} = {table[c]}' for c in word)
            for null in (lookups, ' '.join(table.values()), ' '.join(table[c] for c in word), j.expected[-1]):
                assert not rule.grade(null, j)['verdict']
            assert rule.grade(lookups + '\n' + text, j)['verdict']
            steps = '\n'.join(f'{v} + {table[c]} = {w}' for c, v, w in zip(word[1:], j.expected, j.expected[1:]))
            assert rule.grade(lookups + '\n' + steps, j)['verdict']


SUM = screen.Job('plant', 'free', 'sums', 'dev', 'W3', 'l=2\nh=6\nf=4\na=6\nvalue of the word "lhf"',
                 ('2', '8', '12'), (), 'l = ')
LOOKUPS = '2\nh = 6\nf = 4\n'
ZERO = 'Start with 0\nAfter l: 0 + 2 = 2\nAfter h: 2 + 6 = 8\nAfter f: 8 + 4 = 12'
ORDINAL = ('- First letter: l = 2 → running total = 2\n- Second letter: h = 6 → running total = 2 + 6 = 8\n'
           '- Third letter: f = 4 → running total = 8 + 4 = 12')


@pytest.mark.parametrize('second', ['Answer: 2 8 12', 'Answer: 2 8 13', 'Final answer:\n2 8 12', 'Result: 12'])
def test_duplicate_answer(second):
    base = '2 8 12\nAnswer: 2 8 12'
    assert rule.grade(base, SUM)['kind'] == 'exact'
    assert rule.grade(base + '\n' + second, SUM)['kind'] == 'extra'


@pytest.mark.parametrize('reply,kind', [
    ('a → b → c → d.', 'exact'), ('The path is: a → b → c → d', 'exact'),
    ('The path is:\na → b → c → d.', 'exact'), ('My path is: a → b → c → d', 'wrong'),
    ('a → b → c → d..', 'wrong'), ('Answer: The path is: a → b → c → d', 'wrong'),
])
def test_chain_format(reply, kind):
    chain = replace(SUM, domain='chains', prefix='a', expected=('b', 'c', 'd'))
    assert rule.grade(reply, chain)['kind'] == kind


def test_lookup_criterion():
    # Planted analogues in D3R1H report order, not a rescore.
    intro = 'Now add them one at a time:\n'
    header = 'Running totals:\n'
    steps = '2 + 6 = 8\n8 + 4 = 12'
    annotated = '2 (after l)\n2+6=8 (after h)\n8+4=12 (after f)'
    recap = '\nSo the running totals are:\n2 8 12'
    answer = '\nAnswer: 2 8 12'
    shapes = [
        'Now, add the letters one at a time:\n' + ORDINAL + '\nSo, the running totals are:\n2 8 12' + answer,
        intro + ZERO + '\nRunning totals: 2 8 12\nFinal answer:\n2 8 12',
        intro + '2\n' + steps + answer, 'Running total after each letter:\n2 8 12', header + steps + recap,
        intro + '2 (l)\n2+6=8 (after h)\n8+4=12 (after f)' + recap + answer,
        'Running total after each letter:\n2 8 12\n12',  # index 20
        intro + ZERO + recap + answer, header + annotated + answer,
        intro + annotated + '\nFinal running totals:\n2 8 12' + answer,
        header + annotated + answer, header + steps + answer, intro + ZERO + '\nRunning totals: 2 8 12' + answer,
        header + annotated + recap, intro + ZERO + '\nRunning totals: 2 8 12\nAnswer:\n2 8 12',
        intro + 'First letter: 2\nAfter l: 2\nAfter h: 2+6=8\nAfter f: 8+4=12' + recap + '\nAnswer: **2 8 12**',
        header + '2 (l)\n2+6=8 (lh)\n8+4=12 (lhf)' + recap,
    ]
    assert [rule.grade(LOOKUPS + s, SUM)['kind'] for s in shapes] == ['exact'] * 6 + ['extra'] + ['exact'] * 10


@pytest.mark.parametrize('reply', [
    LOOKUPS + 'Now add them one at a time:\n' + ZERO + '\nAnswer: 2 8 12',
    LOOKUPS + '0 + l = 2\n2+6=8\n8+4=12',
    '2 8 12', '2, 8, 12', '2\n8\n12', '2\nl + h = 2 + 6 = 8\nl + h + f = 12',
    '2\nh = 6 → 2 + 6 = 8\nf = 4 → 8 + 4 = 12', LOOKUPS + '2 + 6 = 8\n8 + 4 = 12',
    LOOKUPS + 'Running totals:\n2 (after l)\n2 + 6 = 8 (after lh)\n8 + 4 = 12 (after lhf)\nAnswer: 2 8 12',
    LOOKUPS + 'Running total after each letter:\n2\n8 (2 + 6)\n12 (8 + 4)\nFinal answer: 2 8 12',
    LOOKUPS + '2 8 12', LOOKUPS + 'Now add them one at a time:\n2 (l)\n2+6=8 (lh)\n8+4=12 (lhf)',
    LOOKUPS + 'Now compute the running totals:\n- First letter: l = 2\n- After h: 2+6=8\n- After f: 8+4=12',
    LOOKUPS + '- l: 2\n- l+h: 2+6=8\n- l+h+f: 8+4=12\nSo the running totals are:\n**2 8 12**',
])
def test_sum_shapes(reply):
    assert rule.grade(reply, SUM)['parsed'] == [2, 8, 12]
    assert rule.grade(reply, SUM)['verdict']
    assert not rule.grade(reply, replace(SUM, expected=('2', '9', '12')))['verdict']


@pytest.mark.parametrize('reply', [
    ZERO.replace('with 0', 'with 1'), ZERO.replace('0 + 2', '1 + 1'), ZERO.replace('0 + 2', '0 + h'),
    ZERO.replace('After l', 'After h'), ZERO.replace('= 2', '= 3'), ZERO + '\n12', 'Start with 0\n2 8 12',
    'Start with 0\n' + ZERO, 'After l: 2\n' + ZERO, 'First letter: 3\nAfter l: 2\n8 12',
    ORDINAL.replace('Second', 'Third'), ORDINAL.replace('h = 6', 'h = 5'),
    '', '12', LOOKUPS, LOOKUPS + '12', '2 9 12', '2 8 12 12', '2 8 12\n2 8 12', '2 8 12\nResult: 2 7 12',
    LOOKUPS + '2 8 12\nAnswer: 12', LOOKUPS + '2 + 5 = 8\n8 + 4 = 12', '2\nl+a=8\n8+4=12',
    '2\nh=5 → 2+6=8\nf=4 → 8+4=12', '2\n2+6=8\n7+5=12', '2 = 8 = 12', '2 8 -12',
    '2\nh=5\nf=4\n2 8 12', '3\nh=6\nf=4\n2 8 12', '2\nl+h=3+5=8\n8+4=12',
    LOOKUPS + '2\n8 (1 + 7)\n12 (8 + 4)', '2\n8 (after f)\n12', '2 8 12 or 2 8 13',
    LOOKUPS + '- l: 2\n- l+a: 2+6=8\n- l+h+f: 8+4=12', '2\n- 8\n12',
])
def test_sum_fail_closed(reply):
    assert not rule.grade(reply, SUM)['verdict']


def test_inventory(jobs):
    rows = list(map(asdict, jobs))
    inventory = json.loads(screen.DISJOINT.read_bytes())
    assert len(inventory['item_ids']) == len(rows) == 432
    assert {r['item_id'] for r in rows} == set(inventory['item_ids'])  # positions, not content keys
    journals = [s for p, s in inventory['sources'].items() if p.endswith('.jsonl')]
    assert len(journals) == 6 and sum(s['rows'] for s in journals) == 470
    assert not any(s['unmatched_pairs'] for s in journals)
    assert screen.exposure_check(rows, inventory)['group_keys']
    for row in (rows[1], rows[-1]):
        inventory['prompt_sha256'].append(screen.prompt_digest(row['prompt'] + row['prefix']))
        with pytest.raises(ValueError, match='exposed prompt hash'):
            screen.exposure_check(rows, inventory)
        inventory['prompt_sha256'].pop()
        problem, families = d3_exposure.fingerprints(row)
        domain = inventory['domains'][row['domain']]
        for field, key in [('problems', problem), ('families', next(iter(families)))]:
            domain[field].append(key)
            with pytest.raises(ValueError, match='exposed'):
                screen.exposure_check(rows, inventory)
            domain[field].pop()


@pytest.mark.parametrize('readable', [7, 8])
def test_rebuild_smoke_and_admission(tmp_path, monkeypatch, readable):
    manifest = tmp_path / 'manifest'
    manifest.write_text('a' * 64 + '  model.safetensors\n')
    donor = 'Qwen3-8B'
    args = ['--protocol', 'v2.3', '--model', donor, '--seed', '877002', '--manifest', str(manifest)]
    a, b = tmp_path / 'a', tmp_path / 'b'
    for directory in (a, b):
        assert screen.main([*args, '--mode', 'transport', '--output', str(directory)]) == 0
    assert {p.name: p.read_bytes() for p in a.iterdir()} == {p.name: p.read_bytes() for p in b.iterdir()}
    freeze = a / 'freeze.json'
    assert 'experiments.d3_rule_v23' in json.loads(freeze.read_bytes())['code_sha256']
    prompts = a / 'prompts-smoke.json'
    rows = json.loads(prompts.read_bytes())
    live = screen.prefixes(json.loads((a / 'prompts.json').read_bytes()))

    def reasons(split):
        return screen.admit_generation(freeze, a, donor, split, None, live)

    assert 'disjoint-review.json' in str(reasons('smoke'))
    assert json.loads(freeze.read_bytes())['sums_criterion'] == rule.CRITERION
    (a / 'disjoint-review.json').write_text(json.dumps(dict(disjoint_sha256=screen.DISJOINT_SHA, reviewer='fixture',
        freeze_sha256=screen.sha(freeze), evidence='planted', disjoint=True)))
    (a / 'disjoint.json').write_text('{}')
    assert 'disjoint evidence' in str(reasons('smoke'))
    (a / 'disjoint.json').write_bytes(screen.DISJOINT.read_bytes())
    assert not reasons('smoke') and reasons('dev')
    replies = []
    for row in rows:
        number = sum(r['domain'] == 'chains' for r in replies)
        text = '999' if row['domain'] == 'sums' else row['prefix'] if number < readable else ''
        replies.append(dict(row, text=text, stop='eos', n_tokens=1, model=donor, freeze_sha256=screen.sha(freeze),
                            prompt_sha256=screen.prompt_digest(row['prompt'] + row['prefix'])))
    path = tmp_path / 'replies.json'
    path.write_text(json.dumps(replies))
    monkeypatch.setattr(rule, 'grade', Mock(side_effect=AssertionError('no smoke grading')))
    rc = screen.main([*args, '--mode', 'smoke-report', '--freeze-record', str(freeze), '--prompts', str(prompts),
                      '--replies', str(path), '--output', str(tmp_path / 'report')])
    assert rc == (0 if readable == 8 else 2)
    assert bool(reasons('dev')) == (readable < 8)
    assert '999' not in (a / 'smoke.json').read_text().replace(screen.sha(freeze), '')

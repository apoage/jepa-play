"""Conservative D3 exposure keys and independent frozen-v2.2 group recount.

DX | D3 | test | Can prior instances and complete groups be independently inventoried?
This does not certify unseen stores or prove semantic novelty beyond the stated keys.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def fingerprints(row):
    """Content, not ID, arm, line order, prefix, or protocol; fail closed on unknown shapes."""
    prompt, domain = row['prompt'], row['domain']
    if domain == 'chains':
        edges = sorted(re.findall(r'^- (\w+) leads to (\w+)$', prompt, re.M))
        start = re.search(r'starts at (\w+)', prompt)
        if not start or not edges or len(dict(edges)) != len(edges):
            raise ValueError('unrecognized chain')
        start = start.group(1)
        problem = digest(['chain', start, edges])
        # One-edge rewirings share at least one deletion fingerprint.
        family = {digest(['chain-minus-one', start, edges[:i] + edges[i + 1:]]) for i in range(len(edges))}
    elif domain == 'sums':
        values = sorted((k, int(v)) for k, v in re.findall(r'^(\w)=(\d+)$', prompt, re.M))
        word = re.search(r'value of the word "(\w+)"', prompt)
        if not word or not values or len(dict(values)) != len(values):
            raise ValueError('unrecognized sum')
        problem = digest(['sum', values, word.group(1)])
        family = {digest(['sum-table', values])}
    else:
        raise ValueError('unknown domain')
    return problem, family


def disjoint(rows, inventory):
    """False on any prior problem or changed-input family; unknown coverage is not cleared."""
    for row in rows:
        problem, families = fingerprints(row)
        prior = inventory['domains'][row['domain']]
        if problem in prior['problems'] or families.intersection(prior['families']):
            return False
    return True


def inventory(paths):
    result = {'schema': 1, 'coverage': 'quarantined: other copies and staged inputs not exhaustively audited',
              'domains': {d: {'problems': set(), 'families': set()} for d in ('chains', 'sums')}, 'sources': {}}
    for path in paths:
        rows = json.loads(path.read_text())
        groups = defaultdict(set)
        for row in rows:
            problem, family = fingerprints(row)
            result['domains'][row['domain']]['problems'].add(problem)
            result['domains'][row['domain']]['families'].update(family)
            groups[(row['split'], row['domain'])].add(row['group'])
        parts = path.parts
        marker = next((i for i in range(len(parts) - 1) if parts[i:i + 2] == ('.data', 'M3')), None)
        label = '/'.join(parts[marker:]) if marker is not None else path.name
        result['sources'][label] = {f'{s}/{d}': len(g) for (s, d), g in sorted(groups.items())}
    for domain in result['domains'].values():
        for key in domain:
            domain[key] = sorted(domain[key])
    return result


def exposure_evidence(root):
    """Rebuild the portable exclusion set; never export prompts, answers or replies."""
    dx = Path(__file__).resolve().parents[1] / 'notes/results/d3-exposure.json'
    prior = json.loads(dx.read_bytes())
    local = root / '.data/M3'
    remote = root / '.data/d3-exposure-remote'
    paths = sorted(local.rglob('d3-transport*/eval.json'))
    if inventory(paths) != prior:
        raise ValueError('local transports differ from DX')
    sources = {}
    ids, hashes, pairs = set(), set(), set()

    def record(path, label):
        data = path.read_bytes()
        sources[label] = {'sha256': hashlib.sha256(data).hexdigest()}
        return data

    record(dx, 'notes/results/d3-exposure.json')
    for path in sorted(paths + list(local.rglob('*prompts*.json'))):
        label = path.relative_to(root).as_posix()
        rows = json.loads(record(path, label))
        sources[label]['rows'] = len(rows)
        for row in rows:
            key = row['item_id']
            text = row['prompt'] + (row.get('prefix') or '')
            sha = hashlib.sha256(text.encode()).hexdigest()
            ids.add(key)
            hashes.add(sha)
            pairs.add((key, sha))

    manifest = remote / 'SHA256SUMS'
    label = manifest.relative_to(root).as_posix()
    entries = record(manifest, label).decode().splitlines()
    if sources[label]['sha256'] != 'cc13401bdeb5d7e74db722c935b4d1084225402942843915501c78f5020bccf0':
        raise ValueError('remote journal inventory changed; review before refreeze')
    expected = {name: sha for sha, name in (entry.split() for entry in entries)}
    if set(expected) != {p.name for p in remote.glob('*.jsonl')}:
        raise ValueError('remote journal set mismatch')
    for name, sha in expected.items():
        path = remote / name
        label = path.relative_to(root).as_posix()
        data = record(path, label)
        if sources[label]['sha256'] != sha:
            raise ValueError('journal hash mismatch: ' + name)
        rows = list(map(json.loads, data.splitlines()))
        keys = {(r['item_id'], r['prompt_sha256']) for r in rows}
        sources[label].update(rows=len(rows), models=sorted({r['model'] for r in rows}),
                              unmatched_pairs=len(keys - pairs))
        for key, fingerprint in keys:
            ids.add(key)
            hashes.add(fingerprint)
    return dict(sources=sources, item_ids=sorted(ids), prompt_sha256=sorted(hashes),
                domains=prior['domains'], coverage=prior['coverage'])


def recount(eval_path, journal_paths, scores_path):
    from experiments.d3_multistep_screen import Job, grade_reply_v2
    rows = json.loads(eval_path.read_text())
    meta = {r['item_id']: r for r in rows}
    correct = set(json.loads(scores_path.read_text())['correct_items'])
    records = {}
    for path in journal_paths:
        for line in path.read_text().splitlines():
            rec = json.loads(line)
            if rec['item_id'] in records:
                raise ValueError('duplicate journal item')
            records[rec['item_id']] = rec
    splits = {meta[ident]['split'] for ident in records}
    expected_ids = {row['item_id'] for row in rows if row['split'] in splits}
    if not splits or set(records) != expected_ids:
        raise ValueError('journal missing or contains unexpected split members')
    groups = defaultdict(list)
    for ident, rec in records.items():
        row = meta[ident]
        if rec.get('prefix', '') != row.get('prefix', ''):
            raise ValueError('prefix mismatch')
        job = Job(**row)
        passed = grade_reply_v2(rec['text'], job, rec.get('stop'))
        if passed != (ident in correct):
            raise ValueError('score disagreement: ' + ident)
        groups[(row['split'], row['arm'], row['domain'], row['group'])].append(passed)
    cells = defaultdict(list)
    for (split, arm, domain, group), verdicts in groups.items():
        expected = [r for r in rows if (r['split'], r['arm'], r['domain'], r['group']) == (split, arm, domain, group)]
        if len(verdicts) != len(expected):
            raise ValueError('incomplete journal group')
        cells[(split, arm, domain)].append(verdicts)
    for cell, gs in sorted(cells.items()):
        print('/'.join(cell), 'correct', sum(map(sum, gs)), '/', sum(map(len, gs)), 'groups', sum(all(g) for g in gs), '/', len(gs))


def main():
    parser = argparse.ArgumentParser()
    subs = parser.add_subparsers(dest='mode', required=True)
    inv = subs.add_parser('inventory')
    inv.add_argument('--output', type=Path, required=True)
    inv.add_argument('evals', nargs='+', type=Path)
    evidence = subs.add_parser('evidence')
    evidence.add_argument('--root', type=Path, required=True)
    evidence.add_argument('--output', type=Path, required=True)
    rec = subs.add_parser('recount')
    rec.add_argument('--eval', type=Path, required=True)
    rec.add_argument('--scores', type=Path, required=True)
    rec.add_argument('journals', nargs='+', type=Path)
    args = parser.parse_args()
    if args.mode == 'inventory':
        args.output.write_text(json.dumps(inventory(args.evals), indent=2) + '\n')
    elif args.mode == 'evidence':
        result = exposure_evidence(args.root)
        with args.output.open('x') as stream:
            json.dump(result, stream, sort_keys=True, indent=1)
        journals = [s for p, s in result['sources'].items() if p.endswith('.jsonl')]
        print('sources', len(result['sources']), 'journals', len(journals), 'rows', sum(s['rows'] for s in journals),
              'unmatched', [s['unmatched_pairs'] for s in journals], 'ids', len(result['item_ids']),
              'hashes', len(result['prompt_sha256']))
    else:
        recount(args.eval, args.journals, args.scores)


if __name__ == '__main__':
    main()

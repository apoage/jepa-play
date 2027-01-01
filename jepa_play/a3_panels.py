"""A3W-3 | A3 | build | Can the two frozen worlds be audited?

Run python -m jepa_play.a3_panels to seal, or add --check for independent
replay. Environment only. No fitted model or held predictions belong here.
"""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from . import a3_register
from .a3_worlds import audit_inputs, graph_adjacency, query_inputs

CONFIG = dict(seeds=dict(train=33001, graph=33002, register=33003),
              lengths=dict(train=[1, 2, 3, 4], graph=[5, 6], register=[7, 8]),
              forks=512, families=128, cap=100_000, rng='PCG64')
ROOT = Path(__file__).resolve().parents[1]
SOURCES = ('jepa_play/a3_panels.py', 'jepa_play/a3_worlds.py', 'jepa_play/a3_register.py',
           'tests/test_a3_worlds.py', 'tests/test_a3_register.py', 'uv.lock',
           'notes/results/a3-predictive-plan.md')
EDGES = graph_adjacency().tolist()


def graph_step(x, color):
    return EDGES[color][x]


def trace(step, x, word):
    path = []
    for color in word:
        x = step(x, color)
        path.append(x)
    return path


def permutation(step, word):
    return tuple(trace(step, x, word)[-1] for x in range(8))


def training(rng, length, config, step, rejects):
    seen = set()
    if length == 1:
        draws = ((x, pair, []) for x in range(8) for pair in combinations(range(12), 2))
    else:
        draws = ((int(rng.integers(8)), sorted(rng.choice(12, 2, replace=False).tolist()),
                  rng.integers(12, size=length - 1).tolist()) for _ in range(config['cap']))
    for x, pair, suffix in draws:
        key = (x, *pair, *suffix)
        if key in seen:
            rejects['duplicate_fork'] += 1
            continue
        words = [[color, *suffix] for color in pair]
        paths = [trace(step, x, w) for w in words]
        ends = [path[-1] for path in paths]
        if ends[0] == ends[1]:
            rejects['coincident'] += 1
            continue
        seen.add(key)
        yield dict(words=[words], cases=[dict(starts=[x, x], ends=[ends], flips=[])],
                   prefixes=paths)
        if length > 1 and len(seen) == config['forks']:
            return
    if length > 1:
        raise ValueError(f'train shortfall at {length}: {len(seen)}, {rejects}')


def make_case(starts, ends):
    a, b = ends
    flips = sorted(g for g in set(a) & set(b) if a.index(g) != b.index(g))
    return dict(starts=starts, ends=ends, flips=flips)


def graph_cases(step, words):
    tables = [[permutation(step, w) for w in version] for version in words]
    cases = []
    for x in range(8):
        ends = [[p[x] for p in version] for version in tables]
        if any(x in row for row in ends):
            continue
        case = make_case([x, x], ends)
        if case['flips']:
            cases.append(case)
    return cases


def opposed(cases, version):
    left, right = zip(*(case['ends'][version] for case in cases))
    return bool(set(left) & set(right))


def held(rng, length, config, step, rejects, used, graph):
    size = length - int(graph)
    accepted = 0
    for _ in range(config['cap']):
        original = rng.integers(12, size=size).tolist()
        pos = int(rng.integers(size))
        replacement = int(rng.integers(11))
        edited = original.copy()
        edited[pos] = replacement + int(replacement >= original[pos])
        words = [[[0, *w], [1, *w]] if graph else [w] for w in (original, edited)]
        keys = {tuple(w) for version in words for w in version}
        if keys & used:
            rejects['reused_word'] += 1
            continue
        if graph:
            cases = graph_cases(step, words)
            if not cases:
                rejects['no_noncopy_flip'] += 1
                continue
            if not all(opposed(cases, v) for v in range(2)):
                rejects['no_opposed_starts'] += 1
                continue
        else:
            ends = [list(permutation(step, w)) for w in (original, edited)]
            case = make_case(list(range(8)), ends)
            if len(case['flips']) < 2:
                rejects['too_few_changes'] += 1
                continue
            cases = [case]
        used.update(keys)
        yield dict(words=words, cases=cases, edit=pos + int(graph))
        accepted += 1
        if accepted == config['families']:
            return
    raise ValueError(f'held shortfall at {length}: {accepted}, {rejects}')


def queries(family):
    """Host-side Cartesian expansion. Goal ID is the key, goal is comparator-only."""
    for i, case in enumerate(family['cases']):
        starts = case['starts']
        for v, ends in enumerate(case['ends']):
            words = family['words'][v]
            programs = words if len(words) == 2 else words * len(starts)
            for goal in sorted(ends):
                for order, stride in enumerate((1, -1)):
                    truth = ends[::stride]
                    yield dict(length=family['length'], family=family['id'], case=i,
                               version=v, goal_id=goal, goal=np.eye(8, dtype=np.float32)[goal],
                               order=order, starts=starts[::stride], programs=programs[::stride],
                               terminals=truth, winner=truth.index(goal), flip=goal in case['flips'])


def cue_audit(train, graph):
    votes = [Counter() for _ in range(8)]
    for fork in train:
        for g, w in zip(fork['cases'][0]['ends'][0], fork['words'][0]):
            if w[0] in (0, 1):
                votes[g][w[0]] += 1
    table = [int(c[1] > c[0]) for c in votes]
    complete = Counter(slot=0, color=0, copy=0)
    for family in graph:
        correct = Counter()
        count = 0
        for q in queries(family):
            count += 1
            g, winner = q['goal_id'], q['winner']
            correct['slot'] += (g % 2 == winner)
            correct['color'] += (table[g] == q['programs'][winner][0])
            # Equal copy predictions tie (and lose), even if both match.
            correct['copy'] += (q['starts'].count(g) == 1 and q['starts'][winner] == g)
        for rule in complete:
            complete[rule] += int(correct[rule] == count)
    if any(complete.values()):
        raise ValueError('cue solves a graph family')
    return dict(complete=complete, majority=table)


def generate(config, *, oracle=False):
    """Swap independent transition implementations for every draw on replay."""
    panels, counts, perms = {}, {}, {}
    used = set()
    for split in ('train', 'graph', 'register'):
        rng = np.random.Generator(np.random.PCG64(config['seeds'][split]))
        step = a3_register.step if (split == 'register') != oracle else graph_step
        rows = panels[split] = []
        counts[split] = {}
        perms[split] = set()
        for length in config['lengths'][split]:
            rejects = Counter()
            if split == 'train':
                stream = training(rng, length, config, step, rejects)
            else:
                stream = held(rng, length, config, step, rejects, used, split == 'graph')
            n = 0
            for i, family in enumerate(stream):
                rows.append(dict(length=length, id=i, **family))
                for version in family['words']:
                    for word in version:
                        if split == 'train':
                            used.add(tuple(word))
                        perms[split].add(permutation(step, word))
                n += 1
            counts[split][str(length)] = dict(accepted=n, rejected=rejects,
                                               attempts=n + rejects.total())
    overlaps = {f'{a}:{b}': len(perms[a] & perms[b]) for a, b in combinations(perms, 2)}
    return panels, dict(counts=counts, shared_permutations=overlaps,
                        cues=cue_audit(panels['train'], panels['graph']))


def encode(obj):
    return (json.dumps(obj, sort_keys=True, separators=(',', ':')) + '\n').encode()


def digest(data):
    return sha256(data).hexdigest()


def build(config, *, oracle=False):
    panels, report = generate(config, oracle=oracle)
    blobs = {name: encode(rows) for name, rows in panels.items()}
    manifest = dict(schema='a3-worlds-v1', config=config, numpy=np.__version__,
                    labels=list(a3_register.LABELS), report=report,
                    sources={p: digest((ROOT / p).read_bytes()) for p in SOURCES},
                    worlds={k: dict(file=k + '.json', sha256=digest(b)) for k, b in blobs.items()})
    return manifest, blobs


def regenerate(manifest):
    """No panel reads. Fail on protocol, source, rejection ledger or byte drift."""
    if manifest['config'] != CONFIG:
        raise ValueError('unexpected world configuration')
    replay, blobs = build(manifest['config'], oracle=True)
    if encode(replay) != encode(manifest):
        raise ValueError('independent regeneration disagrees with manifest')
    return blobs


def load_panel(directory, split):
    """Read only the requested split; callers must separately enforce readiness."""
    seal = json.loads((directory / 'manifest.json').read_bytes())['worlds'][split]
    data = (directory / (split + '.json')).read_bytes()
    if digest(data) != seal['sha256']:
        raise ValueError('world digest mismatch')
    return json.loads(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--directory', type=Path, default=Path('.data/a3'))
    args = parser.parse_args()
    directory = args.directory
    path = directory / 'manifest.json'
    if not args.check:
        manifest, blobs = build(CONFIG)
        if regenerate(manifest) != blobs:
            raise ValueError('world bytes differ')
        for blob in blobs.values():
            for family in json.loads(blob):
                for q in queries(family):
                    audit_inputs(q, query_inputs(q))
        directory.mkdir(parents=True, exist_ok=True)
        outputs = {k + '.json': b for k, b in blobs.items()}
        outputs['manifest.json'] = encode(manifest)
        if any((directory / name).exists() for name in outputs):
            raise FileExistsError('refusing to overwrite an existing panel or manifest')
        for name, blob in outputs.items():
            with (directory / name).open('xb') as f:
                f.write(blob)
    manifest = json.loads(path.read_bytes())
    for name, blob in regenerate(manifest).items():
        if (directory / (name + '.json')).read_bytes() != blob:
            raise ValueError(f'{name} bytes differ')
        print(name, digest(blob))
    print('manifest', digest(path.read_bytes()))


if __name__ == '__main__':
    main()

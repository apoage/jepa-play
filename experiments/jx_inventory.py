"""Read only canonical independent programs, never forecasts or solver tables."""

from io import BytesIO
from itertools import combinations
import json

import numpy as np

from experiments import a4b_oracle, register_v0
from experiments.a4b_data import functions
from experiments.a4b_families import variants
from jepa_play.a3_panels import digest
from jepa_play.a3_register import LABELS
from jepa_play.jx_truth import register_terminals
from jepa_play.jx_worlds import permutation

PINS = {'a3': 'd94df0df64b63bb508c957f41afa310ba67365ececbd47ebebb3b710a85b4cfe',
        'a4b': 'dcb391581b9dbb4f2ee8fea048650f8e49cc075c55dccb89a5945677c5fe4227'}


def checked(path, expected):
    blob = path.read_bytes()
    if digest(blob) != expected:
        raise ValueError(f'wrong independent bytes: {path.name}')
    return blob


def a3_words(rows):
    return {tuple(word) for row in rows for version in row['words'] for word in version}


def inventory(data, main):
    roots = {k: data / f'{k}-sealed-20270101' for k in PINS}
    a3, a4 = [json.loads(checked(roots[k] / 'manifest.json', PINS[k])) for k in ('a3', 'a4b')]
    if tuple(a3['labels']) != LABELS or tuple(register_v0.LABELS) != LABELS:
        raise ValueError('incompatible alphabet')
    register_terminals([[c] for c in range(12)])
    groups = {}
    topology = set()
    for tag, spec in a3['worlds'].items():
        rows = json.loads(checked(roots['a3'] / spec['file'], spec['sha256']))
        groups['a3_'+tag] = a3_words(rows)
        if tag == 'graph':
            # Necessary isomorphism invariants: supplied root fanout and color depth.
            topology.update((len(v), len(v[0])) for row in rows for v in row['words'])
    if topology != {(2, 5), (2, 6)} or topology & {(8, 7), (8, 8)}:
        raise ValueError('unexpected independent topology')
    seen, used = set(), set()
    for tag, rows, orders in a4b_oracle.families():
        split = 'dev' if tag == 'reserved' else tag
        if tag == 'prior':
            name = '.data/j1703/wt/result/traces.npz'
            with np.load(BytesIO(checked(main / name, a4['archive'][name]))) as prior:
                np.testing.assert_array_equal(rows[:, :8], prior['x'])
                np.testing.assert_array_equal(rows[:, 8:], prior['ops'])
        else:
            name = f'{split}/families.bin'
            if checked(roots['a4b'] / name, a4['sha256'][name]) != rows.tobytes()+orders.tobytes():
                raise ValueError('independent A4 family/order mismatch')
        ops = rows[:, 8:].astype(np.int32)
        groups['a4_'+split] = set().union(*(variants(w) for w in ops))
        used.update(groups['a4_'+split])
        _, counts = functions(ops, seen)
        audit = a4['audit'][tag]
        if counts != audit['functions'] or len(used) != audit['used_variants']:
            raise ValueError('A4 permutation/variant mismatch')
    return groups, sorted(topology)


def overlaps(groups):
    perms = {k: {permutation(w) for w in words} for k, words in groups.items()}
    pairs = {}
    for a, b in combinations(groups, 2):
        words = sorted(groups[a] & groups[b])
        shared = sorted(perms[a] & perms[b])
        pairs[a+':'+b] = dict(words=words, functions=shared)
    return dict(pairs=pairs, counts={k: dict(words=len(v), functions=len(perms[k]))
                                     for k, v in groups.items()})

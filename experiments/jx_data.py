"""JXW-2 | A4b | build | Seal supplied programs, not solved menus.

JEPA_PLAY_MAIN=... python -m experiments.jx_data DATA_PARENT [--check]
The fitter needs only train/. Physical world rows are never hypothesis-reordered.
"""

import argparse
from collections import Counter, defaultdict
from io import BytesIO
import os
from pathlib import Path
import platform

import numpy as np

from experiments.jx_inventory import PINS, inventory, overlaps
from jepa_play import a3_models, jx_worlds as worlds
from jepa_play.a3_panels import ROOT, digest, encode, trace
from jepa_play.a3_register import LABELS, step
from jepa_play.jx_adapter import predictor_inputs
from jepa_play.jx_truth import enumerate_family

OUT = ROOT / '.data/jx'
SOURCES = ('notes/results/jx-joint-protocol.md', 'uv.lock', 'experiments/jx_data.py',
           'experiments/jx_inventory.py', 'experiments/a4b_data.py', 'experiments/a4b_oracle.py',
           'experiments/a4b_families.py', 'experiments/register_v0.py', 'jepa_play/a3_panels.py',
           'jepa_play/a3_models.py', 'jepa_play/a3_register.py', 'jepa_play/a3_worlds.py',
           'jepa_play/jx_worlds.py', 'jepa_play/jx_truth.py', 'jepa_play/jx_adapter.py',
           'tests/test_jx_adapter.py', 'tests/test_jx_truth.py', 'tests/test_jx_data.py')


def array_bytes(array):
    out = BytesIO()
    np.save(out, array, allow_pickle=False)
    return out.getvalue()


def training_batch(families):
    rows = []
    for _, colors, _ in families:
        actions = [row[0] for row in colors]
        for x in range(8):
            paths = [trace(step, x, word) for word in actions]
            if paths[0][-1] != paths[1][-1]:
                rows.append((x, actions, paths))
    starts, actions, paths = zip(*rows)
    return a3_models.Batch(np.eye(8, dtype=np.float32)[list(starts)],
                           np.array(actions, np.int32), np.array(paths, np.int32))


def present(colors, hyp, slot):
    """Evaluator-side ordering of canonical int32 colors for one family."""
    starts = np.tile(np.arange(8, dtype=np.int32), (2, 1))
    if hyp:
        colors = colors[::-1]
    if slot:
        starts, colors = starts[:, ::-1], colors[:, ::-1]
    return predictor_inputs(starts=starts, colors=colors)


def audit(histories, inputs, held):
    strata, multies, prices = Counter(), Counter(), Counter()
    goal_only, pre_goal, prompt = defaultdict(Counter), defaultdict(Counter), Counter()
    copied = first = price_ties = 0
    for h in histories:
        _, _, i, goal, hyp, slot = h['key']
        stratum = h['stratum']
        strata[stratum] += 1
        if len(h['separators']) > 1:
            multies[stratum] += 1
        if stratum in ('1', '2', '3'):
            prices[stratum] += 1
            price_ties += h['separators'].count(min(h['separators'])) > 1
        payload = present(inputs[i], hyp, slot)
        starts = payload['starts']
        visible = (starts.tobytes(), payload['colors'].tobytes())
        for world, target in enumerate(h['targets']):
            copied += int(starts[world ^ hyp, target] == goal)
            first += int(target == 0)
            goal_only[goal, hyp, slot, world][target] += 1
            pre_goal[visible, world][target] += 1
        opening = h['targets'][0] if stratum == 'common' else (
            11 if stratum == 'none' else 7 + int(stratum))
        prompt[opening] += 1
    if held and set(strata) != {'common', '1', '2', '3', 'none'}:
        raise ValueError(f'empty held stratum: {strata}')
    n = 2 * len(histories)
    goal_best = sum(max(c.values()) for c in goal_only.values())
    if (max(copied, first, goal_best) >= n or len(prompt) < 2
            or any(len(c) != 8 for c in pre_goal.values())):
        raise ValueError('prompt, goal, copy or pre-goal shortcut')
    return dict(histories=len(histories), worlds=n, strata=strata, multi_separator=multies,
                honest_prices=prices, honest_credits=sum(int(k)*v for k, v in prices.items()),
                cheapest_price_ties=price_ties, copy_hits=copied, first_hits=first,
                goal_order_world_best=goal_best, prompt_honest_opening_best=max(prompt.values()),
                pre_goal_groups=len(pre_goal))


def panel(split, length, families):
    task = 'route' if split == 'route' else 'register'
    metadata, colors, graphs = zip(*families)
    inputs = np.asarray(colors, np.int32)
    histories, service, truth = [], [], []
    for i, (meta, words, pair) in enumerate(families):
        record, rows, answers = enumerate_family(task, length, i, words, pair)
        for x, (a, b) in enumerate(zip(*words)):
            if [t for t in range(length) if a[t] != b[t]] != [meta['edit']]:
                raise ValueError('wrong edit')
            if [worlds.follow(x, w) for w in (a, b)] != [r[x] for r in record['ends']]:
                raise ValueError('permutation mismatch')
        truth.append(record)
        histories.extend(rows)
        service.extend(answers)
    report = audit(histories, inputs, split != 'train')
    report['destination_ties'] = sum(row.count(g) > 1 for r in truth for row in r['ends']
                                     for g in range(8))
    files = {'metadata.json': encode(metadata), 'colors.npy': array_bytes(inputs),
             'truth.json': encode(truth), 'histories.json': encode(histories),
             'service.npy': array_bytes(np.asarray(service, np.int32))}
    if task == 'route':
        files['graphs.json'] = encode(graphs)
    return files, report, [tuple(row) for r in truth for row in r['ends']]


def build(data, main):
    groups, topology = inventory(data, main)
    forbidden = set().union(*(v for k, v in groups.items() if not k.endswith('_train')))
    files, reports, log, batches = {}, {}, [], {}
    functions = {k: {worlds.permutation(w) for w in words} for k, words in groups.items()}
    for split, (seed, lengths) in worlds.STREAMS.items():
        rng = np.random.Generator(np.random.PCG64(seed))
        if split != 'train':
            forbidden.update(set().union(*groups.values()))
        for length in lengths:
            name = f'{split}/{length}'
            rows, counts = worlds.generate(split, length, rng, forbidden, log)
            words = set().union(*(worlds.keys(c) for _, c, _ in rows))
            if split != 'train' and (len(words) != len(rows)*(16 if split == 'route' else 2)
                                     or any(words & other for other in groups.values())):
                raise ValueError('held word reuse')
            groups[name] = words
            blobs, report, maps = panel(split, length, rows)
            # Route maps are composite hop-to-destination functions, not the
            # permutations of individual words listed in overlap.json.
            report['repeated_maps'] = len(maps) - len(set(maps))
            report['shared_maps'] = {k: len(set(maps) & v) for k, v in functions.items()}
            functions[name] = set(maps)
            if split == 'train':
                batch = batches[length] = training_batch(rows)
                report['predictor_rows'] = len(batch.x)
                for field, array in batch._asdict().items():
                    blobs[field+'.npy'] = array_bytes(array)
            reports[name] = dict(**counts, **report)
            files.update({name+'/'+k: v for k, v in blobs.items()})
    a3_models.validate(batches)
    files['inventory.json'] = encode({k: sorted(v) for k, v in groups.items()})
    files['overlap.json'] = encode(overlaps(groups))
    files['rejected.json'] = encode(log)
    manifest = dict(schema='JXW-2', numpy=np.__version__, python=platform.python_version(),
                    machine=platform.machine(), streams=worlds.STREAMS, rng='PCG64',
                    quota=worlds.QUOTA, exhaustive_l1=66, cap=worlds.CAP, labels=LABELS,
                    independent=PINS, a3_fanout_depth=topology, route_fanout_depth=[[8,7],[8,8]],
                    topology='A3 forks not route graphs; compare full color words only',
                    panels=reports, sources={p: digest((ROOT/p).read_bytes()) for p in SOURCES},
                    sha256={k: digest(v) for k, v in files.items()})
    files['manifest.json'] = encode(manifest)
    return files


def seal(files, root, check):
    if not check:
        root.mkdir(parents=True, exist_ok=False)
        for name, blob in files.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as f:
                f.write(blob)
    names = {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}
    if names != files.keys():
        raise ValueError('unexpected or missing files')
    for name, blob in files.items():
        if (root / name).read_bytes() != blob:
            raise ValueError(f'byte mismatch: {name}')
    return digest(files['manifest.json'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    print(seal(build(args.data, Path(os.environ['JEPA_PLAY_MAIN'])), OUT, args.check))

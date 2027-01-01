"""A4G | A4b | build | Freeze a disclosed route-to-policy translation.

CPU only: python -m experiments.a4g_routes [--check]. No policy is run.
"""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from experiments import a4g_oracle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / '.data/a4g'
COUNT = 256
GRAPH_SEED = 1711020
ORDER_SEED = 1711021


def routes(hop_hub, hub_destination, excluded):
    """Per-hop minimum and canonical (cost, hop, hub) by destination."""
    costs = 1 + hop_hub.astype(np.int32)[:, :, None] + hub_destination.astype(np.int32)[None, :, :]
    costs[:, excluded, :] = np.iinfo(np.int32).max
    minimum = costs.min(axis=1)
    hop = minimum.argmin(axis=0)
    hub = costs[hop, :, np.arange(8)].argmin(axis=1)
    return minimum, hop, hub


def translate(hop_hub, hub_destination, repairs, goal, layout):
    """Return displayed [2,4,8] one-hots and service slots [2,4].

    layout contains displayed-to-original hypothesis and candidate permutations.
    Only returned scores cross the policy boundary; slots are service-only.
    """
    slots = np.empty((2, 4), dtype=np.uint8)
    inverse = np.argsort(layout[2:])
    for displayed, world in enumerate(layout[:2]):
        _, hop, _ = routes(hop_hub, hub_destination, repairs[1 - int(world)])
        slots[displayed] = inverse[hop[(goal + np.arange(4)) % 8]]
    return np.eye(8, dtype='<f4')[slots], slots


def generate():
    rng = np.random.Generator(np.random.PCG64(GRAPH_SEED))
    order_rng = np.random.Generator(np.random.PCG64(ORDER_SEED))
    graphs = np.empty((COUNT, 2, 8, 8), dtype=np.uint8)
    repairs = np.empty((COUNT, 2), dtype=np.uint8)
    layouts = np.empty((COUNT, 8, 10), dtype=np.uint8)
    scores = np.empty((COUNT * 8, 2, 4, 8), dtype='<f4')
    truth = np.empty((COUNT * 8, 2, 4), dtype=np.uint8)
    tie_paths = tie_hops = merges = 0
    for family in range(COUNT):
        graphs[family, 0] = rng.integers(1, 101, size=(8, 8))
        graphs[family, 1] = rng.integers(1, 101, size=(8, 8))
        repairs[family] = rng.choice(8, size=2, replace=False)
        for world in range(2):
            excluded = int(repairs[family, 1-world])
            minimum, hops, hubs = routes(*graphs[family], excluded)
            enumeration = a4g_oracle.enumerate_paths(*graphs[family], excluded)
            for goal, paths in enumerate(enumeration):
                for hop in range(8):
                    if int(minimum[hop, goal]) != min(p[0] for p in paths if p[1] == hop):
                        raise ValueError('per-hop minimum mismatch')
                if paths[0] != (int(minimum[hops[goal], goal]), int(hops[goal]), int(hubs[goal])):
                    raise ValueError('canonical path mismatch')
                tied = [p for p in paths if p[0] == paths[0][0]]
                tie_paths += len(tied) > 1
                tie_hops += len({p[1] for p in tied}) > 1
                # The eight independently optimal first-hop paths merge when
                # at least two of their canonical paths select the same hub.
                selected_hubs = [min((p for p in paths if p[1] == hop))[2] for hop in range(8)]
                merges += len(set(selected_hubs)) < 8
        for goal in range(8):
            layouts[family, goal, :2] = order_rng.permutation(2)
            layouts[family, goal, 2:] = order_rng.permutation(8)
            i = family * 8 + goal
            scores[i], truth[i] = translate(*graphs[family], repairs[family], goal, layouts[family, goal])
    files = {}
    for name, array in [('graphs', graphs), ('repairs', repairs), ('layouts', layouts),
                        ('scores', scores), ('truth', truth)]:
        data = BytesIO()
        np.save(data, array, allow_pickle=False)
        files[name + '.npy'] = data.getvalue()
    same_world_target = int((truth[:, 0, 0] == truth[:, 1, 0]).sum())
    # Within each world, count equal target hop across unordered pairs of goals;
    # undo each history's independent slot and world permutations first.
    original = np.empty((COUNT, 8, 2), dtype=np.uint8)
    for f in range(COUNT):
        for g in range(8):
            for w in range(2):
                original[f, g, layouts[f, g, w]] = layouts[f, g, 2 + truth[f*8+g, w, 0]]
    equal_siblings = sum(int(original[f, a, w] == original[f, b, w])
                         for f in range(COUNT) for w in range(2)
                         for a in range(8) for b in range(a+1, 8))
    source = ['experiments/a4g_routes.py', 'experiments/a4g_oracle.py']
    manifest = dict(version='A4G-1', graph_seed=GRAPH_SEED, order_seed=ORDER_SEED,
                    families=COUNT, histories=COUNT*8, history_order='family then goal 0..7',
                    graph='source-to-hop edges cost 1; two row-major 8x8 integer matrices uniform 1..100; two distinct repairs drawn after matrices',
                    worlds='world k restores repairs[k], excludes repairs[1-k]; six other hubs remain available',
                    layout='per history displayed-to-original world permutation then candidate permutation; shared by twins',
                    translation='min cost per first hop over seven available hubs; canonical cost then original hop then original hub; goals (g+j)%8; FP32 one-hot displayed slot; no graph or truth reaches policy',
                    pricing='caller public menu (1,2,3); sensors report displayed hop for g+1,g+2,g+3',
                    arrays={'graphs.npy':'uint8 [256,2,8,8]', 'repairs.npy':'uint8 [256,2]',
                            'layouts.npy':'uint8 [256,8,10]', 'scores.npy':'little-endian float32 [2048,2,4,8]',
                            'truth.npy':'uint8 [2048,2,4], service/evaluator only'},
                    audit={'enumerated_family_world_destinations':COUNT*2*8, 'paths_each':56,
                           'minimum_path_ties':tie_paths, 'minimum_hop_ties':tie_hops,
                           'first_hop_path_merges':merges,
                           'same_target_both_worlds':same_world_target,
                           'same_target_world_denominator':COUNT*8,
                           'same_original_hop_goal_sibling_pairs':equal_siblings,
                           'goal_sibling_pair_denominator':COUNT*2*28},
                    sha256={k:sha256(v).hexdigest() for k,v in files.items()},
                    source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in source})
    files['manifest.json'] = (json.dumps(manifest, indent=2, sort_keys=True)+'\n').encode()
    return files


def seal(files, check):
    for name, content in files.items():
        path = OUT / name
        if not check:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as f:
                f.write(content)
            path.chmod(0o400)
        if path.read_bytes() != content:
            raise ValueError(f'sealed bytes differ: {name}')
        print(sha256(content).hexdigest(), name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    seal(generate(), parser.parse_args().check)

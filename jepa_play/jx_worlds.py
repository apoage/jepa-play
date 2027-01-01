"""JXW-2 | A4b | build | Do supplied route repairs support the register interface?

Environment only. Keys are complete opcode tuples; the source edge is uncolored.
"""

from collections import Counter
from itertools import combinations

import numpy as np

from .a3_worlds import graph_adjacency

STREAMS = {'train': (73101, (1, 2, 3, 4)), 'register': (73102, (7, 8)),
           'route': (73103, (7, 8))}
CAP = 100_000
QUOTA = 128
NEXT = graph_adjacency().tolist()


def follow(x, word):
    for c in word:
        x = NEXT[c][x]
    return x


def permutation(word):
    return tuple(follow(x, word) for x in range(8))


def edit(rng, word):
    i = int(rng.integers(len(word), dtype=np.int64))
    c = int(rng.integers(11, dtype=np.int64))
    other = word.copy()
    other[i] = c + (c >= word[i])
    return other, i


def proposals(rng, split, length):
    if length == 1:
        for a, b in combinations(range(12), 2):
            yield [[a], [b]], None, 0
        return
    for _ in range(CAP):
        if split == 'train':
            first = rng.choice(12, 2, replace=False).tolist()
            tail = rng.integers(12, size=length-1, dtype=np.int64).tolist()
            yield [[c, *tail] for c in first], None, 0
        else:
            arms = None
            if split == 'route':
                arms = rng.integers(12, size=(8, length-3), dtype=np.int64).tolist()
            a = rng.integers(12, size=3 if arms else length, dtype=np.int64).tolist()
            b, pos = edit(rng, a)
            yield [a, b], arms, pos + (length-3 if arms else 0)


def candidates(words, arms):
    return [[arm + word for arm in arms] if arms else [word] * 8 for word in words]


def keys(colors):
    return {tuple(w) for row in colors for w in row}


def rejection(words, arms, seen, forbidden):
    if arms:
        if len(set(map(tuple, arms))) != 8:
            return 'duplicate_arm'
        exits = tuple(follow(i, w) for i, w in enumerate(arms))
        if len(set(exits)) != 8:
            return 'exit_collision'
        if any(exits == permutation(w) for w in arms):
            return 'common_program'
    if sum(a != b for a, b in zip(*map(permutation, words))) < 2:
        return 'coincident'
    if not arms and frozenset(map(tuple, words)) in seen:
        return 'duplicate_pair'
    if not forbidden.isdisjoint(keys(candidates(words, arms))):
        return 'word_overlap'
    return None


def graph(arms, suffix):
    """One reachable node per private step, then all eight lanes at each bank layer."""
    hops = [f'p{i}:0' for i in range(8)]
    edges, labels, lanes = {'s': hops}, {}, {}
    for i, arm in enumerate(arms):
        x = i
        for t, c in enumerate(arm):
            node = f'p{i}:{t}'
            lanes[node] = x
            x = NEXT[c][x]
            edges[node] = [f'p{i}:{t+1}' if t+1 < len(arm) else f'b0:{x}']
            labels[node] = c
    for t, c in enumerate(suffix):
        for x in range(8):
            node = f'b{t}:{x}'
            edges[node] = [f'b{t+1}:{NEXT[c][x]}']
            labels[node] = c
    return dict(edges=edges, labels=labels, lanes=lanes, source='s', hops=hops,
                terminals={f'b3:{i}': i for i in range(8)})


def generate(split, length, rng, forbidden, log):
    quota = 66 if length == 1 else QUOTA
    seen, accepted, rejects = set(), [], Counter()
    before = rng.bit_generator.state
    for attempt, (words, arms, pos) in enumerate(proposals(rng, split, length)):
        reason = rejection(words, arms, seen, forbidden)
        if reason:
            rejects[reason] += 1
            log.append([split, length, attempt, reason])
            continue
        colors = candidates(words, arms)
        if split == 'train':
            seen.add(frozenset(map(tuple, words)))
        else:
            forbidden.update(keys(colors))
        graphs = [graph(arms, w) for w in words] if arms else None
        accepted.append((dict(ordinal=len(accepted), attempt=attempt, edit=pos), colors, graphs))
        if len(accepted) == quota:
            return accepted, dict(before=before, after=rng.bit_generator.state,
                                  accepted=quota, attempts=attempt+1, rejected=rejects)
    raise ValueError(f'{split}/{length} quota shortfall: {len(accepted)}, {rejects}')

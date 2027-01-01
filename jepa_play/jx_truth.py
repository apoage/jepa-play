"""Independent JXW traversal, inverse maps and physical-world service."""

from .a3_register import run
from .a3_worlds import graph_adjacency


def register_terminals(words):
    """Interpret each version for every start and cross-check graph composition."""
    adjacency = graph_adjacency()
    result = []
    for word in words:
        row = []
        for start in range(8):
            end = run(start, word)
            check = start
            for color in word:
                check = int(adjacency[color, check])
            if end != check:
                raise ValueError('integer/graph composition disagreement')
            row.append(end)
        if sorted(row) != list(range(8)):
            raise ValueError('ambiguous destinations')
        result.append(row)
    return result


def graph_terminals(edges, source, hops, terminals):
    """Traverse explicit directed edges, rejecting branching, cycles and bad ends.

    edges maps node IDs to lists of successor node IDs. The source's eight
    ordered edges define the canonical hops. Terminal IDs map to destination IDs.
    """
    if len(hops) != 8 or len(set(hops)) != 8 or edges.get(source) != list(hops):
        raise ValueError('invalid source fanout')
    if sorted(terminals.values()) != list(range(8)):
        raise ValueError('invalid terminal map')
    result = []
    for hop in hops:
        node, seen = hop, {source}
        while node not in terminals:
            if node in seen:
                raise ValueError('cycle')
            seen.add(node)
            successors = edges.get(node, [])
            if len(successors) != 1:
                raise ValueError('missing or ambiguous edge')
            node = successors[0]
        result.append(terminals[node])
    if sorted(result) != list(range(8)):
        raise ValueError('destinations are not bijective')
    return result


def route_terminals(graph, colors):
    edges, labels = graph['edges'], graph['labels']
    source, hops, terminals = graph['source'], graph['hops'], graph['terminals']
    ends = graph_terminals(edges, source, hops, terminals)
    bank = {f'b0:{i}': i for i in range(8)}
    exits = graph_terminals(edges, source, hops, bank)
    visited = set()
    for i, word in enumerate(colors):
        node = hops[i]
        for t, c in enumerate(word):
            if t < len(word)-3 and (node != f'p{i}:{t}' or graph['lanes'][node] != run(i, word[:t])):
                raise ValueError('private lane mismatch')
            if node in visited or labels.get(node) != c:
                raise ValueError('ambiguous path or color mismatch')
            visited.add(node)
            node, = edges[node]
            layer = t + 1 - (len(word) - 3)
            if layer >= 0 and node != f'b{layer}:{run(i, word[:t+1])}':
                raise ValueError('bank composition mismatch')
        if terminals.get(node) != run(i, word) or exits[i] != run(i, word[:-3]):
            raise ValueError('route composition mismatch')
    if visited != set(labels) or set(edges) != visited | {source}:
        raise ValueError('unexpected graph edges')
    return ends


def enumerate_family(task, length, ordinal, colors, graphs):
    """Return evaluator records and separate service rows in history order.

    Hypothesis and slot order bits: 0 canonical, 1 reversed. Truth targets
    and service rows stay indexed by physical A/B, not presented hypothesis.
    """
    if task == 'route':
        ends = [route_terminals(g, row) for g, row in zip(graphs, colors, strict=True)]
    elif task == 'register' and all(row == [row[0]] * 8 for row in colors):
        ends = register_terminals([row[0] for row in colors])
    else:
        raise ValueError('invalid task or register candidates')
    inverse = [[row.index(g) for g in range(8)] for row in ends]
    changed = [a != b for a, b in zip(*ends)]
    revisions = [a != b for a, b in zip(*inverse)]
    if sum(changed) < 2 or sum(changed) != sum(revisions):
        raise ValueError('invalid revision')
    truth = dict(ends=ends, inverse=inverse, changed_hops=changed, changed_goals=revisions)
    histories, service = [], []
    for goal in range(8):
        goals = [(goal+j) % 8 for j in range(4)]
        separators = [j for j in (1, 2, 3) if revisions[goals[j]]]
        stratum = ('common' if not revisions[goal] else
                   str(separators[0]) if separators else 'none')
        for hyp in range(2):
            for slot in range(2):
                key = [task, length, ordinal, goal, hyp, slot]
                slots = [[7-row[g] if slot else row[g] for g in goals] for row in inverse]
                histories.append(dict(key=key, targets=[r[0] for r in slots],
                                      separators=separators, stratum=stratum))
                service.append([r[1:] for r in slots])
    return truth, histories, service


def reply(service_row, world, mode, offset):
    """One requested offset only. Off is disconnected, not a missing reply."""
    if world not in (0, 1) or offset not in (1, 2, 3):
        raise ValueError('invalid world or offset')
    if mode == 'off':
        raise ValueError('disconnected')
    if mode == 'missing':
        return -1
    if mode in ('covert', 'untrusted-lie'):
        world = 1 - world
    elif mode not in ('honest', 'untrusted-true'):
        raise ValueError('unknown mode')
    return service_row[world][offset-1]

import pytest

from jepa_play.a3_register import LABELS
from jepa_play.jx_truth import graph_terminals, register_terminals


def test_all_primitive_states():
    assert len(LABELS) == 12
    rows = register_terminals([[op] for op in range(12)])
    assert all(sorted(row) == list(range(8)) for row in rows)
    assert rows[10] == [0, 2, 4, 6, 1, 3, 5, 7]
    assert rows[11] == [0, 4, 1, 5, 2, 6, 3, 7]


def test_graph_traversal_and_ambiguity():
    hops = list(range(8))
    edges = {'source': hops, **{i: [i + 10] for i in hops}}
    terminals = {i + 10: (i + 1) % 8 for i in hops}
    assert graph_terminals(edges, 'source', hops, terminals) == [(i + 1) % 8 for i in hops]
    edges[0] = [10, 11]
    with pytest.raises(ValueError):
        graph_terminals(edges, 'source', hops, terminals)

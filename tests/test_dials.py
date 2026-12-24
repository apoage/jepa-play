import itertools

import numpy as np

from experiments import dials as d


def test_no_matching_pair_in_training():
    for a in d.ACTIONS:
        for before, after in d.examples(a):
            assert before[0] != before[1] and after[0] != after[1]


def test_facts_are_optional_and_observations_win():
    assert d.observe(3, 0, "fox", {"fox": 2}) == (3, 0)
    assert d.observe(3, None, "fox", {"fox": 0}) == (3, 0)
    assert d.observe(3, None, "fox", {}) is None
    assert d.decode(None) is None
    assert d.decode(np.zeros(10)) is None


def test_rollouts_compose_on_unseen_pairs():
    # Test the rollout using known permutations, independently of local exports.
    swap = np.eye(10)[np.roll(np.arange(10), 5)]
    tick = np.eye(10)[[1, 2, 3, 4, 0, 5, 6, 7, 8, 9]]
    maps = {"tick": tick, "swap": swap}
    for i in range(d.N):
        for seq in itertools.product(d.ACTIONS, repeat=d.STEPS):
            x = y = i
            for action in seq:
                if action == "tick":
                    x = (x + 1) % 5
                else:
                    x, y = y, x
            assert d.decode(d.rollout(maps, (i, i), seq)) == (x, y)


def test_sensor_edges_exclude_test_inputs_and_outputs():
    from experiments import dial_encoder as e
    assert len(e.edges()) == 35
    for src, a, dst in e.edges():
        assert d.step(e.KNOWN[src], d.ACTIONS[a]) == e.KNOWN[dst]
        for x, y in (e.KNOWN[src], e.KNOWN[dst]):
            assert x != y
    assert len(np.unique(e.sensors(), axis=0)) == 25

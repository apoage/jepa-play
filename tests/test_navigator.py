import numpy as np

from experiments.harvest import parse
from experiments.multitoken import pool
from jepa_play import navigator as n


def test_name_pool_ignores_magnitude_and_uses_extra_forms_only_when_requested():
    pieces = {"X": [[0, 1], [1]]}
    vectors = {0: np.array([100., 0]), 1: np.array([0., .1])}
    np.testing.assert_allclose(pool(pieces, vectors, False)["X"], np.sqrt(.5)*np.ones(2))
    assert pool(pieces, vectors, True)["X"][1] > .8


def test_index_rejects_conflicts_and_missing_values():
    mem = n.Memory([("A", "B", "C"), ("D", "B", None)])
    assert mem.lookup(1, "b") is None
    assert mem.follow("B", (1, 2)) == ["B", None]
    assert mem.lookup(2, "D") is None
    assert n.key("  Bogotá") == "bogota"


def test_reject_malformed_completions():
    assert parse({"country":"A", "completion":" B | C"}) == ("A", "B", "C")
    for s in ("", "b", "a | b | c", "b\ntext | c"):
        assert parse({"country":"A", "completion":s}) == ("A", None, None)


def test_one_step_examples_and_frozen_predictor():
    examples = n.observations([("A", "B", "C")])
    assert len(examples) == 16
    assert all(not (s == 1 and t == 2) for s, _, t in examples)
    nav = n.Navigator(np.eye(4), np.zeros((4, 4, 4)))
    for s, a, t in examples:
        nav.maps[a, s, t] = 1
    assert nav.plan(1, 2, 1) is None
    assert nav.plan(1, 2) == (1, 2)
    assert nav.plan(2, 1) == (3, 0)
    assert nav.query(n.Memory([("F","G","H")]), "G", 1, 2) == "H"
    assert nav.query(n.Memory(), "G", 1, 2) is None


def test_local_decoder_threshold_and_fallback():
    familiar = n.Familiar(np.zeros((4, 16, 16)), ["A"], np.stack([n.name_code("A", 16)]))
    assert n.Combined(familiar).follow("B", (1,)) == ["B", None]
    external = n.Memory([("A", "B", "C")])
    assert n.Combined(familiar, external).follow("B", (1, 2)) == ["B", "A", "C"]


def test_saved_atlas_can_run_without_model_or_training_data():
    import json
    from pathlib import Path
    from tools.ro02_probe.fresh import FRESH
    from experiments.harvest import DIRECT, TWO, measure

    root = Path(__file__).resolve().parents[1]
    facts = json.loads((root / "notes/results/atlas-facts.json").read_text())
    report = json.loads((root / "notes/results/harvest.json").read_text())
    mem = n.Memory(facts)
    test = [row.split()[:3] for row in FRESH]

    def replay(x, s, g):
        return mem.follow(x, report["plans"][f"{s}->{g}"])[-1]

    for tasks, name in [(DIRECT, "direct"), (TWO, "two_hop")]:
        result = measure(replay, test, tasks)
        assert result["total"] == 110 and result["strict"] == report["results"][name]["strict"]


def test_swapped_fact_changes_answer_without_changing_plan():
    examples = n.observations([("A", "B", "C")])
    nav = n.Navigator(np.eye(4), np.zeros((4, 4, 4)))
    for s, a, t in examples:
        nav.maps[a, s, t] = 1
    assert [nav.query(n.Memory([("A", "B", x)]), "B", 1, 2) for x in ["C", "D", None]] == ["C", "D", None]

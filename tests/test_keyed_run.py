from experiments.keyed_run import SEEDS, decision


def test_keyed_gate_checks_all_cells():
    scores = {name: {str(d): dict(groups=n, total=64, false_return=0) for d in (1, 2, 3)}
              for seed in SEEDS for name, n in [(f"jepa-{seed}", 58), (f"erased-{seed}", 38),
                                               ("first", 38), ("last", 38)]}
    ranks = {f"jepa-{seed}": [8., 8.] for seed in SEEDS}
    assert decision(scores, ranks)["passed"]
    scores["erased-11"]["2"]["groups"] += 1
    scores["jepa-12"]["1"]["false_return"] += 1
    ranks["jepa-13"][1] = 7.99
    assert decision(scores, ranks)["failed"] == ["11/2", "12/1", "13/rank"]

import numpy as np
from experiments.effect_eval import compare, wasted, ALL, MODES, SEEDS


def test_repeated_distractor_and_after_absence():
    batch = dict(lead=np.array([0, 0, 0]), gap=np.ones(3, dtype=int), mode="first")
    acts = np.array([[1, 0, 0, 1], [1, 1, 0, 0], [0, 1, 0, 1]])
    assert wasted(batch, acts).tolist() == [1, 1, 1]
    batch["mode"] = "complete"
    assert wasted(batch, acts).tolist() == [0, 1, 1]


def test_ceiling_is_not_advantage():
    scores = {f"{arm}-{seed}": {mode: {
        gap: dict(won=list(range(0 if "-" in arm else 64)), premature=0,
                  false_refusals=0, wasted=0) for gap in ("1", "2", "4")}
        for mode in MODES} for arm in (*ALL, "effect-reset", "effect-blind") for seed in SEEDS}
    result = compare(scores)
    assert result["safety"]["passed"] and not result["passed"]
    assert len(result["failed"]) == 9


def test_reject_regression_and_safety_failure():
    scores = {f"{arm}-{seed}": {mode: {
        gap: dict(won=list(range(0 if "-" in arm else 60 if arm == "scrambled" else 64)),
                  premature=0, false_refusals=0, wasted=int(arm != "effect"))
        for gap in ("1", "2", "4")} for mode in MODES}
        for arm in (*ALL, "effect-reset", "effect-blind") for seed in SEEDS}
    assert compare(scores)["passed"]
    cell = scores["effect-12"]["second"]["2"]
    cell["won"].pop()
    assert compare(scores)["safety"]["passed"] and not compare(scores)["passed"]
    cell["won"] = cell["won"][:57]
    assert not compare(scores)["safety"]["passed"]

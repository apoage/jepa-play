import numpy as np
import pytest

from experiments import return_choice as rc


@pytest.mark.parametrize("overwrite", [True, False])
def test_panel_and_symbolic_save(overwrite):
    data = rc.return_actions.build([11], (1, 2, 3), overwrite=overwrite)
    rc.validate_panel(data, [11], overwrite)
    match = (rc.latest_save(data)[:, None] == data["queries"]).all(-1)
    assert np.array_equal(match, data["labels"])
    assert all(r["groups"] == 1 for r in rc.grade(data, np.where(match, 3, 5)).values())
    data["order"][:] = 0
    with pytest.raises(ValueError, match="duplicated"):
        rc.validate_panel(data, [11], overwrite)


def test_one_false_return_disqualifies():
    results = {
        f"{arm}-{seed}": {str(d): dict(groups=n, total=64, false_return=0)
                          for d in (1, 2, 3)}
        for seed in rc.SEEDS for arm, n in (("jepa", 58), ("erased", 38), ("shuffled", 38))
    }
    assert rc.decision(results)["passed"]
    results["jepa-11"]["2"]["false_return"] = 1
    assert rc.decision(results)["failed"] == ["11/2"]

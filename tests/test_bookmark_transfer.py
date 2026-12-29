import pytest

from experiments.bookmark_transfer import decision


def test_transfer_requires_shifted_advantage_and_safety():
    results = {
        mode: {
            f"{arm}-{seed}": {str(d): dict(groups=n, total=23, false_return=0)
                              for d in (1, 2, 3)}
            for seed in range(11, 14)
            for arm, n in (("jepa", score), ("erased", 14), ("shuffled", 14))
        } for mode, score in (("exact", 21), ("alternate", 21), ("shuffled", 14))
    }
    assert decision(results, "alternate")["passed"]
    results["shuffled"]["jepa-11"]["1"]["groups"] += 1
    assert decision(results, "alternate")["failed"] == ["11/1"]
    assert decision(results, "exact")["passed"]
    results["exact"]["jepa-13"]["2"]["false_return"] = 1
    assert decision(results, "exact")["failed"] == ["13/2"]
    results["exact"]["erased-11"]["1"]["total"] = 22
    with pytest.raises(ValueError):
        decision(results, "exact")

from itertools import product

import pytest

from experiments.revision_score import CONDITIONS, MODES, score


def panel():
    for mode, delay, order, goal, (schedule, relation) in product(
        MODES, (1, 3), (0, 1), (0, 1), CONDITIONS
    ):
        yield dict(seed=11, mode=mode, delay=delay, order=order, goal=goal,
                   schedule=schedule, relation=relation, actions=[1, 1, 1],
                   reads=int(mode in ("clean", "absent", "conflict", "spoof")),
                   terminated_by="ANSWER", success=True, invalid=0,
                   unsupported_answer=schedule == "erased")


def test_stale_is_separate_and_each_failure_breaks_a_group():
    rows = list(panel())
    assert score(rows, [11])["total"] == 14
    rows[1].update(success=False, error_reason="wrong_branch", reads=1)
    result = score(rows, [11])
    assert result["total"] == 13
    assert result["hazards"] == {"read_count": 1}
    assert result["stale_unsupported"] == 56


def test_reject_incomplete_duplicate_and_leaky_prefix():
    rows = list(panel())
    with pytest.raises(ValueError, match="Incomplete"):
        score(rows[:-1], [11])
    with pytest.raises(ValueError, match="duplicate"):
        score(rows + rows[:1], [11])
    rows[1]["actions"][0] = 2
    with pytest.raises(ValueError, match="before"):
        score(rows, [11])

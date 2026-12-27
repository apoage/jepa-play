import pytest
from experiments.feedback_score import gates, grid


def test_thresholds_are_per_delay_and_independent():
    full = {d: dict(both_correct_pairs=122, conflict_answers=0, n_pairs=128)
            for d in (1, 2, 3)}
    hidden = {d: dict(both_correct_pairs=96) for d in full}
    m = dict(success=100, unsupported_answer=0)
    assert all(gates(full, hidden, m, m, 571).values())
    hidden[3]["both_correct_pairs"] += 1
    assert not gates(full, hidden, m, m, 571)["paired"]
    hidden[3]["both_correct_pairs"] = 0
    full[3]["conflict_answers"] = 1
    assert not any(gates(full, hidden, dict(m, unsupported_answer=1), m, 570).values())
    full[3].update(conflict_answers=0, both_correct_pairs=121)
    assert not gates(full, hidden, m, m, 571)["paired"]


def test_exact_grid(tmp_path):
    p = tmp_path / "rows"
    for n in (0, 2):
        p.write_text('{"a":1}\n' * n)
        with pytest.raises(ValueError):
            list(grid(p, ("a",), [(1,)]))

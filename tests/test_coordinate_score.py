from experiments.coordinate_score import gates


def test_predeclared_thresholds():
    pairs = {str(d): dict(both_correct_pairs=122, conflict_answers=0)
             for d in (1, 2, 3)}
    memory = dict(success=2662, unsupported_answer=0)
    assert all(gates(memory, memory, 571, pairs).values())
    pairs["3"]["both_correct_pairs"] -= 1
    pairs["1"]["conflict_answers"] += 1
    worse = dict(success=2661, unsupported_answer=1)
    assert not any(gates(worse, memory, 570, pairs).values())

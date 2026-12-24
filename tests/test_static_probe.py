import numpy as np

from tools.ro02_probe import probe


def test_single_token_coverage_and_null():
    tokens = ["Ġ"+word for row in probe.PAIRS[:15] for word in row.split()]
    table = np.eye(15).repeat(2, axis=0)
    good = probe.evaluate(tokens, table.__getitem__)
    assert good["eligible"] == good["correct"] == 15
    assert good["passed"] and good["prefix"] == "Ġ"
    table[:] = 1
    tied = probe.evaluate(tokens, table.__getitem__)
    assert tied["correct"] == 0 and not tied["passed"]
    assert not probe.evaluate([], table.__getitem__)["passed"]

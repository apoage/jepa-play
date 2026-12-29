from types import SimpleNamespace
import pytest
from experiments import qwen_outcomes as probe


class Chars:
    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return SimpleNamespace(ids=[ord(c) for c in text])

    def decode(self, ids, *, skip_special_tokens):
        assert not skip_special_tokens
        return ''.join(map(chr, ids))


def test_round_trip_and_answer_isolation():
    args = (Chars(), probe.base.ALLOWED_MODELS[0])
    case = dict(prompt='put names in order', candidates=list('abcdef'))
    _, options = probe.prepare(*args, case)
    assert options.shape == (6, 1)
    for invalid in [dict(case, correct=3), dict(case, candidates=list('abcdee')),
                    dict(case, candidates=['ab', *list('cdefg')])]:
        with pytest.raises(ValueError):
            probe.prepare(*args, invalid)


def test_ties_abstain():
    assert probe.choose([-1., -2., -2., -2., -2., -3.]) == 0
    assert probe.choose([1.] * 6) is None
    with pytest.raises(ValueError):
        probe.choose([float('nan')] * 6)

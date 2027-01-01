import pytest

from experiments import stream_measure as m


def test_rejects_missing_reordered_and_changed_content():
    reference = (['one', 'two'], [1, 2])
    expected = [(0, 0), (0, 1)]
    m.check(reference, *reference, expected, [], 'off')
    m.check(reference, *reference, expected, expected, 'normal')
    for actual in (expected[:-1], expected[::-1]):
        with pytest.raises(ValueError, match='dropped or reordered'):
            m.check(reference, *reference, expected, actual, 'normal')
    for text, decisions in ((['bad', 'two'], [1, 2]), (reference[0], [1, 3])):
        with pytest.raises(ValueError, match='text or decisions'):
            m.check(reference, text, decisions, expected, expected, 'blocked')


def test_interleave_and_aggregates(monkeypatch):
    order = []
    def fake(path, mode, state):
        order.append(mode)
        return dict(text=['a'], decisions=[1], expected=[(0, 0)],
                    actual=[] if mode == 'off' else [(0, 0)], first=.1, final=.2,
                    drain=.01, peak=1, blocked=mode == 'blocked', elapsed=.3)
    monkeypatch.setattr(m, 'trial', fake)
    result = m.measure('a3', repeats=4)
    assert order == list(m.MODES) * 2 + ['normal', 'slow', 'blocked', 'off'] + [
        'slow', 'blocked', 'off', 'normal', 'blocked', 'off', 'normal', 'slow']
    assert result['cells']['off']['ordered_coverage'] is None
    assert result['cells']['blocked']['blocked_through_text']
    assert result['cells']['normal']['segments_per_s'] == pytest.approx(5)


def test_real_a3_blocked():
    result = m.measure('a3', repeats=1)
    assert result['cells']['blocked']['blocked_through_text']
    assert result['cells']['blocked']['ordered_coverage'] == 1
    assert len({c['text_sha256'] for c in result['cells'].values()}) == 1

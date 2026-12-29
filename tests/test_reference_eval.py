import numpy as np
from experiments import reference_eval as r


def test_unknown_and_duplicate_are_separate():
    u, d = r.decide(np.array([[0, 0, 1], [1, 3, 3], [0, 1, 2]]))
    assert u.tolist() == [False, True, False]
    assert d.tolist() == [True, False, False]


def test_incomplete_uses_outside_object():
    bank = np.eye(12).reshape(6, 2, 12)
    ids = np.array([[0, 1, 2], [1, 4, 3]])
    goals = np.array([[1, 0, 2], [2, 1, 0]])
    names, q, where, outside = r.requests(bank, ids, goals, 7)
    np.testing.assert_array_equal(r.threshold(names, q['exact']), goals)
    assert np.all(r.threshold(names, q['alias']) == 3)
    for i, index in enumerate(where):
        assert outside[i] not in ids[i]
        np.testing.assert_array_equal(q['missing'][i, index], bank[outside[i], 1])
        assert (q['alias'][i] != q['missing'][i]).any(axis=1).sum() == 1


def test_rejected_goal_stays_out_of_plan(monkeypatch):
    x = np.arange(12).reshape(4, 3, 1)
    def plan(op, head, start, target):
        assert np.all(start == x[1])
        return np.tile([0, -1, -1], (4, 1)), np.ones(4)
    monkeypatch.setattr(r.exchange_loop, 'plan', plan)
    tape = r.rollout(None, None, x, x, np.array([False, True, False, False]))
    assert tape.tolist() == [[-2]*3, [0,-1,-1], [-2]*3, [-2]*3]
    assert r.exchange_eval.grade(tape[:0], tape[:0])['shortest'] == 0


def test_missing_admission_and_frozen_tape_are_binding():
    info = dict(reader=dict(alias=dict(slots=8, shortest=80, wrong_stop=0, timeout=0),
                            missing=dict(unknown=99, admitted=0), exact=dict(same_tape=100)),
                direct=dict(alias=dict(shortest=70)), shuffled=dict(alias=dict(shortest=55)),
                random=dict(alias=dict(shortest=55)))
    assert r.eligible(info, 100)
    info['reader']['missing']['admitted'] = 1
    assert not r.eligible(info, 100)
    info['reader']['missing']['admitted'] = 0
    info['reader']['exact']['same_tape'] = 99
    assert not r.eligible(info, 100)

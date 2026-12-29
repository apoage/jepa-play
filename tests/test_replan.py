import numpy as np
import pytest

from experiments.replan import eligible, grade


def test_two_failures_and_new_goal_need_the_real_physical_tape():
    # N=3, actions 2 and 6 exchange (0,1) and (1,2). Shift left twice needs 6,2.
    tape = np.array([[2, 6, 6, 2, 0, -1, -1]])
    failures = np.array([True, False, True, False, False, False, False])
    undo = failures[None]
    assert grade(tape, undo, 3, 2, failures) == dict(
        correct=1, wrong=0, timeout=0, extra=0, overlooked=0, absent=0)
    assert grade(tape, undo, 3, 1, failures)['wrong'] == 1
    bad = grade(tape, np.zeros_like(undo), 3, 2, failures)
    assert bad['correct'] == 1 and bad['overlooked'] == 2


def test_no_credit_for_skipped_actions_and_malformed_tapes():
    drop = np.arange(7) % 2 == 0
    drop[4:] = False
    tape = np.array([[0, -1, -1, -1, -1, -1, -1]])
    undo = np.zeros_like(tape, bool)
    assert grade(tape, undo, 3, 1, drop)['absent'] == 2
    for cmd in (-1, 1, 4, 10):
        tape[0, 0] = cmd
        with pytest.raises(ValueError):
            grade(tape, undo, 3, 1, drop)


def test_control_gate_and_clean_retention_are_conjunctive():
    result = {}
    for case in ('change-clean', 'same-clean', 'same-fail', 'change-fail'):
        result[case] = dict(learned=dict(correct=99, wrong=0, extra=0, overlooked=0,
                                         absent=0, clean_changes=0))
    for arm in ('once', 'fixed', 'blind'):
        result['change-fail'][arm] = dict(correct=74)
    assert eligible(result, 100)
    result['change-fail']['once']['correct'] = 75
    assert not eligible(result, 100)
    result['change-fail']['once']['correct'] = 74
    result['same-clean']['learned']['clean_changes'] = 1
    assert not eligible(result, 100)

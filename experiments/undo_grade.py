"""Replay physical exchanges separately from the controller's internal rollback."""
import numpy as np


def replay(tape, rollback, goal, miss):
    if type(miss) is not int or miss not in (0, 1, 2):
        raise ValueError('invalid miss')
    g, tape, rollback = map(np.asarray, (goal, tape, rollback))
    if g.ndim != 2 or g.dtype.kind not in 'iu' or min(g.shape) < 1:
        raise ValueError('expected an integer goal matrix')
    batch, n = g.shape
    if not (np.sort(g, axis=1) == np.arange(n)).all():
        raise ValueError('goal is not a permutation')
    if tape.shape != (batch, n + 1) or tape.dtype.kind != 'i':
        raise ValueError('expected signed integer commands')
    if rollback.shape != tape.shape or rollback.dtype != bool or rollback[tape <= 0].any():
        raise ValueError('invalid rollback mask')
    state = np.tile(np.arange(n), (batch, 1))
    stopped = np.zeros(batch, bool)
    failure = np.zeros_like(rollback)
    for tick, commands in enumerate(tape.T):
        if (commands < -1).any() or not np.array_equal(stopped, commands == -1):
            raise ValueError('invalid STOP padding')
        stopped |= commands == 0
        rows = np.flatnonzero(commands > 0)
        left, right = np.divmod(commands[rows].astype(np.int64) - 1, n)
        if not ((left < right) & (right < n)).all():
            raise ValueError('invalid exchange')
        if tick + 1 == miss:
            failure[rows, tick] = True
        else:
            state[rows, left], state[rows, right] = state[rows, right], state[rows, left]
    return dict(correct=stopped & (state == g).all(axis=1), stopped=stopped,
                attempted=failure.any(axis=1), caught=(failure & rollback).any(axis=1),
                exact=(failure == rollback).all(axis=1), moves=(tape > 0).sum(axis=1),
                false_rollbacks=(rollback & ~failure).sum(axis=1))

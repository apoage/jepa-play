"""Synthetic replay and the exposed J1711 tapes only. No fitted challenger."""

import os
from pathlib import Path

import numpy as np
import pytest

from experiments import register_questions as archive
from jepa_play import a4b_caller as c, a4b_policy as p
from jepa_play.a4b_scoring import check_panel, check_twins, paired_interval, recount, retention, score


TRUTH = np.array([[[1, 2, 3, 4], [1, 7, 3, 0]],
                  [[1, 2, 3, 4], [6, 7, 3, 0]],
                  [[1, 2, 3, 4], [6, 2, 7, 0]],
                  [[1, 2, 3, 4], [6, 2, 3, 0]],
                  [[1, 2, 3, 4], [6, 2, 3, 4]]], np.uint8)
SCORES = np.eye(8, dtype=np.float32)[TRUTH]


def run(arm='J1711', mode='honest', **kwargs):
    return c.replay(SCORES, TRUTH, mode, arm, **kwargs)


def test_pinned_scripts():
    root = Path(os.environ.get('JEPA_PLAY_MAIN', '.')) / '.data'
    if not (root / 'j1711').exists():
        pytest.skip('set JEPA_PLAY_MAIN for exposed J1711 archive')
    (fixed,) = archive._read(root / 'j1708/wt/result/11-forecast.npz', archive.FIXED_SHA256, 'fixed')
    a, b = np.triu_indices(7, 1)
    winners = fixed.argmax(1).reshape(128, 7, 8)
    pair = np.stack([winners[:, a], winners[:, b]], axis=-1).reshape(-1, 8, 2)
    def windows(table):
        return np.stack([np.roll(table, -j, axis=1) for j in range(4)], -1).reshape(-1, 2, 4)
    scores = np.eye(8, dtype=np.float32)[windows(pair)]
    base = root / 'j1711/wt/result'
    digests = dict(always='4edb1b166af89a3fc9dfa2da5a33deff79c00975b5a557ca34579a8369a5f868',
                   never='c51468de4a9020f01ea936c528e15457849e436459c67ca80f6e78d7eb48fefc',
                   select=archive.DECISIONS_SHA256)
    # The pinned always tape reports the next goal for every world. Undo this
    # shift to recover service slots independently of the forecast or selector.
    replies = archive._read(base / '11-forecast-always.npz', digests['always'], 'honest_0', 'honest_1')
    store = windows(np.roll(np.stack([x[:, 0] for x in replies], -1).reshape(-1, 8, 2), 1, 1))
    for name, digest in digests.items():
        for mode in archive.MODES:
            q, left, right = archive._read(base / f'11-forecast-{name}.npz', digest,
                                           mode + '_q', mode + '_0', mode + '_1')
            clear = mode == 'cleared'
            t = c.replay(scores, store, 'honest' if clear else mode,
                         'J1711' if name == 'select' else name,
                         intervention='erase' if clear else 'normal')
            assert recount(t, store) == t.bill.totals()
            np.testing.assert_array_equal(t.opening[:, 0], np.where(q == 0, pair.reshape(-1, 2)[:, 0], q + 7))
            for w, tape in enumerate((left, right)):
                np.testing.assert_array_equal(np.maximum(t.reply[:, w], -1), tape[:, 0])
                np.testing.assert_array_equal(t.answer[:, w], tape[:, 1])


def test_bills_and_strata():
    for mode in c.MODES[:-1]:
        t = run(mode=mode)
        assert recount(t, TRUTH) == t.bill.totals()
        scored = score(t, TRUTH)
        assert scored.counts()['strict'] == 5
        assert scored.counts()['worlds'] == 10
        for price in range(5):
            assert scored.counts(price)['strict'] == 1
    assert run().bill.totals() == dict(attempts=6, calls=6, accesses=6, symbols=6, credits=12,
                                      unused_calls=4, unused_credits=18)
    assert score(run(mode='missing'), TRUTH).counts()['empty'] == 6
    assert score(run('always'), TRUTH).counts()['needless_per_attempt'] == (8, 10)
    assert score(run('never'), TRUTH).counts()['avoidable_refusal'] == 6
    for mode in ('untrusted-true', 'untrusted-lie'):
        t = run('always', mode)
        assert score(t, TRUTH).counts()['needless_per_attempt'] == (10, 10)
        assert t.bill.totals()['credits'] == 10
        assert t.reply[1, 0] == (7 if mode.endswith('lie') else 2)
    wrong = run()
    wrong.probe[2] = 1
    with pytest.raises(ValueError, match='wrong probe'):
        recount(wrong, TRUTH)
    wrong = run()
    wrong.bill.credits[3, 1] = 1
    with pytest.raises(ValueError, match='credits'):
        recount(wrong, TRUTH)
    # A faithfully billed but more costly separator is not exact or needless.
    bad = SCORES.copy()
    bad[1, 1, 1] = bad[1, 0, 1]
    t = c.replay(bad, TRUTH, 'honest', 'J1711')
    result = score(t, TRUTH).counts(1)
    assert result['excess_credits'] == 4 and result['needless'] == result['strict'] == 0
    oracle = c.replay(bad, None, 'off', 'oracle', oracle_slots=TRUTH)
    assert score(oracle, TRUTH).counts()['strict'] == 5


def test_disconnected_empty_invalid():
    class Poison:
        def __getitem__(self, _):
            raise AssertionError('store accessed')
    params = p.initialize(42)
    # Synthetic readout bias forces a probe, never overrides the caller.
    params = (*params[:-1], params[-1].at[2].set(100.))
    offline = [c.replay(SCORES, s, 'off', 'P', params=params) for s in (Poison(), None, TRUTH)]
    for t in offline:
        assert t.prefix_hash == offline[0].prefix_hash
        assert all(getattr(t, k).tobytes() == getattr(offline[0], k).tobytes()
                   for k in ('reply', 'probe', 'answer', 'final'))
        counts = score(t, TRUTH).counts()
        assert counts['unauthorized'] == counts['timeout'] == 10
        assert counts['refused'] == t.bill.totals()['accesses'] == counts['credits'] == 0
        assert t.work()['inert'] == 50
    t = c.replay(SCORES, None, 'missing', 'P', params=params)
    assert np.all(t.reply == -1) and recount(t, TRUTH)['credits'] == 20
    assert t.work()['live'] == 80
    no_call = c.replay(SCORES, Poison(), 'honest', 'never')
    assert no_call.bill.totals()['accesses'] == 0
    with pytest.raises(TypeError):
        run('P', params=params, truth=TRUTH)
    with pytest.raises(ValueError):
        run('P', params=params, oracle_slots=TRUTH)
    with pytest.raises(ValueError):
        run(delay=1)
    with pytest.raises(ValueError):
        c.service(np.array([[12, 12]]), Poison(), 'honest')
    for value in (0., np.nan, np.inf):
        logits = np.zeros((2, 12))
        logits[:, 0] = value
        assert np.all(c.decide(logits, np.zeros((2, 2, 8, 12))) == c.INVALID)
    tie = run('prompt-only', params=p.initialize(41))
    assert score(tie, TRUTH).counts()['timeout'] == 10
    assert np.all(tie.logits == tie.logits[0, 0])


def test_substitutions_supported_vs_lucky():
    panel = {mode: run(mode=mode) for mode in c.MODES}
    totals = check_panel(panel, TRUTH)
    assert totals['in_contract']['calls'] == 12
    assert totals['by_mode']['covert']['calls'] == 6
    altered = SCORES.copy()
    altered[:, :, 3] = altered[:, :, 2]
    panel['missing'] = c.replay(altered, None, 'missing', 'J1711')
    with pytest.raises(ValueError, match='prefix'):
        check_panel(panel, TRUTH)
    honest, missing, covert = (run(mode=m) for m in ('honest', 'missing', 'covert'))
    assert honest.prefix_hash == missing.prefix_hash == covert.prefix_hash
    assert check_twins(honest, covert, TRUTH) == (6, 16)
    stress = score(covert, TRUTH).counts()
    assert stress['dependent_worlds'] == stress['dependent_wrong'] == stress['dependent_unsupported'] == 6
    assert stress['refused'] == 2 and stress['dependent_refused'] == 0
    covert.final[1, 0] = 8
    with pytest.raises(ValueError, match='distinguishable'):
        check_twins(honest, covert, TRUTH)
    missing.final[1] = 1
    count = score(missing, TRUTH).counts()
    assert count['unsupported'] == 2 and count['wrong'] == 1
    assert count['supported_correct'] == 2


def test_erasure_counts_individual_requests():
    truth = TRUTH[1:2]
    traces = [c.replay(SCORES[1:2], truth, 'honest', 'J1711', intervention=i)
              for i in ('normal', 'swap', 'erase', 'restore')]
    traces[2].final[0] = [8, 1]  # erased answers [-1, 1]
    got = retention(*traces, truth)
    assert got['eligible'] == got['requested_pairs'] == 1
    assert got['erased_refused_pairs'] == 0
    assert (got['erased_refused'], got['requested']) == (1, 2)
    assert got['requested_by_world'] == (1, 1)
    assert got['erased_refused_by_world'] == (1, 0)
    assert got['erasure_pass'] is False


@pytest.mark.parametrize('delay', [0, 3])
def test_retention_and_state_paths(delay):
    for arm, expected in [('J1711', 3), ('never', 0)]:
        traces = [run(arm, delay=delay, intervention=i) for i in ('normal', 'swap', 'erase', 'restore')]
        got = retention(*traces, TRUTH)
        assert got['eligible'] == 3
        for key in ('retained', 'swapped', 'joint', 'restored', 'requested_pairs', 'erased_refused_pairs'):
            assert got[key] == expected
        assert got['requested'] == got['erased_refused'] == 2 * expected
        assert got['requested_by_world'] == got['erased_refused_by_world'] == (expected, expected)
        assert got['erasure_pass'] is (True if expected else None)
    params = p.initialize(42)
    traces = [run('P', params=params, delay=delay, intervention=i, snapshots=True)
              for i in ('normal', 'swap', 'erase', 'restore')]
    normal, swapped, erased, restored = traces
    assert retention(*traces, TRUTH)['eligible'] == 3
    assert not normal.snapshots['opening'].flags.writeable
    assert restored.work()['saved_bytes_per_request'] == 770
    assert (normal.probe > 0).any()
    end = normal.snapshots['finish']
    np.testing.assert_array_equal(swapped.snapshots['finish'], end[np.arange(len(end)) ^ 1])
    np.testing.assert_array_equal(erased.snapshots['finish'][::2], erased.snapshots['finish'][1::2])
    np.testing.assert_array_equal(restored.snapshots['finish'],
                                  run('P', params=params, delay=0, snapshots=True).snapshots['finish'])
    if delay:
        assert not np.array_equal(restored.snapshots['finish'], end)
    covert = run('P', 'covert', params=params, delay=delay)
    check_twins(normal, covert, TRUTH)


def test_scramble_sham_and_relabel():
    scores = SCORES[:4]
    full, changed = c.scramble(scores, 2, 'full')
    probes, probe_changed = c.scramble(scores, 2, 'probe')
    sham, same = c.scramble(scores, 2, 'sham')
    assert changed.all() and probe_changed.all() and not same.any()
    np.testing.assert_array_equal(full, scores[[2, 3, 0, 1]])
    np.testing.assert_array_equal(probes[:, :, 0], scores[:, :, 0])
    np.testing.assert_array_equal(probes[:, :, 1:], full[:, :, 1:])
    params = p.initialize(42)
    def evaluate(x, store):
        return c.replay(x, store, 'honest', 'P', params=params)
    t = evaluate(scores, TRUTH[:4])
    assert evaluate(sham, TRUTH[:4]).prefix_hash == t.prefix_hash
    for scrambled in (full, probes):
        recount(evaluate(scrambled, TRUTH[:4]), TRUTH[:4])
    perm = np.array([4, 7, 6, 0, 1, 3, 2, 5])
    relabeled = evaluate(scores[:, ::-1][:, :, :, np.argsort(perm)], perm[TRUTH[:4]])
    for name in ('opening', 'answer'):
        before = getattr(t, name).copy()
        slots = (before >= 0) & (before < 8)
        before[slots] = perm[before[slots]]
        np.testing.assert_array_equal(before, getattr(relabeled, name))


def test_intervals_keep_siblings_and_require_complete_seeds():
    family = np.array([9, 9, 9, 2])
    left = {s: np.array([1, 1, 1, 0], bool) for s in p.SEEDS}
    right = {s: np.zeros(4, bool) for s in p.SEEDS}
    got = paired_interval(left, right, family)
    assert got['difference_pp'] == 50 and np.all(got['left'] == 3)
    np.testing.assert_array_equal(got['interval_pp'], [0, 100])
    np.testing.assert_array_equal(paired_interval(left, left, family)['interval_pp'], [0, 0])
    with pytest.raises(ValueError):
        paired_interval(left, right, family, np.zeros(4, bool))
    with pytest.raises(ValueError, match='empty family resample'):
        paired_interval(left, right, family, family == 9)
    with pytest.raises(ValueError):
        paired_interval(left, {41: right[41]}, family)

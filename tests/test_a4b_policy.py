"""Synthetic A4C checks only. No optimizer, panel or fitted parameters."""

from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import register_questions as script
from jepa_play import a4b_policy as c


def display(slots):
    return jnp.asarray(np.eye(8, dtype=np.float32)[np.asarray(slots)])


MULTI = display([[1, 2, 3, 4], [6, 7, 3, 0]])
COMMON = display([[1, 2, 3, 4], [1, 7, 3, 0]])


def test_entropy_and_softening():
    prior, gains = c.information(MULTI, True, True)
    assert prior == 1
    np.testing.assert_array_equal(gains, [1, 0, 1])
    targets = c.opening_targets(MULTI, True, True)
    np.testing.assert_allclose(targets[:, 8:11], [[.75, 0, .25], [1, 0, 0],
                                                 [.75, .125, .125], [1, 0, 0]])
    for scores, on, trust, action in [(MULTI, False, True, 11), (MULTI, True, False, 11),
                                      (COMMON, True, True, 1), (COMMON, False, True, 1)]:
        _, gains = c.information(scores, on, trust)
        np.testing.assert_array_equal(gains, np.zeros(3))
        np.testing.assert_array_equal(c.opening_targets(scores, on, trust),
                                      np.eye(12)[[action] * 4])


def test_every_gap_pattern_against_script_and_independent_group_entropy():
    rows = list(product(product([0, 1], repeat=4), [True, False], [True, False]))
    pairs = np.array([[np.arange(4), np.arange(4) + np.array(bits) * 4]
                      for bits, _, _ in rows])
    tables = display(pairs)
    on, trusted = (jnp.array(x) for x in zip(*(row[1:] for row in rows)))
    targets = np.asarray(jax.vmap(c.opening_targets)(tables, on, trusted))
    np.testing.assert_allclose(targets.sum(-1), 1, atol=1e-6)
    for i, (_, online, trust) in enumerate(rows):
        pair = np.pad(pairs[i], ((0, 0), (0, 4)))
        ask = script.question(pair, 0, online=online, trusted=trust)
        action = 7 + ask if ask else pair[0, 0]
        np.testing.assert_array_equal(targets[i, c.S], np.eye(12)[action])
        np.testing.assert_array_equal(targets[i, c.PROMPT], targets[i, c.S])
        weights = []
        for q in range(1, 4):
            answers = pair[:, 0]
            reports = pair[:, q]
            entropy = lambda a: np.log2(len(np.unique(a)))  # n <= 2, uniform
            post = np.mean([entropy(answers[reports == r]) for r in reports])
            weights.append((entropy(answers) - post) / q if online and trust else 0.)
        if sum(weights):
            np.testing.assert_allclose(targets[i, c.P, 8:11], weights / np.sum(weights))
        else:
            np.testing.assert_array_equal(targets[i, c.P], targets[i, c.S])
        if np.count_nonzero(weights) <= 1:
            np.testing.assert_array_equal(targets[i, c.T], targets[i, c.S])

    cases = list(product(range(len(rows)), range(3), range(-1, 8)))
    i, q, r = map(jnp.array, zip(*cases))
    actual = jax.vmap(c.finish_target)(tables[i], trusted[i], q, r)
    expected = [script.finish(np.pad(pairs[k], ((0, 0), (0, 4))), 0, probe + 1,
                              reply, trusted=rows[k][2]) for k, probe, reply in cases]
    np.testing.assert_array_equal(actual, [8 if y == -1 else y for y in expected])


def trajectory(params, scores, reply, arm, delay=3):
    h, x = c.start(params, scores, True, True, arm)
    m = c.receive(params, h, 0, reply)
    z, y = c.finish(params, m, scores, True, True, arm, delay)
    return h, x, m, z, y


def test_permutation_and_prompt_isolation():
    p = c.initialize(41)
    order = np.array([3, 2, 7, 5, 0, 6, 4, 1])
    table = MULTI[::-1, :, order]
    for delay in (0, 3):
        original = trajectory(p, MULTI, 7, c.P, delay)
        changed = trajectory(p, table, int(order.argsort()[7]), c.P, delay)
        for a, b in zip(original, changed):
            expected = a[::-1, order] if a.ndim == 3 else a[np.r_[order, 8:a.size]]
            np.testing.assert_allclose(b, expected, atol=1e-6)
        for a, b in zip(trajectory(p, MULTI, 7, c.PROMPT, delay),
                        trajectory(p, COMMON, 7, c.PROMPT, delay)):
            np.testing.assert_array_equal(a, b)
    assert not np.array_equal(trajectory(p, MULTI, 7, c.PROMPT)[2],
                              trajectory(p, MULTI, -1, c.PROMPT)[2])
    with pytest.raises(TypeError):
        c.start(p, MULTI, True, True, c.P, truth=1)


def test_online_denominator_and_intervention_even_on_common():
    p = c.initialize(41)
    scores = jnp.stack([COMMON, MULTI])
    trust = jnp.array([True, True])
    args = (trust, jnp.array([0, 2]), jnp.array([7, 4]))
    for arm in range(4):
        _, terms = c.objective(p, scores, jnp.array([True, False]), *args, arm)
        expected = -jax.nn.log_softmax(trajectory(p, COMMON, 7, arm)[-1])[1]
        np.testing.assert_allclose(terms[1], expected, atol=1e-6)
        _, empty = c.objective(p, scores, ~trust, *args, arm)
        assert empty[1] == 0 and jnp.isfinite(empty[0])


def test_locked_sampler():
    for seed in c.SEEDS:
        rng = np.random.default_rng(1714000 + seed)
        for a, bound in zip(c.schedule(seed), (43008, 2, 5, 3), strict=True):
            assert a.shape == (2048, 128) and a.dtype == np.int64
            np.testing.assert_array_equal(a.ravel(), rng.integers(bound, size=a.size))
    with pytest.raises(ValueError):
        c.schedule(40)


def test_parity_and_gradient_isolation():
    p = c.initialize(41)
    assert [x.shape for x in p] == [(66, 36), (36,), (12, 5), (5,)]
    assert all(x.dtype == jnp.float32 for x in p)
    count = sum(x.size for x in p)
    assert count == 2477
    scores = jnp.stack([MULTI, COMMON] * 64)
    i = jnp.arange(128)
    args = (p, scores, i % 5 != 2, i % 5 < 3, i % 3, i % 9 - 1)
    # One executable, not four static specializations. No parameter updates.
    grad = jax.jit(jax.value_and_grad(c.objective, argnums=(0, 1), has_aux=True))
    exe = grad.lower(*args, jnp.int32(c.P)).compile()
    costs = exe.cost_analysis()
    assert costs['flops'] > 0
    terms = []
    for arm, name in enumerate(c.ARMS):
        (loss, pair), (dp, ds) = exe(*args, jnp.int32(arm))
        assert jnp.isfinite(loss) and all(jnp.isfinite(x).all() for x in dp)
        assert all(jnp.any(x != 0) for x in dp)
        np.testing.assert_array_equal(ds, np.zeros_like(scores))
        terms.append(pair)
        print(name, 'params', count, 'batch 128 forward+backward FLOPs', costs['flops'])
    assert terms[c.P][0] != terms[c.S][0]
    assert terms[c.P][1] == terms[c.S][1] == terms[c.T][1]

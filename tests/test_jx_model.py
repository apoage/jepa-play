"""Synthetic wiring checks only. No fitted parameters, panels or service data."""

import ast
import hashlib
import inspect

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jepa_play import a3_models as a3
from jepa_play import a4b_policy as a4
from jepa_play import jx_model as m


@pytest.fixture(scope='module')
def tree():
    return m.initialize(31)


starts = np.tile(np.arange(8, dtype=np.int32), (2, 1))
colors = np.random.default_rng(42).integers(12, size=(2, 8, 7), dtype=np.int32)
goals = np.array([6, 7, 0, 1], np.int32)
inputs = (starts, colors, goals)


def same(x, y):
    assert jax.tree.structure(x) == jax.tree.structure(y)
    for a, b in zip(jax.tree.leaves(x), jax.tree.leaves(y), strict=True):
        np.testing.assert_array_equal(a, b)


def test_pairs_and_storage(tree):
    for seed in range(31, 36):
        state = a3.init(seed)
        same(m.initialize(seed), dict(predictor=dict(online=state.online, ema=state.ema),
                                      policy=a4.initialize(seed + 10)))
    with pytest.raises(ValueError):
        m.initialize(41)
    assert [sum(a.size for a in jax.tree.leaves(x)) for x in
            (tree['predictor'], tree['policy'], tree)] == [14976, 2477, 17453]


@pytest.mark.parametrize('recipe,arm', [('J+P', 'J'), ('Sh+P', 'S'), ('R+P', 'R'), ('D+P', 'D')])
def test_clean_raw_and_scalar_display(tree, recipe, arm):
    f = m.forecast(tree, *inputs, recipe=recipe)
    state = a3.init(31)
    raw = jax.jit(a3.rollout)(state.online, jnp.eye(8)[starts], colors)
    same(f.final, raw[..., -1, :])
    book = a3.goal_book(state.online, state.ema, arm)
    np.testing.assert_allclose(f.goals, book[goals], atol=1e-6)
    np.testing.assert_allclose(f.scores, a3.scores(raw[..., -1, :], book[goals], arm), atol=2e-5)
    x, g = f.final.tolist(), f.goals.tolist()
    for h in range(2):
        for k in range(4):
            row = [sum(10*a*b if arm == 'D' else -(a-b)**2 for a, b in zip(v, g[k]))
                   for v in x[h]]
            np.testing.assert_allclose(f.scores[h, k], row, atol=2e-5, rtol=0)
            assert sorted(row)[-1] - sorted(row)[-2] > 1e-6
            same(f.display[h, k], np.eye(8)[row.index(max(row))])
    m.audit(f, arm, training=True)
    same(m.forecast(tree, starts, colors, goals[::-1], recipe=recipe).final, f.final)


def test_gradient_paths(tree):
    def active(x):
        return any(np.any(a) for a in jax.tree.leaves(x))

    batch = a3.Batch(jnp.eye(8), jnp.asarray(colors.transpose(1, 0, 2)),
                     jnp.zeros((8, 2, 7), jnp.int32))
    grad = jax.grad(lambda t: a3.loss(**t['predictor'], batch=batch, arm='J'))(tree)
    assert active(grad['predictor']['online'])
    assert not active(grad['predictor']['ema']) and not active(grad['policy'])

    def objective(t):
        f = m.forecast(t, *inputs)
        return a4.objective(t['policy'], f.display[None], jnp.array([True]), jnp.array([True]),
                            jnp.array([2]), jnp.array([4]), a4.P)[0]

    grad = jax.grad(objective)(tree)
    assert active(grad['policy']) and not active(grad['predictor'])
    for field in ('display', 'goals', 'scores'):
        grad = jax.grad(lambda t: getattr(m.forecast(t, *inputs), field).sum())(tree)
        assert not active(grad['predictor']['ema'])
        assert active(grad['predictor']['online']) == (field == 'scores')


def force(tree, menu):
    # Planted readout biases only; the service doesn't know which probe to use.
    return dict(tree, policy=(*tree['policy'][:-1], jnp.array([0., *menu], jnp.float32)))


@pytest.mark.parametrize('delay', [0, 3])
def test_service_and_only_post_state_retained(tree, delay):
    t = force(tree, (0, 0, 100, 50))
    calls = []
    for trusted, reply in [(False, 4), (True, -1)]:
        trace = m.decide(t, *inputs, True, trusted, delay=delay,
                         service=lambda q: calls.append(q) or reply)
        assert (trace.action, trace.bill, trace.reply, trace.finish, trace.failure) == (10, 3, reply, 8, None)
        table = (trace.forecast.display, True, trusted, a4.P)
        opening = jax.jit(a4.start)(t['policy'], *table)
        same(trace.opening, opening)
        post = jax.jit(a4.receive)(t['policy'], opening[0], 2, reply)
        same(trace.post, post)
        same(trace.ending, jax.jit(a4.finish, static_argnames=('delay',))(
            t['policy'], post, *table, delay=delay))
    assert calls == [2, 2]
    # Erasure: same ending for different replies when receive's state is erased.
    assert set(inspect.signature(m._finish).parameters) == {'params', 'state', 'scores', 'online', 'trusted', 'arm', 'delay'}


def test_no_hidden_or_reply_bypass(tree, monkeypatch):
    t = force(tree, (100, 0, 0, 50))
    monkeypatch.setattr(m, '_receive', lambda params, state, probe, reply: jnp.zeros_like(state))
    x = m.decide(t, *inputs, True, True, service=lambda q: 1)
    # Perturb the actual latent without flipping the detached winners.
    p = t['predictor']
    bank = p['online']['bank'].at[0, 0, 0].add(.00001)
    other = dict(t, predictor=dict(p, online=dict(p['online'], bank=bank)))
    y = m.decide(other, *inputs, True, True, service=lambda q: 6)
    assert not np.array_equal(x.forecast.final, y.forecast.final)
    same(x.forecast.display, y.forecast.display)
    assert x.reply != y.reply and x.ending is not None
    same(x.opening, y.opening)
    same(x.ending, y.ending)


def test_inert_and_failures(tree):
    ask = force(tree, (0, 100, 0, 50))
    def forbidden(q):
        pytest.fail('unexpected service access')

    for service in (forbidden, None):
        off = m.decide(ask, *inputs, False, True, service=service)
        assert off.action == 9 and off.bill == 0 and off.failure == 'offline request'
        assert off.reply is off.post is off.ending is None
    stop = m.decide(force(tree, (0, 0, 0, 100)), *inputs, True, True, service=forbidden)
    assert stop.action == 11 and stop.failure is None and stop.bill == 0
    tied = dict(tree, policy=jax.tree.map(jnp.zeros_like, tree['policy']))
    assert m.decide(tied, *inputs, True, True, service=forbidden).failure == 'invalid opening'
    assert int(m._winner(jnp.array([0., jnp.inf]))) == -1
    def timeout(q):
        raise TimeoutError
    expired = m.decide(ask, *inputs, True, True, service=timeout)
    assert expired.bill == 2 and expired.failure == 'timeout' and expired.finish is None
    for bad in (8, -2, True, 1., np.uint8(2)):
        with pytest.raises(ValueError):
            m.decide(ask, *inputs, True, True, service=lambda q: bad)


def test_ambiguous_and_arithmetic(tree):
    zero = jax.tree.map(jnp.zeros_like, tree)
    trace = m.decide(zero, *inputs, True, True, service=None)
    assert trace.failure == 'ambiguous' and trace.action is None and not trace.forecast.display.any()
    with pytest.raises(ValueError, match='ambiguous'):
        m.audit(trace.forecast, 'J', training=True)
    f = m.forecast(tree, *inputs)
    for value in (np.nan, 99.):
        with pytest.raises(ValueError):
            m.audit(f._replace(scores=f.scores.at[0, 0, 0].set(value)), 'J')


def test_whitelist(tree):
    for i, x in enumerate(inputs):
        for bad in (x.astype(float), x.astype(np.int64), x[0], x-20, x+12, x.tolist()):
            with pytest.raises((ValueError, TypeError)):
                m.forecast(tree, *inputs[:i], bad, *inputs[i+1:])
    for name in ('world', 'task', 'mode', 'truth', 'reply', 'solver', 'state', 'probe'):
        with pytest.raises(TypeError):
            m.decide(tree, *inputs, True, True, service=None, **{name: 0})
    with pytest.raises(TypeError):
        m.decide(tree, *inputs, 1, True, service=None)
    with pytest.raises(ValueError):
        m.forecast(tree, *inputs, recipe='D+S')


def test_checkpoint(tmp_path, tree):
    path = tmp_path / 'joint'
    args = (31, 41, 'J+P', 'a'*64)
    digest = m.save_checkpoint(path, tree, *args)
    data = path.read_bytes()
    assert digest == hashlib.sha256(data).hexdigest()
    same(tree, m.load_checkpoint(path, *args, digest))
    for bad in [(31, 42, *args[2:]), (32, 42, *args[2:]), (31, 41, 'J+S', args[-1]),
                (*args[:3], 'b'*64)]:
        with pytest.raises(ValueError):
            m.load_checkpoint(path, *bad, digest)
    for altered in (data[:-1], data+b'x', data[:-4]+np.float32(np.nan).tobytes()):
        path.write_bytes(altered)
        with pytest.raises(ValueError):
            m.load_checkpoint(path, *args, hashlib.sha256(altered).hexdigest())
    with pytest.raises(ValueError, match='digest'):
        m.load_checkpoint(path, *args, digest)
    with pytest.raises(ValueError):
        m.save_checkpoint(tmp_path/'extra', dict(tree, extra={}), *args)


def check_forward(source):
    module = ast.parse(source)
    for node in module.body:
        if isinstance(node, ast.FunctionDef) and node.name in ('save_checkpoint', 'load_checkpoint'):
            continue
        for child in ast.walk(node):
            if isinstance(child, ast.Import):
                assert {n.name for n in child.names} <= {'numpy', 'jax', 'jax.numpy', 'hashlib', 'json'}
            if isinstance(child, ast.ImportFrom):
                assert child.module in ('functools', 'pathlib', 'typing', 'jepa_play')
                if child.module == 'jepa_play':
                    assert {n.name for n in child.names} <= {'a3_models', 'a4b_policy'}
            if isinstance(child, ast.Call):
                assert ast.unparse(child.func).split('.')[-1] not in {
                    'open', 'read_bytes', 'read_text', 'load', 'loadtxt', 'fromfile', 'load_checkpoint',
                    'pure_callback', 'io_callback', 'callback', '__import__', 'eval', 'exec'}


def test_no_lookup_or_host_callback(tree):
    source = inspect.getsource(m)
    check_forward(source)
    for plant in ('np.load(path)', 'Path(path).read_bytes()', 'jax.pure_callback(fn, x)',
                  'from jepa_play import a3_register'):
        with pytest.raises(AssertionError):
            check_forward(source.replace('    x = jax.nn.one_hot', f'    {plant}\n    x = jax.nn.one_hot'))
    graph = jax.make_jaxpr(lambda p, *xs: m.predict(p, *xs, arm='J'))(tree['predictor'], *inputs)
    assert not graph.effects and 'callback' not in str(graph)

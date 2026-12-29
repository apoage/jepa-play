import jax
import jax.numpy as jnp
import numpy as np

from experiments import check_move, effect_sensor, exchange_predict_eval, role_operator


def test_recovery_requires_an_observation_and_changes_the_next_action(monkeypatch):
    x = jnp.eye(3, 32, dtype=jnp.float32)[None, ...]
    op = role_operator.init(jax.random.PRNGKey(11))
    head = exchange_predict_eval.authored()
    reader = dict(w=jnp.float32(1.), b=jnp.float32(-.002))
    monkeypatch.setattr(check_move.predictive, 'encode', lambda _, a: a)

    def update(_, z, flags):
        # The only intended move exchanges the first two slots.
        return z[:, [1, 0, 2]]
    monkeypatch.setattr(check_move.role_discrete, 'hard_step', update)
    for drop, arm, tape, reads in (
        (False, 'cost', [2, 0, -1, -1], [0, 0, 0, 0]),
        (True, 'cost', [2, 2, 0, -1], [1, 0, 0, 0]),
        (True, 'blind', [2, 0, -1, -1], [0, 0, 0, 0]),
    ):
        got, did, err = check_move.plan(op, head, reader, x, x[:, [1, 0, 2]],
                                        jnp.zeros((4, 1, 2, 8)), effect_sensor.projection(), drop, arm)
        np.testing.assert_array_equal(got[0], tape)
        np.testing.assert_array_equal(did[0], reads)
        assert bool(err[0, 0] > .002) == drop


def test_no_free_recovery_from_always_refresh():
    clean = dict(same=10, correct=10, requests=0)
    failed = dict(attempted=8, recovered=8, correct=10, exact_reads=10, requests=8)
    lower = dict(attempted=8, recovered=6)
    result = dict(normal=dict(cost=clean, always=dict(requests=8)), drop=dict(
        cost=failed, always=dict(requests=16), shuffle=lower, never=lower, blind=lower))
    assert check_move.eligible(result, 10)
    failed['exact_reads'] = 9
    assert not check_move.eligible(result, 10)
    failed['exact_reads'] = 10
    clean['requests'] = 1
    assert not check_move.eligible(result, 10)


def test_paired_cost_arm_must_keep_success_and_cut_reads():
    arms = dict(cost=dict(correct=8, requests=3), prior=dict(correct=8, requests=5))
    assert check_move.beats_prior(dict(normal=arms, drop=arms))
    arms['cost']['correct'] -= 1
    assert not check_move.beats_prior(dict(normal=arms, drop=arms))
    arms['cost'].update(correct=8, requests=4)
    assert not check_move.beats_prior(dict(normal=arms, drop=arms))


def test_primary_keeps_seed_across_slot_counts(tmp_path, monkeypatch):
    # DEV uses a constant seed, so it cannot detect reuse of the primary seed
    # variable for the previous world's action tape.
    seen = []

    def worlds(seed, batch, n):
        seen.append((seed, n))
        goal = np.tile(np.arange(n), (batch, 1))
        return None, None, goal

    def fake_roll(op, h, p, x, dest, noise, projection, drop, arm):
        steps, batch = noise.shape[:2]
        tape = np.full((batch, steps), -1, dtype=int)
        tape[:, 0] = 0
        return tape, np.zeros_like(tape, bool), np.zeros_like(tape, float)

    monkeypatch.setattr(jax, 'default_backend', lambda: 'gpu')
    monkeypatch.setattr(jax, 'devices', lambda: [None])
    monkeypatch.setattr(jax, 'jit', lambda *args, **kwargs: fake_roll)
    monkeypatch.setattr(check_move.exchange_fit, 'observations', worlds)
    monkeypatch.setattr(check_move.exchange_fit, 'load_operator', lambda _: {})
    monkeypatch.setattr(np, 'savez_compressed', lambda *args, **kwargs: None)
    for prior, seed in ((None, 925500), (tmp_path, 933500)):
        seen.clear()
        check_move.run(tmp_path, tmp_path, tmp_path, tmp_path / str(seed), False, prior)
        assert seen == [(seed + n, n) for n in (3, 5, 8, 16)]

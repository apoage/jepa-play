import jax.numpy as jnp
import numpy as np

from experiments import exchange_predict_eval, undo_move


def test_second_failed_move_revises_belief_only_from_evidence(monkeypatch):
    x = jnp.eye(3, 32, dtype=jnp.float32)[None, ...]
    head = exchange_predict_eval.authored()
    monkeypatch.setattr(undo_move.predictive, 'encode', lambda _, a: a)

    def update(_, z, flags):
        # Supply perfect internal predictions. Test whether the belief is revised.
        slots = jnp.arange(3)[None, :]
        opposite = (flags * slots).sum(1, keepdims=True) - slots
        index = jnp.where(flags > 0, opposite, slots).astype(int)
        return jnp.take_along_axis(z, index[..., None], axis=1)

    monkeypatch.setattr(undo_move.role_discrete, 'hard_step', update)
    for w, miss, expected, success in (
        (jnp.eye(8), 0, [0, 0, 0, 0], True),
        (jnp.eye(8), 2, [0, 1, 0, 0], True),
        (jnp.zeros((8, 8)), 2, [0, 0, 0, 0], False),
    ):
        goal = np.array([[1, 2, 0]])
        tape, rollback, score = map(np.asarray, undo_move.plan(
            None, head, w, x, x[:, goal[0]], jnp.zeros((4, 1, 2, 8)),
            jnp.eye(32, 8), miss))
        np.testing.assert_array_equal(rollback[0], expected)
        np.testing.assert_array_equal(score > 0, rollback)
        stats = undo_move.summarize(tape, rollback, goal, miss, tape, tape)
        assert bool(stats['correct']) == success
        if miss and success:
            assert tape[0, 1] == tape[0, 2] > 0
            assert stats['caught'] == stats['eligible'] == stats['recovered'] == 1


def test_no_pass_if_shuffled_pairs_explain_correction():
    clean = dict(total=4, correct=4, exact=4, same=4)
    rollback = dict(total=4, correct=4, exact=4, attempted=4, caught=4, eligible=4, recovered=4)
    miss = dict(learned=rollback, blind=dict(recovered=0),
                random=dict(recovered=3), shuffle=dict(recovered=3))
    scores = {str(n): {'0': dict(learned=clean), '1': miss, '2': miss} for n in (3, 5, 8)}
    assert undo_move.assess(scores)['passed']
    miss['shuffle']['recovered'] = 4
    assert not undo_move.assess(scores)['passed']
    miss['shuffle']['recovered'] = 3
    clean['exact'] = 3
    assert not undo_move.assess(scores)['passed']

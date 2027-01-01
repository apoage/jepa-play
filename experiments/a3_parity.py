"""Synthetic A3 capacity and work audit. No world files, no optimizer steps."""

import jax
import numpy as np

from jepa_play import a3_models as m


def synthetic_panel():
    start, color = np.indices((8, 12)).reshape(2, -1)
    x = np.eye(8, dtype=np.float32)[start]
    panel = {}
    for length in m.LENGTHS:
        actions = np.tile(color[:, None, None], (1, 2, length)).astype(np.int32)
        actions[:, 1, 0] = (color + 1) % 12
        targets = (start[:, None, None] + actions.cumsum(-1) + 1) % 8
        # Consecutive colors 11 and 0 differ modulo eight too.
        panel[length] = m.Batch(x, actions, targets.astype(np.int32))
    return panel


def size(tree):
    return sum(a.size for a in jax.tree.leaves(tree))


def main():
    panel = synthetic_panel()
    m.validate(panel)
    for seed in m.SEEDS:
        state = m.init(seed)
        streams = [m.batches(panel, seed, arm) for arm in m.ARMS]
        work = np.zeros((len(m.ARMS), 4), dtype=int)
        for step, group in enumerate(zip(*streams, strict=True), 1):
            ref = group[0][0]
            for i, (batch, changed) in enumerate(group):
                assert np.array_equal(batch.x, ref.x)
                assert np.array_equal(batch.successors, ref.successors)
                assert batch.actions.shape == ref.actions.shape
                assert np.array_equal(changed, (batch.actions != ref.actions).sum(0))
                if m.ARMS[i] != 'S':
                    assert not changed.any()
                n, slots, length = batch.actions.shape
                assert (n, slots) == (64, 2)
                work[i, length - 1] += batch.actions.size
        assert step == m.STEPS and (work == work[0]).all()
        for arm, uses in zip(m.ARMS, work, strict=True):
            print(seed, arm, 'online', size(state.online), 'EMA', size(state.ema),
                  'optimizer bytes', sum(a.nbytes for a in jax.tree.leaves(state.opt)),
                  'updates', step, 'forks/update', n, 'paths/update', n * slots,
                  'matrix uses by length', uses.tolist())
    print('Matched capacity and rollout work, not FLOPs or active deployment cost.')


if __name__ == '__main__':
    main()

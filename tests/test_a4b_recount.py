"""A4G4: planted winner tables only; keep v1's exact action check intact."""

from itertools import product

import numpy as np

from experiments import a4b_score as run
from jepa_play import a4b_equivariant as fixed


def test_joint_decisions(monkeypatch):
    # One deliberately fragile untrained controller for every cell. Ask 1;
    # the common reply cannot distinguish the two symmetric hypotheses.
    params = tuple(np.array(v) for v in run.policy.initialize(43))
    params[-1][:] = [0, 10, 0, 0, -10]
    arms = ('P', 'S', 'T', 'full', 'probe', 'sham')
    seeds = run.policy.SEEDS

    def failures(*, canonical=False):
        failed = set()
        for seed in seeds:
            rng = np.random.default_rng(seed)
            rows = np.array([rng.permutation(8) for _ in range(64)], np.uint8).reshape(-1, 2, 4)
            rows[:, 1, 1] = rows[:, 0, 1]
            # Second family changes probes without breaking target symmetry.
            truth = np.concatenate((rows, rows[:, :, [0, 1, 3, 2]]))
            scores = np.eye(8, dtype=np.float32)[truth]
            for arm, delay in product(arms, (0, 3)):
                view, actual = scores, arm
                if arm not in run.policy.ARMS:
                    view, _ = run.caller.scramble(scores, len(rows), arm)
                    actual = 'P'
                traces, offline, exact = run.replay_cell(view, truth, actual, params, delay)
                assert offline and (traces['honest'].opening == 8).all()
                if canonical and delay == 3:
                    # Preserve the top tie as a timeout, not a refusal or a
                    # convenient fixed slot. Check the actual archived plane.
                    plane = run.plane(traces['honest'])
                    assert (plane[3] == run.caller.INVALID).all()
                if not exact:
                    failed.add((arm, seed, delay))
        return failed

    assert failures() == set(product(arms, seeds, (3,)))
    for name in ('start', 'receive', 'finish'):
        monkeypatch.setattr(run.caller, '_' + name, getattr(fixed, name))
    assert failures(canonical=True) == set()

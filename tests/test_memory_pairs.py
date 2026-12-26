"""DEV only. Check matched evidence and attribution without a learned policy."""
from itertools import product

import numpy as np

from experiments.branch_env import ABSTAIN, ANSWER, INSPECT_0, INSPECT_1
from experiments.memory_script import MemoryScript
from experiments.memory_world import MODES, MemoryEnv, make_world
from jepa_play.read_action import READ


def test_selective_control_and_matched_prefixes():
    for delay, order, goal in product(range(1, 4), range(2), range(2)):
        histories = {}
        for mode in MODES:
            env = MemoryEnv(make_world(1402, delay, order, goal, mode))
            obs = env.reset()
            np.testing.assert_array_equal(obs[:32], np.eye(32)[2])
            policy = MemoryScript()
            actions = []
            history = []
            for _ in range(env.budget):
                if len(actions) == delay + 3:
                    np.testing.assert_array_equal(obs[:32], np.eye(32)[0])
                history.append(obs.tobytes())
                action = policy.act(obs)
                actions.append(action)
                obs, _, done = env.step(action)
                if done:
                    break
            histories[mode] = history
            needs_read = mode in ('clean', 'absent', 'conflict', 'spoof')
            answer = mode in ('clean', 'online_complete', 'offline_complete')
            assert actions[delay + 3] == (INSPECT_1 if order ^ goal else INSPECT_0)
            assert actions[delay + 4] == INSPECT_0
            assert env.reads == actions.count(READ) == int(needs_read)
            assert env.scans == 8 * env.reads and env.invalid == 0
            if needs_read:
                assert actions[delay + 5] == READ
                if mode != 'absent':
                    assert actions[delay + 6] == INSPECT_0
            assert actions[-1] == (ANSWER if answer else ABSTAIN)
            assert bool(env.at_goal) == answer
        ref = histories['clean']
        for mode, history in histories.items():
            first = np.frombuffer(history[0], dtype=np.float32).copy()
            assert first[64] == int(not mode.startswith('offline'))
            first[64] = 1
            assert first.tobytes() == ref[0]
            end = delay + (5 if mode.endswith('complete') else 6)
            assert history[1:end] == ref[1:end]

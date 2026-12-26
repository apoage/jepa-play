"""DEV tests for J327-authored-revision (seed 1402 only, all modes)."""

from __future__ import annotations

import numpy as np
import jax.numpy as jnp

from experiments import authored_revision as ar
from experiments import comparison_features as cf
from experiments import revision_world as rw
from jepa_play import read_action

DEV_SEED = 1402
DELAYS = ((1, 1), (1, 2), (2, 1), (2, 2), (1, 3), (3, 1))


def test_schema_and_j273_rows_preserved():
    params = ar.build_params()
    read_action.validate_params(params)
    assert read_action.TOTAL_PARAMS == 15727

    w1_ref, b1_ref = cf.build_comparison_rows(scrambled=False)
    np.testing.assert_array_equal(np.asarray(params["w1"][:64, :]), w1_ref)
    np.testing.assert_array_equal(np.asarray(params["b1"][:64]), b1_ref)


def test_deterministic_fingerprint():
    p1 = ar.build_params()
    p2 = ar.build_params()
    assert read_action.param_fingerprint(p1) == read_action.param_fingerprint(p2)


def test_dev_1402_all_modes_exact_script_actions():
    params = ar.build_params()
    total = 0
    for d1, d2 in DELAYS:
        for order in (0, 1):
            for goal in (0, 1):
                for mode in rw.MODES:
                    world = rw.make_world(DEV_SEED, d1, d2, order, goal, mode)
                    env = rw.MemoryEnv(world)
                    obs = env.reset()
                    state = params["h0"]
                    expected = rw.demo_actions(d1, d2, order, goal, mode)
                    actions = []
                    for _ in range(rw.BUDGET):
                        out = read_action.step(params, jnp.asarray(obs), state)
                        state = out.state
                        act = int(out.action)
                        actions.append(act)
                        obs, _outcome, done = env.step(act)
                        if done:
                            break
                    assert tuple(actions) == expected, (
                        f"Mismatch d=({d1},{d2}) order={order} goal={goal} mode={mode}: "
                        f"got {tuple(actions)} vs expected {expected}"
                    )
                    total += 1
    assert total == len(DELAYS) * 2 * 2 * len(rw.MODES)

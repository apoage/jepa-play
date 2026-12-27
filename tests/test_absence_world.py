"""DEV tests for experiments.absence_world (J397)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from experiments import absence_world as aw

DEV_SEED: int = 1402
DEV_N: int = 2
DEV_DELAYS = (1, 2, 3)



def test_grid_and_validate_cases() -> None:
    items = list(aw.cases(seed=DEV_SEED, n=DEV_N, delays=DEV_DELAYS))
    assert len(items) == DEV_N * len(DEV_DELAYS) * 2 * 3
    keys = [k for k, _ in items]
    assert keys == sorted(keys)
    aw.validate_cases(items, n=DEV_N, delays=DEV_DELAYS)


def test_nonaliasing_across_triple() -> None:
    items = list(aw.cases(seed=DEV_SEED, n=DEV_N, delays=(1,)))
    by_key = dict(items)
    w0 = by_key[(0, 1, 0, aw.KIND_CONTROL)]
    w1 = by_key[(0, 1, 0, aw.KIND_ONE_MISSING)]
    w2 = by_key[(0, 1, 0, aw.KIND_BOTH_MISSING)]
    assert w0.edges is not w1.edges and w0.edges is not w2.edges and w1.edges is not w2.edges
    assert w0.node_vecs is not w1.node_vecs and w0.node_vecs is not w2.node_vecs
    assert not np.shares_memory(w0.goal_vec, w1.goal_vec)
    assert not np.shares_memory(w1.goal_vec, w2.goal_vec)
    for nid in w0.node_vecs:
        assert not np.shares_memory(w0.node_vecs[nid], w1.node_vecs[nid])
        assert not np.shares_memory(w1.node_vecs[nid], w2.node_vecs[nid])


def test_expert_inputs_no_cue_and_matched() -> None:
    items = dict(aw.cases(seed=DEV_SEED, n=1, delays=(1, 2)))
    for d in (1, 2):
        for s in (0, 1):
            x0 = aw.expert_inputs((0, d, s, 0), items[(0, d, s, 0)])
            x1 = aw.expert_inputs((0, d, s, 1), items[(0, d, s, 1)])
            x2 = aw.expert_inputs((0, d, s, 2), items[(0, d, s, 2)])
            assert x0.shape == (d + 7, aw.PACK_DIM) and x0.dtype == np.float32
            assert x1.shape == (d + 6, aw.PACK_DIM) and x1.dtype == np.float32
            assert x2.shape == (d + 6, aw.PACK_DIM) and x2.dtype == np.float32

            # No action/clock cue in branch_clock.pack output (last_action [64:70], clock [77]).
            for x in (x0, x1, x2):
                assert np.all(x[:, 64:70] == 0.0)
                assert np.all(x[:, 77] == 0.0)

            assert x0[: d + 4].tobytes() == x1[: d + 4].tobytes() == x2[: d + 4].tobytes()
            assert x1[: d + 5].tobytes() == x2[: d + 5].tobytes()
            assert x2[d + 4].tobytes() == x2[d + 5].tobytes()

        for k in aw.KINDS:
            assert (
                aw.expert_inputs((0, d, 0, k), items[(0, d, 0, k)])[d + 2].tobytes()
                == aw.expert_inputs((0, d, 1, k), items[(0, d, 1, k)])[d + 2].tobytes()
            )


def test_validate_cases_rejects_malformed() -> None:
    items = list(aw.cases(seed=DEV_SEED, n=1, delays=(1,)))

    # Missing key
    with pytest.raises(ValueError, match="Key grid mismatch"):
        aw.validate_cases(items[:-1], n=1, delays=(1,))

    # Unsorted keys
    swapped = list(items)
    swapped[0], swapped[1] = swapped[1], swapped[0]
    with pytest.raises(ValueError, match="Key grid mismatch"):
        aw.validate_cases(swapped, n=1, delays=(1,))

    # Aliased edges dict
    aliased = list(items)
    k0, w0 = aliased[0]
    k1, w1 = aliased[1]
    aliased[1] = (k1, dataclasses.replace(w1, edges=w0.edges))
    with pytest.raises(ValueError, match="Aliased edges"):
        aw.validate_cases(aliased, n=1, delays=(1,))

    # Bad k2 goal_node_id
    bad_k2 = list(items)
    k2, w2 = bad_k2[2]
    bad_k2[2] = (k2, dataclasses.replace(w2, goal_node_id=0))
    with pytest.raises(ValueError, match="Invalid k2 metadata"):
        aw.validate_cases(bad_k2, n=1, delays=(1,))


def test_helper_validation() -> None:
    with pytest.raises(ValueError):
        aw.budget_for_delay(0)
    with pytest.raises(ValueError):
        aw.fork_node_for_delay(-1)
    with pytest.raises(ValueError):
        aw.expert_actions(1, 2, 0)
    with pytest.raises(ValueError):
        aw.expert_actions(1, 0, 3)

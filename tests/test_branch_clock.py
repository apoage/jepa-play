"""Tests for J260-clock-control."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.branch_clock import (
    PACK_DIM,
    StatelessClockPolicy,
    check_restricted_equalities,
    mirror_pair,
    pack,
    restrict_observation,
    run_audit,
    run_episode_view,
)
from experiments.branch_env import (
    DEV_SEED,
    INSPECT_0,
    NUM_ACTIONS,
    NUM_OUTCOMES,
    OUTCOME_RESTORED,
    OUTCOME_SAVED,
    RETURN,
    SAVE,
    STRATA,
    VEC_DIM,
    BranchEnv,
    generate_dev_pairs,
    verify_replay,
)


def test_pack_shape_order_and_restriction() -> None:
    pairs = generate_dev_pairs(seed=DEV_SEED, pairs_per_stratum=16)
    world = pairs["return_challenge"][0].complete
    env = BranchEnv(world)
    env.reset()
    obs_saved, out_s, _ = env.step(SAVE)
    assert out_s == OUTCOME_SAVED
    env.step(INSPECT_0)
    obs_restored, out_r, _ = env.step(RETURN)
    assert out_r == OUTCOME_RESTORED

    p_saved = pack(obs_saved)
    p_restored = pack(obs_restored)
    assert p_saved.shape == (PACK_DIM,) and p_saved.dtype == np.float32
    assert p_restored.shape == (PACK_DIM,) and p_restored.dtype == np.float32

    # Order: current_vec(32), goal_vec(32), last_action(6), last_outcome(7), remaining_frac(1)
    assert np.array_equal(p_saved[:VEC_DIM], obs_saved.current_vec)
    assert np.array_equal(p_saved[VEC_DIM : 2 * VEC_DIM], obs_saved.goal_vec)
    # Zeroed last_action and remaining_frac
    a_start = 2 * VEC_DIM
    o_start = a_start + NUM_ACTIONS
    assert np.all(p_saved[a_start:o_start] == 0.0)
    assert p_saved[-1] == 0.0
    # OUTCOME_RESTORED mapped to OUTCOME_SAVED
    assert p_restored[o_start + OUTCOME_SAVED] == 1.0
    assert p_restored[o_start + OUTCOME_RESTORED] == 0.0
    # Identical packed observations on same-root SAVE vs RETURN
    assert np.array_equal(p_saved, p_restored)

    # Mutating restricted copy does not mutate input obs
    r = restrict_observation(obs_saved)
    r.current_vec[:] = 0.0
    assert np.linalg.norm(obs_saved.current_vec) == pytest.approx(1.0, abs=1e-5)


def test_mirror_pair_swaps_root_only() -> None:
    pairs = generate_dev_pairs(seed=DEV_SEED, pairs_per_stratum=16)
    p = pairs["return_challenge"][0]
    mp = mirror_pair(p)

    assert mp.winning_side == 1 - p.winning_side
    assert mp.present_first == p.present_first
    assert np.array_equal(mp.complete.goal_vec, p.complete.goal_vec)
    assert np.array_equal(mp.missing.goal_vec, p.missing.goal_vec)
    for nid in p.complete.node_vecs:
        assert np.array_equal(mp.complete.node_vecs[nid], p.complete.node_vecs[nid])
    # Root edge labels swapped; non-root unchanged
    for (parent, label), child in p.complete.edges.items():
        expected_label = (1 - label) if parent == p.complete.root_id else label
        assert mp.complete.edges[(parent, expected_label)] == child


def test_equality_checks_pass() -> None:
    pairs = generate_dev_pairs(seed=DEV_SEED, pairs_per_stratum=16)
    eq = check_restricted_equalities(pairs)
    assert eq["all_passed"]
    assert eq["save_vs_return_equal"] == eq["save_vs_return_checked"] > 0
    assert eq["initial_mirror_equal"] == eq["initial_mirror_checked"] > 0


def test_audit_gates_and_replay() -> None:
    report = run_audit(seed=DEV_SEED, pairs_per_stratum=16)
    g = report["gates"]
    assert g["shortcut_confirmed"] is True
    assert g["raw_clock_all_strata_ge_90pct"] is True
    assert g["raw_clock_margin_over_best_fixed_rc"] >= 0.20
    assert g["restriction_validated"] is True
    assert g["scripted_all_quartets_both_views"] is True
    assert g["restricted_clock_rc_pair_le_50pct"] is True
    assert g["restricted_clock_rc_zero_quartets"] is True
    assert g["equality_checks_passed"] is True

    # Replay check on restricted episode
    pairs = generate_dev_pairs(seed=DEV_SEED, pairs_per_stratum=16)
    world = pairs["return_challenge"][0].complete
    res = run_episode_view(world, StatelessClockPolicy(), view="restricted")
    verify_replay(world, res.trace)


def test_saved_traces_and_paired_counts():
    import json
    from pathlib import Path
    from experiments.branch_env import BranchEnv

    saved = json.loads(Path("notes/results/branch-clock.json").read_text())
    regenerated = run_audit()
    # Normalizing the random FP32 vectors can differ by ulps across NumPy builds.
    assert regenerated.pop("input_hash") == run_audit()["input_hash"]
    assert len(saved.pop("input_hash")) == 16
    assert saved == regenerated
    worlds = generate_dev_pairs()
    assert len(saved["traces"]) == 1536

    def replay(world, trace):
        actions, outcomes = trace
        env = BranchEnv(world)
        env.reset()
        done = False
        for action, expected in zip(actions, outcomes, strict=True):
            assert not done
            _, outcome, done = env.step(action)
            assert outcome == expected
        assert done
        return env.score()[0]

    for view, policies in saved["results"].items():
        for policy, strata in policies.items():
            for name, metrics in strata.items():
                scores = []
                for pair in worlds[name]:
                    for member in (pair, mirror_pair(pair)):
                        both = []
                        for world in (member.complete, member.missing):
                            trace = saved["traces"][f"{view}/{policy}/{world.world_id}"]
                            both.append(replay(world, trace))
                        scores.append(all(both))
                assert sum(scores) == metrics["pair_correct_count"]
                assert sum(a and b for a, b in zip(scores[::2], scores[1::2])) == metrics["both_mirror_pairs_correct_count"]
    trace[1][0] = -1
    with pytest.raises(AssertionError):
        replay(world, trace)

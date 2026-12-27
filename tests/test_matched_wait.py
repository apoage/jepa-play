"""DEV tests for experiments.matched_wait on real MemoryEnv."""

from __future__ import annotations

import numpy as np
import pytest

from experiments import branch_env as be
from experiments import feedback_batch as fb
from experiments import matched_wait as mw_exp
from experiments import memory_world as mw
from experiments import revisit_world as rw


def _strict_route(d: int, s: int, mode: str) -> list[int]:
    prefix = [be.INSPECT_0] * (d + 2) + [be.SAVE, 1 + s, be.INSPECT_0]
    if mode == "branch_hit":
        return prefix + [be.ANSWER]
    if mode == "branch_miss":
        return prefix + [be.RETURN, 2 - s, be.ANSWER]
    if mode == "bridge_hit":
        return prefix + [be.RETURN, 2 - s, mw.READ, be.INSPECT_0, be.INSPECT_0, be.ANSWER]
    if mode == "bridge_miss":
        return prefix + [be.RETURN, 2 - s, mw.READ, be.INSPECT_0, be.INSPECT_0, be.ABSTAIN]
    raise ValueError(f"Unknown mode: {mode}")


def _rollout_encoded(
    world: object, actions: list[int]
) -> tuple[list[np.ndarray], list[int], bool, mw.MemoryEnv]:
    env = mw.MemoryEnv(world)
    obs = env.reset()
    encoded: list[np.ndarray] = [fb.encode(obs, None, "feedback")]
    outcomes: list[int] = []
    done = False
    for act in actions:
        assert not done, "Episode ended early"
        obs, outcome, done = env.step(act)
        outcomes.append(int(outcome))
        if not done:
            encoded.append(fb.encode(obs, act, "feedback"))
    return encoded, outcomes, done, env


def _assert_terminal_outcome(mode: str, env: mw.MemoryEnv) -> None:
    if mode in ("branch_hit", "branch_miss", "bridge_hit"):
        assert env.at_goal
        assert env._terminated_by == "ANSWER"
    elif mode == "bridge_miss":
        assert not env.at_goal
        assert env._terminated_by == "ABSTAIN"
    else:
        raise ValueError(f"Unknown mode: {mode}")


def test_counts_keys_and_budgets() -> None:
    for repeat in (False, True):
        items = list(mw_exp.cases(seed=1402, n=1, delays=(1, 6), repeat=repeat))
        assert len(items) == 1 * 2 * 2 * 4
        for (i, d, s, mode), world in items:
            assert i == 0
            assert d in (1, 6)
            assert s in (0, 1)
            assert mode in rw.MODES
            assert world.mode == mode
            assert world.delay == d
            assert world.budget == d + 13


def test_matched_wait_replay_invariants() -> None:
    base_map = {
        (i, s, mode): w
        for (i, d, s, mode), w in rw.cases(seed=1402, n=1, delays=(6,))
    }
    nat_map = {
        k: w for k, w in mw_exp.cases(seed=1402, n=1, delays=(1, 6), repeat=False)
    }
    rep_map = {
        k: w for k, w in mw_exp.cases(seed=1402, n=1, delays=(1, 6), repeat=True)
    }

    assert set(nat_map.keys()) == set(rep_map.keys())

    for s in (0, 1):
        for mode in rw.MODES:
            base_w = base_map[(0, s, mode)]
            short_nat = nat_map[(0, 1, s, mode)]
            short_rep = rep_map[(0, 1, s, mode)]
            long_nat = nat_map[(0, 6, s, mode)]
            long_rep = rep_map[(0, 6, s, mode)]

            # Rollout all four variants plus base world.
            enc_base, _, done_base, env_base = _rollout_encoded(
                base_w, _strict_route(6, s, mode)
            )
            enc_sn, _, done_sn, env_sn = _rollout_encoded(
                short_nat, _strict_route(1, s, mode)
            )
            enc_sr, _, done_sr, env_sr = _rollout_encoded(
                short_rep, _strict_route(1, s, mode)
            )
            enc_ln, _, done_ln, env_ln = _rollout_encoded(
                long_nat, _strict_route(6, s, mode)
            )
            enc_lr, _, done_lr, env_lr = _rollout_encoded(
                long_rep, _strict_route(6, s, mode)
            )

            for done, env in (
                (done_base, env_base),
                (done_sn, env_sn),
                (done_sr, env_sr),
                (done_ln, env_ln),
                (done_lr, env_lr),
            ):
                assert done
                assert env.invalid == 0
                _assert_terminal_outcome(mode, env)

            # Natural long is byte-identical to base world.
            assert len(enc_ln) == len(enc_base)
            for a, b in zip(enc_ln, enc_base):
                assert a.tobytes() == b.tobytes()

            # Short worlds are identical across repeat=False and repeat=True.
            assert len(enc_sn) == len(enc_sr)
            for a, b in zip(enc_sn, enc_sr):
                assert a.tobytes() == b.tobytes()

            # Removing the 5 extra neutral slots (indices 3..7: after root=0,
            # cue=1, first_neutral=2) leaves a byte-identical input sequence.
            ln_dropped = enc_ln[:3] + enc_ln[8:]
            lr_dropped = enc_lr[:3] + enc_lr[8:]
            assert len(ln_dropped) == len(enc_sn)
            assert len(lr_dropped) == len(enc_sr)
            for a, b in zip(ln_dropped, enc_sn):
                assert a.tobytes() == b.tobytes()
            for a, b in zip(lr_dropped, enc_sr):
                assert a.tobytes() == b.tobytes()

            # In repeated long, the 5 extra neutral slots (3..7) are
            # byte-identical to the first neutral slot (2).
            first_neutral_bytes = enc_lr[2].tobytes()
            for t in range(3, 8):
                assert enc_lr[t].tobytes() == first_neutral_bytes


def test_no_mutation_of_base_world() -> None:
    base_before = {
        (i, s, mode): {
            "node_vecs": {nid: v.copy() for nid, v in w.node_vecs.items()},
            "edges": dict(w.edges),
            "budget": w.budget,
            "delay": w.delay,
        }
        for (i, d, s, mode), w in rw.cases(seed=1402, n=1, delays=(6,))
    }

    for repeat in (False, True):
        for (i, d, s, mode), w in mw_exp.cases(
            seed=1402, n=1, delays=(1, 6), repeat=repeat
        ):
            # Mutate the returned world to verify isolation.
            w.edges[(999, 0)] = 1000
            for nid in list(w.node_vecs.keys()):
                w.node_vecs[nid][:] = 999.0

    for (i, d, s, mode), w in rw.cases(seed=1402, n=1, delays=(6,)):
        snap = base_before[(i, s, mode)]
        assert w.budget == snap["budget"]
        assert w.delay == snap["delay"]
        assert w.edges == snap["edges"]
        assert set(w.node_vecs.keys()) == set(snap["node_vecs"].keys())
        for nid, vec in snap["node_vecs"].items():
            assert np.array_equal(w.node_vecs[nid], vec)


def test_invalid_args() -> None:
    with pytest.raises(ValueError):
        list(mw_exp.cases(seed=1402, n=0, delays=(1, 6)))
    with pytest.raises(ValueError):
        list(mw_exp.cases(seed=1402, n=1, delays=()))
    with pytest.raises(ValueError):
        list(mw_exp.cases(seed=1402, n=1, delays=(3,)))

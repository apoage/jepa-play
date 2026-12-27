"""Unit tests for experiments.joint_stream (DEV seed 1402, untrained init)."""

from __future__ import annotations

import json

import jax

from experiments import joint_stream
from jepa_play import read_action, recurrent


def _untrained_params(seed: int = 1402):
    return read_action.upgrade(recurrent.init_params(seed))


def test_audit_dev_1402_json_safe_and_counts():
    params = _untrained_params(1402)
    report = joint_stream.audit(params, seed=1402)

    # Strictly JSON-safe
    roundtrip = json.loads(json.dumps(report))
    assert isinstance(roundtrip["passed"], bool)
    assert roundtrip["passed"] is True

    diag = roundtrip["diagnostics"]
    assert diag["seed"] == 1402
    assert diag["revision_seed"] == 1402
    assert diag["delay"] == 3
    assert diag["memory_cases"] == 28
    assert diag["revision_cases"] == 6
    assert diag["total_cases"] == 34
    assert diag["error_count"] == 0
    assert diag["text_s_total"] >= 0.0
    assert diag["text_s_max"] >= 0.0

    # Every case has ordered, complete digests matching its actions
    cases = roundtrip["cases"]
    assert len(cases) == 34
    for case in cases:
        assert case["stream_ok"] is True
        assert case["tiles"] == len(case["actions"])
        digests = case["digests"]
        assert len(digests) == len(case["actions"])
        for i, d in enumerate(digests):
            assert d["query_id"] == case["query_id"]
            assert d["segment_index"] == i
            assert isinstance(d["digest"], str) and len(d["digest"]) > 0


def test_offline_branch_env_handles_read_without_store():
    from experiments import branch_env as branch
    from experiments import revise_world

    key, world = next(revise_world.cases(seed=1402, n=1, delays=(3,)))
    _i, d, _s, _k = key
    env = joint_stream._OfflineBranchEnv(
        world,
        max_ops=revise_world.budget_for_delay(d),
        fork_id=revise_world.fork_node_for_delay(d),
    )
    obs = env.reset()
    next_obs, outcome, done = env.step(read_action.READ)

    assert done is True
    assert outcome == branch.OUTCOME_INVALID
    assert env.reads == 1
    assert env.offline_read is True
    assert next_obs is obs

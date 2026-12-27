"""DEV unit tests for J499-terminal-audit (seed=1402, n=1)."""

from __future__ import annotations

import json

from experiments import branch_env as be
from experiments import terminal_audit as ta

DEV_SEED: int = 1402
DEV_N: int = 1


class _AlwaysActionController:
    def __init__(self, action: int) -> None:
        self._action = int(action)

    def act(self, obs78) -> int:
        assert obs78.shape == (78,)
        return self._action


def test_always_answer_fails_and_is_json_safe() -> None:
    def make_policy(variant: str):
        assert variant in ta.VARIANTS
        return _AlwaysActionController(be.ANSWER)

    report = ta.run(seed=DEV_SEED, n=DEV_N, make_policy=make_policy)

    # JSON round-trip check
    dumped = json.dumps(report)
    reloaded = json.loads(dumped)
    assert reloaded["experiment_id"] == ta.EXPERIMENT_ID
    assert reloaded["seed"] == DEV_SEED
    assert reloaded["n"] == DEV_N
    assert reloaded["total_groups"] == 4
    assert reloaded["passed"] is False

    for variant in ta.VARIANTS:
        vs = reloaded["by_variant"][variant]
        assert vs["passed"] is False
        assert vs["total_groups"] == 4
        assert vs["total_episodes"] == 28
        assert vs["total_wrong_answers"] > 0
        assert vs["total_reads"] == 0
        assert vs["total_invalid_ops"] == 0
        assert vs["total_timeouts"] == 0
        assert vs["first_counterexample"] is not None
        assert vs["failure_count"] == len(vs["failures"])
        assert set(vs["by_mode"].keys()) == set(ta.ALL_MODES)


def test_always_abstain_has_no_wrong_answers_but_fails_groups() -> None:
    def make_policy(variant: str):
        assert variant in ta.VARIANTS
        return _AlwaysActionController(be.ABSTAIN)

    report = ta.run(seed=DEV_SEED, n=DEV_N, make_policy=make_policy)
    assert report["passed"] is False

    rev = report["by_variant"]["reverse"]
    assert rev["total_wrong_answers"] == 0
    assert rev["total_reads"] == 0
    assert rev["total_invalid_ops"] == 0
    assert rev["complete_terminal_groups"] == 0
    assert rev["total_raw_steps"] == 28
    assert rev["total_premature"] == 28
    assert rev["by_mode"]["bridge_hit"]["terminal_ok"] == 0
    assert rev["by_mode"]["bridge_miss"]["terminal_ok"] == 0
    assert rev["by_mode"]["direct"]["terminal_ok"] == 0


def test_dev_reverse_and_partial_evidence():
    report = ta.run(seed=DEV_SEED, n=DEV_N)
    assert report["passed"]
    variants = report["by_variant"]
    assert variants["reverse"]["complete_exact_groups"] == 0
    for mode in ta.BRIDGE_MODES:
        assert variants["immediate"]["by_mode"][mode]["premature"] == 4
        assert variants["explore"]["by_mode"][mode]["terminal_ok"] == 4

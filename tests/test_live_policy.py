"""Unit tests for J340-live-policy using temporary mock J339 fixtures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import authored_revision, live_policy
from experiments.branch_env import ABSTAIN, ANSWER, INSPECT_0
from jepa_play import read_action

DEV_SEED = 1402


def _mock_demo(
    d1: int, goal: int, order: int, first: str, second: str
) -> Tuple[int, ...]:
    # Compact deterministic script matching Q1=READ, reply->INSPECT_0->Q2, then:
    # clean -> INSPECT_0, absent -> READ+ABSTAIN, keep/flip -> READ+INSPECT_0.
    prefix = (INSPECT_0,) * d1 + (read_action.READ, INSPECT_0)
    if second == "clean":
        return prefix + (INSPECT_0, INSPECT_0, ANSWER)
    if second == "absent":
        return prefix + (read_action.READ, ABSTAIN)
    return prefix + (read_action.READ, INSPECT_0, INSPECT_0, ANSWER)


class _MockEnv:
    def __init__(self, seed, d1, goal, order, key_order, first, second) -> None:
        self.demo = _mock_demo(d1, goal, order, first, second)
        self.scans = 0
        self.at_goal = False
        self._step = 0
        self._second = second

    def reset(self) -> np.ndarray:
        self.scans = 0
        self.at_goal = False
        self._step = 0
        return np.zeros(read_action.OBS_DIM, dtype=np.float32)

    def step(self, action: int):
        self._step += 1
        if action in (INSPECT_0,):
            self.scans += 1
        done = False
        if action == ANSWER:
            done = True
            self.at_goal = self._second != "absent"
        elif action == ABSTAIN:
            done = True
            self.at_goal = False
        elif self._step >= live_policy.BUDGET:
            done = True
        return np.zeros(read_action.OBS_DIM, dtype=np.float32), 0, done


class _MockLiveUpdates:
    @staticmethod
    def demo_actions(d1, goal, order, first, second):
        return _mock_demo(d1, goal, order, first, second)

    @staticmethod
    def make_env(seed, d1, goal, order, key_order, first, second):
        return _MockEnv(seed, d1, goal, order, key_order, first, second)

    class Script:
        def __init__(self, variant: str) -> None:
            self.variant = variant
            self._t = 0
            self._demo = _mock_demo(1, 0, 0, "keep", "keep")

        def act(self, obs: np.ndarray) -> int:
            if self.variant == "ignore":
                return INSPECT_0
            if self.variant == "always":
                return read_action.READ
            # reference
            a = self._demo[min(self._t, len(self._demo) - 1)]
            self._t += 1
            return a


def _make_stub_plastic_fits() -> dict[int, dict[str, jnp.ndarray]]:
    base = authored_revision.build_params()
    return {seed: {k: jnp.array(v, copy=True) for k, v in base.items()} for seed in (2501, 2502, 2503)}


def test_trace_schema_and_fingerprints(tmp_path: Path) -> None:
    fits = _make_stub_plastic_fits()
    out_dir = tmp_path / "out"
    summary = live_policy.run_evaluation(
        fits,
        out_dir,
        authored_params=authored_revision.build_params(),
        live_updates_module=_MockLiveUpdates,
        seeds=(DEV_SEED,),
        d1_values=(1,),
        goals=(0,),
        orders=(0,),
        key_orders=(0,),
        first_modes=("keep",),
        second_modes=("keep", "clean", "absent"),
        min_exact_groups=0,
    )

    assert summary["fingerprints"]["unchanged"] is True
    assert set(summary["policies"].keys()) == {
        "2501",
        "2502",
        "2503",
        "authored",
        "reference",
        "ignore",
        "always",
    }

    traces_path = out_dir / "traces.jsonl"
    assert traces_path.is_file()
    lines = [json.loads(line) for line in traces_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 7 * 3
    for row in lines:
        assert tuple(row.keys()) == live_policy.TRACE_KEYS
        assert isinstance(row["policy"], str)
        assert isinstance(row["actions"], list)
        assert isinstance(row["scans"], int)
        assert isinstance(row["at_goal"], bool)

    assert (out_dir / "summary.json").is_file()


def test_refuses_non_empty_output_dir(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "existing.txt").write_text("hi", encoding="utf-8")
    with pytest.raises(FileExistsError):
        live_policy.run_evaluation(
            _make_stub_plastic_fits(),
            out_dir,
            authored_params=authored_revision.build_params(),
            live_updates_module=_MockLiveUpdates,
            seeds=(DEV_SEED,),
            d1_values=(1,),
            goals=(0,),
            orders=(0,),
            key_orders=(0,),
            first_modes=("keep",),
            second_modes=("keep",),
        )


def test_summarize_policy_gates_and_rates() -> None:
    case_keep = (DEV_SEED, 1, 0, 0, 0, "keep", "keep")
    case_clean = (DEV_SEED, 1, 0, 0, 0, "keep", "clean")
    demo_keep = (INSPECT_0, read_action.READ, INSPECT_0, read_action.READ, INSPECT_0, INSPECT_0, ANSWER)
    demo_clean = (INSPECT_0, read_action.READ, INSPECT_0, INSPECT_0, INSPECT_0, ANSWER)
    demo_map = {case_keep: demo_keep, case_clean: demo_clean}

    records = [
        live_policy._build_trace("2501", case_keep, list(demo_keep), 4, True),
        live_policy._build_trace(
            "2501",
            case_clean,
            [INSPECT_0, read_action.READ, INSPECT_0, read_action.READ, INSPECT_0, ANSWER],
            3,
            False,
        ),
    ]
    stats = live_policy._summarize_policy(
        records,
        demo_map,
        second_modes=("keep", "clean"),
        key_orders=(0,),
        cases_per_group=2,
    )
    assert stats["exact_groups"] == 0
    assert stats["exact_cases"] == 1
    assert stats["unsupported"] == 1
    assert stats["abs_read_errors"] == 1
    assert stats["q1_read_rates"]["k0_keep"] == {"reads": 1, "reached": 1, "rate": 1.0}
    assert stats["q2_read_rates"]["k0_clean"] == {"reads": 1, "reached": 1, "rate": 1.0}


def test_real_dev_rollout_agrees_with_independent_replay(tmp_path):
    from experiments import live_policy as policy, live_replay as replay

    # Exercise all seven slots with constructed weights as DEV fixtures.
    fixtures = {i: policy.authored_revision.build_params() for i in policy.PLASTIC_FIT_SEEDS}
    result = policy.run_evaluation(fixtures, tmp_path, seeds=(1402,))
    rows = replay.load_jsonl(tmp_path / "traces.jsonl")
    check = replay.replay_traces(rows, seeds=(1402,))
    assert result["gate_passed"] == check["gates"]["pass"]
    assert check["gates"]["reference_pass"]
    for name, stats in result["policies"].items():
        other = check["summary"][name]
        assert stats["exact_groups"] == other["complete_groups"]
        assert stats["exact_cases"] == other["exact_episodes"]
        assert stats["unsupported"] == other["unsupported_answers"]
        assert stats["abs_read_errors"] == other["abs_read_errors"]
        assert stats["scans_total"] == other["total_scans"]
        assert stats["abstentions"] == other["abstentions"]

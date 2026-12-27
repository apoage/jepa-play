"""CPU unit tests for experiments/chain_rollout.py (J386) using mocks only."""

from __future__ import annotations

import ast
import gzip
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import jax.numpy as jnp
import numpy as np

from experiments import chain_rollout
from jepa_play import read_action


@dataclass
class _MockObs:
    current_vec: np.ndarray
    goal_vec: np.ndarray
    last_action: np.ndarray
    last_outcome: np.ndarray
    remaining_frac: np.float32


@dataclass
class _MockWorld:
    d: int
    side: int
    is_complete: bool
    goal_vec: np.ndarray
    first_vec: np.ndarray


class _MockBranchEnv:
    """Minimal deterministic mock matching the chain rollout grammar."""

    def __init__(self, world: _MockWorld, max_ops: int, extra_forks: set[int]) -> None:
        self.world = world
        self.max_ops = max_ops
        self.extra_forks = set(extra_forks)
        self._step = 0
        self._invalid_ops = False
        self._done = False
        self._correct = False
        self._fork_idx = 2 + world.d
        self._last_action = -1

    def _obs(self, outcome_idx: int, cur_vec: np.ndarray) -> _MockObs:
        last_action = np.zeros(6, dtype=np.float32)
        if 0 <= self._last_action < 6:
            last_action[self._last_action] = 1.0
        last_outcome = np.zeros(6, dtype=np.float32)
        last_outcome[outcome_idx] = 1.0
        rem = np.float32(max(0, self.max_ops - self._step) / max(1, self.max_ops))
        return _MockObs(
            current_vec=cur_vec.copy(),
            goal_vec=self.world.goal_vec.copy(),
            last_action=last_action,
            last_outcome=last_outcome,
            remaining_frac=rem,
        )

    def reset(self) -> _MockObs:
        self._step = 0
        return self._obs(0, self.world.first_vec)

    def step(self, action: int) -> Tuple[_MockObs, int, bool]:
        self._last_action = int(action)
        idx = self._step
        self._step += 1

        if action in (chain_rollout.ANSWER, chain_rollout.ABSTAIN):
            self._done = True
            if idx == self._fork_idx + 1:
                if self.world.is_complete:
                    self._correct = action == chain_rollout.ANSWER
                else:
                    self._correct = action == chain_rollout.ABSTAIN
            else:
                self._correct = False
            return self._obs(chain_rollout.OUTCOME_MOVED, self.world.goal_vec), chain_rollout.OUTCOME_MOVED, True

        if idx < self._fork_idx:
            if action != chain_rollout.INSPECT_0:
                self._invalid_ops = True
            # Step 0->1 delivers preview vector; matches goal iff side == 0
            cur = self.world.goal_vec if (idx == 0 and self.world.side == 0) else np.zeros(32, dtype=np.float32)
            out = chain_rollout.OUTCOME_MOVED
        elif idx == self._fork_idx:
            expected = chain_rollout.INSPECT_0 if self.world.side == 0 else chain_rollout.INSPECT_1
            if action == expected and self.world.is_complete:
                out = chain_rollout.OUTCOME_MOVED
                cur = self.world.goal_vec
            else:
                out = chain_rollout.OUTCOME_MISSING_EDGE
                cur = np.zeros(32, dtype=np.float32)
        else:
            self._invalid_ops = True
            out = chain_rollout.OUTCOME_MISSING_EDGE
            cur = np.zeros(32, dtype=np.float32)

        if self._step >= self.max_ops:
            self._done = True
        return self._obs(out, cur), out, self._done

    def score(self) -> Tuple[bool, str]:
        return bool(self._correct), "ok" if self._correct else "wrong"


def _mock_pack(obs: _MockObs) -> np.ndarray:
    vec = np.zeros(78, dtype=np.float32)
    vec[:32] = obs.current_vec
    vec[32:64] = obs.goal_vec
    vec[70:76] = obs.last_outcome
    vec[76] = obs.remaining_frac
    return vec


def _mock_pack_next(obs: _MockObs) -> np.ndarray:
    vec = _mock_pack(obs)
    vec[70:76] = 0.0
    vec[70 + chain_rollout.OUTCOME_MOVED] = 1.0
    return vec


def _make_mock_params(seed: int) -> Dict[str, jnp.ndarray]:
    params: Dict[str, jnp.ndarray] = {}
    for name, shape in read_action.PARAM_SHAPES.items():
        params[name] = jnp.zeros(shape, dtype=jnp.float32)
    # Slightly deterministic non-zero h0 within [-1, 1]
    params["h0"] = jnp.full((read_action.STATE_DIM,), np.float32(0.01 * (seed % 5)), dtype=jnp.float32)
    return params


def _make_mock_cases(n: int = 2) -> List[Tuple[chain_rollout.CaseKey, _MockWorld, _MockWorld]]:
    cases = []
    for i in range(n):
        goal = np.ones(32, dtype=np.float32) * np.float32(i + 1)
        root = np.full(32, np.float32(-1.0), dtype=np.float32)
        for d1, d2 in ((2, 1), (3, 3)):
            for s1 in (0, 1):
                for m1 in (0, 1):
                    for s2 in (0, 1):
                        for m2 in (0, 1):
                            key = (i, d1, d2, s1, m1, s2, m2)
                            w1 = _MockWorld(d=d1, side=s1, is_complete=(m1 == 0), goal_vec=goal, first_vec=goal if s1 == 0 else root)
                            w2 = _MockWorld(d=d2, side=s2, is_complete=(m2 == 0), goal_vec=goal, first_vec=goal if s2 == 0 else root)
                            cases.append((key, w1, w2))
    return cases


def test_no_top_level_sibling_imports() -> None:
    src = Path(chain_rollout.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("experiments."):
            raise AssertionError(f"Forbidden top-level sibling import: from {node.module}")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("experiments."):
                    raise AssertionError(f"Forbidden top-level sibling import: import {alias.name}")


def test_run_evaluation_mock_dev_n2(tmp_path: Path) -> None:
    out_dir = tmp_path / "eval_out"
    mock_env_mod = SimpleNamespace(BranchEnv=_MockBranchEnv)
    cases = _make_mock_cases(n=2)

    summary = chain_rollout.run_evaluation(
        root=tmp_path / "fits",
        out_dir=out_dir,
        seed=chain_rollout.DEV_SEED,
        n=2,
        fit_seeds=(2901,),
        cases_iter=cases,
        load_frozen_fn=lambda root, arm, seed: _make_mock_params(seed),
        init_params_fn=lambda seed: _make_mock_params(seed),
        pack_fn=_mock_pack,
        pack_next_fn=_mock_pack_next,
        branch_env_mod=mock_env_mod,
        held_out=False,
    )

    assert (out_dir / "summary.json").exists()
    traces_path = out_dir / "traces.jsonl.gz"
    assert traces_path.exists()

    assert summary["num_cases"] == len(cases)
    assert summary["input_checks"]["fork_bit_identical"] is True
    assert summary["input_checks"]["twins_identical"] is True
    assert summary["gates"]["script_perfect"] is True
    assert summary["arms"]["script"]["accuracy"] == 1.0
    assert summary["arms"]["script"]["replay_failures"] == 0
    assert summary["arms"]["fixed"]["accuracy"] < 1.0

    expected_arms = {
        "carry_2901",
        "restart_2901",
        "fork_reset_2901",
        "external_2901",
        "initial_2901",
        "script",
        "fixed",
    }
    assert set(summary["arms"].keys()) == expected_arms

    seen_arms = set()
    line_count = 0
    with gzip.open(traces_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            line_count += 1
            seen_arms.add(rec["arm"])
            assert len(rec["key"]) == 7
            assert isinstance(rec["tree1_actions"], list)
            assert isinstance(rec["tree2_actions"], list)
            assert isinstance(rec["tree1_states_after"], list)
            assert isinstance(rec["tree2_states_after"], list)
            assert isinstance(rec["joint_correct"], bool)
            if rec["arm"].startswith("carry_"):
                assert len(rec["tree1_states_after"]) == len(rec["tree1_actions"])
                if rec["tree1_states_after"]:
                    assert len(rec["tree1_states_after"][0]) == 32
    assert seen_arms == expected_arms
    assert line_count == len(cases) * len(expected_arms)


def test_read_action_stops_e1_and_skips_e2() -> None:
    mock_env_mod = SimpleNamespace(BranchEnv=_MockBranchEnv)
    key, w1, w2 = _make_mock_cases(n=1)[0]
    h0 = jnp.zeros((32,), dtype=jnp.float32)

    def _always_read(obs: jnp.ndarray, state: jnp.ndarray):
        return state, jnp.int32(chain_rollout.READ_ACTION), jnp.float32(1.0)

    rec = chain_rollout.rollout_case(
        "carry_2901",
        key,
        w1,
        w2,
        jit_step=_always_read,
        h0=h0,
        pack_fn=_mock_pack,
        pack_next_fn=_mock_pack_next,
        branch_env_mod=mock_env_mod,
    )
    assert rec["read_failed"] is True
    assert rec["e2_entered"] is False
    assert rec["joint_correct"] is False
    assert rec["tree1_actions"] == [chain_rollout.READ_ACTION]
    assert rec["tree2_actions"] == []
    assert rec["tree2_states_after"] == []
    assert rec["replay_ok"] is True


def test_dev_chain_integration(tmp_path):
    from experiments import chain_preview, chain_fit, chain_audit, memory_fit
    chain_fit.validate_batch(chain_preview.training_batch(seed=1402, n=2))
    def loader(root, arm, seed):
        return memory_fit.init_memory_params(seed)
    summary = chain_rollout.run_evaluation(tmp_path, tmp_path / "eval", fit_seeds=(2901,),
                                            load_frozen_fn=loader)
    assert all(summary["input_checks"].values())
    assert summary["gates"]["script_perfect"]
    assert summary["arms"]["carry_2901"]["divergent_eligible"] == 16
    chain_audit.run_audit(tmp_path, tmp_path / "eval/traces.jsonl.gz", tmp_path / "audit",
                          load_frozen_fn=loader, train_seed=1402, train_n=2)


def test_wrong_answer_even_when_goal_exists():
    from experiments.chain_preview import cases
    pair = next(cases(1402, 2, train=False))
    rec = chain_rollout.rollout_case("carry_2901", *pair, h0=jnp.zeros(32),
                                     jit_step=lambda obs, h: (h, 4, 1.0))
    assert rec["unsupported_answer"] and rec["replay_ok"] and rec["e2_entered"]
    group = dict(accuracy=.98, complete_groups=30)
    arm = dict(by_schedule={"2,1": group}, unseen_s1m1={"2,1": group},
               divergent_ok=256, divergent_eligible=256, read_failed=0, invalid=0,
               replay_failures=0, unsupported_answer=int(rec["unsupported_answer"]))
    controls = {k: dict(by_schedule={"2,1": dict(accuracy=0.)})
                for k in ("fixed", "restart_2901", "fork_reset_2901")}
    controls.update(script=dict(by_schedule={"2,1": dict(accuracy=1.)}), carry_2901=arm)
    assert not chain_rollout._evaluate_gates(controls, [2901], 32)["gate_passed"]
    arm["unsupported_answer"] = 0
    assert chain_rollout._evaluate_gates(controls, [2901], 32)["gate_passed"]

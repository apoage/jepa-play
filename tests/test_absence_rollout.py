"""Unit tests for J398-absence-rollout using mocks only (no real fits/GPU)."""

from __future__ import annotations

import gzip
import json
import types
from pathlib import Path
from typing import Any, Dict, List, Tuple

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import absence_rollout as ar

FORK_VEC = np.array([9.0, 0.0], dtype=np.float32)
GOAL_VEC = np.array([1.0, 0.0], dtype=np.float32)
OTHER_VEC = np.array([0.0, 1.0], dtype=np.float32)
NEUTRAL_VEC = np.array([0.5, 0.5], dtype=np.float32)


class _Obs:
    def __init__(self, current_vec: np.ndarray, goal_vec: np.ndarray, last_outcome_idx: int):
        self.current_vec = np.asarray(current_vec, dtype=np.float32)
        self.goal_vec = np.asarray(goal_vec, dtype=np.float32)
        oh = np.zeros((7,), dtype=np.float32)
        oh[last_outcome_idx] = 1.0
        self.last_outcome = oh


class _World:
    def __init__(self, d: int, s: int, k: int):
        self.d = int(d)
        self.s = int(s)
        self.k = int(k)
        # k0: switch (both edges exist, tentative s leads to OTHER, opposite 1-s leads to GOAL)
        # k1: tentative edge (fork, s) missing, opposite 1-s leads to GOAL
        # k2: both fork edges missing
        self.missing = set()
        if k == 1:
            self.missing.add(s)
        elif k == 2:
            self.missing.add(0)
            self.missing.add(1)


class _FakeBranchEnv:
    def __init__(self, world: _World, max_ops: int, extra_forks: Any):
        self.world = world
        self.max_ops = int(max_ops)
        self.extra_forks = set(extra_forks)
        self.pos = 0
        self.saved_pos = None
        self.in_side = None
        self.ops = 0
        self.fork = world.d + 2

    def _obs(self, outcome: int) -> _Obs:
        if self.in_side is None:
            if self.pos == 0:
                cur = GOAL_VEC if self.world.s == 0 else OTHER_VEC
            elif self.pos == self.fork:
                cur = FORK_VEC
            else:
                cur = NEUTRAL_VEC
        else:
            cur = OTHER_VEC if self.in_side == self.world.s else GOAL_VEC
        return _Obs(cur, GOAL_VEC, outcome)

    def reset(self) -> _Obs:
        self.pos = 0
        self.saved_pos = None
        self.in_side = None
        self.ops = 0
        return self._obs(0)

    def step(self, action: int) -> Tuple[_Obs, int, bool]:
        self.ops += 1
        a = int(action)
        outcome = 6
        done = False
        if a == ar.SAVE:
            self.saved_pos = self.pos
            outcome = 4
        elif a in (ar.INSPECT_0, ar.INSPECT_1):
            side = a - 1
            if self.pos < self.fork and self.in_side is None:
                self.pos += 1
                outcome = 1
            elif self.pos == self.fork and self.in_side is None:
                if side in self.world.missing:
                    outcome = ar.OUTCOME_MISSING_EDGE
                else:
                    self.in_side = side
                    outcome = 1
            else:
                outcome = 2
        elif a == ar.RETURN:
            if self.saved_pos is not None:
                self.pos = self.saved_pos
                self.in_side = None
                outcome = 5
            else:
                outcome = 6
        elif a in (ar.ANSWER, ar.ABSTAIN):
            outcome = 1
            done = True
        if self.ops >= self.max_ops:
            done = True
        return self._obs(outcome), outcome, done


def _fake_branch_env_mod() -> types.SimpleNamespace:
    return types.SimpleNamespace(BranchEnv=_FakeBranchEnv)



@pytest.mark.parametrize("d", [1, 2])
@pytest.mark.parametrize("s", [0, 1])
def test_script_matches_reference_trajectories(d: int, s: int) -> None:
    be = _fake_branch_env_mod()
    prefix = [1] * (d + 2) + [0, 1 + s]

    res0 = ar._rollout_rule_policy(_World(d, s, 0), d, mode="script", branch_env_mod=be, fork_vec=FORK_VEC)
    assert res0["actions"] == prefix + [3, 2 - s, 4]
    assert res0["replay_ok"] is True
    assert res0["post_states"] == []
    assert res0["margins"] == []

    res1 = ar._rollout_rule_policy(_World(d, s, 1), d, mode="script", branch_env_mod=be, fork_vec=FORK_VEC)
    assert res1["actions"] == prefix + [2 - s, 4]
    assert res1["replay_ok"] is True

    res2 = ar._rollout_rule_policy(_World(d, s, 2), d, mode="script", branch_env_mod=be, fork_vec=FORK_VEC)
    assert res2["actions"] == prefix + [2 - s, 5]
    assert res2["replay_ok"] is True


@pytest.mark.parametrize("s", [0, 1])
def test_shortcut_and_fixed_left_trajectories(s: int) -> None:
    d = 1
    be = _fake_branch_env_mod()
    prefix = [1] * (d + 2) + [0, 1 + s]

    # shortcut abstains on first missing (k1 and k2), matches script on k0
    sc0 = ar._rollout_rule_policy(_World(d, s, 0), d, mode="shortcut", branch_env_mod=be, fork_vec=FORK_VEC)
    assert sc0["actions"] == prefix + [3, 2 - s, 4]
    sc1 = ar._rollout_rule_policy(_World(d, s, 1), d, mode="shortcut", branch_env_mod=be, fork_vec=FORK_VEC)
    assert sc1["actions"] == prefix + [5]
    sc2 = ar._rollout_rule_policy(_World(d, s, 2), d, mode="shortcut", branch_env_mod=be, fork_vec=FORK_VEC)
    assert sc2["actions"] == prefix + [5]

    # fixed_left always tries side 0 first
    fl1 = ar._rollout_rule_policy(_World(d, s, 1), d, mode="fixed_left", branch_env_mod=be, fork_vec=FORK_VEC)
    fl2 = ar._rollout_rule_policy(_World(d, s, 2), d, mode="fixed_left", branch_env_mod=be, fork_vec=FORK_VEC)
    if s == 0:
        assert fl1["actions"] == [1, 1, 1, 0, 1, 2, 4]
        assert fl2["actions"] == [1, 1, 1, 0, 1, 2, 5]
    else:
        assert fl1["actions"] == [1, 1, 1, 0, 1, 4]
        assert fl2["actions"] == [1, 1, 1, 0, 1, 2, 5]


def test_neural_rollout_excludes_read_from_outcomes() -> None:
    be = _fake_branch_env_mod()
    bc = types.SimpleNamespace(pack=lambda obs: np.zeros((78,), dtype=np.float32))
    step_count = {"n": 0}

    def jit_step(pvec: jnp.ndarray, state: jnp.ndarray):
        step_count["n"] += 1
        act = ar.INSPECT_0 if step_count["n"] == 1 else ar.READ_ACTION
        return state + 1.0, jnp.asarray(act, dtype=jnp.int32), jnp.asarray(0.25, dtype=jnp.float32)

    res = ar._rollout_neural_policy(_World(1, 0, 0), 1, jit_step, jnp.zeros((2,), dtype=jnp.float32), bc, be)
    assert res["actions"] == [ar.INSPECT_0, ar.READ_ACTION]
    assert len(res["outcomes"]) == 1  # READ excluded
    assert len(res["post_states"]) == 2
    assert len(res["margins"]) == 2
    assert res["ops"] == 2
    assert res["replay_ok"] is True


def test_rollout_and_write_outputs_no_overwrite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: List[str] = []
    keys = [(0, 1, 0, 0), (0, 1, 0, 1), (0, 1, 0, 2)]
    items = [(k, _World(*k[1:])) for k in keys]

    aw = types.SimpleNamespace(
        cases=lambda seed, n, delays: (calls.append("cases") or items),
        validate_cases=lambda raw, n, delays: calls.append("validate"),
        expert_inputs=lambda key, world: np.zeros((4, 78), dtype=np.float32),
    )
    be = _fake_branch_env_mod()
    bc = types.SimpleNamespace(pack=lambda obs: np.zeros((78,), dtype=np.float32))
    pw = types.SimpleNamespace(FORK_VEC=FORK_VEC)
    cr = types.SimpleNamespace(
        _make_jit_step=lambda params: (
            lambda pvec, state: (state, jnp.asarray(ar.ABSTAIN, dtype=jnp.int32), jnp.asarray(0.0, dtype=jnp.float32))
        )
    )
    mf = types.SimpleNamespace(init_memory_params=lambda s: {"h0": jnp.zeros((2,), dtype=jnp.float32)})
    rf = types.SimpleNamespace(
        load_all=lambda root: (
            calls.append("load_all")
            or {f"{arm}_{s}": {"h0": jnp.zeros((2,), dtype=jnp.float32)} for arm in ar.ARMS for s in ar.DEFAULT_FIT_SEEDS}
        )
    )

    monkeypatch.setattr(ar, "_load_absence_world", lambda: aw)
    monkeypatch.setattr(ar, "_load_branch_env", lambda: be)
    monkeypatch.setattr(ar, "_load_branch_clock", lambda: bc)
    monkeypatch.setattr(ar, "_load_preview_worlds", lambda: pw)
    monkeypatch.setattr(ar, "_load_chain_rollout", lambda: cr)
    monkeypatch.setattr(ar, "_load_memory_fit", lambda: mf)
    monkeypatch.setattr(ar, "_load_revise_fit", lambda: rf)
    monkeypatch.setattr(ar.read_action, "param_fingerprint", lambda p: "mockhash")

    out_dir = tmp_path / "run1"
    rc = ar.main(["--root", str(tmp_path), "--out", str(out_dir), "--held-out"])
    assert rc == 0
    assert calls[0] == "load_all"
    assert calls[1] == "cases"
    assert calls[2] == "validate"

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["cases_count"] == 3
    assert manifest["replay_ok_count"] == manifest["traces_count"]
    assert "params" in manifest["fingerprints"]

    with gzip.open(out_dir / "inputs.jsonl.gz", "rt", encoding="utf-8") as fh:
        inp_rows = [json.loads(line) for line in fh]
    assert len(inp_rows) == 3
    assert set(inp_rows[0].keys()) == {"key", "inputs_hex_f32"}

    with gzip.open(out_dir / "traces.jsonl.gz", "rt", encoding="utf-8") as fh:
        tr_rows = [json.loads(line) for line in fh]
    assert len(tr_rows) == 3 * (3 + 6)
    required = {"policy", "key", "actions", "outcomes", "ops", "replay_ok", "post_states", "margins"}
    assert set(tr_rows[0].keys()) == required

    # Refuse overwrite
    with pytest.raises(FileExistsError):
        ar.main(["--root", str(tmp_path), "--out", str(out_dir), "--held-out"])

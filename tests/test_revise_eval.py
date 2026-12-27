"""Tests for J396-revise-eval using DEV seed 1402 n=2 and mocks."""

from __future__ import annotations

import gzip
import json
import sys
import types
from pathlib import Path
from typing import Any, Dict, List, Tuple

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import branch_clock, branch_env, preview_gaps, preview_worlds
from experiments import revise_eval


def _build_dev_revise_world_module() -> types.ModuleType:
    """In-memory mock matching experiments.revise_world contract on DEV seed 1402."""
    mod = types.ModuleType("experiments.revise_world")

    def expert_actions(d: int, s: int, kind: int) -> Tuple[int, ...]:
        prefix = (branch_env.INSPECT_0,) * (d + 2) + (
            branch_env.SAVE,
            1 + s,
        )
        if kind == 0:
            return prefix + (branch_env.ANSWER,)
        if kind == 1:
            return prefix + (branch_env.RETURN, 2 - s, branch_env.ANSWER)
        if kind == 2:
            return prefix + (branch_env.RETURN, 2 - s, branch_env.ABSTAIN)
        raise ValueError(f"Unknown kind: {kind}")

    def cases(seed: int, n: int, delays: Tuple[int, ...]):
        out = []
        for d in delays:
            quartets = preview_worlds.preview_worlds(seed, n, d)
            for i in range(n):
                q = quartets[i]
                for s in (0, 1):
                    order = "AB" if s == 0 else "BA"
                    base = preview_worlds._build_world(
                        f"dev_{i}_d{d}_s{s}_k0",
                        d,
                        order,
                        "A",
                        q.vec_a,
                        q.vec_b,
                        q.neutral_vecs,
                    )
                    out.append(((i, d, s, 0), base))

                    # Switch: swap ONLY the two leaf vectors, update winning_side & goal_node_id
                    fork_id = d + 2
                    leaf0 = base.edges[(fork_id, 0)]
                    leaf1 = base.edges[(fork_id, 1)]
                    sw_vecs = dict(base.node_vecs)
                    sw_vecs[leaf0], sw_vecs[leaf1] = (
                        sw_vecs[leaf1].copy(),
                        sw_vecs[leaf0].copy(),
                    )
                    sw = branch_env.BranchWorld(
                        world_id=f"dev_{i}_d{d}_s{s}_k1",
                        stratum=base.stratum,
                        is_complete=True,
                        winning_side=1 - s,
                        root_id=base.root_id,
                        goal_vec=base.goal_vec.copy(),
                        goal_node_id=leaf1 if (1 - s) == 1 else leaf0,
                        node_vecs=sw_vecs,
                        edges=dict(base.edges),
                        hidden_edge=None,
                    )
                    out.append(((i, d, s, 1), sw))

                    # Gap: hide opposite edge from fork d+2
                    gap = preview_gaps.make_missing_twin(
                        sw, fork_id, f"dev_{i}_d{d}_s{s}_k2"
                    )
                    out.append(((i, d, s, 2), gap))
        out.sort(key=lambda item: item[0])
        return out

    mod.cases = cases
    mod.expert_actions = expert_actions
    return mod


def _install_mock_modules(
    monkeypatch: pytest.MonkeyPatch,
    *,
    world_mod: types.ModuleType,
    step_fn_factory,
) -> None:
    rollout_mod = types.ModuleType("experiments.chain_rollout")
    rollout_mod._make_jit_step = step_fn_factory

    mem_mod = types.ModuleType("experiments.memory_fit")
    mem_mod.init_memory_params = lambda seed: {"h0": jnp.zeros((4,), dtype=jnp.float32)}

    monkeypatch.setitem(sys.modules, "experiments.revise_world", world_mod)
    monkeypatch.setitem(sys.modules, "experiments.chain_rollout", rollout_mod)
    monkeypatch.setitem(sys.modules, "experiments.memory_fit", mem_mod)


def _dummy_fits() -> Dict[str, Dict[str, Any]]:
    return {
        f"{arm}_{seed}": {"h0": jnp.zeros((4,), dtype=jnp.float32), "tag": f"{arm}_{seed}"}
        for arm in revise_eval.ARMS
        for seed in revise_eval.DEFAULT_FIT_SEEDS
    }


def _make_stateful_rule_step(params: Dict[str, Any]):
    """Mock neural step: uses only obs vector + latent state (no world/kind/side)."""
    def _step(obs_vec: jnp.ndarray, state: jnp.ndarray):
        cur = np.asarray(obs_vec[:32], dtype=np.float32)
        goal = np.asarray(obs_vec[32:64], dtype=np.float32)
        last_out = int(np.argmax(np.asarray(obs_vec[70:77], dtype=np.float32)))
        s = np.asarray(state, dtype=np.float32).copy()
        # s[0]: preview0 matched (1=yes, -1=no, 0=unseen)
        # s[1]: phase (0=prefix, 1=at_fork_saved, 2=in_branch, 3=returned)
        is_fork = float(cur[0]) > 0.999 and float(np.linalg.norm(cur[1:])) < 1e-4

        if s[0] == 0.0:
            s[0] = 1.0 if float(np.dot(cur, goal)) > 0.999 else -1.0
            action = branch_env.INSPECT_0
        elif last_out == branch_env.OUTCOME_MISSING_EDGE:
            action = branch_env.ABSTAIN
        elif s[1] == 2.0:
            if float(np.dot(cur, goal)) > 0.999:
                action = branch_env.ANSWER
            else:
                action = branch_env.RETURN
                s[1] = 3.0
        elif is_fork and s[1] == 0.0:
            action = branch_env.SAVE
            s[1] = 1.0
        elif s[1] == 1.0:
            side = 0 if s[0] > 0 else 1
            action = branch_env.INSPECT_0 if side == 0 else branch_env.INSPECT_1
            s[1] = 2.0
        elif s[1] == 3.0:
            side = 1 if s[0] > 0 else 0
            action = branch_env.INSPECT_0 if side == 0 else branch_env.INSPECT_1
            s[1] = 2.0
        else:
            action = branch_env.INSPECT_0

        return jnp.asarray(s, dtype=jnp.float32), jnp.asarray(action, dtype=jnp.int32), jnp.asarray(1.0, dtype=jnp.float32)

    return _step


def test_dev_eval_passes_with_perfect_mock_and_controls(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    world_mod = _build_dev_revise_world_module()
    _install_mock_modules(
        monkeypatch, world_mod=world_mod, step_fn_factory=_make_stateful_rule_step
    )
    res = revise_eval.evaluate(
        fits=_dummy_fits(),
        seed=revise_eval.DEV_SEED,
        n=revise_eval.DEV_N,
        delays=(1, 2),
    )
    summ = res["summary"]
    pols = summ["policies"]

    # Script: 100% exact & efficient
    assert pols["script"]["exact"] == pols["script"]["total"]
    assert pols["script"]["efficient_success"] == pols["script"]["total"]
    assert pols["script"]["replay_ok"] == pols["script"]["total"]

    # Fixed-left: exactly 5/6 efficient success (only direct-right exceeds budget)
    assert pols["fixed_left"]["efficient_rate"] == pytest.approx(5.0 / 6.0)
    assert pols["fixed_left"]["raw_success"] == pols["fixed_left"]["total"]
    assert pols["fixed_left"]["replay_ok"] == pols["fixed_left"]["total"]

    # Both arms pass with our stateful mock
    assert summ["gate"]["plain"]["passed"] is True
    assert summ["gate"]["stable"]["passed"] is True
    assert summ["recommendation"] == "prefer_plain"

    # Outputs write cleanly and refuse overwrite
    out_dir = tmp_path / "eval_out"
    revise_eval._write_outputs(out_dir, res)
    assert (out_dir / "summary.json").exists()
    assert (out_dir / "traces.jsonl.gz").exists()
    assert (out_dir / "inputs.jsonl.gz").exists()
    with gzip.open(out_dir / "inputs.jsonl.gz", "rt", encoding="utf-8") as fh:
        first_inp = json.loads(fh.readline())
    assert len(first_inp["inputs_hex_f32"]) > 0
    with pytest.raises(FileExistsError):
        revise_eval._write_outputs(out_dir, res)


def test_read_action_fails_immediately(monkeypatch: pytest.MonkeyPatch) -> None:
    world_mod = _build_dev_revise_world_module()

    def _read_step(params):
        def _step(obs_vec, state):
            return state, jnp.asarray(revise_eval.READ_ACTION, dtype=jnp.int32), jnp.asarray(0.0, dtype=jnp.float32)
        return _step

    _install_mock_modules(monkeypatch, world_mod=world_mod, step_fn_factory=_read_step)
    res = revise_eval.evaluate(
        fits=_dummy_fits(),
        seed=revise_eval.DEV_SEED,
        n=revise_eval.DEV_N,
        delays=(1,),
    )
    pol = res["summary"]["policies"]["plain_2901"]
    assert pol["read_failed"] == pol["total"]
    assert pol["efficient_success"] == 0
    assert pol["replay_ok"] == pol["total"]
    assert res["summary"]["gate"]["plain"]["passed"] is False


def test_validate_cases_refuses_missing() -> None:
    with pytest.raises(ValueError, match="Case set mismatch"):
        revise_eval._validate_cases([], n=1, delays=(1,))


def test_broken_saved_restored_invariant_fails() -> None:
    world_mod = _build_dev_revise_world_module()
    cases_list = world_mod.cases(revise_eval.DEV_SEED, 1, (1,))

    class _BadClock:
        def __init__(self):
            self.calls = 0

        def pack(self, obs):
            self.calls += 1
            v = branch_clock.pack(obs).copy()
            v[0] = float(self.calls)  # breaks SAVED == RESTORED
            return v

    with pytest.raises(ValueError, match="SAVED and RESTORED"):
        revise_eval._collect_expert_inputs_and_check_invariants(
            cases_list, world_mod, _BadClock(), branch_env
        )


def test_real_dev_world_and_untrained_rollout():
    from experiments import memory_fit
    params = memory_fit.init_memory_params(2901)
    result = revise_eval.evaluate(fits={k: params for k in revise_eval._expected_fit_keys()},
                                  seed=1402, n=2, delays=(1, 2, 3))
    assert len(result["traces"]) == 36 * 14
    policies = result["summary"]["policies"]
    assert policies["script"]["exact"] == 36
    for d in ("1", "2", "3"):
        assert policies["fixed_left"]["by_delay"][d]["efficient_success"] == 10
    assert all(r["replay_ok"] for r in result["traces"])

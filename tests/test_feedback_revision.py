"""Tests for J423-feedback-revision using mocks only."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any, Dict, Tuple

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import branch_env, preview_gaps, preview_worlds
from experiments import feedback_revision


def _build_dev_revise_world_module() -> types.ModuleType:
    """In-memory mock matching experiments.revise_world contract on DEV seed."""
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

                    gap = preview_gaps.make_missing_twin(
                        sw, fork_id, f"dev_{i}_d{d}_s{s}_k2"
                    )
                    out.append(((i, d, s, 2), gap))
        out.sort(key=lambda item: item[0])
        return out

    mod.cases = cases
    mod.expert_actions = expert_actions
    return mod


def _make_stateful_rule_step(params: Dict[str, Any]):
    """Mock neural step: uses only obs vector + latent state."""

    def _step(obs_vec: jnp.ndarray, state: jnp.ndarray):
        cur = np.asarray(obs_vec[:32], dtype=np.float32)
        goal = np.asarray(obs_vec[32:64], dtype=np.float32)
        last_out = int(np.argmax(np.asarray(obs_vec[70:77], dtype=np.float32)))
        s = np.asarray(state, dtype=np.float32).copy()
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

        return (
            jnp.asarray(s, dtype=jnp.float32),
            jnp.asarray(action, dtype=jnp.int32),
            jnp.asarray(1.0, dtype=jnp.float32),
        )

    return _step


def _dummy_fits() -> Dict[str, Dict[str, Any]]:
    return {
        f"{arm}_{seed}": {"h0": jnp.zeros((4,), dtype=jnp.float32)}
        for arm in feedback_revision.ARMS
        for seed in feedback_revision.DEFAULT_FIT_SEEDS
    }


def _install_mocks(monkeypatch: pytest.MonkeyPatch, step_factory) -> None:
    world_mod = _build_dev_revise_world_module()
    rollout_mod = types.ModuleType("experiments.chain_rollout")
    rollout_mod._make_jit_step = step_factory
    mem_mod = types.ModuleType("experiments.memory_fit")
    mem_mod.init_memory_params = lambda seed: {"h0": jnp.zeros((4,), dtype=jnp.float32)}
    fit_mod = types.ModuleType("experiments.feedback_fit")
    fit_mod.load_all = lambda root: _dummy_fits()

    monkeypatch.setitem(sys.modules, "experiments.revise_world", world_mod)
    monkeypatch.setitem(sys.modules, "experiments.chain_rollout", rollout_mod)
    monkeypatch.setitem(sys.modules, "experiments.memory_fit", mem_mod)
    monkeypatch.setitem(sys.modules, "experiments.feedback_fit", fit_mod)


def test_evaluate_and_write_outputs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_mocks(monkeypatch, _make_stateful_rule_step)
    res = feedback_revision.evaluate(
        fits=_dummy_fits(),
        seed=feedback_revision.DEV_SEED,
        n=feedback_revision.DEV_N,
        delays=(1, 2),
    )

    summ = res["summary"]
    assert summ["experiment_id"] == "J423-feedback-revision"
    assert set(summ["policies"].keys()) == set(feedback_revision._expected_fit_keys())
    # 6 fits * 2 n * 2 delays * 2 sides * 3 kinds = 144 records
    assert len(res["records"]) == 144

    for fit_key, pol in summ["policies"].items():
        assert pol["total"] == 24
        assert pol["efficient_success"] == 24
        assert pol["exact"] == 24
        assert pol["replay_ok"] == 24
        assert pol["by_delay"]["1"]["efficient_success"] == 12
        assert pol["by_delay"]["2"]["efficient_success"] == 12

    out_dir = tmp_path / "rev_out"
    feedback_revision._write_outputs(out_dir, res)
    assert (out_dir / "summary.json").exists()
    assert (out_dir / "revision.jsonl").exists()

    lines = (out_dir / "revision.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 144
    row = json.loads(lines[0])
    for field in ("policy", "key", "actions", "outcomes", "efficient_success", "replay_ok"):
        assert field in row

    with pytest.raises(FileExistsError):
        feedback_revision._write_outputs(out_dir, res)


def test_evaluate_rejects_wrong_fit_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_mocks(monkeypatch, _make_stateful_rule_step)
    bad = _dummy_fits()
    bad.pop("hidden_2901")
    with pytest.raises(ValueError, match="Expected fit keys"):
        feedback_revision.evaluate(
            fits=bad,
            seed=feedback_revision.DEV_SEED,
            n=1,
            delays=(1,),
        )


def test_cli_refuses_overwrite(tmp_path: Path) -> None:
    existing = tmp_path / "exists"
    existing.mkdir()
    with pytest.raises(FileExistsError):
        feedback_revision.main(
            ["--root", str(tmp_path), "--out", str(existing), "--held-out"]
        )

"""Unit tests for J411-route-repair (DEV seed 1402, n=2, untrained init)."""

from __future__ import annotations

import gzip
import json
import ast
from pathlib import Path
from typing import Any, Dict, Tuple

import jax
import numpy as np
import pytest

from experiments import memory_eval, route_repair
from experiments.memory_script import MemoryScript
from experiments.memory_world import MemoryEnv, make_world
from jepa_play import read_action

DEV_SEEDS: Tuple[int, ...] = (1402, 1403)
REQUIRED_COND_FIELDS = (
    "actions",
    "proposed_actions",
    "outcomes",
    "success",
    "unsupported_answer",
    "reads",
    "scans",
    "invalid",
    "at_goal",
)


def _selective_record(seed: int, delay: int, order: int, goal: int, mode: str) -> Dict[str, Any]:
    world = make_world(seed=seed, delay=delay, order=order, goal=goal, mode=mode)
    env = MemoryEnv(world)
    obs = env.reset()
    policy = MemoryScript(strategy="selective")
    actions = []
    outcomes = []
    done = False
    while not done:
        action = int(policy.act(obs))
        obs, outcome, done = env.step(action)
        actions.append(action)
        outcomes.append(int(outcome))
    return {
        "variant": "selective",
        "seed": seed,
        "delay": delay,
        "order": order,
        "goal": goal,
        "mode": mode,
        "actions": actions,
        "outcomes": outcomes,
        "reads": int(env.reads),
        "scans": int(env.scans),
        "invalid": int(env.invalid),
        "at_goal": bool(env.at_goal),
        "terminated_by": env._terminated_by,
        "success": True,
        "unsupported_answer": False,
    }


def _dev_params():
    key = jax.random.PRNGKey(1402)
    keys = jax.random.split(key, len(read_action.PARAM_SHAPES))
    params = {}
    for k, (name, shape) in zip(keys, read_action.PARAM_SHAPES.items()):
        params[name] = jax.random.normal(k, shape, dtype=jax.numpy.float32) * 0.1
    params["h0"] = jax.numpy.clip(params["h0"], -1.0, 1.0)
    return params


def test_no_sibling_imports_at_module_load() -> None:
    for node in ast.parse(Path(route_repair.__file__).read_text()).body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            assert "route_trace" not in ast.unparse(node)
            assert "route_analysis" not in ast.unparse(node)


def test_run_episode_conditions_and_proposed_vs_executed() -> None:
    params = _dev_params()
    jitted_step = memory_eval._make_jitted_step()
    seed, delay, order, goal, mode = DEV_SEEDS[0], 1, 0, 0, "offline_complete"
    fork_step = delay + 3
    sel = _selective_record(seed, delay, order, goal, mode)

    res_none = route_repair.run_episode(
        condition="none",
        seed=seed,
        delay=delay,
        order=order,
        goal=goal,
        mode=mode,
        params=params,
        selective_actions=sel["actions"],
        jitted_step=jitted_step,
    )
    res_before = route_repair.run_episode(
        condition="before",
        seed=seed,
        delay=delay,
        order=order,
        goal=goal,
        mode=mode,
        params=params,
        selective_actions=sel["actions"],
        jitted_step=jitted_step,
    )
    res_through = route_repair.run_episode(
        condition="through",
        seed=seed,
        delay=delay,
        order=order,
        goal=goal,
        mode=mode,
        params=params,
        selective_actions=sel["actions"],
        jitted_step=jitted_step,
    )

    for res in (res_none, res_before, res_through):
        for field in REQUIRED_COND_FIELDS:
            assert field in res
        assert len(res["actions"]) == len(res["proposed_actions"]) == len(res["outcomes"])

    # In 'none', executed actions always equal proposed actions.
    assert res_none["actions"] == res_none["proposed_actions"]

    # In 'before', t < fork_step are forced to selective.
    n_before = min(fork_step, len(res_before["actions"]))
    assert res_before["actions"][:n_before] == sel["actions"][:n_before]
    # After fork_step (including fork_step itself), executed == proposed.
    assert res_before["actions"][fork_step:] == res_before["proposed_actions"][fork_step:]

    # In 'through', t <= fork_step are forced to selective.
    n_through = min(fork_step + 1, len(res_through["actions"]))
    assert res_through["actions"][:n_through] == sel["actions"][:n_through]
    # Strictly after fork_step, executed == proposed.
    assert res_through["actions"][fork_step + 1 :] == res_through["proposed_actions"][fork_step + 1 :]


def test_evaluate_pair_baseline_check() -> None:
    params = _dev_params()
    jitted_step = memory_eval._make_jitted_step()
    seed, delay, order, goal, mode = DEV_SEEDS[1], 2, 1, 0, "clean"
    sel = _selective_record(seed, delay, order, goal, mode)

    main_ref = route_repair.run_episode(
        condition="none",
        seed=seed,
        delay=delay,
        order=order,
        goal=goal,
        mode=mode,
        params=params,
        selective_actions=sel["actions"],
        jitted_step=jitted_step,
    )

    row = route_repair.evaluate_pair(
        policy="plain_2901",
        seed=seed,
        delay=delay,
        order=order,
        goal=goal,
        mode=mode,
        params=params,
        main_ref=main_ref,
        selective_ref=sel,
        jitted_step=jitted_step,
        check_baseline=True,
    )
    assert row["policy"] == "plain_2901"
    assert (row["seed"], row["delay"], row["order"], row["goal"], row["mode"]) == (
        seed,
        delay,
        order,
        goal,
        mode,
    )
    assert set(row.keys()) == {
        "policy",
        "seed",
        "delay",
        "order",
        "goal",
        "mode",
        "none",
        "before",
        "through",
        "selective",
    }

    bad_main = dict(main_ref)
    bad_main["reads"] = int(main_ref["reads"]) + 1
    with pytest.raises(ValueError, match="Baseline mismatch"):
        route_repair.evaluate_pair(
            policy="plain_2901",
            seed=seed,
            delay=delay,
            order=order,
            goal=goal,
            mode=mode,
            params=params,
            main_ref=bad_main,
            selective_ref=sel,
            jitted_step=jitted_step,
            check_baseline=True,
        )


def test_run_route_repair_refuses_overwrite_and_writes_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    params = _dev_params()
    non_empty = tmp_path / "existing"
    non_empty.mkdir()
    (non_empty / "sentinel.txt").write_text("x", encoding="utf-8")

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        route_repair.run_route_repair(
            root=tmp_path / "fits",
            archive=tmp_path / "archive",
            out_dir=non_empty,
            seeds=DEV_SEEDS,
            fit_seeds=(2901,),
        )

    archive_dir = tmp_path / "archive"
    (archive_dir / "memory").mkdir(parents=True)
    summary = {
        "experiment_id": "J408-joint-eval",
        "fingerprints": {"params": {k: read_action.param_fingerprint(params)
                                     for k in ("plain_2901", "stable_2901")}},
        "memory": {"plain_2901": {}, "stable_2901": {}},
    }
    (archive_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

    for policy in ("plain_2901", "stable_2901"):
        (archive_dir / "memory" / f"{policy}.jsonl").write_text("", encoding="utf-8")

    jitted_step = memory_eval._make_jitted_step()
    sel = _selective_record(DEV_SEEDS[0], 1, 0, 0, "offline_complete")
    main_ref = route_repair.run_episode(
        condition="none",
        seed=DEV_SEEDS[0],
        delay=1,
        order=0,
        goal=0,
        mode="offline_complete",
        params=params,
        selective_actions=sel["actions"],
        jitted_step=jitted_step,
    )
    fake_pairs = {
        (DEV_SEEDS[0], 1, 0, 0, "offline_complete"): {"main": main_ref, "selective": sel},
    }

    class _FakeJointFit:
        @staticmethod
        def load_all(_root: Path):
            return {"plain_2901": params, "stable_2901": params}

    class _FakeRouteTrace:
        @staticmethod
        def load_pairs(_path: Path, _seeds):
            return fake_pairs

    monkeypatch.setattr(route_repair, "_load_joint_fit", lambda: _FakeJointFit)
    monkeypatch.setattr(route_repair, "_load_route_trace", lambda: _FakeRouteTrace)

    out_dir = tmp_path / "out"
    manifest = route_repair.run_route_repair(
        root=tmp_path / "fits",
        archive=archive_dir,
        out_dir=out_dir,
        seeds=DEV_SEEDS,
        fit_seeds=(2901,),
        held_out=False,
    )

    assert manifest["total_rows"] == 2
    assert (out_dir / "manifest.json").is_file()
    rows_path = out_dir / "rows.jsonl.gz"
    assert rows_path.is_file()
    with gzip.open(rows_path, "rt", encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    assert len(rows) == 2
    assert {r["policy"] for r in rows} == {"plain_2901", "stable_2901"}
    for r in rows:
        for cond in ("none", "before", "through"):
            assert len(r[cond]["actions"]) == len(r[cond]["proposed_actions"])


def test_real_dev_pipeline(tmp_path):
    from experiments import route_trace, route_analysis
    params = _dev_params()
    trace = tmp_path / "dev.jsonl"
    memory_eval.evaluate(params, DEV_SEEDS, trace)
    pairs = route_trace.load_pairs(trace, DEV_SEEDS)
    rows = route_repair.evaluate_policy(policy="plain_2901", params=params, pairs=pairs)
    report = route_analysis.analyze_rows(rows)
    assert report["total_rows"] == 168
    assert not any(report["prefix_match_invariance_totals"].values())
    rows[0]["through"]["proposed_actions"][-1] = -1
    with pytest.raises(ValueError, match="outside prefix"):
        route_analysis.analyze_rows(rows, held_out=True)

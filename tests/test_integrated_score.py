"""DEV tests for experiments.integrated_score (no held-out evaluation)."""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import pytest

from experiments import (
    branch_env,
    integrated_score,
    memory_replay,
    memory_script,
    memory_world,
    revise_eval,
    revise_world,
)

DEV_POLICIES = ("rotated_1402",)
DEV_VARIANTS = ("control", "constant", "aligned")
DEV_MEM_SEEDS = (1402,)
DEV_REV_SEED = 1403
DEV_REV_N = 1
DEV_DELAYS = (1, 2, 3)


def _memory_expert_actions(seed: int, delay: int, order: int, goal: int, mode: str) -> list[int]:
    world = memory_world.make_world(seed=seed, delay=delay, order=order, goal=goal, mode=mode)
    env = memory_world.MemoryEnv(world)
    obs = env.reset()
    policy = memory_script.MemoryScript("selective")
    actions: list[int] = []
    done = False
    while not done:
        act = int(policy.act(obs))
        actions.append(act)
        obs, _outcome, done = env.step(act)
    return actions


def _make_dev_files(
    tmp_path: Path,
    *,
    constant_drop_one_memory: bool = True,
    aligned_drop_one_memory: bool = False,
    stream_ok: bool = True,
    bad_stream_action: bool = False,
) -> tuple[Path, Path, Path]:
    mem_path = tmp_path / "memory.jsonl"
    rev_path = tmp_path / "revision.jsonl"
    str_path = tmp_path / "stream.jsonl"

    mem_rows = []
    stream_rows = []
    qid = 0

    for p, v, seed, delay, order, goal, mode in product(
        DEV_POLICIES,
        DEV_VARIANTS,
        DEV_MEM_SEEDS,
        DEV_DELAYS,
        integrated_score.ORDERS,
        integrated_score.GOALS,
        memory_replay.MODES,
    ):
        actions = _memory_expert_actions(seed, delay, order, goal, mode)
        if constant_drop_one_memory and v == "constant" and (delay, order, goal, mode) == (1, 0, 0, memory_replay.MODES[0]):
            actions = [memory_script.ABSTAIN]
        if aligned_drop_one_memory and v == "aligned" and (delay, order, goal, mode) == (1, 0, 0, memory_replay.MODES[0]):
            actions = [memory_script.ABSTAIN]
        ev = memory_replay.replay_episode(delay, order, goal, mode, actions)
        row = {
            "policy": p,
            "variant": v,
            "seed": seed,
            "delay": delay,
            "order": order,
            "goal": goal,
            "mode": mode,
            "actions": actions,
            **ev,
        }
        mem_rows.append(row)

        if v == "aligned" and seed == DEV_MEM_SEEDS[0] and delay == 3:
            s_actions = list(actions)
            if bad_stream_action and qid == 0:
                s_actions[0] = (s_actions[0] + 1) % 6
            stream_rows.append(
                {
                    "query_id": qid,
                    "task": "memory",
                    "seed": seed,
                    "delay": delay,
                    "order": order,
                    "goal": goal,
                    "mode": mode,
                    "policy": p,
                    "variant": "aligned",
                    "actions": s_actions,
                    "tiles": len(s_actions),
                    "text_s": 0.01,
                    "stream_ok": stream_ok,
                    "digests": [
                        {"query_id": qid, "segment_index": i, "digest": f"d{qid}_{i}"}
                        for i in range(len(s_actions))
                    ],
                }
            )
            qid += 1

    worlds = dict(revise_world.cases(DEV_REV_SEED, DEV_REV_N, DEV_DELAYS))
    rev_rows = []
    for p, v, k in product(DEV_POLICIES, DEV_VARIANTS, sorted(worlds)):
        i, d, s, kind = k
        actions = [int(a) for a in revise_world.expert_actions(d, s, kind)]
        env = branch_env.BranchEnv(worlds[k], max_ops=revise_eval._max_ops_for(d), extra_forks={revise_eval._fork_step_index(d)})
        env.reset()
        outcomes = []
        for a in actions:
            _, out, done = env.step(a)
            outcomes.append(int(out))
            if done:
                break
        ev = revise_eval._replay_episode(worlds[k], d, kind, actions, outcomes, None, None, branch_env)
        assert ev["replay_ok"]
        rev_rows.append(
            {
                "policy": p,
                "variant": v,
                "key": list(k),
                "actions": actions,
                "outcomes": outcomes,
                "raw_success": ev["raw_success"],
                "efficient_success": ev["efficient_success"],
            }
        )
        if v == "aligned" and i == 0 and d == 3:
            stream_rows.append(
                {
                    "query_id": qid,
                    "task": "revision",
                    "key": list(k),
                    "policy": p,
                    "variant": "aligned",
                    "actions": actions,
                    "tiles": len(actions),
                    "text_s": 0.02,
                    "stream_ok": True,
                    "digests": [
                        {"query_id": qid, "segment_index": idx, "digest": f"r{qid}_{idx}"}
                        for idx in range(len(actions))
                    ],
                }
            )
            qid += 1

    mem_path.write_text("\n".join(json.dumps(r) for r in mem_rows) + "\n", encoding="utf-8")
    rev_path.write_text("\n".join(json.dumps(r) for r in rev_rows) + "\n", encoding="utf-8")
    str_path.write_text("\n".join(json.dumps(r) for r in stream_rows) + "\n", encoding="utf-8")
    return mem_path, rev_path, str_path


def _score_dev(mem_path: Path, rev_path: Path, str_path: Path) -> dict:
    return integrated_score.score(
        mem_path,
        rev_path,
        str_path,
        policies=DEV_POLICIES,
        variants=DEV_VARIANTS,
        memory_seeds=DEV_MEM_SEEDS,
        revision_seed=DEV_REV_SEED,
        revision_n=DEV_REV_N,
        delays=DEV_DELAYS,
        stream_memory_seed=DEV_MEM_SEEDS[0],
        stream_memory_delay=3,
        stream_revision_index=0,
        stream_revision_delay=3,
    )


def test_score_passes_dev_fixture(tmp_path: Path) -> None:
    mem_p, rev_p, str_p = _make_dev_files(tmp_path)
    report = _score_dev(mem_p, rev_p, str_p)
    assert report["passed"] is True
    assert report["stream"]["rotated_1402"]["total"] == 34
    assert report["stream"]["rotated_1402"]["passed"] == 34
    assert report["comparisons"]["rotated_1402"]["memory_aligned_vs_constant"]["gains"] == 1
    assert report["comparisons"]["rotated_1402"]["memory_aligned_vs_control"]["losses"] == 0
    assert report["comparisons"]["rotated_1402"]["revision_aligned_vs_control"]["losses"] == 0


def test_score_detects_lost_control_and_stream_failure(tmp_path: Path) -> None:
    mem_p, rev_p, str_p = _make_dev_files(
        tmp_path,
        constant_drop_one_memory=False,
        aligned_drop_one_memory=True,
        stream_ok=False,
    )
    report = _score_dev(mem_p, rev_p, str_p)
    assert report["passed"] is False
    g = report["gates"]["rotated_1402"]
    assert g["memory_retain_control"] is False
    assert g["memory_exceed_constant"] is False
    assert g["stream_all_passed"] is False
    assert report["comparisons"]["rotated_1402"]["memory_aligned_vs_control"]["losses"] == 1


def test_score_rejects_stream_action_mismatch(tmp_path: Path) -> None:
    mem_p, rev_p, str_p = _make_dev_files(tmp_path, bad_stream_action=True)
    with pytest.raises(ValueError, match="Stream actions mismatch"):
        _score_dev(mem_p, rev_p, str_p)


def test_cli_refuses_overwrite(tmp_path: Path) -> None:
    out = tmp_path / "existing.json"
    out.write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError):
        integrated_score.main(
            [
                "--memory",
                str(tmp_path / "m.jsonl"),
                "--revision",
                str(tmp_path / "r.jsonl"),
                "--stream",
                str(tmp_path / "s.jsonl"),
                "--out",
                str(out),
                "--held-out",
            ]
        )


def test_wrong_tile_count_fails_even_with_all_digests(tmp_path):
    mem, rev, stream = _make_dev_files(tmp_path)
    rows = [json.loads(line) for line in stream.read_text().splitlines()]
    rows[0]["tiles"] = 0
    stream.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert not _score_dev(mem, rev, stream)["passed"]

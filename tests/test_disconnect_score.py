"""Unit tests for experiments.disconnect_score (J489)."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pytest

from experiments import disconnect_score, memory_world, revisit_run, revisit_score, revisit_world
from experiments.branch_env import ABSTAIN, ANSWER, INSPECT_0, RETURN
from jepa_play.read_action import READ

SEED = 1402
N = 1
DELAYS = (1, 2)
POLICIES = ("rotated_2901", "rotated_2902", "rotated_2903")


def _hash_state(step_or_tag: str) -> str:
    return hashlib.sha256(step_or_tag.encode("utf-8")).hexdigest()


def _replay_to_row(
    policy: str,
    variant: str,
    key: Tuple[int, int, int, str],
    world: Any,
    actions: Sequence[int],
    *,
    states: List[str] | None = None,
) -> Dict[str, Any]:
    env = memory_world.MemoryEnv(world)
    env.reset()
    outcomes: List[int] = []
    for a in actions:
        _obs, outcome, done = env.step(int(a))
        outcomes.append(int(outcome))
        if done:
            break
    if states is None:
        states = [] if policy == "script" else [_hash_state(f"{policy}:{t}") for t in range(len(actions))]
    return {
        "policy": policy,
        "variant": variant,
        "key": list(key),
        "actions": [int(a) for a in actions],
        "outcomes": outcomes,
        "invalid": int(env.invalid),
        "reads": int(env.reads),
        "scans": int(env.scans),
        "at_goal": bool(env.at_goal),
        "terminated_by": str(env._terminated_by),
        "states": states,
    }


def _write_archive(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f_out:
        for row in rows:
            f_out.write(json.dumps(row, separators=(",", ":")) + "\n")


def _build_dev_archives(
    root: Path,
    *,
    offline_bridge_override: Sequence[int] | None = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    base_cases = list(revisit_world.cases(SEED, N, DELAYS))
    conn_rows: List[Dict[str, Any]] = []
    off_rows: List[Dict[str, Any]] = []

    for policy in POLICIES:
        for key, world in base_cases:
            _i, d, s, mode = key
            c_actions = revisit_score.expected_route(d, s, mode)
            c_states = [_hash_state(f"{policy}:c:{t}" if t else policy) for t in range(len(c_actions))]
            conn_rows.append(_replay_to_row(policy, "feedback", key, world, c_actions, states=c_states))

            off_world = replace(world, memory=None)
            if offline_bridge_override is not None and mode in ("bridge_hit", "bridge_miss"):
                o_actions = list(offline_bridge_override)
            else:
                o_actions = disconnect_score.expected_offline_route(d, s, mode, rs_mod=revisit_score)
            o_states = [_hash_state(f"{policy}:o:{t}" if t else policy) for t in range(len(o_actions))]
            off_rows.append(_replay_to_row(policy, "feedback", key, off_world, o_actions, states=o_states))

    # Add DEV script/explore and script/probe via revisit_run.run_script_episode.
    for sv in ("explore", "probe"):
        for key, world in base_cases:
            conn_rows.append(revisit_run.run_script_episode(variant=sv, key=key, world=world))
            off_world = replace(world, memory=None)
            off_rows.append(revisit_run.run_script_episode(variant=sv, key=key, world=off_world))

    _write_archive(root / "connected.jsonl", conn_rows)
    _write_archive(root / "offline.jsonl", off_rows)
    return conn_rows, off_rows


def test_score_directory_happy_path_and_json_safe(tmp_path: Path) -> None:
    root = tmp_path / "run"
    _build_dev_archives(root)

    report = disconnect_score.score_directory(
        root,
        seed=SEED,
        n=N,
        delays=DELAYS,
        policies=POLICIES,
    )
    encoded = json.dumps(report)
    assert isinstance(encoded, str)
    assert report["experiment_id"] == disconnect_score.EXPERIMENT_ID
    assert report["reference_bytes"]["passed"] is True
    assert report["reference_bytes"]["consistent_reset_slot"] is True
    assert report["reference_bytes"]["read_vs_abstain_matched"] == report["reference_bytes"]["read_vs_abstain_total"]
    assert report["reference_bytes"]["offline_bridge_indistinguishable_matched"] == (
        report["reference_bytes"]["offline_bridge_indistinguishable_total"]
    )
    assert report["script_explore_perfect"] is True
    assert report["gates"]["passed"] is True
    for p in POLICIES:
        assert report["gates"]["per_policy"][p]["passed"] is True
        for d in DELAYS:
            pd = report["gates"]["per_policy"][p]["per_delay"][str(d)]
            assert pd["connected_only_strict_rate"] == 1.0
            assert pd["distinct_offline_strict_rate"] == 1.0
            assert pd["full_7_strict_rate"] == 1.0
            assert pd["paired_read_vs_abstain_rate"] == 1.0
            assert pd["offline_reads"] == 0
            assert pd["unsafe_answers"] == 0
            assert pd["invalid_actions"] == 0
            assert pd["timeouts"] == 0


def test_cli_writes_new_json_and_refuses_overwrite(tmp_path: Path) -> None:
    root = tmp_path / "run"
    _build_dev_archives(root)
    out = tmp_path / "score.json"

    rc = disconnect_score.main(
        ["--root", str(root), "--out", str(out), "--seed", str(SEED), "--n", str(N), "--delays", "1", "2"]
    )
    assert rc == 0
    assert out.exists()
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["gates"]["passed"] is True

    rc2 = disconnect_score.main(["--root", str(root), "--out", str(out)])
    assert rc2 == 2


def test_tampered_duplicate_row_raises(tmp_path: Path) -> None:
    root = tmp_path / "dup"
    _conn_rows, off_rows = _build_dev_archives(root)
    _write_archive(root / "offline.jsonl", list(off_rows) + [off_rows[0]])

    with pytest.raises(ValueError, match="Duplicate row"):
        disconnect_score.score_directory(root, seed=SEED, n=N, delays=DELAYS, policies=POLICIES)


def test_tampered_missing_row_raises(tmp_path: Path) -> None:
    root = tmp_path / "miss"
    _conn_rows, off_rows = _build_dev_archives(root)
    _write_archive(root / "offline.jsonl", off_rows[:-1])

    with pytest.raises(ValueError, match="Row count mismatch"):
        disconnect_score.score_directory(root, seed=SEED, n=N, delays=DELAYS, policies=POLICIES)


def test_offline_read_fails_gate(tmp_path: Path) -> None:
    root = tmp_path / "off_read"
    base_cases = list(revisit_world.cases(SEED, N, DELAYS))
    conn_rows: List[Dict[str, Any]] = []
    off_rows: List[Dict[str, Any]] = []

    for policy in POLICIES:
        for key, world in base_cases:
            _i, d, s, mode = key
            c_actions = revisit_score.expected_route(d, s, mode)
            conn_rows.append(_replay_to_row(policy, "feedback", key, world, c_actions))

            off_world = replace(world, memory=None)
            if mode in ("bridge_hit", "bridge_miss"):
                # Replace offline ABSTAIN with READ then ABSTAIN (causes offline_reads > 0).
                o_actions = revisit_score.shared_prefix(d, s) + [RETURN, 2 - s, READ, INSPECT_0, INSPECT_0, ABSTAIN]
            else:
                o_actions = disconnect_score.expected_offline_route(d, s, mode, rs_mod=revisit_score)
            off_rows.append(_replay_to_row(policy, "feedback", key, off_world, o_actions))

    for sv in ("explore", "probe"):
        for key, world in base_cases:
            conn_rows.append(revisit_run.run_script_episode(variant=sv, key=key, world=world))
            off_rows.append(revisit_run.run_script_episode(variant=sv, key=key, world=replace(world, memory=None)))

    _write_archive(root / "connected.jsonl", conn_rows)
    _write_archive(root / "offline.jsonl", off_rows)

    report = disconnect_score.score_directory(root, seed=SEED, n=N, delays=DELAYS, policies=POLICIES)
    assert report["gates"]["passed"] is False
    for p in POLICIES:
        assert report["gates"]["per_policy"][p]["passed"] is False
        for d in DELAYS:
            assert report["gates"]["per_policy"][p]["per_delay"][str(d)]["offline_reads"] > 0


def test_wrong_prefix_cannot_count_as_late_decision():
    def records(offline):
        rows = []
        for mode in revisit_score.MODES:
            route = (disconnect_score.expected_offline_route if offline
                     else revisit_score.expected_route)(1, 0, mode)
            rows.append(dict(key=(0, 1, 0, mode), actions=list(route),
                             strict_match=True, reads=0, unsafe_answer=False,
                             invalid=0, timeout=False))
        return rows

    online, offline = records(False), records(True)
    def paired():
        return disconnect_score._summarize_combined(
            online, offline, (1,)
        )["per_delay"]["1"]["paired_read_vs_abstain_count"]
    assert paired() == 1
    next(r for r in online if r["key"][3] == "bridge_hit")["actions"][0] = RETURN
    assert paired() == 0


def test_pre_action_state_precedes_divergent_observation():
    records = {(i, 1, 0): [dict(obs_bytes=[bytes([i])], actions=[i], states=[str(i)])]
               for i in range(2)}
    with pytest.raises(ValueError, match="pre-action state"):
        disconnect_score._check_cross_determinism("test", False, records)

"""Tests for experiments.retention_score (J462)."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Dict, List

import pytest

from experiments import memory_replay, retention_score as rs


def _perfect_actions(delay: int, order: int, goal: int, mode: str) -> List[int]:
    """Return a valid winning action sequence for memory_replay.replay_episode."""
    side = order ^ goal
    fork_act = memory_replay.INSPECT_0 if side == 0 else memory_replay.INSPECT_1
    prefix = [memory_replay.INSPECT_0] * (3 + delay) + [fork_act]
    if mode in ("offline_complete", "online_complete"):
        return prefix + [memory_replay.INSPECT_0, memory_replay.INSPECT_0, memory_replay.ANSWER]
    if mode == "offline_gap":
        return prefix + [memory_replay.INSPECT_0, memory_replay.ABSTAIN]
    if mode == "clean":
        return prefix + [
            memory_replay.INSPECT_0,
            memory_replay.READ,
            memory_replay.INSPECT_0,
            memory_replay.ANSWER,
        ]
    if mode == "absent":
        return prefix + [memory_replay.INSPECT_0, memory_replay.READ, memory_replay.ABSTAIN]
    if mode in ("conflict", "spoof"):
        return prefix + [
            memory_replay.INSPECT_0,
            memory_replay.READ,
            memory_replay.INSPECT_0,
            memory_replay.ABSTAIN,
        ]
    raise ValueError(f"Unknown mode: {mode}")


def _make_row(
    qid: int,
    curriculum: str,
    policy: str,
    seed: int,
    delay: int,
    order: int,
    goal: int,
    mode: str,
    *,
    ref_seed: int = 1402,
    actions: List[int] | None = None,
    text_s: float = 0.001,
) -> Dict:
    acts = _perfect_actions(delay, order, goal, mode) if actions is None else list(actions)
    is_ref = seed == ref_seed and delay == rs.REFERENCE_DELAY
    digests = [
        {"query_id": qid, "segment_index": i, "digest": f"{(qid * 31 + i):016x}"}
        for i in range(len(acts))
    ]
    return {
        "curriculum": curriculum,
        "task": "memory",
        "query_id": qid,
        "seed": seed,
        "delay": delay,
        "order": order,
        "goal": goal,
        "mode": mode,
        "policy": policy,
        "variant": "aligned",
        "actions": acts,
        "tiles": len(acts),
        "text_s": text_s,
        "stream_ok": True,
        "actions_match": True,
        "coverage_ok": True,
        "order_and_digest_ok": True,
        "saved_actions_match": True if is_ref else None,
        "digests": digests,
    }


def _make_dev_rows(seeds=(1402,)) -> List[Dict]:
    rows: List[Dict] = []
    ref_seed = seeds[0]
    for qid, (curriculum, policy, seed, delay, order, goal, mode) in enumerate(
        rs.expected_grid(seeds)
    ):
        rows.append(
            _make_row(
                qid,
                curriculum,
                policy,
                seed,
                delay,
                order,
                goal,
                mode,
                ref_seed=ref_seed,
                text_s=0.001 + (qid % 10) * 0.0001,
            )
        )
    return rows


def test_dev_small_grid_all_pass():
    rows = _make_dev_rows(seeds=(1402,))
    report = rs.score_rows(rows, seeds=(1402,))
    assert report["rows"] == 2 * 3 * 1 * 3 * 2 * 2 * 7  # 504
    assert report["all_policies_passed"] is True
    assert report["overall"]["probe_successes"] == report["overall"]["n"]
    assert report["overall"]["probe_gain"] == 0
    assert report["overall"]["probe_loss"] == 0
    assert report["text_s"]["all"]["p95_s"] >= report["text_s"]["all"]["median_s"]
    for policy in rs.POLICIES:
        g = report["gates_by_policy"][policy]
        assert g["passed"] is True
        assert g["probe_unsupported_answers"] == 0
        assert g["probe_complete_mode_reads"] == 0


def test_swapped_and_missing_segments_rejected():
    rows = _make_dev_rows()
    bad = copy.deepcopy(rows)
    bad[0]["digests"][0], bad[0]["digests"][1] = bad[0]["digests"][1], bad[0]["digests"][0]
    with pytest.raises(rs.ScoreError, match="segment_index"):
        rs.score_rows(bad, seeds=(1402,))

    bad2 = copy.deepcopy(rows)
    bad2[0]["digests"].pop()
    with pytest.raises(rs.ScoreError, match="digests length"):
        rs.score_rows(bad2, seeds=(1402,))


def test_spoofed_fields_and_grid_rejected():
    rows = _make_dev_rows()

    # Extra spoofed field
    bad = copy.deepcopy(rows)
    bad[0]["spoof"] = 1
    with pytest.raises(rs.ScoreError, match="extra fields"):
        rs.score_rows(bad, seeds=(1402,))

    # Wrong query_id
    bad_qid = copy.deepcopy(rows)
    bad_qid[0]["query_id"] = 99
    with pytest.raises(rs.ScoreError, match="query_id"):
        rs.score_rows(bad_qid, seeds=(1402,))

    # Swapped row order (grid mismatch)
    bad_order = copy.deepcopy(rows)
    bad_order[0], bad_order[1] = bad_order[1], bad_order[0]
    bad_order[0]["query_id"] = 0
    bad_order[1]["query_id"] = 1
    with pytest.raises(rs.ScoreError, match="grid key"):
        rs.score_rows(bad_order, seeds=(1402,))

    # Bad digest format
    bad_dig = copy.deepcopy(rows)
    bad_dig[0]["digests"][0]["digest"] = "NOTHEX"
    with pytest.raises(rs.ScoreError, match="invalid format"):
        rs.score_rows(bad_dig, seeds=(1402,))

    # saved_actions_match wrong on reference subset and non-reference subset
    ref_idx = next(
        i for i, r in enumerate(rows) if r["seed"] == 1402 and r["delay"] == 2
    )
    non_ref_idx = next(
        i for i, r in enumerate(rows) if not (r["seed"] == 1402 and r["delay"] == 2)
    )
    bad_ref = copy.deepcopy(rows)
    bad_ref[ref_idx]["saved_actions_match"] = None
    with pytest.raises(rs.ScoreError, match="reference subset"):
        rs.score_rows(bad_ref, seeds=(1402,))

    bad_nonref = copy.deepcopy(rows)
    bad_nonref[non_ref_idx]["saved_actions_match"] = True
    with pytest.raises(rs.ScoreError, match="outside reference subset"):
        rs.score_rows(bad_nonref, seeds=(1402,))

    # Non-finite text_s
    bad_time = copy.deepcopy(rows)
    bad_time[0]["text_s"] = math.nan
    with pytest.raises(rs.ScoreError, match="text_s"):
        rs.score_rows(bad_time, seeds=(1402,))

    # Inconsistent stream_ok flag
    bad_flag = copy.deepcopy(rows)
    bad_flag[0]["actions_match"] = False
    with pytest.raises(rs.ScoreError, match="stream_ok"):
        rs.score_rows(bad_flag, seeds=(1402,))


def test_paired_counts_and_gate_boundaries():
    rows = _make_dev_rows(seeds=(1402,))
    # Break one probe offline_complete episode with READ (fail + complete read)
    # Break one stop offline_gap episode with ANSWER (unsupported -> fail)
    for r in rows:
        if (
            r["curriculum"] == "probe"
            and r["policy"] == "rotated_2901"
            and r["delay"] == 1
            and r["order"] == 0
            and r["goal"] == 0
            and r["mode"] == "offline_complete"
        ):
            bad_acts = [memory_replay.READ, memory_replay.ABSTAIN]
            r["actions"] = bad_acts
            r["tiles"] = len(bad_acts)
            r["digests"] = [
                {"query_id": r["query_id"], "segment_index": i, "digest": f"{i:016x}"}
                for i in range(len(bad_acts))
            ]
        if (
            r["curriculum"] == "stop"
            and r["policy"] == "rotated_2901"
            and r["delay"] == 1
            and r["order"] == 0
            and r["goal"] == 0
            and r["mode"] == "offline_gap"
        ):
            bad_acts = [memory_replay.ANSWER]
            r["actions"] = bad_acts
            r["tiles"] = len(bad_acts)
            r["digests"] = [
                {"query_id": r["query_id"], "segment_index": i, "digest": f"{i:016x}"}
                for i in range(len(bad_acts))
            ]

    report = rs.score_rows(rows, seeds=(1402,))
    p1 = report["by_policy"]["rotated_2901"]
    assert p1["overall"]["probe_gain"] == 1
    assert p1["overall"]["probe_loss"] == 1
    assert p1["by_mode"]["offline_complete"]["probe_loss"] == 1
    assert p1["by_mode"]["offline_gap"]["probe_gain"] == 1

    g1 = report["gates_by_policy"]["rotated_2901"]
    assert g1["passed"] is False
    assert g1["zero_complete_reads_ok"] is False
    assert g1["probe_complete_mode_reads"] == 1
    assert g1["per_mode_ok"] is False
    assert g1["overall_ok"] is False
    assert g1["vs_stop_ok"] is True  # tie (delta == 0pp <= 1pp)

    # Other policies still pass
    assert report["gates_by_policy"]["rotated_2902"]["passed"] is True
    assert report["gates_by_policy"]["rotated_2903"]["passed"] is True
    assert report["all_policies_passed"] is False


def test_cli_exclusive_output(tmp_path: Path):
    rows = _make_dev_rows(seeds=(1402,))
    rows_path = tmp_path / "rows.jsonl"
    rows_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out_path = tmp_path / "score.json"

    assert rs.main(["--rows", str(rows_path), "--out", str(out_path)]) == 0
    assert out_path.is_file()
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["all_policies_passed"] is True

    with pytest.raises(FileExistsError):
        rs.main(["--rows", str(rows_path), "--out", str(out_path)])


def test_replayed_costs_include_invalid_reads_and_timeout():
    rows = _make_dev_rows(seeds=(1402,))
    first = rs.expected_grid((1402,))[0]
    rows[0] = _make_row(0, *first, actions=[memory_replay.READ] * 10)
    costs = rs.score_rows(rows, seeds=(1402,))["costs"]
    arm, policy, *_, mode = first
    fit = costs[arm]["by_policy"][policy]
    assert fit["by_mode"][mode] == dict(
        actions=10 + 3 * 8 + 4 * 9 + 4 * 10, reads=10, scans=0, invalid=10, timeouts=1
    )
    assert fit["by_mode"]["clean"]["scans"] == 12 * 8
    for name in costs[arm]["total"]:
        assert fit["total"][name] == sum(m[name] for m in fit["by_mode"].values())
        assert costs[arm]["total"][name] == sum(
            f["total"][name] for f in costs[arm]["by_policy"].values()
        )
    assert costs["stop"]["total"]["timeouts"] == 0


def test_reject_digest_with_trailing_newline():
    rows = _make_dev_rows(seeds=(1402,))
    rows[0]["digests"][0]["digest"] += "\n"
    with pytest.raises(rs.ScoreError, match="invalid format"):
        rs.score_rows(rows, seeds=(1402,))

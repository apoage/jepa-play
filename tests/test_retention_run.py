"""Tests for experiments.retention_run (J461-retention-run)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import pytest

from experiments import retention_run


def _mock_policies(tag: str) -> dict[str, dict[str, str]]:
    return {name: {"tag": f"{tag}:{name}"} for name in retention_run.EXPECTED_POLICIES}


def _make_fake_eval_and_stream(*, mismatch_ref: bool = False):
    calls: list[dict[str, Any]] = []

    def fake_run_eval(
        policies: Mapping[str, Any],
        *,
        out_path: Path | str,
        seeds: Sequence[int],
        delays: Sequence[int],
        orders: Sequence[int],
        goals: Sequence[int],
        modes: Sequence[str],
        variants: Sequence[str],
        expected_policies: Sequence[str],
        step_fn_factory=None,
        encode_fn=None,
    ) -> int:
        out = Path(out_path)
        count = 0
        with out.open("x", encoding="utf-8") as fh:
            for policy in expected_policies:
                tag = policies[policy]["tag"]
                for variant in variants:
                    for seed in seeds:
                        for delay in delays:
                            for order in orders:
                                for goal in goals:
                                    for mode in modes:
                                        row = {
                                            "policy": policy,
                                            "variant": variant,
                                            "seed": int(seed),
                                            "delay": int(delay),
                                            "order": int(order),
                                            "goal": int(goal),
                                            "mode": str(mode),
                                            "actions": [0, 1, 4],
                                            "tag": tag,
                                        }
                                        fh.write(json.dumps(row) + "\n")
                                        count += 1
        return count

    def fake_stream_case(
        params: Mapping[str, Any],
        policy: str,
        seed: int,
        delay: int,
        order: int,
        goal: int,
        mode: str,
        query_id: int,
        *,
        step_fn: Any,
        saved_actions: Any = None,
        encode_fn: Any = None,
    ) -> dict[str, Any]:
        calls.append(
            {
                "policy": policy,
                "seed": seed,
                "delay": delay,
                "order": order,
                "goal": goal,
                "mode": mode,
                "query_id": query_id,
                "saved_actions": saved_actions,
                "step_fn": step_fn,
            }
        )
        actions = [0, 1, 4]
        saved_match = None
        if saved_actions is not None:
            saved_match = (not mismatch_ref) and (actions == list(saved_actions))
        return {
            "task": "memory",
            "query_id": int(query_id),
            "seed": int(seed),
            "delay": int(delay),
            "order": int(order),
            "goal": int(goal),
            "mode": str(mode),
            "policy": str(policy),
            "variant": "aligned",
            "actions": actions,
            "tiles": 3,
            "text_s": 0.001,
            "stream_ok": True,
            "actions_match": True,
            "coverage_ok": True,
            "order_and_digest_ok": True,
            "saved_actions_match": saved_match,
            "digests": [],
        }

    return fake_run_eval, fake_stream_case, calls


def test_run_retention_order_count_and_reference_binding():
    fake_eval, fake_stream, calls = _make_fake_eval_and_stream()
    sentinel_step = object()
    modes = ("offline_complete", "clean")
    records = retention_run.run_retention(
        _mock_policies("probe"),
        _mock_policies("stop"),
        seeds=(1402, 1403),
        delays=(1, 2, 3),
        orders=(0, 1),
        goals=(0, 1),
        modes=modes,
        step_fn=sentinel_step,
        stream_case_fn=fake_stream,
        run_eval_fn=fake_eval,
    )

    expected_count = 2 * 3 * 2 * 3 * 2 * 2 * len(modes)
    assert len(records) == expected_count
    assert [r["query_id"] for r in records] == list(range(expected_count))
    assert all(c["step_fn"] is sentinel_step for c in calls)

    # First half is probe, second half is stop.
    assert {r["curriculum"] for r in records[: expected_count // 2]} == {"probe"}
    assert {r["curriculum"] for r in records[expected_count // 2 :]} == {"stop"}

    # Reference binding: seed 1402 & delay 2 only.
    ref_rows = [r for r in records if r["seed"] == 1402 and r["delay"] == 2]
    non_ref_rows = [r for r in records if not (r["seed"] == 1402 and r["delay"] == 2)]
    assert len(ref_rows) == 2 * 3 * 2 * 2 * len(modes)
    assert all(r["saved_actions_match"] is True for r in ref_rows)
    assert all(r["saved_actions_match"] is None for r in non_ref_rows)


def test_run_retention_rejects_reference_mismatch():
    fake_eval, fake_stream, _calls = _make_fake_eval_and_stream(mismatch_ref=True)
    with pytest.raises(RuntimeError, match="Reference repeatability mismatch"):
        retention_run.run_retention(
            _mock_policies("probe"),
            _mock_policies("stop"),
            seeds=(1402,),
            delays=(2,),
            orders=(0,),
            goals=(0,),
            modes=("offline_complete",),
            step_fn=object(),
            stream_case_fn=fake_stream,
            run_eval_fn=fake_eval,
        )


def test_write_retention_jsonl_refuses_overwrite(tmp_path: Path):
    out = tmp_path / "out.jsonl"
    retention_run.write_retention_jsonl([{"query_id": 0, "curriculum": "probe"}], out)
    assert out.is_file()
    with pytest.raises(FileExistsError):
        retention_run.write_retention_jsonl([{"query_id": 1, "curriculum": "stop"}], out)


def test_held_out_grid_constants():
    assert len(retention_run.HELD_OUT_SEEDS) == 16
    assert retention_run.HELD_OUT_SEEDS[0] == 461000
    assert retention_run.HELD_OUT_SEEDS[-1] == 461015
    assert retention_run.CURRICULA == ("probe", "stop")
    assert len(retention_run.EXPECTED_POLICIES) == 3
    assert retention_run.DELAYS == (1, 2, 3)
    assert retention_run.ORDERS == (0, 1)
    assert retention_run.GOALS == (0, 1)

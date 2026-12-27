"""Unit tests for J415-answer-rollout using DEV seeds and mocks only."""

from __future__ import annotations

import gzip
import hashlib
import json
import ast
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

from experiments import answer_rollout, memory_fit
from jepa_play import read_action, recurrent

REQUIRED_ROW_KEYS = {
    "policy",
    "seed",
    "delay",
    "order",
    "goal",
    "mode",
    "variant",
    "actions",
    "outcomes",
    "invalid",
    "reads",
    "scans",
    "at_goal",
    "success",
    "unsupported_answer",
    "terminal_match",
    "terminated_by",
    "error_reason",
}


def _mock_step(params, obs, state, *, variant: str):
    out = read_action.step(params, obs, state)
    if variant == "constant":
        logits = out.logits.at[1].add(jnp.float32(-6.0))
        action = jnp.argmax(logits)
        return out._replace(logits=logits, action=action)
    if variant == "aligned":
        diff = obs[:32] - obs[32:64]
        penalty = jnp.sum(jnp.abs(diff))
        logits = out.logits.at[1].add(-penalty)
        action = jnp.argmax(logits)
        return out._replace(logits=logits, action=action)
    return out


def test_no_j414_j416_imports_at_load():
    for node in ast.parse(Path(answer_rollout.__file__).read_text()).body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            assert "answer_skip" not in ast.unparse(node)
            assert "answer_analysis" not in ast.unparse(node)


def test_run_rollout_schema_and_hashes(tmp_path: Path):
    params = memory_fit.init_memory_params(1402)
    out_dir = tmp_path / "out"
    manifest = answer_rollout.run_rollout(
        policies={"dev_1402": params},
        seeds=(1402,),
        out_dir=out_dir,
        step_fn=_mock_step,
        validate_fn=lambda p: None,
        held_out=False,
    )

    assert manifest["experiment"] == "J415-answer-rollout"
    assert manifest["policies"] == ["dev_1402"]
    assert manifest["variants"] == ["control", "constant", "aligned", "selective"]
    assert manifest["cases_per_policy_variant"] == 84
    assert manifest["total_rows"] == 84 * 4
    assert manifest["param_fingerprints"]["dev_1402"] == read_action.param_fingerprint(params)

    rows_path = out_dir / "rows.jsonl.gz"
    manifest_path = out_dir / "manifest.json"
    assert rows_path.is_file()
    assert manifest_path.is_file()
    assert manifest["rows_sha256"] == hashlib.sha256(rows_path.read_bytes()).hexdigest()

    with gzip.open(rows_path, "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]

    assert len(rows) == 84 * 4
    for row in rows:
        assert set(row.keys()) == REQUIRED_ROW_KEYS
        assert row["policy"] == "dev_1402"
        assert isinstance(row["invalid"], int)
        assert isinstance(row["terminal_match"], bool)
        assert isinstance(row["success"], bool)
        assert isinstance(row["unsupported_answer"], bool)

    selective_rows = [r for r in rows if r["variant"] == "selective"]
    assert len(selective_rows) == 84
    assert all(r["success"] for r in selective_rows)
    assert all(not r["unsupported_answer"] for r in selective_rows)


def test_refuses_overwrite(tmp_path: Path):
    params = memory_fit.init_memory_params(1402)
    out_dir = tmp_path / "existing"
    out_dir.mkdir()
    (out_dir / "marker.txt").write_text("keep", encoding="utf-8")

    with pytest.raises(FileExistsError):
        answer_rollout.run_rollout(
            policies={"dev_1402": params},
            seeds=(1402,),
            out_dir=out_dir,
            step_fn=_mock_step,
            validate_fn=lambda p: None,
        )


def test_validates_all_policies_before_scoring(tmp_path: Path):
    p1 = memory_fit.init_memory_params(1402)
    p2 = memory_fit.init_memory_params(1403)
    out_dir = tmp_path / "out_fail"
    calls = []

    def _validate(p):
        calls.append(1)
        if len(calls) == 2:
            raise ValueError("noncanonical alignment")

    with pytest.raises(ValueError, match="noncanonical alignment"):
        answer_rollout.run_rollout(
            policies={"a_1402": p1, "b_1403": p2},
            seeds=(1402,),
            out_dir=out_dir,
            step_fn=_mock_step,
            validate_fn=_validate,
        )

    assert not out_dir.exists()


def test_dev_with_actual_step_and_scorer(tmp_path):
    from experiments import answer_analysis, memory_replay
    p = memory_fit.init_memory_params(1402)
    root = tmp_path / "dev"
    answer_rollout.run_rollout({"plain_2901": p}, [1402, 1403], root)
    with gzip.open(root / "rows.jsonl.gz") as f:
        rows = list(map(json.loads, f))
    assert len(rows) == 672
    for r in rows:
        expected = memory_replay.replay_episode(r["delay"], r["order"], r["goal"], r["mode"], r["actions"])
        assert all(r[k] == v for k, v in expected.items())
    fit = answer_analysis.analyze_rows(rows)["per_fit"]["plain_2901"]
    assert fit["variants"]["selective"]["answer_mode_success"] == 72
    assert fit["variants"]["selective"]["correct_refusals"] == 96
    assert fit["by_mode"]["spoof"]["selective"]["correct_refusals"] == 24
    for changes in (dict(invalid=999), dict(terminated_by="BAD"),
                    dict(outcomes=[6] * len(rows[0]["actions"])),
                    dict(success=not rows[0]["success"], unsupported_answer=False)):
        with pytest.raises(ValueError):
            answer_analysis.analyze_rows([dict(rows[0], **changes), *rows[1:]])

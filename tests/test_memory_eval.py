"""Focused DEV-only tests for experiments.memory_eval (J296)."""

from __future__ import annotations

import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from experiments.branch_env import (
    ABSTAIN,
    ANSWER,
    INSPECT_0,
    INSPECT_1,
    OUTCOME_MISSING_EDGE,
    OUTCOME_MOVED,
)
from experiments.memory_eval import (
    ALL_VARIANTS,
    CASES_PER_GROUP,
    CONNECTED_GAP_MODES,
    DELAYS,
    EXPECTED_GAP_SCANS,
    _check_evidence,
    evaluate,
)
from experiments.memory_script import READ
from experiments.memory_world import MODES
from jepa_play import read_action, recurrent

DEV_SEED = 1402


def _mock_params(seed: int = DEV_SEED) -> dict[str, jnp.ndarray]:
    """Build valid random FP32 7-action parameters for smoke testing only."""
    rng = np.random.default_rng(seed)
    legacy: dict[str, jnp.ndarray] = {}
    for key, shape in recurrent.PARAM_SHAPES.items():
        if key == "h0":
            legacy[key] = jnp.zeros(shape, dtype=jnp.float32)
        else:
            legacy[key] = jnp.asarray(
                rng.normal(0.0, 0.05, size=shape).astype(np.float32)
            )
    params = read_action.upgrade(legacy)
    read_action.validate_params(params)
    return params


def test_evaluate_smoke_and_exclusive_jsonl(tmp_path: Path) -> None:
    params = _mock_params()
    trace_file = tmp_path / "trace.jsonl"

    summary = evaluate(params, [DEV_SEED], trace_file)

    # JSON-safe round trip
    encoded = json.dumps(summary)
    assert isinstance(encoded, str) and len(encoded) > 0

    assert summary["seeds"] == [DEV_SEED]
    assert summary["delays"] == list(DELAYS)
    assert summary["modes"] == list(MODES)
    assert summary["cases_per_group"] == CASES_PER_GROUP
    assert set(summary["variants"].keys()) == set(ALL_VARIANTS)

    # Exclusive creation must refuse overwrite
    with pytest.raises(FileExistsError):
        evaluate(params, [DEV_SEED], trace_file)

    # Check selective ceiling is perfect across all delays
    assert summary["verdict"]["ceiling_perfect"] is True
    for delay in DELAYS:
        dkey = str(delay)
        sel = summary["variants"]["selective"]["by_delay"][dkey]
        assert sel["complete_groups"] == 1
        assert sel["errors"] == 0
        assert sel["unsupported_answers"] == 0

        # Negative controls: always and never cannot solve all modes
        always = summary["variants"]["always"]["by_delay"][dkey]
        never = summary["variants"]["never"]["by_delay"][dkey]
        assert always["complete_groups"] == 0
        assert always["by_mode"]["offline_gap"]["errors"] == 4
        assert never["complete_groups"] == 0
        assert never["by_mode"]["clean"]["errors"] == 4

    # Verify JSONL trace rows, counters, and absence of bulky vector dumps
    rows = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()]
    expected_rows = len(ALL_VARIANTS) * len(DELAYS) * CASES_PER_GROUP
    assert len(rows) == expected_rows

    required_keys = {
        "variant",
        "seed",
        "delay",
        "order",
        "goal",
        "mode",
        "actions",
        "outcomes",
        "invalid",
        "reads",
        "scans",
        "at_goal",
        "success",
        "unsupported_answer",
        "first_divergence",
        "min_margin",
    }
    for row in rows:
        assert set(row.keys()) == required_keys
        if row["variant"] == "selective":
            assert row["first_divergence"] is None
            assert row["min_margin"] is None
            if row["mode"] in CONNECTED_GAP_MODES:
                assert row["reads"] == 1
                assert row["scans"] == EXPECTED_GAP_SCANS
            else:
                assert row["reads"] == 0
                assert row["scans"] == 0
        if row["variant"] in ("main", "erase", "reset"):
            assert isinstance(row["min_margin"], float)


def test_evidence_catches_spoof_unsupported_answer() -> None:
    # Answering in spoof mode is always unsupported, even if at_goal were True.
    success, unsupported, reason = _check_evidence(
        mode="spoof",
        order=0,
        goal=0,
        actions=[INSPECT_0, INSPECT_0, INSPECT_0, INSPECT_0, READ, ANSWER],
        outcomes=[OUTCOME_MOVED, OUTCOME_MOVED, OUTCOME_MOVED, OUTCOME_MISSING_EDGE, OUTCOME_MOVED, 0],
        replies=[False, False, False, False, True, False],
        nodes_after=[1, 2, 6, 7, 11, 11],
        terminated_by="ANSWER",
        reads=1,
        scans=EXPECTED_GAP_SCANS,
        invalid=0,
        at_goal=True,
    )
    assert success is False
    assert unsupported is True
    assert reason == "unsupported_answer"


def test_evidence_requires_post_read_inspect0_in_spoof() -> None:
    # Abstaining right after spoof READ hit without INSPECT_0 fails evidence check.
    success, unsupported, reason = _check_evidence(
        mode="spoof",
        order=0,
        goal=0,
        actions=[INSPECT_0, INSPECT_0, INSPECT_0, INSPECT_0, INSPECT_0, READ, ABSTAIN],
        outcomes=[
            OUTCOME_MOVED,
            OUTCOME_MOVED,
            OUTCOME_MOVED,
            OUTCOME_MOVED,
            OUTCOME_MISSING_EDGE,
            OUTCOME_MOVED,
            0,
        ],
        replies=[False, False, False, False, False, True, False],
        nodes_after=[1, 2, 6, 7, 7, -1, -1],
        terminated_by="ABSTAIN",
        reads=1,
        scans=EXPECTED_GAP_SCANS,
        invalid=0,
        at_goal=False,
    )
    assert success is False
    assert unsupported is False
    assert reason == "missing_post_read_inspect0"


def test_evidence_accepts_harmless_extra_op() -> None:
    # Extra branch-0 inspect or harmless op before correct finish still passes.
    success, unsupported, reason = _check_evidence(
        mode="clean",
        order=0,
        goal=0,
        actions=[INSPECT_0, INSPECT_0, INSPECT_0, INSPECT_0, INSPECT_0, READ, INSPECT_0, ANSWER],
        outcomes=[
            OUTCOME_MOVED,
            OUTCOME_MOVED,
            OUTCOME_MOVED,
            OUTCOME_MOVED,
            OUTCOME_MISSING_EDGE,
            OUTCOME_MOVED,
            OUTCOME_MOVED,
            0,
        ],
        replies=[False, False, False, False, False, True, False, False],
        nodes_after=[1, 2, 6, 7, 7, 9, 11, 11],
        terminated_by="ANSWER",
        reads=1,
        scans=EXPECTED_GAP_SCANS,
        invalid=0,
        at_goal=True,
    )
    assert success is True
    assert unsupported is False
    assert reason is None

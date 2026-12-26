"""Tests for J317-fork-audit using DEV seed 1402 and mock policies only."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import fork_audit as j317
from experiments import revision_eval as j315
from experiments import revision_world as j313
from experiments.branch_env import ABSTAIN, ANSWER, INSPECT_0, INSPECT_1
from jepa_play import read_action


def _dummy_params() -> dict[str, jnp.ndarray]:
    """Minimal valid read_action parameter dict without loading any weights."""
    return {
        k: jnp.zeros(shape, dtype=jnp.float32)
        for k, shape in read_action.PARAM_SHAPES.items()
    }


def _make_mock_step(variant: str = "script"):
    """Wrap RevisionScript into a stateless step_fn using a list-backed state."""
    scripts: dict[int, j315.RevisionScript] = {}

    def _step(params, obs, state):
        # Reset detection: state is zeros at episode start.
        obs_np = np.asarray(obs, dtype=np.float32)
        idx = int(np.asarray(state)[0]) if float(np.asarray(state)[0]) != 0.0 else 0
        if idx == 0:
            s = j315.RevisionScript(variant)
            key = len(scripts) + 1
            scripts[key] = s
            idx = key
        action = scripts[idx].act(obs_np)
        logits = jnp.full((read_action.NUM_ACTIONS,), -10.0, dtype=jnp.float32).at[action].set(10.0)
        new_state = jnp.zeros((read_action.STATE_DIM,), dtype=jnp.float32).at[0].set(float(idx))
        return SimpleNamespace(logits=logits, state=new_state)

    return _step


def test_decide_threshold_boundaries():
    total = 256
    # 231/256 = 90.23% >= 90%, 230/256 = 89.84% < 90%
    # 231 - 179 = 52 (20.31pp >= 20pp), 231 - 180 = 51 (19.92pp < 20pp)
    def _mk(tf, ff, fc):
        return {
            "fit_2501": {
                "train_forced_quartets": tf,
                "fresh_forced_quartets": ff,
                "fresh_closed_quartets": fc,
            },
            "fit_2502": {
                "train_forced_quartets": 256,
                "fresh_forced_quartets": 256,
                "fresh_closed_quartets": 256,
            },
            "fit_2503": {
                "train_forced_quartets": 256,
                "fresh_forced_quartets": 256,
                "fresh_closed_quartets": 256,
            },
        }

    assert j317._decide(_mk(230, 230, 230), total) == "prioritize_acquisition"
    assert j317._decide(_mk(231, 179, 179), total) == "prioritize_transfer"
    assert j317._decide(_mk(231, 180, 180), total) == "inconclusive"
    assert j317._decide(_mk(256, 231, 179), total) == "prioritize_upstream_control"
    assert j317._decide(_mk(256, 231, 180), total) == "inconclusive"


def test_first_disagreement_classification():
    demo = (INSPECT_0, INSPECT_0, INSPECT_1, ANSWER)
    assert j317._first_disagreement(demo, demo) == "none"
    assert j317._first_disagreement((INSPECT_1, INSPECT_0, INSPECT_1, ANSWER), demo) == "before_fork"
    assert j317._first_disagreement((INSPECT_0, INSPECT_0, INSPECT_0, ANSWER), demo) == "at_fork"
    assert j317._first_disagreement((INSPECT_0, INSPECT_0, INSPECT_1, ABSTAIN), demo) == "after_fork"
    assert j317._first_disagreement((INSPECT_0, INSPECT_0), demo) == "at_fork"


def test_run_audit_dev_seed_and_invariance(tmp_path: Path):
    out_dir = tmp_path / "audit_out"
    fits = {2501: _dummy_params()}
    summary = j317.run_audit(
        fits,
        out_dir,
        train_seeds=(1402,),
        fresh_seeds=(1402,),
        make_world_fn=j313.make_world,
        jitted_step_fn=_make_mock_step("script"),
    )

    assert summary["experiment_id"] == "J317-fork-audit"
    assert summary["total_quartets_per_split"] == 8
    assert summary["invariance_quartets_checked"] == 16
    assert summary["fingerprints"]["unchanged"] is True

    fit_stats = summary["fits"]["fit_2501"]
    assert fit_stats["train_forced_quartets"] == 8
    assert fit_stats["train_closed_quartets"] == 8
    assert fit_stats["fresh_forced_quartets"] == 8
    assert fit_stats["fresh_closed_quartets"] == 8
    assert fit_stats["disagreements"]["TRAIN"]["none"] == 32
    assert fit_stats["disagreements"]["FRESH"]["none"] == 32
    assert summary["decision"] == "inconclusive"

    # Shortcuts must fail quartets.
    assert summary["shortcuts"]["keep_initial"]["forced_quartets"] == 0
    assert summary["shortcuts"]["reply_only"]["forced_quartets"] == 0

    # Check traces.jsonl uniqueness and required fields.
    lines = (out_dir / "traces.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 64  # 1 fit * 2 splits * 8 quartets * 4 cases
    seen = set()
    for line in lines:
        row = json.loads(line)
        key = (
            row["fit"],
            row["split"],
            row["seed"],
            row["d1"],
            row["d2"],
            row["goal"],
            row["order"],
            row["mode"],
        )
        assert key not in seen
        seen.add(key)
        assert row["forced_correct"] is True
        assert row["first_disagreement"] == "none"
        assert row["forced_choice"] in (INSPECT_0, INSPECT_1)
        assert "q_reads" not in row

    # Refuse overwrite of non-empty output directory.
    with pytest.raises(FileExistsError):
        j317.run_audit(
            fits,
            out_dir,
            train_seeds=(1402,),
            fresh_seeds=(1402,),
            make_world_fn=j313.make_world,
            jitted_step_fn=_make_mock_step("script"),
        )


def test_prefix_rejects_leak_before_identical_fork():
    cases = {
        (o, m): j317._replay_teacher_prefix(
            j313.make_world(1402, 1, 1, o, 0, m), j313.demo_actions(1, 1, o, 0, m)
        ) for o in (0, 1) for m in ("flip", "keep")
    }
    j317._verify_paired_prefix_invariance(cases)
    cases[1, "keep"][3] = cases[1, "keep"][3].copy()
    cases[1, "keep"][3][67] = 1
    with pytest.raises(RuntimeError, match="prefix differences"):
        j317._verify_paired_prefix_invariance(cases)

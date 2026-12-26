"""Focused DEV-only tests for experiments/natural_errors.py (J301)."""

from __future__ import annotations

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import natural_errors
from experiments.branch_env import ABSTAIN, ANSWER, INSPECT_0, INSPECT_1
from jepa_play import read_action

DEV_SEED = 1402




def _make_dummy_params(action_fn=None):
    """Build valid 7-action read_action params with zero weights and small bias."""
    params = {}
    for k, shape in read_action.PARAM_SHAPES.items():
        params[k] = jnp.zeros(shape, dtype=jnp.float32)
    return params


def test_authored_two_bit_control_matches_preview_and_fork():
    vec_a = np.eye(32, dtype=np.float32)[0]
    vec_b = np.eye(32, dtype=np.float32)[1]

    obs_match = np.zeros(78, dtype=np.float32)
    obs_match[:32] = vec_a
    obs_match[32:64] = vec_a
    assert natural_errors.authored_two_bit_control(obs_match, INSPECT_0) == ANSWER
    assert natural_errors.authored_two_bit_control(obs_match, INSPECT_1) == ABSTAIN

    obs_diff = np.zeros(78, dtype=np.float32)
    obs_diff[:32] = vec_b
    obs_diff[32:64] = vec_a
    assert natural_errors.authored_two_bit_control(obs_diff, INSPECT_1) == ANSWER
    assert natural_errors.authored_two_bit_control(obs_diff, INSPECT_0) == ABSTAIN


def test_insufficient_support_is_inconclusive():
    fits = {2501: _make_dummy_params()}
    summary, traces = natural_errors.run_evaluation(
        fits,
        seeds=(DEV_SEED,),
        orders=(0,),
        goals=(0,),
        delay=3,
    )
    assert summary["status"] == "INCONCLUSIVE"
    assert summary["support"]["eligible_pairs_pooled"] < natural_errors.MIN_ELIGIBLE_PAIRS
    assert len(traces) == 1
    assert traces[0]["eligible"] is False
    assert traces[0]["dropout_reason"] == "both_noncanonical"


def test_write_outputs_exclusive(tmp_path: Path):
    out_dir = tmp_path / "j301_out"
    summary = {"experiment": natural_errors.EXPERIMENT_ID, "status": "INCONCLUSIVE"}
    traces = [{"seed": DEV_SEED, "eligible": False}]
    natural_errors.write_outputs(out_dir, summary, traces)
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "traces.jsonl").is_file()

    with pytest.raises(FileExistsError):
        natural_errors.write_outputs(out_dir, summary, traces)


def test_obs_alignment_checks_previews_and_other_slots():
    base = [f"h{t}" for t in range(11)]
    diff_previews = list(base)
    diff_previews[1] = "p1_conflict"
    diff_previews[2] = "p2_conflict"

    ok, err = natural_errors._check_obs_alignment(base, diff_previews)
    assert ok is True
    assert err is None

    # Preview not different
    same_p1 = list(diff_previews)
    same_p1[1] = base[1]
    ok, err = natural_errors._check_obs_alignment(base, same_p1)
    assert ok is False
    assert err == "preview_not_different"

    # Mismatch outside preview
    bad_leaf = list(diff_previews)
    bad_leaf[10] = "leaf_mismatch"
    ok, err = natural_errors._check_obs_alignment(base, bad_leaf)
    assert ok is False
    assert err == "obs_mismatch_outside_preview"


def test_classify_pair_next_categories():
    assert natural_errors._classify_pair_next(ANSWER, ABSTAIN) == "paired_correction"
    assert natural_errors._classify_pair_next(ANSWER, ANSWER) == "both_answer"
    assert natural_errors._classify_pair_next(ABSTAIN, ABSTAIN) == "both_abstain"
    assert natural_errors._classify_pair_next(ABSTAIN, ANSWER) == "reverse"
    assert natural_errors._classify_pair_next(INSPECT_0, ABSTAIN) == "other"


@pytest.mark.parametrize("goal", [0, 1])
def test_real_read_hit_counts_toward_support(monkeypatch, goal):
    from types import SimpleNamespace

    prefix = [INSPECT_0] * 6 + [INSPECT_1 if goal else INSPECT_0,
                                INSPECT_0, read_action.READ, INSPECT_0, ANSWER]
    actions = iter(prefix * 2)

    def fake_step(params, obs, state):
        return SimpleNamespace(action=next(actions), margin=1.0, state=state)

    monkeypatch.setattr(natural_errors, "_make_jitted_step", lambda: fake_step)
    summary, traces = natural_errors.run_evaluation(
        {2501: _make_dummy_params()}, seeds=(DEV_SEED,), orders=(0,), goals=(goal,),
    )
    assert summary["support"]["eligible_pairs_pooled"] == 1
    assert traces[0]["eligible"]
    assert traces[0]["classification"] == "both_answer"

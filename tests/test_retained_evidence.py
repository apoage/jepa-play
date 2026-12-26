"""DEV and mock tests for J282-retained-evidence.

Uses DEV seed 1402 (n=4) and mocked weights/outputs only. No real fits,
weights, GPU, or held-out worlds.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Dict

import jax
import numpy as np
import pytest

from experiments import branch_env as j257
from experiments import joint_route as j280
from experiments import preview_worlds as j279
from experiments import retained_evidence as j282
from jepa_play import recurrent as j272

DEV_SEED = 1402
DEV_N = 4


def _make_record(
    *,
    world_id: str,
    group_id: str,
    length: str,
    order: str,
    goal_label: str,
    correct_side: int,
    fork_choice: int | None,
    fork_margin: float | None,
    prefix_optimal: bool = True,
    fork_obs_hash: str = "same_fork_hash",
    answer_ok: bool = True,
) -> j282.EpisodeRecord:
    opt_prefix = j282.optimal_prefix_actions(length)
    if fork_choice == 0:
        branch_action = j257.INSPECT_0
    elif fork_choice == 1:
        branch_action = j257.INSPECT_1
    else:
        branch_action = j257.ANSWER
    last_action = j257.ANSWER if answer_ok else j257.INSPECT_0
    actions = opt_prefix + (branch_action, last_action)
    return j282.EpisodeRecord(
        world_id=world_id,
        group_id=group_id,
        length=length,
        order=order,
        goal_label=goal_label,
        correct_side=correct_side,
        policy_id="mock",
        actions=actions,
        outcomes=(0,) * len(actions),
        ops_used=len(actions),
        correct=bool(prefix_optimal and fork_choice == correct_side and answer_ok),
        fork_reached=prefix_optimal,
        fork_choice=fork_choice,
        fork_correct=bool(prefix_optimal and fork_choice == correct_side),
        fork_step_idx=len(opt_prefix) if prefix_optimal else None,
        fork_logits=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        fork_margin=fork_margin,
        fork_obs_hash=fork_obs_hash,
        prefix_optimal=prefix_optimal,
        first_divergence=None if (prefix_optimal and fork_choice == correct_side and answer_ok) else 6,
        obs_hashes=("h",) * len(actions),
        obs_seq_hash="seq_h",
        terminated_by="answer" if answer_ok else "budget",
    )


def test_shorten_delay3_world_preserves_structure():
    quartets = j279.preview_worlds(seed=DEV_SEED, n=DEV_N, delay=3)
    for q in quartets:
        for world in q.ordered_worlds():
            long_w = j280.tagged(world)
            short_w = j282.shorten_delay3_world(long_w)

            assert 4 not in short_w.node_vecs
            assert (4, 0) not in short_w.edges
            assert short_w.edges[(3, 0)] == 5
            assert j282.is_fork_vec(short_w.node_vecs[5])
            assert np.array_equal(short_w.node_vecs[5], long_w.node_vecs[5])
            assert np.array_equal(short_w.node_vecs[6], long_w.node_vecs[6])
            assert np.array_equal(short_w.node_vecs[7], long_w.node_vecs[7])
            assert np.array_equal(short_w.node_vecs[2], long_w.node_vecs[2])
            assert np.array_equal(short_w.node_vecs[3], long_w.node_vecs[3])
            assert np.array_equal(short_w.goal_vec, long_w.goal_vec)
            assert short_w.winning_side == long_w.winning_side
            assert short_w.goal_node_id == long_w.goal_node_id


def test_script_solves_dev_long_and_short_with_matching_prefixes():
    quartets = j279.preview_worlds(seed=DEV_SEED, n=DEV_N, delay=3)
    ok, info = j282.verify_script_solves_all(quartets, j280.tagged, j280.TaggedPolicy)
    assert ok is True
    assert info["total_worlds"] == DEV_N * 4 * 2
    assert info["solved"] == info["total_worlds"]
    assert info["pre_fork_prefix_checked"] == DEV_N * 4
    assert info["pre_fork_prefix_ok"] == DEV_N * 4


def test_ranking_exact_tie_and_missing_fork():
    quartets = j279.preview_worlds(seed=DEV_SEED, n=3, delay=3)
    records: Dict[str, j282.EpisodeRecord] = {}

    for i, q in enumerate(quartets):
        for goal_label in ("A", "B"):
            w_ab = q.worlds[("AB", goal_label)]
            w_ba = q.worlds[("BA", goal_label)]
            if i == 0 and goal_label == "A":
                # Missing fork / ineligible pair
                records[f"{q.group_id}|long|AB|{goal_label}"] = _make_record(
                    world_id=w_ab.world_id, group_id=q.group_id, length="long",
                    order="AB", goal_label=goal_label, correct_side=w_ab.winning_side,
                    fork_choice=None, fork_margin=None, prefix_optimal=False,
                )
                records[f"{q.group_id}|long|BA|{goal_label}"] = _make_record(
                    world_id=w_ba.world_id, group_id=q.group_id, length="long",
                    order="BA", goal_label=goal_label, correct_side=w_ba.winning_side,
                    fork_choice=w_ba.winning_side, fork_margin=0.5,
                )
            elif i == 1 and goal_label == "A":
                # Exact tie on failed eligible pair => must fail ranking
                records[f"{q.group_id}|long|AB|{goal_label}"] = _make_record(
                    world_id=w_ab.world_id, group_id=q.group_id, length="long",
                    order="AB", goal_label=goal_label, correct_side=w_ab.winning_side,
                    fork_choice=1, fork_margin=-0.5,
                )
                records[f"{q.group_id}|long|BA|{goal_label}"] = _make_record(
                    world_id=w_ba.world_id, group_id=q.group_id, length="long",
                    order="BA", goal_label=goal_label, correct_side=w_ba.winning_side,
                    fork_choice=1, fork_margin=-0.5,
                )
            elif i == 2 and goal_label == "A":
                # Correctly ordered failed eligible pair with shifted margins (fixed by midpoint -0.5)
                # w_first (winning_side=0) has m=-0.2, w_second (winning_side=1) has m=-0.8
                for order, w in (("AB", w_ab), ("BA", w_ba)):
                    margin = -0.2 if w.winning_side == 0 else -0.8
                    records[f"{q.group_id}|long|{order}|{goal_label}"] = _make_record(
                        world_id=w.world_id, group_id=q.group_id, length="long",
                        order=order, goal_label=goal_label, correct_side=w.winning_side,
                        fork_choice=1, fork_margin=margin,
                    )
            else:
                # Passing eligible pair
                for order, w in (("AB", w_ab), ("BA", w_ba)):
                    margin = 1.0 if w.winning_side == 0 else -1.0
                    records[f"{q.group_id}|long|{order}|{goal_label}"] = _make_record(
                        world_id=w.world_id, group_id=q.group_id, length="long",
                        order=order, goal_label=goal_label, correct_side=w.winning_side,
                        fork_choice=w.winning_side, fork_margin=margin,
                    )

    summary = j282._length_summary(records, quartets, "long", threshold=-0.5)
    assert summary["total_pairs"] == 6
    assert summary["ineligible_pairs"] == 1
    assert summary["eligible_pairs"] == 5
    assert summary["failed_eligible_pairs"] == 2
    assert summary["failed_exact_ties"] == 1
    assert summary["failed_ordered_ok"] == 1
    assert summary["eligible_pair_baseline_ok"] == 3
    assert summary["eligible_pair_mid_ok"] == 4
    assert summary["eligible_pair_mid_net_fixed"] == 1
    # Headline rates keep ineligible pair as failure
    assert summary["headline_pair_mid_ok"] == 4


def test_decision_gates_and_insufficient_evidence():
    # Insufficient failed eligible pairs => inconclusive
    d_ins = j282.classify_fit_decision(
        script_ok=True,
        fork_input_mismatches=0,
        long_summary={"failed_eligible_pairs": 9, "failed_ordered_ok": 9, "eligible_pair_mid_net_fixed": 9},
        short_summary={"eligible_pairs": 10, "eligible_pair_baseline_ok": 10, "eligible_pair_mid_ok": 10},
        midpoint=-0.2,
    )
    assert d_ins["status"] == "inconclusive"

    # Invalid script => inconclusive
    d_scr = j282.classify_fit_decision(
        script_ok=False,
        fork_input_mismatches=0,
        long_summary={"failed_eligible_pairs": 12, "failed_ordered_ok": 12, "eligible_pair_mid_net_fixed": 12},
        short_summary={"eligible_pairs": 10, "eligible_pair_baseline_ok": 10, "eligible_pair_mid_ok": 10},
        midpoint=-0.2,
    )
    assert d_scr["status"] == "inconclusive"

    # Readout OK
    d_ro = j282.classify_fit_decision(
        script_ok=True,
        fork_input_mismatches=0,
        long_summary={"failed_eligible_pairs": 10, "failed_ordered_ok": 9, "eligible_pair_mid_net_fixed": 5},
        short_summary={"eligible_pairs": 100, "eligible_pair_baseline_ok": 90, "eligible_pair_mid_ok": 88},
        midpoint=-0.2,
    )
    assert d_ro["status"] == "readout_ok"

    # Recurrence OK
    d_rec = j282.classify_fit_decision(
        script_ok=True,
        fork_input_mismatches=0,
        long_summary={"failed_eligible_pairs": 10, "failed_ordered_ok": 6, "eligible_pair_mid_net_fixed": 0},
        short_summary={"eligible_pairs": 100, "eligible_pair_baseline_ok": 90, "eligible_pair_mid_ok": 90},
        midpoint=-0.2,
    )
    assert d_rec["status"] == "recurrence_ok"

    assert j282.aggregate_decision({"a": d_ro, "b": d_ro}) == "prioritize_readout"
    assert j282.aggregate_decision({"a": d_rec, "b": d_rec}) == "prioritize_recurrence"
    assert j282.aggregate_decision({"a": d_ro, "b": d_rec}) == "mixed_inconclusive"
    assert j282.aggregate_decision({"a": d_ro, "b": d_ins}) == "inconclusive"


def test_run_retained_evidence_end_to_end_mock(tmp_path: Path):
    mock_params = {
        "fit_mock": j272.init_params(seed=0),
    }

    report = j282.run_retained_evidence(
        data_dir=tmp_path / "data",
        output_dir=tmp_path / "out",
        load_frozen_fn=lambda _p: mock_params,
        tagged_fn=j280.tagged,
        script_policy_cls=j280.TaggedPolicy,
        cal_seed=DEV_SEED,
        cal_n=DEV_N,
        test_seed=DEV_SEED,
        test_n=DEV_N,
        write_traces=True,
    )

    assert report["experiment"] == "J282-retained-evidence"
    assert (tmp_path / "out" / "report.json").exists()
    trace_path = tmp_path / "out" / "trace_test_fit_mock.jsonl.gz"
    assert trace_path.exists()
    with gzip.open(trace_path, "rt", encoding="utf-8") as f:
        lines = [json.loads(line) for line in f if line.strip()]
    assert len(lines) == DEV_N * 4 * 2
    assert "fork_logits" in lines[0]
    assert "obs_seq_hash" in lines[0]
    assert "actions" in lines[0]
    assert "outcomes" in lines[0]

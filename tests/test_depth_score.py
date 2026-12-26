"""Tests for J344 depth_score independent scorer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

import pytest

from experiments import depth_score as ds
from experiments import live_replay, revision_eval, revision_fit, revision_world
from jepa_play import read_action

DEV_SEEDS: Tuple[int, ...] = (1402,)
DEV_FIT_SEEDS: Tuple[int, ...] = (2501, 2502)
DEV_DELAY_PAIRS: Tuple[Tuple[int, int], ...] = ((1, 1), (1, 2))
DEV_DOUBLE_D1: Tuple[int, ...] = (1,)
DEV_DOUBLE_GOALS: Tuple[int, ...] = (0, 1)
DEV_DOUBLE_POLICIES: Tuple[str, ...] = ("2501", "2502", "reference", "ignore", "always")

INIT_FP: Dict[str, str] = {str(fs): f"init-{fs}" for fs in DEV_FIT_SEEDS}
FINAL_FP_MIXED: Dict[str, str] = {str(fs): f"fin-mixed-{fs}" for fs in DEV_FIT_SEEDS}
FINAL_FP_TIMING: Dict[str, str] = {str(fs): f"fin-timing-{fs}" for fs in DEV_FIT_SEEDS}
HASH_MIXED = "a" * 64
HASH_TIMING = "b" * 64


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def _make_manifest(
    arm: str,
    *,
    fit_seeds: Sequence[int] = DEV_FIT_SEEDS,
    initial_fp: Mapping[str, str] = INIT_FP,
    final_fp: Mapping[str, str] | None = None,
    batch_hash: str | None = None,
    frozen_rows_byte_equal: bool = True,
    train_modes: List[str] | None = None,
) -> Dict[str, Any]:
    fin = (FINAL_FP_MIXED if arm == "mixed" else FINAL_FP_TIMING) if final_fp is None else final_fp
    bhash = (HASH_MIXED if arm == "mixed" else HASH_TIMING) if batch_hash is None else batch_hash
    checkpoints = {
        str(fs): {"fit_seed": fs, "initial_fingerprint": initial_fp[str(fs)], "fingerprint": fin[str(fs)]}
        for fs in fit_seeds
    }
    fits = {
        str(fs): {
            "fit_seed": fs,
            "initial_fingerprint": initial_fp[str(fs)],
            "final_fingerprint": fin[str(fs)],
            "frozen_rows_byte_equal": frozen_rows_byte_equal,
        }
        for fs in fit_seeds
    }
    return {
        "experiment": f"J343-{arm}",
        "frozen": True,
        "project_h0": True,
        "epochs": revision_fit.DEFAULT_EPOCHS,
        "batch_size": revision_fit.DEFAULT_BATCH_SIZE,
        "lr": revision_fit.DEFAULT_LR,
        "train_seeds": list(ds.TRAIN_SEEDS),
        "train_delays": list(ds.TRAIN_DELAYS),
        "train_modes": ["j313", arm] if train_modes is None else train_modes,
        "fit_seeds": list(fit_seeds),
        "num_train_examples": ds.NUM_TRAIN_EXAMPLES,
        "total_params": read_action.TOTAL_PARAMS,
        "batch_hash": bhash,
        "checkpoints": checkpoints,
        "fits": fits,
    }


def _make_double_rows(
    *,
    policies: Sequence[str] = DEV_DOUBLE_POLICIES,
    seeds: Sequence[int] = DEV_SEEDS,
    d1_values: Sequence[int] = DEV_DOUBLE_D1,
    goals: Sequence[int] = DEV_DOUBLE_GOALS,
    corrupt_fn: Callable[[str, int, int, int, int, int, str, str, List[int]], List[int]] | None = None,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for policy in policies:
        for seed in seeds:
            for d1 in d1_values:
                for goal in goals:
                    for order in live_replay.ORDERS:
                        for key_order in live_replay.KEY_ORDERS:
                            for first in live_replay.FIRST_MODES:
                                for second in live_replay.SECOND_MODES:
                                    if policy in ("ignore", "always"):
                                        # Non-reference action sequence ending in ANSWER.
                                        actions = [live_replay.INSPECT_0] * (d1 + 5) + [
                                            live_replay.ANSWER
                                        ]
                                    else:
                                        actions = live_replay.expected_actions(
                                            d1, goal, order, first, second
                                        )
                                    if corrupt_fn is not None:
                                        actions = corrupt_fn(
                                            policy, seed, d1, goal, order, key_order, first, second, actions
                                        )
                                    scans, at_goal, _term, _reads = live_replay.replay_graph(
                                        d1, goal, order, first, second, actions
                                    )
                                    rows.append(
                                        {
                                            "policy": policy,
                                            "seed": seed,
                                            "d1": d1,
                                            "goal": goal,
                                            "order": order,
                                            "key_order": key_order,
                                            "first": first,
                                            "second": second,
                                            "actions": actions,
                                            "scans": scans,
                                            "at_goal": at_goal,
                                        }
                                    )
    return rows


def _run_single_episode(
    policy: str,
    seed: int,
    d1: int,
    d2: int,
    order: int,
    goal: int,
    mode: str,
    actions: Sequence[int],
) -> Dict[str, Any]:
    world = revision_world.make_world(seed, d1, d2, order, goal, mode)
    steps = iter(actions)
    return revision_eval._run_episode(
        revision_world.MemoryEnv(world),
        policy_name=policy,
        seed=seed,
        d1=d1,
        d2=d2,
        order=order,
        goal=goal,
        mode=mode,
        choose_action=lambda _: next(steps),
    )


def _make_single_rows(
    *,
    fit_seeds: Sequence[int] = DEV_FIT_SEEDS,
    seeds: Sequence[int] = DEV_SEEDS,
    delay_pairs: Sequence[Tuple[int, int]] = DEV_DELAY_PAIRS,
    corrupt_fn: Callable[[str, int, int, int, int, int, str, List[int]], List[int]] | None = None,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    policies = [f"fit_{fs}" for fs in fit_seeds] + list(revision_eval.SCRIPT_VARIANTS)
    for policy in policies:
        for seed in seeds:
            for d1, d2 in delay_pairs:
                for order in revision_fit.TRAIN_ORDERS:
                    for goal in revision_fit.TRAIN_GOALS:
                        for mode in revision_fit.MODES:
                            if policy == "keep_initial":
                                side = order ^ goal
                                actions = (
                                    [live_replay.INSPECT_0] * (d1 + d2 + 5)
                                    + [live_replay.INSPECT_0 if side == 0 else live_replay.INSPECT_1]
                                    + [live_replay.ANSWER]
                                )
                            else:
                                actions = list(revision_world.demo_actions(d1, d2, order, goal, mode))
                            if corrupt_fn is not None:
                                actions = corrupt_fn(policy, seed, d1, d2, order, goal, mode, actions)
                            rows.append(
                                _run_single_episode(policy, seed, d1, d2, order, goal, mode, actions)
                            )
    return rows


def _make_fp_summary(
    final_fp: Mapping[str, str],
    *,
    seeds: Sequence[int] = DEV_SEEDS,
    delay_pairs: Sequence[Tuple[int, int]] = DEV_DELAY_PAIRS,
    unchanged: bool = True,
    after_override: Mapping[str, str] | None = None,
) -> Dict[str, Any]:
    return {
        "seeds": list(seeds),
        "delay_pairs": [list(p) for p in delay_pairs],
        "fingerprints": {
            "before": dict(final_fp),
            "after": dict(final_fp if after_override is None else after_override),
            "unchanged": unchanged,
        },
    }


def _build_root(
    tmp_path: Path,
    *,
    timing_double_corrupt: Callable[..., List[int]] | None = None,
    mixed_double_corrupt: Callable[..., List[int]] | None = None,
    timing_single_corrupt: Callable[..., List[int]] | None = None,
    mixed_single_corrupt: Callable[..., List[int]] | None = None,
    mixed_manifest_kwargs: Dict[str, Any] | None = None,
    timing_manifest_kwargs: Dict[str, Any] | None = None,
    double_summary_override: Dict[str, Dict[str, Any]] | None = None,
    single_summary_override: Dict[str, Dict[str, Any]] | None = None,
) -> Path:
    root = tmp_path / "run"
    for arm, d_corrupt, s_corrupt, m_kwargs, fin_fp in (
        ("mixed", mixed_double_corrupt, mixed_single_corrupt, mixed_manifest_kwargs or {}, FINAL_FP_MIXED),
        ("timing", timing_double_corrupt, timing_single_corrupt, timing_manifest_kwargs or {}, FINAL_FP_TIMING),
    ):
        _write_json(root / arm / "manifest.json", _make_manifest(arm, **m_kwargs))
        _write_jsonl(
            root / f"double-{arm}" / "traces.jsonl",
            _make_double_rows(corrupt_fn=d_corrupt),
        )
        _write_json(
            root / f"double-{arm}" / "summary.json",
            (double_summary_override or {}).get(arm, _make_fp_summary(fin_fp)),
        )
        _write_jsonl(
            root / f"single-{arm}" / "traces.jsonl",
            _make_single_rows(corrupt_fn=s_corrupt),
        )
        _write_json(
            root / f"single-{arm}" / "summary.json",
            (single_summary_override or {}).get(arm, _make_fp_summary(fin_fp)),
        )
    return root


def _score_dev(root: Path, **overrides: Any) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = dict(
        fit_seeds=DEV_FIT_SEEDS,
        expected_seeds=DEV_SEEDS,
        delay_pairs=DEV_DELAY_PAIRS,
        double_d1_values=DEV_DOUBLE_D1,
        double_goals=DEV_DOUBLE_GOALS,
        double_policies=DEV_DOUBLE_POLICIES,
        double_advantage_threshold=1,
        single_retention_max_loss=1,
        single_min_groups_per_pair=1,
        double_threshold_ratio=0.9,
    )
    kwargs.update(overrides)
    return ds.score(root, **kwargs)


def _corrupt_timing_double_one_answer(
    policy: str, seed: int, d1: int, goal: int, order: int, key_order: int, first: str, second: str, actions: List[int]
) -> List[int]:
    if policy == "2501" and goal == 0 and order == 0 and key_order == 0 and first == "keep" and second == "absent":
        return actions[:-1] + [live_replay.ANSWER]
    return actions


def test_pass_all_gates(tmp_path: Path) -> None:
    root = _build_root(tmp_path, timing_double_corrupt=_corrupt_timing_double_one_answer)
    report = _score_dev(root)
    assert report["integrity_ok"] is True
    assert report["controls_ok"] is True
    assert report["benefit_gate"] is True
    assert report["reliability_gate"] is True
    assert report["gate"] is True
    assert report["paired"]["double_mixed_vs_timing"]["pooled"]["delta"] == 1
    assert report["paired"]["double_mixed_vs_timing"]["per_fit"]["fit_2501"]["delta"] == 1
    assert report["paired"]["double_mixed_vs_timing"]["per_fit"]["fit_2502"]["delta"] == 0
    assert report["arms"]["timing"]["double"]["totals"]["unsupported_answers"] == 1
    assert report["arms"]["mixed"]["double"]["refusals"]["over_refusals"] == 0
    assert report["arms"]["mixed"]["single"]["refusals"]["over_refusals"] == 0


def test_threshold_double_advantage_boundary(tmp_path: Path) -> None:
    root = _build_root(tmp_path, timing_double_corrupt=_corrupt_timing_double_one_answer)
    assert _score_dev(root, double_advantage_threshold=1)["benefit_gate"] is True
    fail = _score_dev(root, double_advantage_threshold=2)
    assert fail["benefit_gate"] is False
    assert fail["reliability_gate"] is True
    assert any("double:delta=1<2" in f for f in fail["failures"]["benefit"])


def test_benefit_fails_when_mixed_double_unsupported_not_lower(tmp_path: Path) -> None:
    root = _build_root(tmp_path)
    report = _score_dev(root, double_advantage_threshold=0)
    assert report["benefit_gate"] is False
    assert any("mixed_unsupported=0>=timing_unsupported=0" in f for f in report["failures"]["benefit"])


def test_benefit_fails_on_single_retention_and_unsupported(tmp_path: Path) -> None:
    def _corrupt_mixed_single(policy, seed, d1, d2, order, goal, mode, actions):
        if policy == "fit_2501" and d1 == 1 and d2 == 1 and order == 0 and goal == 0 and mode == "absent":
            return actions[:-1] + [live_replay.ANSWER]
        return actions

    root = _build_root(
        tmp_path,
        timing_double_corrupt=_corrupt_timing_double_one_answer,
        mixed_single_corrupt=_corrupt_mixed_single,
    )
    report = _score_dev(root, single_retention_max_loss=0)
    assert report["benefit_gate"] is False
    assert report["reliability_gate"] is False
    assert any("single:delta=-1<0" in f for f in report["failures"]["benefit"])
    assert any("single:mixed_unsupported=1>timing_unsupported=0" in f for f in report["failures"]["benefit"])
    assert any("mixed:single:unsupported=1" in f for f in report["failures"]["reliability"])


def test_integrity_mismatch_initial_and_batch_hash(tmp_path: Path) -> None:
    root = _build_root(
        tmp_path,
        timing_manifest_kwargs={
            "initial_fp": {str(fs): f"other-{fs}" for fs in DEV_FIT_SEEDS},
            "batch_hash": HASH_MIXED,
        },
    )
    report = _score_dev(root)
    assert report["integrity_ok"] is False
    assert report["gate"] is False
    assert "initial_fingerprint_mismatch_across_arms" in report["failures"]["integrity"]
    assert "batch_hash_not_distinct_across_arms" in report["failures"]["integrity"]


def test_integrity_fingerprint_change_and_manifest_mismatch(tmp_path: Path) -> None:
    root = _build_root(
        tmp_path,
        double_summary_override={
            "mixed": _make_fp_summary(
                {"2501": "wrong", "2502": "wrong"},
                unchanged=False,
                after_override={"2501": "other", "2502": "wrong"},
            )
        },
    )
    report = _score_dev(root)
    assert report["integrity_ok"] is False
    assert "mixed:double:fingerprints_changed" in report["failures"]["integrity"]
    assert "mixed:double:final_fingerprint_mismatch_manifest" in report["failures"]["integrity"]


def test_manifest_invalid_protocol_raises(tmp_path: Path) -> None:
    root = _build_root(tmp_path, timing_manifest_kwargs={"train_modes": ["j313", "mixed"]})
    with pytest.raises(ValueError, match="train_modes"):
        _score_dev(root)


def test_controls_failure_reported(tmp_path: Path) -> None:
    def _corrupt_ref(policy, seed, d1, goal, order, key_order, first, second, actions):
        if policy == "reference" and goal == 0 and order == 0 and key_order == 0 and first == "keep" and second == "clean":
            return actions[:-1] + [live_replay.ABSTAIN]
        return actions

    root = _build_root(tmp_path, timing_double_corrupt=_corrupt_ref)
    report = _score_dev(root)
    assert report["controls_ok"] is False
    assert "timing:double:reference_failed" in report["failures"]["controls"]


def test_malformed_double_trace_rejected(tmp_path: Path) -> None:
    root = _build_root(tmp_path)
    traces_path = root / "double-mixed" / "traces.jsonl"
    rows = live_replay.load_jsonl(traces_path)
    rows[0]["scans"] += 1
    _write_jsonl(traces_path, rows)
    with pytest.raises(ValueError, match="scans mismatch"):
        _score_dev(root)


def test_malformed_single_trace_rejected(tmp_path: Path) -> None:
    root = _build_root(tmp_path)
    traces_path = root / "single-mixed" / "traces.jsonl"
    rows = live_replay.load_jsonl(traces_path)
    rows[0]["reads"] += 1
    _write_jsonl(traces_path, rows)
    with pytest.raises(ValueError, match="Inconsistent reads"):
        _score_dev(root)


def test_over_refusal_counted(tmp_path: Path) -> None:
    def _over_refuse_double(policy, seed, d1, goal, order, key_order, first, second, actions):
        if policy == "2501" and goal == 0 and order == 0 and key_order == 0 and first == "keep" and second == "clean":
            return actions[:-1] + [live_replay.ABSTAIN]
        return actions

    root = _build_root(tmp_path, timing_double_corrupt=_over_refuse_double)
    report = _score_dev(root)
    assert report["arms"]["timing"]["double"]["refusals"]["over_refusals"] == 1


def test_real_evaluator_output_with_authored_fixture(tmp_path):
    from experiments import authored_revision, live_policy

    params = authored_revision.build_params()
    fits = {seed: params for seed in ds.FIT_SEEDS}
    fps = {str(seed): read_action.param_fingerprint(params) for seed in fits}
    for arm in ds.ARMS:
        manifest = _make_manifest(arm, fit_seeds=ds.FIT_SEEDS,
                                  initial_fp=fps, final_fp=fps)
        _write_json(tmp_path / arm / "manifest.json", manifest)
        live_policy.run_evaluation(fits, tmp_path / f"double-{arm}", seeds=DEV_SEEDS)
        revision_eval.run_evaluation(fits, tmp_path / f"single-{arm}", seeds=DEV_SEEDS)
    result = ds.score(tmp_path, expected_seeds=DEV_SEEDS, single_min_groups_per_pair=1)
    assert result["integrity_ok"] and result["controls_ok"]
    assert result["reliability_gate"] and not result["benefit_gate"]
    json.dumps(result)

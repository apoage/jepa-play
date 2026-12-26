"""DEV tests for J285-preview-gaps (seed 1402, n=4, mocks only)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from experiments import branch_clock as j260
from experiments import branch_env as j257
from experiments import joint_route as j280
from experiments import preview_gaps as j285
from jepa_play import recurrent as j272


def test_default_extra_forks_unchanged() -> None:
    """Default BranchEnv keeps DEAD_EDGE and no _absences on non-root missing label 1."""
    by_delay = j285.build_quartet_twins(
        seed=j285.DEV_SEED,
        n_per_delay=j285.DEV_N,
        delays=(1,),
        order_seed=j285.ORDER_SEED,
    )
    pair = next(p for q in by_delay[1] for p in q.pairs if p.winning_side == 1)
    env = j257.BranchEnv(pair.missing, max_ops=pair.budget)
    env.reset()
    # Walk tag(-1) -> preview0(0) -> preview1(1) -> neutral(2) -> fork(3)
    for _ in range(4):
        _, out, _ = env.step(j257.INSPECT_0)
        assert out == j257.OUTCOME_MOVED
    _, out, _ = env.step(j257.INSPECT_1)
    assert out == j257.OUTCOME_DEAD_EDGE
    assert pair.missing.hidden_edge not in env._absences


def test_extra_forks_reports_missing_both_sides() -> None:
    """With extra_forks={fork_node}, both winning_side 0 and 1 return MISSING_EDGE."""
    by_delay = j285.build_quartet_twins(
        seed=j285.DEV_SEED,
        n_per_delay=j285.DEV_N,
        delays=(1, 2),
        order_seed=j285.ORDER_SEED,
    )
    for delay in (1, 2):
        fork_node = 2 + delay
        seen_sides = set()
        for q in by_delay[delay]:
            for pair in q.pairs:
                seen_sides.add(pair.winning_side)
                env = j257.BranchEnv(
                    pair.missing,
                    max_ops=pair.budget,
                    extra_forks=frozenset({fork_node}),
                )
                env.reset()
                for _ in range(3 + delay):
                    _, out, _ = env.step(j257.INSPECT_0)
                    assert out == j257.OUTCOME_MOVED
                action = j257.INSPECT_0 if pair.winning_side == 0 else j257.INSPECT_1
                _, out, _ = env.step(action)
                assert out == j257.OUTCOME_MISSING_EDGE
                assert pair.missing.hidden_edge in env._absences
        assert seen_sides == {0, 1}


def test_complete_cases_identical_to_default_env() -> None:
    """Complete preview cases produce identical traces with and without extra_forks."""
    by_delay = j285.build_quartet_twins(
        seed=j285.DEV_SEED,
        n_per_delay=j285.DEV_N,
        delays=(1, 2),
        order_seed=j285.ORDER_SEED,
    )
    policy = j280.TaggedPolicy()
    for delay in (1, 2):
        fork_node = 2 + delay
        for q in by_delay[delay]:
            for pair in q.pairs:
                r_default = j260.run_episode_view(
                    pair.complete,
                    policy,
                    view="restricted",
                    pair_id=pair.pair_id,
                    max_ops=pair.budget,
                )
                init_fn, step_fn = j285.make_policy_runner(policy)
                r_extra = j285.run_single_episode(
                    pair.complete,
                    budget=pair.budget,
                    fork_node=fork_node,
                    step_fn=step_fn,
                    init_state_fn=init_fn,
                )
                assert list(r_default.trace.actions) == r_extra["actions"]
                assert list(r_default.trace.outcomes) == r_extra["outcomes"]
                assert r_default.correct == r_extra["correct"]


def test_substitution_isolation() -> None:
    """substitute_missing_with_moved alters ONLY MISSING_EDGE and MOVED outcome slots."""
    packed = np.zeros(j260.PACK_DIM, dtype=np.float32)
    packed[0] = 0.5
    packed[32] = -0.25
    packed[64 + j257.INSPECT_1] = 1.0
    packed[70 + j257.OUTCOME_MISSING_EDGE] = 1.0
    packed[77] = 0.4
    out = j285.substitute_missing_with_moved(packed)
    assert out[70 + j257.OUTCOME_MISSING_EDGE] == 0.0
    assert out[70 + j257.OUTCOME_MOVED] == 1.0
    # All other entries byte-identical
    mask = np.ones(j260.PACK_DIM, dtype=bool)
    mask[70 + j257.OUTCOME_MISSING_EDGE] = False
    mask[70 + j257.OUTCOME_MOVED] = False
    assert np.array_equal(packed[mask], out[mask])
    # Original unmodified
    assert packed[70 + j257.OUTCOME_MISSING_EDGE] == 1.0


def test_failure_before_fork_detected() -> None:
    """Policy that abstains at step 0 records failure_before_fork=True."""
    by_delay = j285.build_quartet_twins(
        seed=j285.DEV_SEED,
        n_per_delay=1,
        delays=(1,),
        order_seed=j285.ORDER_SEED,
    )
    pair = by_delay[1][0].pairs[0]
    res = j285.run_single_episode(
        pair.missing,
        budget=pair.budget,
        fork_node=pair.fork_node,
        step_fn=lambda packed, state: (j257.ABSTAIN, state),
        init_state_fn=lambda: None,
    )
    assert not res["correct"]
    assert not res["arrived_at_fork"]
    assert res["failure_before_fork"]


def test_controls_and_mock_evaluation(tmp_path: Path) -> None:
    """Script perfect, blind 100/0, twin prefixes ok, and mock report writes cleanly."""
    mock_params = {fk: j272.init_params(seed=i) for i, fk in enumerate(j285.FIT_KEYS)}
    out_dir = tmp_path / "j285_dev"
    report = j285.run_evaluation(
        mock_params,
        output_dir=out_dir,
        seed=j285.DEV_SEED,
        n_per_delay=j285.DEV_N,
        delays=(1, 2),
        order_seed=j285.ORDER_SEED,
    )
    assert (out_dir / "report.json").is_file()
    assert (out_dir / "traces.jsonl.gz").is_file()
    loaded = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert loaded["experiment"] == "J285-preview-gaps"
    assert report["gates"]["script_ok"] is True
    assert report["gates"]["blind_ok"] is True
    assert report["gates"]["twin_prefix_ok"] is True
    for d in ("1", "2"):
        assert report["results"]["script"][d]["all_eight_rate"] == 1.0
        assert report["results"]["blind"][d]["complete_rate"] == 1.0
        assert report["results"]["blind"][d]["missing_rate"] == 0.0

    # Refuse overwrite
    with pytest.raises(FileExistsError):
        j285.run_evaluation(
            mock_params,
            output_dir=out_dir,
            seed=j285.DEV_SEED,
            n_per_delay=1,
            delays=(1,),
        )


def test_evaluate_gates_thresholds_and_grouping() -> None:
    """evaluate_gates enforces 0.90 all-eight and per-side paired thresholds."""
    perfect = {
        "complete_rate": 1.0,
        "missing_rate": 1.0,
        "paired_rate": 1.0,
        "all_eight_rate": 1.0,
        "twin_prefix_all_ok": True,
        "by_side": {"side_0": {"paired_rate": 1.0}, "side_1": {"paired_rate": 1.0}},
    }
    blind = {
        "complete_rate": 1.0,
        "missing_rate": 0.0,
        "paired_rate": 0.0,
        "all_eight_rate": 0.0,
        "twin_prefix_all_ok": True,
        "by_side": {"side_0": {"paired_rate": 0.0}, "side_1": {"paired_rate": 0.0}},
    }
    res_pass = {
        "script": {"1": perfect},
        "blind": {"1": blind},
        "aligned_s2501": {"1": perfect},
    }
    assert j285.evaluate_gates(res_pass, fit_keys=("aligned_s2501",), delays=(1,))["status"] == "pass"

    low_side = dict(perfect, by_side={"side_0": {"paired_rate": 0.89}, "side_1": {"paired_rate": 1.0}})
    res_fail = {
        "script": {"1": perfect},
        "blind": {"1": blind},
        "aligned_s2501": {"1": low_side},
    }
    assert j285.evaluate_gates(res_fail, fit_keys=("aligned_s2501",), delays=(1,))["status"] == "fail"


def test_control_traces_retained(tmp_path):
    import gzip
    import json
    from jepa_play import recurrent
    out = tmp_path / "run"
    j285.run_evaluation({"dev": recurrent.init_params(seed=0)}, output_dir=out,
                        seed=1402, order_seed=1402, n_per_delay=4,
                        delays=(1,), fit_keys=("dev",))
    with gzip.open(out / "substitution.jsonl.gz") as f:
        rows = [json.loads(line) for line in f]
    assert len({r["pair_id"] for r in rows}) == len(rows) == 16
    for r in rows:
        rec = r["missing"]
        assert not rec["is_complete"]
        assert len(rec["packed_hashes"]) == len(rec["actions"]) == rec["ops_used"]

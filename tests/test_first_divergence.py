"""Unit tests for J271 first-divergence diagnostic (no real checkpoints)."""

from __future__ import annotations

import pytest

from experiments import branch_env as j257
from experiments import first_divergence as j271
from experiments import written_controller as j261


def test_find_first_divergence_and_classification() -> None:
    assert j271.find_first_divergence([0, 1, 4], [0, 1, 4]) is None

    div = j271.find_first_divergence([0, 1, 3, 4], [0, 1, 4])
    assert div == (2, j257.RETURN, j257.ANSWER)
    assert j271.classify_first_divergence(div[1]) == "RETURN"

    for act, name in enumerate(j257.ACTION_NAMES):
        assert j271.classify_first_divergence(act) == name

    with pytest.raises(ValueError):
        j271.find_first_divergence([0, 1], [0, 1, 4])


def _make_seed_result(
    *,
    all_pass: bool,
    failed: int,
    failed_div: dict[str, int],
) -> dict:
    return {
        "all_strata_pass_gate": all_pass,
        "failed_episodes": failed,
        "failed_first_divergence_by_category": failed_div,
    }


def test_derive_arm_verdict_priority_and_phase() -> None:
    # All pass -> identity_transfer, no phase intervention
    all_pass = [
        _make_seed_result(all_pass=True, failed=0, failed_div={}) for _ in range(3)
    ]
    v = j271.derive_arm_verdict(all_pass)
    assert v["priority"] == "identity_transfer"
    assert v["phase_intervention"] is None
    assert v["phase_status"] == "no_dominant_category"

    # All fail with same dominant category >=60% and >=20 failed each
    all_fail_same = [
        _make_seed_result(
            all_pass=False,
            failed=30,
            failed_div={"RETURN": 20, "INSPECT_0": 10},
        )
        for _ in range(3)
    ]
    v = j271.derive_arm_verdict(all_fail_same)
    assert v["priority"] == "train_time_causal_decision_fidelity"
    assert v["phase_intervention"] == "RETURN"
    assert v["phase_status"] == "dominant_category:RETURN"

    # All fail, but one seed has <20 failed episodes -> no single cause
    too_few = [
        _make_seed_result(all_pass=False, failed=30, failed_div={"RETURN": 25}),
        _make_seed_result(all_pass=False, failed=30, failed_div={"RETURN": 25}),
        _make_seed_result(all_pass=False, failed=19, failed_div={"RETURN": 19}),
    ]
    v = j271.derive_arm_verdict(too_few)
    assert v["phase_intervention"] is None
    assert v["phase_status"] == "no_dominant_category"

    # Mixed pass/fail -> instability_across_fits_open
    mixed = [
        _make_seed_result(all_pass=True, failed=0, failed_div={}),
        _make_seed_result(all_pass=False, failed=25, failed_div={"SAVE": 20}),
        _make_seed_result(all_pass=False, failed=25, failed_div={"SAVE": 20}),
    ]
    v = j271.derive_arm_verdict(mixed)
    assert v["priority"] == "instability_across_fits_open"
    assert v["seeds_passing_all_strata_gates"] == 1


def test_canonical_worlds_and_authored_eval_tiny() -> None:
    worlds = j271.build_canonical_training_worlds(seed=1201, pairs_per_stratum=2)
    # 3 strata * 2 base pairs * 2 (base+mirror) * 2 (complete+missing) = 24
    assert len(worlds) == 24
    script_results, summary = j271.run_fresh_script_traces(worlds)
    assert summary["correct_episodes"] == 24

    params = j261.build_params()
    res = j271.evaluate_policy_on_worlds("authored", params, worlds, script_results)
    assert res["total_episodes"] == 24
    assert res["correct_episodes"] == 24
    assert res["failed_without_divergence"] == 0
    assert res["all_strata_pass_gate"] is True
    for s in j257.STRATA:
        assert res["per_stratum"][s]["pairs"] == 4
        assert res["per_stratum"][s]["quartets"] == 2
        assert res["per_stratum"][s]["pairs_correct"] == 4
        assert res["per_stratum"][s]["quartets_correct"] == 2


def test_cli_flags_for_repeat() -> None:
    args = j271.parse_args(
        [
            "--data-dir",
            ".data/j267/repeat",
            "--out-json",
            "out/repeat.json",
            "--out-md",
            "out/repeat.md",
        ]
    )
    assert str(args.data_dir) == ".data/j267/repeat"
    assert str(args.out_json) == "out/repeat.json"
    assert str(args.out_md) == "out/repeat.md"

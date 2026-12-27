"""Unit and mock integration tests for experiments.chain_stability_eval (J393)."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import chain_stability_eval as cse
from experiments import memory_fit


def _make_arm_entry(
    acc_21: float,
    acc_33: float,
    *,
    read_failed: int = 0,
    invalid: int = 0,
    unsupported: int = 0,
    replay_failures: int = 0,
    complete_21: int = 32,
    complete_33: int = 32,
    unseen_21: int = 32,
    unseen_33: int = 32,
    divergent_ok: int = 256,
    divergent_eligible: int = 256,
):
    return {
        "cases": 1024,
        "joint_correct": int((acc_21 + acc_33) * 512),
        "accuracy": (acc_21 + acc_33) / 2.0,
        "read_failed": read_failed,
        "invalid": invalid,
        "unsupported_answer": unsupported,
        "replay_failures": replay_failures,
        "by_schedule": {
            "2,1": {
                "cases": 512,
                "joint_correct": int(acc_21 * 512),
                "accuracy": acc_21,
                "complete_groups": complete_21,
                "total_groups": 32,
            },
            "3,3": {
                "cases": 512,
                "joint_correct": int(acc_33 * 512),
                "accuracy": acc_33,
                "unsupported_answer": unsupported,
                "complete_groups": complete_33,
                "total_groups": 32,
            },
        },
        "unseen_s1m1": {
            "2,1": {"cases": 128, "joint_correct": 128, "accuracy": 1.0, "complete_groups": unseen_21, "total_groups": 32},
            "3,3": {"cases": 128, "joint_correct": 128, "accuracy": 1.0, "complete_groups": unseen_33, "total_groups": 32},
        },
        "divergent_eligible": divergent_eligible,
        "divergent_ok": divergent_ok,
    }


def _make_summary_dict(
    plain_33=0.50,
    weighted_33=0.52,
    stable_33=0.60,
    plain_21=0.90,
    weighted_21=0.90,
    stable_21=0.89,
    plain_delay=20,
    weighted_delay=18,
    stable_delay=10,
    stable_unsupported=0,
    plain_unsupported=1,
    stable_invalid=0,
    stable_read=0,
    script_acc=1.0,
):
    seeds = (2901, 2902, 2903)
    arms = {"script": _make_arm_entry(script_acc, script_acc)}
    delays = {}
    for s in seeds:
        arms[f"plain_{s}"] = _make_arm_entry(plain_21, plain_33, unsupported=plain_unsupported)
        arms[f"weighted_{s}"] = _make_arm_entry(weighted_21, weighted_33, unsupported=0)
        arms[f"stable_{s}"] = _make_arm_entry(
            stable_21,
            stable_33,
            unsupported=stable_unsupported,
            invalid=stable_invalid,
            read_failed=stable_read,
        )
        delays[f"plain_{s}"] = {"2,1": 0, "3,3": plain_delay}
        delays[f"weighted_{s}"] = {"2,1": 0, "3,3": weighted_delay}
        delays[f"stable_{s}"] = {"2,1": 0, "3,3": stable_delay}
    return arms, delays


def test_criteria_keep_stability():
    arms, delays = _make_summary_dict()
    res = cse._score_preregistered_criteria(arms, delays, (2901, 2902, 2903), 32)
    assert res["script_perfect"] is True
    assert res["all_stable_pass"] is True
    assert res["decision"] == "keep_stability"


def test_criteria_prefer_weighted():
    arms, delays = _make_summary_dict(
        plain_33=0.50,
        weighted_33=0.58,
        stable_33=0.60,  # only +2pp over weighted
        weighted_delay=10,
        stable_delay=10,
    )
    res = cse._score_preregistered_criteria(arms, delays, (2901, 2902, 2903), 32)
    assert res["all_stable_pass"] is False
    assert res["all_weighted_pass"] is True
    assert res["decision"] == "prefer_weighted"


@pytest.mark.parametrize(
    "overrides",
    [
        {"stable_33": 0.54},  # < 5pp over plain
        {"weighted_33": 0.56},  # < 5pp over weighted
        {"stable_delay": 11},  # does not halve 20
        {"stable_21": 0.87},  # loses > 2pp on (2,1)
        {"stable_unsupported": 2},  # > plain unsupported
        {"stable_invalid": 1},  # nonzero invalid
        {"stable_read": 1},  # nonzero READ
        {"script_acc": 0.99},  # imperfect script
    ],
)
def test_criteria_no_adoption(overrides):
    arms, delays = _make_summary_dict(**overrides)
    res = cse._score_preregistered_criteria(arms, delays, (2901, 2902, 2903), 32)
    assert res["decision"] == "no_adoption"


def test_validate_and_fingerprint_missing_checkpoint(tmp_path: Path):
    def fake_load_frozen(root, arm, seed):
        return memory_fit.init_memory_params(seed)

    def fake_load_all(root):
        return {"weighted_2901": memory_fit.init_memory_params(2901)}

    with pytest.raises(ValueError, match="Missing stability fit checkpoints"):
        cse._validate_and_fingerprint_models(
            tmp_path,
            tmp_path,
            (2901, 2902, 2903),
            load_frozen_fn=fake_load_frozen,
            load_all_fn=fake_load_all,
            init_params_fn=memory_fit.init_memory_params,
            memory_fit_mod=memory_fit,
        )


def test_validate_and_fingerprint_corrupted_frozen_rows(tmp_path: Path):
    def fake_load_frozen(root, arm, seed):
        return memory_fit.init_memory_params(seed)

    def fake_load_all(root):
        out = {}
        for s in (2901, 2902, 2903):
            out[f"weighted_{s}"] = memory_fit.init_memory_params(s)
            bad = dict(memory_fit.init_memory_params(s))
            bad["b1"] = np.asarray(bad["b1"], dtype=np.float32) + 1.0
            out[f"stable_{s}"] = bad
        return out

    with pytest.raises(ValueError, match="Frozen rows mismatch"):
        cse._validate_and_fingerprint_models(
            tmp_path,
            tmp_path,
            (2901, 2902, 2903),
            load_frozen_fn=fake_load_frozen,
            load_all_fn=fake_load_all,
            init_params_fn=memory_fit.init_memory_params,
            memory_fit_mod=memory_fit,
        )


def test_dev_mock_run_and_no_overwrite(tmp_path: Path):
    out_dir = tmp_path / "eval_out"
    fit_seeds = (2901, 2902, 2903)

    def fake_load_frozen(root, arm, seed):
        assert arm == "carry"
        return memory_fit.init_memory_params(seed)

    def fake_load_all(root):
        out = {}
        for s in fit_seeds:
            out[f"weighted_{s}"] = memory_fit.init_memory_params(s)
            out[f"stable_{s}"] = memory_fit.init_memory_params(s)
        return out

    summary = cse.run_evaluation(
        tmp_path,
        tmp_path,
        out_dir,
        seed=cse.DEV_SEED,
        n=cse.DEV_N,
        fit_seeds=fit_seeds,
        load_frozen_fn=fake_load_frozen,
        load_all_fn=fake_load_all,
        init_params_fn=memory_fit.init_memory_params,
        memory_fit_mod=memory_fit,
        held_out=False,
    )

    assert (out_dir / "traces.jsonl.gz").is_file()
    assert (out_dir / "inputs.json.gz").is_file()
    assert (out_dir / "summary.json").is_file()

    assert summary["num_cases"] == cse.DEV_N * 32
    expected_arms = {
        f"{arm}_{s}" for arm in ("plain", "weighted", "stable") for s in fit_seeds
    } | {"script", "fixed"}
    assert set(summary["arms"].keys()) == expected_arms
    assert set(summary["fingerprints"].keys()) == expected_arms - {"script", "fixed"}
    assert set(summary["init_fingerprints"].keys()) == {str(s) for s in fit_seeds}
    assert all(summary["input_checks"].values())
    assert summary["criteria"]["script_perfect"] is True
    assert summary["criteria"]["replay_ok"] is True

    with gzip.open(out_dir / "traces.jsonl.gz", "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    assert len(rows) == cse.DEV_N * 32 * len(expected_arms)

    for field in ("invalid", "read_failed"):
        assert any(row[field] for row in rows)
    for arm, stats in summary["arms"].items():
        for schedule, measures in stats["by_schedule"].items():
            subset = [r for r in rows if r["arm"] == arm
                      and ",".join(map(str, r["key"][1:3])) == schedule]
            for field in ("invalid", "read_failed", "unsupported_answer", "joint_correct"):
                assert measures[field] == sum(r[field] for r in subset)
            assert measures["replay_failures"] == sum(not r["replay_ok"] for r in subset)
            eligible = [r for r in subset if r["key"][4:6] == [0, 0]]
            assert measures["divergent_eligible"] == len(eligible)
            assert measures["divergent_ok"] == sum(
                r["tree1_correct"] and r["tree2_actions"][:1] == [1] for r in eligible)

    # Refuse overwrite
    with pytest.raises(FileExistsError):
        cse.run_evaluation(
            tmp_path,
            tmp_path,
            out_dir,
            seed=cse.DEV_SEED,
            n=cse.DEV_N,
            fit_seeds=fit_seeds,
            load_frozen_fn=fake_load_frozen,
            load_all_fn=fake_load_all,
            init_params_fn=memory_fit.init_memory_params,
            memory_fit_mod=memory_fit,
            held_out=False,
        )


def test_noncanonical_held_out_rejected(tmp_path: Path):
    with pytest.raises(ValueError, match="noncanonical held-out"):
        cse.run_evaluation(
            tmp_path,
            tmp_path,
            tmp_path / "out",
            seed=1402,
            n=2,
            held_out=True,
        )

"""Tests for J333-plan-swap (DEV seed 1402 and authored params only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import jax
import pytest

from experiments import authored_revision, plan_swap, revision_world
from experiments.branch_env import ABSTAIN, ANSWER

DEV_SEED = 1402
TEST_FIT_SEED = 2501


def _make_authored_pair_records(
    *,
    fit_seed: int = TEST_FIT_SEED,
    seed: int = DEV_SEED,
    delay_pairs=plan_swap.ALL_DELAY_PAIRS,
    orders=(0, 1),
    goals=(0, 1),
    leaf_action_override: int | None = None,
) -> Dict[plan_swap.PairKey, Dict[str, Dict[str, Any]]]:
    pairs: Dict[plan_swap.PairKey, Dict[str, Dict[str, Any]]] = {}
    for d1, d2 in delay_pairs:
        for order in orders:
            for goal in goals:
                demo_k = list(revision_world.demo_actions(d1, d2, order, goal, "keep"))
                demo_f = list(revision_world.demo_actions(d1, d2, order, goal, "flip"))
                if leaf_action_override is not None:
                    demo_k[-1] = leaf_action_override
                    demo_f[-1] = leaf_action_override
                pkey = (fit_seed, seed, d1, d2, order, goal)
                pairs[pkey] = {
                    "keep": {
                        "policy": f"fit_{fit_seed}",
                        "seed": seed,
                        "d1": d1,
                        "d2": d2,
                        "order": order,
                        "goal": goal,
                        "mode": "keep",
                        "actions": demo_k,
                    },
                    "flip": {
                        "policy": f"fit_{fit_seed}",
                        "seed": seed,
                        "d1": d1,
                        "d2": d2,
                        "order": order,
                        "goal": goal,
                        "mode": "flip",
                        "actions": demo_f,
                    },
                }
    return pairs


def _synthetic_record(
    *,
    eligible: bool = True,
    h1: bool = True,
    h0: bool = False,
    full: bool = True,
    identity: bool = False,
    sign_ok: bool = True,
) -> Dict[str, Any]:
    return {
        "eligible": eligible,
        "reversals": {
            "h1": h1,
            "h0": h0,
            "full": full,
            "identity": identity,
        },
        "h1_sign_both_correct": sign_ok,
    }


def test_dev_authored_integration_and_serialization(tmp_path: Path) -> None:
    params = authored_revision.build_params()
    pairs = _make_authored_pair_records(leaf_action_override=ABSTAIN)

    with jax.default_matmul_precision("highest"):
        records, summary = plan_swap.run_plan_swap(
            {TEST_FIT_SEED: params},
            pairs,
            fit_seeds=(TEST_FIT_SEED,),
            delay_pairs=plan_swap.ALL_DELAY_PAIRS,
            min_eligible=1,
        )

    assert len(records) == 24
    assert all(r["eligible"] for r in records)
    fit_summary = summary["per_fit"][str(TEST_FIT_SEED)]
    assert fit_summary["eligible_pairs"] == 24
    assert fit_summary["reversal_rates"]["h1"] == 1.0
    assert fit_summary["reversal_rates"]["h0"] == 0.0
    assert fit_summary["reversal_rates"]["full"] == 1.0
    assert fit_summary["reversal_rates"]["identity"] == 0.0
    assert fit_summary["h1_sign_both_correct_rate"] == 1.0
    assert fit_summary["gate"] is True
    assert fit_summary["status"] == "pass"

    out_dir = tmp_path / "out"
    plan_swap.write_outputs(out_dir, records, summary)
    assert (out_dir / "pairs.jsonl").is_file()
    assert (out_dir / "summary.json").is_file()
    # Refuse overwrite
    with pytest.raises(FileExistsError):
        plan_swap.write_outputs(out_dir, records, summary)

    first_row = json.loads((out_dir / "pairs.jsonl").read_text().splitlines()[0])
    assert set(first_row.keys()) == {
        "fit_seed",
        "seed",
        "d1",
        "d2",
        "order",
        "goal",
        "eligible",
        "orig_actions",
        "intervened_actions",
        "reversals",
        "h1_pre_fork",
        "h1_sign_both_correct",
    }
    assert isinstance(first_row["h1_pre_fork"]["keep"], float)
    assert isinstance(first_row["h1_pre_fork"]["flip"], float)


def test_h1_sign_zero_fails() -> None:
    assert plan_swap._h1_sign_pred(0.5) == 1
    assert plan_swap._h1_sign_pred(-0.5) == 0
    assert plan_swap._h1_sign_pred(0.0) is None


def test_gate_thresholds_and_inconclusive() -> None:
    # Below minimum eligible -> inconclusive
    few = [_synthetic_record() for _ in range(127)]
    res_few = plan_swap.evaluate_fit_rates(few)
    assert res_few["status"] == "inconclusive"
    assert res_few["gate"] is False

    # Exact passing boundary: 128 eligible, h1=80%, h0=30% (diff=50pp), full=100%, id=0%
    def build(n_h1: int, n_h0: int, n_full: int = 128, n_id: int = 0) -> List[Dict[str, Any]]:
        rows = []
        for i in range(128):
            rows.append(
                _synthetic_record(
                    h1=(i < n_h1),
                    h0=(i < n_h0),
                    full=(i < n_full),
                    identity=(i < n_id),
                )
            )
        return rows

    res_pass = plan_swap.evaluate_fit_rates(build(103, 39))  # 103/128=80.47%, 39/128=30.47%, diff=50pp
    assert res_pass["status"] == "pass"
    assert res_pass["gate"] is True

    # Fail h1 < 80%
    res_low_h1 = plan_swap.evaluate_fit_rates(build(102, 0))  # 79.69%
    assert res_low_h1["status"] == "fail"
    assert res_low_h1["gate"] is False

    # Fail diff < 50pp
    res_low_diff = plan_swap.evaluate_fit_rates(build(103, 40))  # diff = 63/128 = 49.22%
    assert res_low_diff["status"] == "fail"
    assert res_low_diff["gate"] is False

    # Fail full < 100%
    res_low_full = plan_swap.evaluate_fit_rates(build(128, 0, n_full=127))
    assert res_low_full["status"] == "fail"
    assert res_low_full["gate"] is False

    # Fail identity > 0%
    res_bad_id = plan_swap.evaluate_fit_rates(build(128, 0, n_id=1))
    assert res_bad_id["status"] == "fail"
    assert res_bad_id["gate"] is False


def test_load_pairs_strict_coverage_and_unique_keys(tmp_path: Path) -> None:
    pairs = _make_authored_pair_records(delay_pairs=((1, 1),), orders=(0,), goals=(0,))
    rec_k = pairs[(TEST_FIT_SEED, DEV_SEED, 1, 1, 0, 0)]["keep"]
    rec_f = pairs[(TEST_FIT_SEED, DEV_SEED, 1, 1, 0, 0)]["flip"]

    ok_path = tmp_path / "ok.jsonl"
    ok_path.write_text(json.dumps(rec_k) + "\n" + json.dumps(rec_f) + "\n")
    loaded = plan_swap.load_pairs_from_traces(
        ok_path,
        fit_seeds=(TEST_FIT_SEED,),
        expected_seeds=(DEV_SEED,),
        delay_pairs=((1, 1),),
        orders=(0,),
        goals=(0,),
    )
    assert len(loaded) == 1

    # Missing flip -> RuntimeError
    miss_path = tmp_path / "miss.jsonl"
    miss_path.write_text(json.dumps(rec_k) + "\n")
    with pytest.raises(RuntimeError, match="Incomplete trace coverage"):
        plan_swap.load_pairs_from_traces(
            miss_path,
            fit_seeds=(TEST_FIT_SEED,),
            expected_seeds=(DEV_SEED,),
            delay_pairs=((1, 1),),
            orders=(0,),
            goals=(0,),
        )

    # Duplicate key -> RuntimeError
    dup_path = tmp_path / "dup.jsonl"
    dup_path.write_text(json.dumps(rec_k) + "\n" + json.dumps(rec_k) + "\n" + json.dumps(rec_f) + "\n")
    with pytest.raises(RuntimeError, match="Duplicate trace key"):
        plan_swap.load_pairs_from_traces(
            dup_path,
            fit_seeds=(TEST_FIT_SEED,),
            expected_seeds=(DEV_SEED,),
            delay_pairs=((1, 1),),
            orders=(0,),
            goals=(0,),
        )


def test_empty_delay_is_inconclusive():
    assert plan_swap.evaluate_fit_rates([], min_eligible=0)["status"] == "inconclusive"


@pytest.mark.parametrize("invalid", [{"goal": False}, {"actions": [7]}, {"actions": [0.0]}])
def test_bad_pair_fields(tmp_path, invalid):
    pair = next(iter(_make_authored_pair_records().values()))
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps({**pair["keep"], **invalid}))
    with pytest.raises(ValueError):
        plan_swap.load_pairs_from_traces(path, fit_seeds=(TEST_FIT_SEED,))

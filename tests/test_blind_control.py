"""Unit tests for J263-blind-control (uses DEV/synthetic fixtures only)."""

from __future__ import annotations

import json
from pathlib import Path

from experiments import blind_control as j263
from experiments import branch_clock as j260
from experiments import branch_env as j257


def test_freeze_models_matches_j261_hash():
    frozen = j263.freeze_models()
    assert frozen["param_count"] == 15694
    assert (
        frozen["hashes"]["authored"]
        == "e2a692c6aa1ada666bf05577adb90d1e08c15e36a88f22431e6b27bfc1336bb4"
    )
    assert frozen["nonzero_counts"]["authored"] == 287
    assert frozen["hashes"]["glorot"] != frozen["hashes"]["orthogonal"]


def test_dev_fixture_authored_and_ablations_and_replay():
    dev = j257.generate_dev_pairs(seed=j257.DEV_SEED, pairs_per_stratum=2)
    frozen = j263.freeze_models()
    params = frozen["params"]["authored"]

    for stratum in j257.STRATA:
        quartets = [(p, j260.mirror_pair(p)) for p in dev[stratum]]
        for base, mir in quartets:
            for world in (base.complete, base.missing, mir.complete, mir.missing):
                rec = j263.run_neural_episode(world, params, base.pair_id)
                j263.replay_verify_actions(world, rec)
                j263.replay_verify_neural(world, params, rec)
                assert rec.correct is True
                assert rec.forward_calls == rec.ops_used

                srec = j263.run_scripted_episode(world, "scripted", base.pair_id)
                j263.replay_verify_actions(world, srec)
                assert srec.correct is True

        # Reset-every-step should fail return_challenge quartets
        if stratum == "return_challenge":
            summary = j263._evaluate_policy_on_quartets(
                "authored_reset_every_step", quartets, frozen
            )
            assert summary["pair_acc"] <= 0.5
            assert summary["quartet_acc"] == 0.0


def test_saved_result_replay_if_present():
    out_json = Path("notes/results/blind-control.json")
    if not out_json.exists():
        return
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["experiment"] == "J263-blind-control"
    assert data["metadata"]["pilot_seeds"] == [1101, 1102, 1103]
    assert data["criteria"]["verdict"] in ("PASS", "FAIL", "INCONCLUSIVE")
    assert data["criteria"] == j263.evaluate_criteria(data["results"])
    assert set(data["results"]) == {"1101", "1102", "1103"}
    for seed in data["results"].values():
        assert set(seed) == set(j257.STRATA)
        for group in seed.values():
            assert set(group) == set(j263.ALL_POLICIES)
            for name, stats in group.items():
                assert stats["n_quartets"] == 128
                assert stats["n_pairs"] == 256
                assert stats["n_episodes"] == 512
                calls = stats["mean_ops"] * 512 if name in j263.NEURAL_POLICIES else 0
                assert calls == stats["forward_calls_total"]

    results = data["results"]
    results["1102"]["direct"]["authored"]["quartet_acc"] = 0.899
    assert j263.evaluate_criteria(results)["verdict"] == "FAIL"
    results["1103"]["deep"]["scripted"]["pair_acc"] = 0.999
    assert j263.evaluate_criteria(results)["verdict"] == "INCONCLUSIVE"

"""Pure unit tests for J273 comparison_features (no optimizer updates, no real runs)."""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import blind_control as j263
from experiments import branch_env as j257
from experiments import comparison_features as j273
from experiments import goal_twins as j266
from experiments import learned_choice as j267
from experiments import written_controller as j261
from jepa_play import recurrent as j272


def test_init_arm_params_and_counts() -> None:
    seed = 999
    ord_p = j273.init_arm_params(seed, "ordinary")
    aln_p = j273.init_arm_params(seed, "aligned")
    scr_p = j273.init_arm_params(seed, "scrambled")

    for arm, p in (("ordinary", ord_p), ("aligned", aln_p), ("scrambled", scr_p)):
        j272.validate_params(p)
        counts = j273.arm_param_counts(arm)
        assert counts["deployed_params"] == 15694
        if arm == "ordinary":
            assert counts["fixed_params"] == 0
            assert counts["trainable_params"] == 15694
        else:
            assert counts["fixed_params"] == 64 * 111
            assert counts["trainable_params"] == 15694 - 64 * 111

    # Remaining parameters and h0 are identical across all three arms
    for key in sorted(ord_p.keys()):
        if key not in ("w1", "b1"):
            np.testing.assert_array_equal(np.asarray(ord_p[key]), np.asarray(aln_p[key]))
            np.testing.assert_array_equal(np.asarray(ord_p[key]), np.asarray(scr_p[key]))
    np.testing.assert_array_equal(
        np.asarray(ord_p["w1"][64:, :]), np.asarray(aln_p["w1"][64:, :])
    )
    np.testing.assert_array_equal(
        np.asarray(ord_p["w1"][64:, :]), np.asarray(scr_p["w1"][64:, :])
    )
    np.testing.assert_array_equal(
        np.asarray(ord_p["b1"][64:]), np.asarray(aln_p["b1"][64:])
    )
    np.testing.assert_array_equal(
        np.asarray(ord_p["b1"][64:]), np.asarray(scr_p["b1"][64:])
    )

    # First 64 biases are zero in constructed arms
    np.testing.assert_array_equal(np.asarray(aln_p["b1"][:64]), np.zeros(64, dtype=np.float32))
    np.testing.assert_array_equal(np.asarray(scr_p["b1"][:64]), np.zeros(64, dtype=np.float32))

    # Aligned matches J261 first 64 rows exactly
    authored = j261.build_params()
    np.testing.assert_array_equal(
        np.asarray(aln_p["w1"][:64, :]), np.asarray(authored["w1"][:64, :])
    )

    # Scrambled compares c[i] - g[(i+1)%32]
    for i in range(32):
        g_idx = (i + 1) % 32
        assert float(scr_p["w1"][i, i]) == 1.0
        assert float(scr_p["w1"][i, 32 + g_idx]) == -1.0
        assert float(scr_p["w1"][32 + i, i]) == -1.0
        assert float(scr_p["w1"][32 + i, 32 + g_idx]) == 1.0
        assert float(np.sum(np.abs(np.asarray(scr_p["w1"][i, :])))) == 2.0
        assert float(np.sum(np.abs(np.asarray(scr_p["w1"][32 + i, :])))) == 2.0


def test_gradient_mask_and_byte_equality() -> None:
    p = j273.init_arm_params(7, "aligned")
    obs = jnp.zeros((2, 4, j272.OBS_DIM), dtype=jnp.float32)
    act = jnp.zeros((2, 4), dtype=jnp.int32)
    val = jnp.ones((2, 4), dtype=bool)

    def _loss(params):
        loss, _ = j273.compute_imitation_ce_loss(params, obs, act, val)
        return loss

    raw_grads = jax.grad(_loss)(p)

    # Aligned & scrambled zero w1[:64] and b1[:64] only
    for arm in ("aligned", "scrambled"):
        masked = j273.mask_grads_for_arm(raw_grads, arm)
        assert float(jnp.max(jnp.abs(masked["w1"][:64, :]))) == 0.0
        assert float(jnp.max(jnp.abs(masked["b1"][:64]))) == 0.0
        np.testing.assert_array_equal(
            np.asarray(masked["w1"][64:, :]), np.asarray(raw_grads["w1"][64:, :])
        )
        np.testing.assert_array_equal(
            np.asarray(masked["b1"][64:]), np.asarray(raw_grads["b1"][64:])
        )
        np.testing.assert_array_equal(
            np.asarray(masked["wa"]), np.asarray(raw_grads["wa"])
        )

    # Ordinary leaves all grads untouched
    ord_grads = j273.mask_grads_for_arm(raw_grads, "ordinary")
    np.testing.assert_array_equal(
        np.asarray(ord_grads["w1"]), np.asarray(raw_grads["w1"])
    )

    # Byte equality helper
    assert j273.verify_frozen_rows_byte_equal(p, p, "aligned")
    p_mod = dict(p)
    p_mod["w1"] = p["w1"].at[0, 0].set(0.999)
    assert not j273.verify_frozen_rows_byte_equal(p, p_mod, "aligned")
    assert j273.verify_frozen_rows_byte_equal(p, p_mod, "ordinary")


def test_load_verified_checkpoints_refuses_missing_and_unfrozen(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        j273.load_verified_checkpoints(tmp_path, fit_seeds=(1801,))

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({"frozen": False, "checkpoints": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="frozen"):
        j273.load_verified_checkpoints(tmp_path, fit_seeds=(1801,))

    # Frozen but missing checkpoint entry
    manifest_path.write_text(json.dumps({"frozen": True, "checkpoints": {}}), encoding="utf-8")
    with pytest.raises(KeyError, match="authored"):
        j273.load_verified_checkpoints(tmp_path, fit_seeds=(1801,))

    # Valid entry pointing to missing file
    p = j261.build_params()
    manifest_path.write_text(
        json.dumps(
            {
                "frozen": True,
                "checkpoints": {
                    "authored": {
                        "path": "checkpoints/authored.npz",
                        "fingerprint": j272.param_fingerprint(p),
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError):
        j273.load_verified_checkpoints(tmp_path, fit_seeds=(1801,))


def _make_gate_input(pair_rate: float, quartet_rate: float, both_rate: float):
    train_strata = {s: {"pair_rate": pair_rate, "quartet_rate": quartet_rate} for s in j257.STRATA}
    fresh_strata = {s: {"pair_acc": pair_rate, "quartet_acc": quartet_rate} for s in j257.STRATA}
    transfer = {
        "pair_acc": pair_rate,
        "quartet_acc": quartet_rate,
        "both_complete_correct_rate": both_rate,
    }
    return train_strata, fresh_strata, transfer


def test_gates_and_decision_rule() -> None:
    train_hi, fresh_hi, tr_hi = _make_gate_input(0.95, 0.95, 0.95)
    _train_lo, _fresh_lo, tr_lo = _make_gate_input(0.50, 0.50, 0.50)

    g_pass = j273.evaluate_policy_gates(
        train_strata=train_hi,
        fresh_strata=fresh_hi,
        fresh_transfer=tr_hi,
        fresh_return_reset_pair_rate=0.50,
        fixed_0_fresh_return_pair_rate=0.50,
        fixed_1_fresh_return_pair_rate=0.50,
        fixed_0_transfer_pair_rate=0.50,
        fixed_1_transfer_pair_rate=0.50,
    )
    assert g_pass["passed"] is True

    g_fail_reset = j273.evaluate_policy_gates(
        train_strata=train_hi,
        fresh_strata=fresh_hi,
        fresh_transfer=tr_hi,
        fresh_return_reset_pair_rate=0.90,
        fixed_0_fresh_return_pair_rate=0.50,
        fixed_1_fresh_return_pair_rate=0.50,
        fixed_0_transfer_pair_rate=0.50,
        fixed_1_transfer_pair_rate=0.50,
    )
    assert g_fail_reset["passed"] is False
    assert g_fail_reset["reset_drop_ok"] is False

    # Prefer ordinary when ordinary passes
    block_ord_pass = {
        "fit_seed": 1801,
        "arms": {
            "ordinary": {"gates": {"passed": True, "train_ok": True}, "fresh": {"transfer": tr_hi, "strata": fresh_hi}},
            "aligned": {"gates": {"passed": True, "train_ok": True}, "fresh": {"transfer": tr_hi, "strata": fresh_hi}},
            "scrambled": {"gates": {"passed": False, "train_ok": False}, "fresh": {"transfer": tr_lo, "strata": _fresh_lo}},
        },
    }
    assert j273.derive_decision([block_ord_pass])["decision"] == "prefer_ordinary"

    # Adopt aligned when it passes and beats both by >= 20pp
    block_adopt = {
        "fit_seed": 1801,
        "arms": {
            "ordinary": {"gates": {"passed": False, "train_ok": True}, "fresh": {"transfer": tr_lo, "strata": _fresh_lo}},
            "aligned": {"gates": {"passed": True, "train_ok": True}, "fresh": {"transfer": tr_hi, "strata": fresh_hi}},
            "scrambled": {"gates": {"passed": False, "train_ok": True}, "fresh": {"transfer": tr_lo, "strata": _fresh_lo}},
        },
    }
    assert j273.derive_decision([block_adopt])["decision"] == "adopt_aligned_scaffolding"

    # The second adoption margin concerns direct pairs, not transfer pairs.
    block_adopt["arms"]["ordinary"]["fresh"]["strata"] = fresh_hi
    assert j273.derive_decision([block_adopt])["decision"] == "do_not_adopt"

    # Do not adopt when aligned failed to fit training
    block_fit_fail = {
        "fit_seed": 1801,
        "arms": {
            "ordinary": {"gates": {"passed": False, "train_ok": False}, "fresh": {"transfer": tr_lo, "strata": _fresh_lo}},
            "aligned": {"gates": {"passed": False, "train_ok": False}, "fresh": {"transfer": tr_lo, "strata": _fresh_lo}},
            "scrambled": {"gates": {"passed": False, "train_ok": False}, "fresh": {"transfer": tr_lo, "strata": _fresh_lo}},
        },
    }
    res_fail = j273.derive_decision([block_fit_fail])
    assert res_fail["decision"] == "do_not_adopt"
    assert res_fail["reason"] == "aligned_failed_to_fit_training"


def test_dev_fixture_scoring_and_markdown() -> None:
    quartets = j263.generate_pilot_quartets(77, 2)
    transfers = j266.goal_twins(88, 2)
    authored = j261.build_params()

    res_script = j273._eval_fresh_block(
        policy_id="script",
        policy_kind="scripted",
        quartets_by_stratum=quartets,
        transfer_groups=transfers,
        scripted_name="scripted",
    )
    res_authored = j273._eval_fresh_block(
        policy_id="authored",
        policy_kind="neural",
        quartets_by_stratum=quartets,
        transfer_groups=transfers,
        params=authored,
    )
    for s in j257.STRATA:
        assert res_script["strata"][s]["quartet_acc"] == 1.0
        assert res_authored["strata"][s]["quartet_acc"] == 1.0
    assert res_script["transfer"]["quartet_acc"] == 1.0
    assert res_authored["transfer"]["quartet_acc"] == 1.0

    # Format markdown smoke test
    train_hi, fresh_hi, tr_hi = _make_gate_input(1.0, 1.0, 1.0)
    gate_ok = j273.evaluate_policy_gates(
        train_strata=train_hi,
        fresh_strata=fresh_hi,
        fresh_transfer=tr_hi,
        fresh_return_reset_pair_rate=0.5,
        fixed_0_fresh_return_pair_rate=0.5,
        fixed_1_fresh_return_pair_rate=0.5,
        fixed_0_transfer_pair_rate=0.5,
        fixed_1_transfer_pair_rate=0.5,
    )
    fake_report = {
        "status": "ok",
        "decision": {"decision": "prefer_ordinary", "reason": "dev_test"},
        "config": {
            "train_seed": 1201,
            "fit_seeds": [1801],
            "evaluator_step_note": "parity verified",
        },
        "blocks": [
            {
                "fit_seed": 1801,
                "arms": {
                    arm: {"gates": gate_ok, "fresh": {"transfer": tr_hi, "strata": fresh_hi}}
                    for arm in j273.ARMS
                },
            }
        ],
    }
    md = j273._format_markdown(fake_report)
    assert "# J273 Comparison Features" in md
    assert "ordinary" in md
    assert "aligned" in md
    assert "scrambled" in md

def test_training_replay_dev(tmp_path):
    worlds = j273.j271.build_canonical_training_worlds(seed=1001, pairs_per_stratum=2)
    scripts, _ = j273.j271.run_fresh_script_traces(worlds)
    pairs = j257.generate_dev_pairs(seed=1001, pairs_per_stratum=2)
    result = j273._training_replay("dev", j261.build_params(), pairs, scripts, tmp_path / "dev.gz")
    import gzip
    with gzip.open(tmp_path / "dev.gz") as logs:
        assert len([json.loads(line) for line in logs]) == len(worlds)
    assert result["missed_answer"] == result["premature_answer"] == 0
    assert all(v["quartet_rate"] == 1 for v in result["per_stratum"].values())
    with pytest.raises(ValueError, match="Schedule"):
        j273._verify_schedule({}, {}, (1801,), j273.ARMS, 32, 32)

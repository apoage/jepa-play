"""Unit tests for J267-learned-choice using tiny dev fixtures only.

No held-out evaluation seeds (1501-1503 / 1601-1603) and no full training runs.
"""

from __future__ import annotations

import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import control_traces as j264
from experiments import goal_twins as j266
from experiments import learned_choice as j267
from experiments import recurrent_policy as j259


def _tiny_batch(n: int = 4, t: int = 5) -> j264.TrainingBatch:
    rng = np.random.default_rng(7)
    obs = rng.normal(size=(n, t, j259.OBS_DIM)).astype(np.float32)
    nxt = rng.normal(size=(n, t, j259.OBS_DIM)).astype(np.float32)
    actions = rng.integers(0, j259.NUM_ACTIONS, size=(n, t), dtype=np.int32)
    valid = np.ones((n, t), dtype=bool)
    predict = np.ones((n, t), dtype=bool)
    return j264.TrainingBatch(
        observations=obs,
        actions=actions,
        valid=valid,
        next_observations=nxt,
        predict=predict,
        groups=np.zeros((n,), dtype=np.int32),
    )


def test_checkpoint_roundtrip_and_deltas(tmp_path: Path) -> None:
    params = j259.init_params(99, kind="glorot")
    path = tmp_path / "p.npz"
    j267.save_params_npz(path, params)
    loaded = j267.load_params_npz(path)
    assert j259.param_fingerprint(loaded) == j259.param_fingerprint(params)

    zero_delta = j267.weight_delta_stats(params, loaded)
    assert zero_delta["weight_delta_l2"] == 0.0
    assert zero_delta["weight_delta_max_abs"] == 0.0

    modified = dict(loaded)
    modified["ba"] = loaded["ba"] + jnp.asarray(0.5, dtype=jnp.float32)
    pos_delta = j267.weight_delta_stats(params, modified)
    assert pos_delta["weight_delta_l2"] > 0.0
    assert pos_delta["weight_delta_max_abs"] == pytest.approx(0.5)


def test_presentation_order_and_reverse_independence() -> None:
    groups = j266.goal_twins(seed=j266.DEV_SEED, n=4)
    params = j259.init_params(42, kind="orthogonal")

    seen_orders = set()
    for left_pair, _right_pair in groups:
        c1, m1, ord1 = j267.run_pair_honoring_presentation(
            left_pair,
            policy_kind="neural",
            policy_id="test_orth",
            params=params,
            verify_replay=True,
            reverse_presentation=False,
        )
        c2, m2, ord2 = j267.run_pair_honoring_presentation(
            left_pair,
            policy_kind="neural",
            policy_id="test_orth",
            params=params,
            verify_replay=True,
            reverse_presentation=True,
        )
        assert ord1[0] == left_pair.present_first
        assert ord2 == (ord1[1], ord1[0])
        seen_orders.add(ord1[0])
        # Independent resets guarantee identical canonical outputs regardless of order
        assert c1.actions == c2.actions
        assert c1.outcomes == c2.outcomes
        assert c1.state_seq_hash == c2.state_seq_hash
        assert m1.actions == m2.actions
        assert m1.outcomes == m2.outcomes
        assert m1.state_seq_hash == m2.state_seq_hash

    assert seen_orders == {"complete", "missing"}


def test_score_and_fingerprint_guard(tmp_path: Path, monkeypatch) -> None:
    def fake_fit(*, fit_seed, init_kind, **kwargs):
        params = j267.j265.init_policy_params(fit_seed, init_kind)
        params["ba"] = params["ba"] + 0.125
        return dict(policy_params=params, history=[{}], policy_total_params=15694,
                    aux_total_params=1248)

    monkeypatch.setattr(j267.j265, "fit_control", fake_fit)
    data_dir = tmp_path / "j267_dev"
    batch = _tiny_batch(n=4, t=5)
    manifest = j267.run_fit(
        data_dir=data_dir,
        fit_seeds=(9901,),
        inits=("glorot",),
        arms=("detached", "joint"),
        epochs=1,
        batch_size=2,
        lr=0.003,
        batch=batch,
    )
    assert manifest["frozen"] is True
    assert manifest["deployed_params"] == 15694
    assert manifest["aux_discarded_params"] == 1248
    assert "authored" in manifest["checkpoints"]
    assert "untrained_glorot_s9901" in manifest["checkpoints"]
    assert "glorot_detached_s9901" in manifest["fits"]
    assert "glorot_joint_s9901" in manifest["fits"]
    assert manifest["fits"]["glorot_joint_s9901"]["weight_delta_l2"] > 0.0
    assert 0.0 <= manifest["fits"]["glorot_joint_s9901"]["teacher_forced_action_acc"] <= 1.0

    # Score tiny dev fixture
    out_json = tmp_path / "learned-choice.json"
    out_md = tmp_path / "learned-choice.md"
    report = j267.run_score(
        data_dir=data_dir,
        out_json=out_json,
        out_md=out_md,
        base_pairs_per_stratum=2,
        goal_twin_groups=2,
        verify_replay=True,
    )
    assert out_json.exists()
    assert out_md.exists()
    assert "9901" in report["blocks"]
    block = report["blocks"]["9901"]
    assert block["controls"]["all_ok"] is True
    assert "glorot_joint_s9901" in block["gates"]
    assert (data_dir / "traces" / "s9901" / "glorot_joint_s9901.jsonl.gz").exists()

    # Tampered checkpoint must be rejected before held-out generation
    bad_ckpt = data_dir / manifest["checkpoints"]["authored"]["path"]
    p = j267.load_params_npz(bad_ckpt)
    p["ba"] = p["ba"] + jnp.asarray(1.0, dtype=j267.jnp.float32)
    j267.save_params_npz(bad_ckpt, p)
    with pytest.raises(ValueError, match="Fingerprint mismatch"):
        j267.run_score(
            data_dir=data_dir,
            out_json=out_json,
            out_md=out_md,
            base_pairs_per_stratum=2,
            goal_twin_groups=2,
        )

    # Unfrozen manifest must be rejected
    manifest_path = data_dir / "manifest.json"
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    m["frozen"] = False
    manifest_path.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(ValueError, match="not marked frozen"):
        j267.run_score(data_dir=data_dir, out_json=out_json, out_md=out_md)


def test_cli_parser_subcommands() -> None:
    parser = j267.build_parser()
    a_fit = parser.parse_args(["fit", "--fit-seeds", "1301"])
    assert a_fit.command == "fit"
    assert a_fit.fit_seeds == [1301]
    a_score = parser.parse_args(["score", "--base-pairs-per-stratum", "32"])
    assert a_score.command == "score"
    assert a_score.base_pairs_per_stratum == 32


def test_partial_pilot_rejected_before_generation():
    with pytest.raises(ValueError, match="Incomplete"):
        j267._validate_freeze(dict(fit_seeds=[1301], inits=["glorot"], arms=["joint"]), 32, 32)

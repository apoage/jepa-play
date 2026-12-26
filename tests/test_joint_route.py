"""Pure CPU tests for J280-joint-route (DEV 1402 n=4 and mocks only)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from experiments import branch_clock as j260
from experiments import branch_env as j257
from experiments import comparison_features as j273
from experiments import control_traces as j264
from experiments import joint_route as j280
from experiments import learned_choice as j267
from experiments import preview_worlds as j279
from experiments import written_controller as j261
from jepa_play import recurrent as j272


def test_tagged_prepends_root_without_mutation() -> None:
    quartet = j279.preview_worlds(seed=1402, n=1, delay=1)[0]
    orig = quartet.worlds[("AB", "A")]
    orig_root = orig.root_id
    orig_nodes = set(orig.node_vecs.keys())
    orig_edges = dict(orig.edges)

    tw = j280.tagged(orig)
    assert tw.root_id == j280.TAG_ROOT_ID == -1
    assert np.allclose(tw.node_vecs[-1], j280.TAG_VEC, atol=0.0)
    assert tw.node_vecs[-1][1] == np.float32(1.0)
    assert tw.edges[(-1, 0)] == orig_root
    # Original world unchanged
    assert orig.root_id == orig_root
    assert set(orig.node_vecs.keys()) == orig_nodes
    assert orig.edges == orig_edges

    with pytest.raises(ValueError, match="already contains tag root id"):
        j280.tagged(tw)


def test_tagged_policy_perfect_on_dev_1402_n4() -> None:
    for delay in (1, 2, 3):
        quartets = j279.preview_worlds(seed=1402, n=4, delay=delay)
        max_ops = j280.tagged_budget_for_delay(delay)
        assert max_ops == delay + 5
        for q in quartets:
            for world in q.ordered_worlds():
                tw = j280.tagged(world)
                res = j260.run_episode_view(
                    tw,
                    j280.TaggedPolicy(),
                    view="restricted",
                    pair_id=q.group_id,
                    max_ops=max_ops,
                )
                j257.verify_replay(tw, res.trace, max_ops=max_ops)
                assert res.correct is True
                assert res.trace.actions[0] == j257.INSPECT_0
                assert res.trace.actions[-1] == j257.ANSWER
                assert len(res.trace.actions) == max_ops


@pytest.mark.parametrize("fixed_side", [0, 1])
def test_fixed_side_fails_all_paired_orders(fixed_side: int) -> None:
    quartets = j279.preview_worlds(seed=1402, n=4, delay=1)
    max_ops = j280.tagged_budget_for_delay(1)
    pair_wins = 0
    for q in quartets:
        for goal_label in ("A", "B"):
            w_ab, w_ba = q.same_goal_twins(goal_label)
            r_ab = j260.run_episode_view(
                j280.tagged(w_ab),
                j280.TaggedPolicy(fixed_side=fixed_side),
                view="restricted",
                max_ops=max_ops,
            )
            r_ba = j260.run_episode_view(
                j280.tagged(w_ba),
                j280.TaggedPolicy(fixed_side=fixed_side),
                view="restricted",
                max_ops=max_ops,
            )
            if r_ab.correct and r_ba.correct:
                pair_wins += 1
    assert pair_wins == 0


def test_reset_at_fork_fails_all_paired_orders() -> None:
    quartets = j279.preview_worlds(seed=1402, n=4, delay=1)
    max_ops = j280.tagged_budget_for_delay(1)
    pair_wins = 0
    for q in quartets:
        for goal_label in ("A", "B"):
            w_ab, w_ba = q.same_goal_twins(goal_label)
            r_ab = j260.run_episode_view(
                j280.tagged(w_ab),
                j280.TaggedPolicy(reset_at_fork=True),
                view="restricted",
                max_ops=max_ops,
            )
            r_ba = j260.run_episode_view(
                j280.tagged(w_ba),
                j280.TaggedPolicy(reset_at_fork=True),
                view="restricted",
                max_ops=max_ops,
            )
            if r_ab.correct and r_ba.correct:
                pair_wins += 1
    assert pair_wins == 0


def test_pack_preview_and_concat_masks_and_groups() -> None:
    quartets = j279.preview_worlds(seed=1402, n=2, delay=1)
    preview = j280._pack_preview_quartets(quartets, start_group_id=10)
    assert preview.observations.shape == (8, j257.MAX_OPS, j260.PACK_DIM)
    assert preview.actions.shape == (8, j257.MAX_OPS)
    assert preview.valid.shape == (8, j257.MAX_OPS)
    assert preview.next_observations.shape == (8, j257.MAX_OPS, j260.PACK_DIM)
    assert preview.predict.shape == (8, j257.MAX_OPS)
    assert preview.groups.tolist() == [10, 10, 10, 10, 11, 11, 11, 11]

    # Padding must be strictly zero and invalid.
    for i in range(8):
        n_valid = int(preview.valid[i].sum())
        assert n_valid == j280.tagged_budget_for_delay(1)
        assert not np.any(preview.valid[i, n_valid:])
        assert not np.any(preview.predict[i, n_valid:])
        assert np.all(preview.actions[i, n_valid:] == 0)
        assert np.all(preview.observations[i, n_valid:] == 0.0)
        assert np.all(preview.next_observations[i, n_valid:] == 0.0)
        # Terminal ANSWER step is valid but never predicted.
        assert preview.actions[i, n_valid - 1] == j257.ANSWER
        assert bool(preview.predict[i, n_valid - 1]) is False
        assert bool(preview.predict[i, 0]) is True

    mock_legacy = j264.TrainingBatch(
        observations=np.zeros((2, j257.MAX_OPS, j260.PACK_DIM), dtype=np.float32),
        actions=np.zeros((2, j257.MAX_OPS), dtype=np.int32),
        valid=np.zeros((2, j257.MAX_OPS), dtype=bool),
        next_observations=np.zeros((2, j257.MAX_OPS, j260.PACK_DIM), dtype=np.float32),
        predict=np.zeros((2, j257.MAX_OPS), dtype=bool),
        groups=np.array([0, 1], dtype=np.int32),
    )
    merged = j280.concat_batches(mock_legacy, preview)
    assert merged.observations.shape[0] == 10
    assert set(mock_legacy.groups.tolist()).isdisjoint(set(preview.groups.tolist()))
    assert j280.batch_hash(merged) == j280.batch_hash(merged)


def test_refuse_overwrite_and_load_frozen_mock(tmp_path: Path) -> None:
    out_dir = tmp_path / "run1"
    out_dir.mkdir()
    (out_dir / "existing.txt").write_text("hi", encoding="utf-8")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        j280.run_joint_fit(out_dir, batch=None)

    # Create a mocked frozen directory without running any training updates.
    mock_dir = tmp_path / "mock_frozen"
    ckpt_dir = mock_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True)

    authored = j261.build_params()
    authored_path = ckpt_dir / "authored.npz"
    j267.save_params_npz(authored_path, authored)
    checkpoints = {
        "authored": {
            "path": "checkpoints/authored.npz",
            "fingerprint": j272.param_fingerprint(authored),
            "kind": "authored_original",
        }
    }
    for s in j280.FIT_SEEDS:
        p = j273.init_arm_params(s, "aligned")
        aid = f"aligned_s{s}"
        path = ckpt_dir / f"{aid}.npz"
        j267.save_params_npz(path, p)
        checkpoints[aid] = {
            "path": f"checkpoints/{aid}.npz",
            "fingerprint": j272.param_fingerprint(p),
            "kind": "fitted",
            "arm": "aligned",
            "fit_seed": s,
        }

    manifest = {
        "experiment": "J273-comparison-features",
        "arms": list(j280.FIT_ARMS),
        "fit_seeds": list(j280.FIT_SEEDS),
        "epochs": j273.DEFAULT_EPOCHS,
        "batch_size": j273.DEFAULT_BATCH_SIZE,
        "lr": float(j273.DEFAULT_LR),
        "checkpoints": checkpoints,
        "train_seed": j264.TRAIN_SEED,
        "num_train_examples": 3072,
        "frozen": True,
        "fits": {k: dict(v, history=[{}]*16, frozen_rows_byte_equal=True,
                         final_fingerprint=v["fingerprint"])
                 for k,v in checkpoints.items() if k != "authored"},
    }
    (mock_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    mock_batch = j264.TrainingBatch(
        observations=np.zeros((1, j257.MAX_OPS, j260.PACK_DIM), dtype=np.float32),
        actions=np.zeros((1, j257.MAX_OPS), dtype=np.int32),
        valid=np.zeros((1, j257.MAX_OPS), dtype=bool),
        next_observations=np.zeros((1, j257.MAX_OPS, j260.PACK_DIM), dtype=np.float32),
        predict=np.zeros((1, j257.MAX_OPS), dtype=bool),
        groups=np.zeros((1,), dtype=np.int32),
    )
    meta = j280._save_metadata(mock_dir, manifest, mock_batch)
    meta["total_episodes"] = 3072
    path = mock_dir / "j280_metadata.json"
    path.write_text(json.dumps(meta))
    with patch.object(j280, "joint_batch", return_value=mock_batch):
        loaded = j280.load_frozen(mock_dir)
        meta["batch_hash"] = "0"*64
        path.write_text(json.dumps(meta))
        with pytest.raises(ValueError, match="provenance"):
            j280.load_frozen(mock_dir)
    assert set(loaded.keys()) == {"authored", "aligned_s2501", "aligned_s2502", "aligned_s2503"}

    # Verify CLI / run_joint_fit calls j273.run_fit with expected kwargs (mocked).
    out_dir2 = tmp_path / "run2"
    with patch.object(j273, "run_fit", return_value=manifest) as mock_fit:
        meta = j280.run_joint_fit(out_dir2, batch=mock_batch)
        assert mock_fit.called
        _, kwargs = mock_fit.call_args
        assert kwargs["arms"] == ("aligned",)
        assert kwargs["fit_seeds"] == (2501, 2502, 2503)
        assert kwargs["epochs"] == 16
        assert kwargs["batch_size"] == 64
        assert kwargs["lr"] == 0.003
        assert meta["experiment"] == j280.EXPERIMENT_ID

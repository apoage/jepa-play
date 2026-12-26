"""Unit tests for J286-gap-transfer (pure DEV 1402 n=4 and mocks only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np
import pytest

from experiments import branch_env as j257
from experiments import comparison_features as j273
from experiments import control_traces as j264
from experiments import gap_transfer as j286
from experiments import joint_route as j280
from experiments import learned_choice as j267
from experiments import preview_worlds as j279
from jepa_play import recurrent as j272

DEV_SEED = 1402
DEV_ORDER_SEED = 1403
DEV_N = 4
DEV_DELAYS = (1, 2)
DEV_LEGACY_OFFSET = 4


def _make_dev_base_batch() -> j264.TrainingBatch:
    """Build a tiny synthetic legacy prefix + DEV preview batch (no prod batch)."""
    quartets = []
    for d in DEV_DELAYS:
        quartets.extend(j279.preview_worlds(seed=DEV_SEED, n=DEV_N, delay=d))
    preview = j280._pack_preview_quartets(quartets, start_group_id=100)

    legacy = j264.TrainingBatch(
        observations=np.zeros((DEV_LEGACY_OFFSET, j257.MAX_OPS, preview.observations.shape[2]), dtype=np.float32),
        actions=np.zeros((DEV_LEGACY_OFFSET, j257.MAX_OPS), dtype=np.int32),
        valid=np.zeros((DEV_LEGACY_OFFSET, j257.MAX_OPS), dtype=bool),
        next_observations=np.zeros((DEV_LEGACY_OFFSET, j257.MAX_OPS, preview.observations.shape[2]), dtype=np.float32),
        predict=np.zeros((DEV_LEGACY_OFFSET, j257.MAX_OPS), dtype=bool),
        groups=np.arange(DEV_LEGACY_OFFSET, dtype=np.int32),
    )
    return j280.concat_batches(legacy, preview)


@pytest.mark.parametrize("arm_side", [0, 1])
def test_build_arm_batch_dev_invariants(arm_side: int) -> None:
    base = _make_dev_base_batch()
    base_hash_before = j280.batch_hash(base)

    out = j286.build_arm_batch(
        base,
        arm_side,
        preview_seed=DEV_SEED,
        order_seed=DEV_ORDER_SEED,
        delays=DEV_DELAYS,
        quartets_per_delay=DEV_N,
        legacy_offset=DEV_LEGACY_OFFSET,
    )

    # Base batch is not mutated.
    assert j280.batch_hash(base) == base_hash_before

    # Masks, groups, and legacy rows are byte-identical.
    assert np.array_equal(out.valid, base.valid)
    assert np.array_equal(out.predict, base.predict)
    assert np.array_equal(out.groups, base.groups)
    assert np.array_equal(out.observations[:DEV_LEGACY_OFFSET], base.observations[:DEV_LEGACY_OFFSET])
    assert np.array_equal(out.actions[:DEV_LEGACY_OFFSET], base.actions[:DEV_LEGACY_OFFSET])
    assert np.array_equal(
        out.next_observations[:DEV_LEGACY_OFFSET], base.next_observations[:DEV_LEGACY_OFFSET]
    )

    # Count changed episodes: 2 delays * (4/2 even quartets) * 2 winning-side members = 8.
    changed_eps = []
    for ep_idx in range(DEV_LEGACY_OFFSET, out.observations.shape[0]):
        obs_diff = not np.array_equal(out.observations[ep_idx], base.observations[ep_idx])
        act_diff = not np.array_equal(out.actions[ep_idx], base.actions[ep_idx])
        nxt_diff = not np.array_equal(out.next_observations[ep_idx], base.next_observations[ep_idx])
        if obs_diff or act_diff or nxt_diff:
            changed_eps.append(ep_idx)
            n_steps = int(base.valid[ep_idx].sum())
            # Prefix through fork attempt is byte-identical.
            assert np.array_equal(
                out.observations[ep_idx, : n_steps - 1], base.observations[ep_idx, : n_steps - 1]
            )
            assert np.array_equal(
                out.actions[ep_idx, : n_steps - 1], base.actions[ep_idx, : n_steps - 1]
            )
            # Only terminal obs, terminal action (ABSTAIN), and prev next_obs changed.
            assert int(out.actions[ep_idx, n_steps - 1]) == j257.ABSTAIN
            assert float(out.observations[ep_idx, n_steps - 1, j286._MISSING_IDX]) > 0.5
            assert np.array_equal(
                out.next_observations[ep_idx, n_steps - 2], out.observations[ep_idx, n_steps - 1]
            )
        else:
            n_steps = int(base.valid[ep_idx].sum())
            assert not np.any(out.observations[ep_idx, :n_steps, j286._MISSING_IDX] > 0.5)

    assert len(changed_eps) == 8


def test_build_arm_batch_rejects_invalid_side() -> None:
    base = _make_dev_base_batch()
    with pytest.raises(ValueError, match="arm_side"):
        j286.build_arm_batch(base, 2)


def test_run_fits_refuses_non_empty_dir(tmp_path: Path) -> None:
    out_dir = tmp_path / "existing"
    out_dir.mkdir()
    (out_dir / "sentinel.txt").write_text("x", encoding="utf-8")
    with pytest.raises(FileExistsError):
        j286.run_fits(out_dir, base_batch=_make_dev_base_batch())


def _write_mock_arm(
    arm_dir: Path,
    arm: str,
    base_hash: str,
    arm_hash: str,
    params_by_seed: Dict[int, dict],
) -> None:
    arm_dir.mkdir(parents=True, exist_ok=True)
    ckpts = {}
    meta_ckpts = {}
    fits = {}

    authored_path = arm_dir / "authored.npz"
    j267.save_params_npz(authored_path, params_by_seed[j286.FIT_SEEDS[0]])
    authored_fp = j272.param_fingerprint(params_by_seed[j286.FIT_SEEDS[0]])
    ckpts["authored"] = {"path": "authored.npz", "fingerprint": authored_fp, "arm": "authored"}
    meta_ckpts["authored"] = authored_fp

    for s in j286.FIT_SEEDS:
        key = f"aligned_s{s}"
        rel = f"{key}.npz"
        j267.save_params_npz(arm_dir / rel, params_by_seed[s])
        fp = j272.param_fingerprint(params_by_seed[s])
        ckpts[key] = {"path": rel, "fingerprint": fp, "arm": "aligned", "fit_seed": s}
        meta_ckpts[key] = fp
        fits[key] = {
            "fit_seed": s,
            "arm": "aligned",
            "initial_fingerprint": fp,
            "final_fingerprint": fp,
            "frozen_rows_byte_equal": True,
            "history": [{}] * j273.DEFAULT_EPOCHS,
        }

    manifest = {
        "experiment": "J273-comparison-features",
        "arms": ["aligned"],
        "fit_seeds": list(j286.FIT_SEEDS),
        "epochs": j273.DEFAULT_EPOCHS,
        "batch_size": j273.DEFAULT_BATCH_SIZE,
        "lr": float(j273.DEFAULT_LR),
        "frozen": True,
        "num_train_examples": j280.TOTAL_TRAIN_EPISODES,
        "checkpoints": ckpts,
        "fits": fits,
    }
    meta = {
        "experiment": j286.EXPERIMENT_ID,
        "arm": arm,
        "arm_side": j286.ARM_SIDES[arm],
        "base_batch_hash": base_hash,
        "batch_hash": arm_hash,
        "preview_seed": j286.TRAIN_PREVIEW_SEED,
        "order_seed": j286.TRAIN_ORDER_SEED,
        "preview_delays": list(j286.TRAIN_DELAYS),
        "preview_quartets_per_delay": j286.TRAIN_QUARTETS_PER_DELAY,
        "legacy_episodes": j286.LEGACY_OFFSET,
        "total_episodes": j280.TOTAL_TRAIN_EPISODES,
        "changed_episodes": j286.EXPECTED_CHANGED_PER_ARM,
        "fit_seeds": list(j286.FIT_SEEDS),
        "epochs": j273.DEFAULT_EPOCHS,
        "batch_size": j273.DEFAULT_BATCH_SIZE,
        "lr": float(j273.DEFAULT_LR),
        "checkpoints": meta_ckpts,
        "j273_manifest_experiment": manifest["experiment"],
    }
    (arm_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (arm_dir / "j286_metadata.json").write_text(json.dumps(meta), encoding="utf-8")


def test_load_verified_with_mocks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dev_base = _make_dev_base_batch()
    base_hash = j280.batch_hash(dev_base)
    dev_arm_batches = {
        0: j286.build_arm_batch(
            dev_base, 0, preview_seed=DEV_SEED, order_seed=DEV_ORDER_SEED,
            delays=DEV_DELAYS, quartets_per_delay=DEV_N, legacy_offset=DEV_LEGACY_OFFSET,
        ),
        1: j286.build_arm_batch(
            dev_base, 1, preview_seed=DEV_SEED, order_seed=DEV_ORDER_SEED,
            delays=DEV_DELAYS, quartets_per_delay=DEV_N, legacy_offset=DEV_LEGACY_OFFSET,
        ),
    }

    params_by_seed = {s: j273.init_arm_params(s, "aligned") for s in j286.FIT_SEEDS}
    mock_baseline = {"authored": params_by_seed[j286.FIT_SEEDS[0]]}
    for s in j286.FIT_SEEDS:
        mock_baseline[f"aligned_s{s}"] = params_by_seed[s]

    out_dir = tmp_path / "j286"
    _write_mock_arm(out_dir / "train0", "train0", base_hash, j280.batch_hash(dev_arm_batches[0]), params_by_seed)
    _write_mock_arm(out_dir / "train1", "train1", base_hash, j280.batch_hash(dev_arm_batches[1]), params_by_seed)

    monkeypatch.setattr(j280, "load_frozen", lambda _p: mock_baseline)
    monkeypatch.setattr(j280, "joint_batch", lambda: dev_base)
    monkeypatch.setattr(j286, "build_arm_batch", lambda _b, side: dev_arm_batches[side])

    (tmp_path / "baseline").mkdir()
    source = tmp_path / "baseline" / "manifest.json"
    original = (out_dir / "train0" / "manifest.json").read_text()
    source.write_text(original)
    loaded = j286.load_verified(out_dir, tmp_path / "baseline")
    assert set(loaded.keys()) == {"baseline", "train0", "train1"}
    for group in ("baseline", "train0", "train1"):
        assert set(loaded[group].keys()) == set(j286.FIT_KEYS)
        assert "authored" not in loaded[group]

    different = json.loads(original)
    different["fits"]["aligned_s2501"]["initial_fingerprint"] = "0"*64
    source.write_text(json.dumps(different))
    with pytest.raises(ValueError, match="Initial fingerprint mismatch"):
        j286.load_verified(out_dir, tmp_path / "baseline")
    source.write_text(original)

    # Tamper batch_hash in train0 metadata -> must fail.
    meta_path = out_dir / "train0" / "j286_metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["batch_hash"] = "0" * 64
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="Arm batch hash mismatch"):
        j286.load_verified(out_dir, tmp_path / "baseline")

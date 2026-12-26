"""Mocked unit tests for J314-revision-fit (DEV seed 1402, no optimizer steps)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import branch_env as j257
from experiments import control_traces as j264
from experiments import memory_fit
from experiments import memory_world
from experiments import revision_fit
from jepa_play import read_action
from jepa_play.vector_memory import VectorMemory

DEV_SEED = 1402


def _unit_vec(rng: np.random.Generator) -> np.ndarray:
    v = rng.normal(size=(j257.VEC_DIM,)).astype(np.float32)
    return (v / np.linalg.norm(v)).astype(np.float32)


class _MockRevisionWorld:
    """Minimal mock satisfying the J313 contract for DEV testing."""

    MODES: Tuple[str, ...] = revision_fit.MODES

    @staticmethod
    def demo_actions(d1: int, d2: int, order: int, goal: int, mode: str) -> Tuple[int, ...]:
        acts = [j257.INSPECT_0] * (2 + d1 + 1)  # start -> p0 -> p1 -> d1 -> Q
        if mode == "offline_uncertain":
            acts.append(j257.ABSTAIN)
            return tuple(acts)
        if mode in ("flip", "keep", "absent"):
            acts.append(read_action.READ)
            if mode == "absent":
                acts.append(j257.ABSTAIN)
                return tuple(acts)
        # Continue across Q -> d2 -> FORK
        acts.extend([j257.INSPECT_0] * (1 + d2))
        side = order ^ goal ^ int(mode == "flip")
        acts.append(j257.INSPECT_0 if side == 0 else j257.INSPECT_1)
        acts.append(j257.ANSWER)
        return tuple(acts)

    @staticmethod
    def make_world(
        seed: int,
        d1: int,
        d2: int,
        order: int,
        goal: int,
        mode: str,
    ) -> memory_world.MemoryWorld:
        rng = np.random.default_rng(seed)
        e0 = np.eye(j257.VEC_DIM, dtype=np.float32)[0]
        e2 = np.eye(j257.VEC_DIM, dtype=np.float32)[2]
        e3 = np.eye(j257.VEC_DIM, dtype=np.float32)[3]
        vec_a = _unit_vec(rng)
        vec_b = _unit_vec(rng)
        d1_vecs = [_unit_vec(rng) for _ in range(3)]
        d2_vecs = [_unit_vec(rng) for _ in range(3)]
        clean_q_vec = _unit_vec(rng)
        keep_val = _unit_vec(rng)
        goal_vec = vec_b if goal == 1 else vec_a

        p0_vec, p1_vec = (vec_a, vec_b) if order == 0 else (vec_b, vec_a)
        is_uncertain = mode in ("flip", "keep", "absent", "offline_uncertain")
        q_vec = e3 if is_uncertain else clean_q_vec

        node_vecs: Dict[int, np.ndarray] = {
            0: e2,
            1: p0_vec,
            2: p1_vec,
            10: q_vec,
            20: e0,
            30: p1_vec if mode == "flip" else p0_vec,
            31: p0_vec if mode == "flip" else p1_vec,
        }
        edges: Dict[Tuple[int, int], int] = {
            (0, 0): 1,
            (1, 0): 2,
        }
        cur = 2
        for i in range(d1):
            nid = 3 + i
            node_vecs[nid] = d1_vecs[i]
            edges[(cur, 0)] = nid
            cur = nid
        edges[(cur, 0)] = 10  # Q

        first_d2 = 11
        edges[(10, 0)] = first_d2
        cur = first_d2
        for i in range(d2):
            nid = first_d2 + i
            node_vecs[nid] = d2_vecs[i]
            next_id = 20 if i == d2 - 1 else nid + 1
            edges[(cur, 0)] = next_id
            cur = next_id

        edges[(20, 0)] = 30
        edges[(20, 1)] = 31

        goal_leaf_id = 30 if (order ^ goal ^ int(mode == "flip")) == 0 else 31

        memory = None
        w_vec_to_node: Tuple[Tuple[np.ndarray, int], ...] = ()
        if mode != "offline_clean" and mode != "offline_uncertain":
            keys = [_unit_vec(rng) for _ in range(8)]
            vals = [_unit_vec(rng) for _ in range(8)]
            if mode == "flip":
                keys[0] = e3
                vals[0] = goal_vec
                node_vecs[40] = goal_vec
                edges[(40, 0)] = first_d2
                w_vec_to_node = ((goal_vec, 40),)
            elif mode == "keep":
                keys[0] = e3
                vals[0] = keep_val
                node_vecs[41] = keep_val
                edges[(41, 0)] = first_d2
                w_vec_to_node = ((keep_val, 41),)
            memory = VectorMemory(
                keys=np.stack(keys, axis=0),
                values=np.stack(vals, axis=0),
            )

        return memory_world.MemoryWorld(
            seed=seed,
            delay=d1 + d2,
            order=order,
            goal=goal,
            mode=mode,
            root_id=0,
            fork_id=20,
            goal_vec=goal_vec,
            goal_leaf_id=goal_leaf_id,
            node_vecs=node_vecs,
            edges=edges,
            w_vec_to_node=w_vec_to_node,
            memory=memory,
            budget=16,
        )


def _dummy_batch(n: int = 8) -> j264.TrainingBatch:
    return j264.TrainingBatch(
        observations=np.zeros((n, revision_fit.MAX_STEPS, read_action.OBS_DIM), dtype=np.float32),
        actions=np.zeros((n, revision_fit.MAX_STEPS), dtype=np.int32),
        valid=np.ones((n, revision_fit.MAX_STEPS), dtype=bool),
        next_observations=np.zeros(
            (n, revision_fit.MAX_STEPS, read_action.OBS_DIM), dtype=np.float32
        ),
        predict=np.zeros((n, revision_fit.MAX_STEPS), dtype=bool),
        groups=np.zeros((n,), dtype=np.int32),
    )


def _write_fake_frozen_dir(
    out_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    corrupt_frozen_row: bool = False,
) -> j264.TrainingBatch:
    fake_batch = _dummy_batch()
    monkeypatch.setattr(revision_fit, "training_batch", lambda *a, **k: fake_batch)

    def _fake_fit_single_seed(*, fit_seed, batch, epochs, batch_size, lr):
        init_params = memory_fit.init_memory_params(fit_seed)
        params = dict(init_params)
        if corrupt_frozen_row:
            params["w1"] = params["w1"].at[0, 0].add(1.0)
        fp = read_action.param_fingerprint(params)
        record = {
            "fit_seed": int(fit_seed),
            "initial_fingerprint": read_action.param_fingerprint(init_params),
            "final_fingerprint": fp,
            "frozen_rows_byte_equal": True,
            "history": [{"epoch": float(e), "ce_loss": 1.0} for e in range(epochs)],
        }
        return params, record

    monkeypatch.setattr(memory_fit, "_fit_single_seed", _fake_fit_single_seed)
    revision_fit.run_fit(out_dir, batch=fake_batch)
    return fake_batch


def test_training_batch_padding_and_nesting_dev_seed() -> None:
    batch = revision_fit.training_batch(seeds=(DEV_SEED,), world_module=_MockRevisionWorld)
    # 1 seed * 2 d1 * 2 d2 * 2 orders * 2 goals * 6 modes = 96
    assert batch.observations.shape == (96, revision_fit.MAX_STEPS, read_action.OBS_DIM)
    assert batch.actions.shape == (96, revision_fit.MAX_STEPS)
    assert batch.valid.shape == (96, revision_fit.MAX_STEPS)
    assert batch.predict.shape == (96, revision_fit.MAX_STEPS)
    assert not bool(np.any(batch.predict))
    assert np.all(batch.groups == 0)

    # Every episode has a contiguous valid prefix through terminal decision and zero padding after.
    for i in range(96):
        v = batch.valid[i]
        n_valid = int(np.sum(v))
        assert 1 <= n_valid <= revision_fit.MAX_STEPS
        assert bool(np.all(v[:n_valid]))
        assert not bool(np.any(v[n_valid:]))
        assert bool(np.all(batch.actions[i, n_valid:] == 0))
        assert bool(np.all(batch.observations[i, n_valid:] == 0.0))


def test_run_fit_refuses_overwrite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out_dir = tmp_path / "frozen"
    _write_fake_frozen_dir(out_dir, monkeypatch)
    with pytest.raises(FileExistsError):
        revision_fit.run_fit(out_dir, batch=_dummy_batch())


def test_load_frozen_valid_and_malformed_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_dir = tmp_path / "frozen"
    _write_fake_frozen_dir(out_dir, monkeypatch)
    # Adjust manifest num_train_examples to match protocol constant for the valid check.
    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["num_train_examples"] = revision_fit.TOTAL_TRAIN_EPISODES
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    loaded = revision_fit.load_frozen(out_dir)
    assert sorted(loaded.keys()) == list(revision_fit.FIT_SEEDS)

    for field in ("train_seeds", "train_delays", "train_modes"):
        manifest_path.write_text(json.dumps({**manifest, field: []}))
        with pytest.raises(ValueError, match=field):
            revision_fit.load_frozen(out_dir)
    for section in ("fits", "checkpoints"):
        bad = json.loads(json.dumps(manifest))
        bad[section]["2501"]["fit_seed"] = 2502
        manifest_path.write_text(json.dumps(bad))
        with pytest.raises(ValueError, match="fit identity"):
            revision_fit.load_frozen(out_dir)

    # Bad experiment name.
    bad = dict(manifest, experiment="WRONG")
    manifest_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected experiment"):
        revision_fit.load_frozen(out_dir)

    # Bad batch hash.
    bad = dict(manifest, batch_hash="0" * 64)
    manifest_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="Training batch"):
        revision_fit.load_frozen(out_dir)

    # Bad history length.
    bad = json.loads(json.dumps(manifest))
    bad["fits"]["2501"]["history"] = bad["fits"]["2501"]["history"][:-1]
    manifest_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="Epoch history"):
        revision_fit.load_frozen(out_dir)

    # Corrupted frozen comparison row.
    bad_dir = tmp_path / "bad_frozen"
    _write_fake_frozen_dir(bad_dir, monkeypatch, corrupt_frozen_row=True)
    bm_path = bad_dir / "manifest.json"
    bm = json.loads(bm_path.read_text(encoding="utf-8"))
    bm["num_train_examples"] = revision_fit.TOTAL_TRAIN_EPISODES
    bm_path.write_text(json.dumps(bm), encoding="utf-8")
    with pytest.raises(ValueError, match="Frozen comparison rows"):
        revision_fit.load_frozen(bad_dir)

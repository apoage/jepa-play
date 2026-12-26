"""Unit tests for J343-depth-fit and revision_fit metadata overrides."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import control_traces as j264
from experiments import depth_fit, memory_fit, revision_fit
from jepa_play import read_action


def _make_mock_batch(n_examples: int = 16, max_steps: int = 4, seed: int = 0) -> j264.TrainingBatch:
    rng = np.random.default_rng(seed)
    observations = rng.normal(size=(n_examples, max_steps, read_action.OBS_DIM)).astype(np.float32)
    actions = rng.integers(0, read_action.NUM_ACTIONS, size=(n_examples, max_steps), dtype=np.int32)
    valid = np.ones((n_examples, max_steps), dtype=bool)
    next_observations = np.zeros_like(observations)
    predict = np.zeros((n_examples, max_steps), dtype=bool)
    groups = np.arange(n_examples, dtype=np.int32)
    return j264.TrainingBatch(
        observations=observations,
        actions=actions,
        valid=valid,
        next_observations=next_observations,
        predict=predict,
        groups=groups,
    )


def _teacher_forced_actions(params: Dict[str, jax.Array], obs: np.ndarray) -> np.ndarray:
    n_examples, num_steps, _ = obs.shape
    out = np.zeros((n_examples, num_steps), dtype=np.int32)
    h0 = jnp.asarray(params["h0"], dtype=jnp.float32)
    for i in range(n_examples):
        state = h0
        for t in range(num_steps):
            step_out = read_action.step(params, jnp.asarray(obs[i, t], dtype=jnp.float32), state)
            out[i, t] = int(jnp.argmax(step_out.logits))
            state = step_out.state
    return out


@pytest.fixture(autouse=True)
def mock_optimizer(monkeypatch):
    """Exercise metadata and checkpoint I/O without an optimizer run."""
    def unchanged(*, fit_seed, initial_params=None, **kwargs):
        params = initial_params or memory_fit.init_memory_params(fit_seed)
        fp = read_action.param_fingerprint(params)
        return params, dict(fit_seed=fit_seed, initial_fingerprint=fp,
                            final_fingerprint=fp, frozen_rows_byte_equal=True,
                            history=[dict(epoch=0, ce_loss=1.0)])
    monkeypatch.setattr(memory_fit, "_fit_single_seed", unchanged)


def test_config() -> None:
    for arm in ("mixed", "timing"):
        cfg = depth_fit.config(arm)
        assert cfg["experiment_id"] == f"J343-{arm}"
        assert cfg["project_h0"] is True
        assert "extra_frozen_rows" not in cfg
        assert cfg["train_seeds"] == depth_fit.TRAIN_SEEDS
        assert cfg["train_modes"] == ("j313", arm)
        assert len(cfg["train_seeds"]) == 28
        assert cfg["train_seeds"][0] == 342000
        assert cfg["train_seeds"][-1] == 342027
    with pytest.raises(ValueError, match="Unknown arm"):
        depth_fit.config("invalid")


def test_precheck_live_first_seed_counts_complete_groups() -> None:
    params = memory_fit.init_memory_params(2501)
    batch = _make_mock_batch(n_examples=12, max_steps=3, seed=1402)
    exact_actions = _teacher_forced_actions(params, batch.observations)

    # Offset 4, 8 examples (2 groups of 4): group 0 exact, group 1 wrong on last step.
    actions = exact_actions.copy()
    actions[11, 2] = (actions[11, 2] + 1) % read_action.NUM_ACTIONS
    patched = j264.TrainingBatch(
        observations=batch.observations,
        actions=actions,
        valid=batch.valid,
        next_observations=batch.next_observations,
        predict=batch.predict,
        groups=batch.groups,
    )
    assert (
        depth_fit.precheck_live_first_seed(
            params, patched, offset=4, cases_per_seed=8, cases_per_group=4
        )
        == 1
    )


def test_revision_fit_metadata_rejection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(revision_fit, "FIT_SEEDS", (2501,))
    monkeypatch.setattr(revision_fit, "DEFAULT_EPOCHS", 1)
    monkeypatch.setattr(revision_fit, "DEFAULT_BATCH_SIZE", 4)
    monkeypatch.setattr(revision_fit, "TOTAL_TRAIN_EPISODES", 8)

    batch = _make_mock_batch(n_examples=8, max_steps=3, seed=7)
    b_hash = revision_fit.batch_hash(batch)
    out_dir = tmp_path / "arm"
    revision_fit.run_fit(
        out_dir,
        batch=batch,
        fit_seeds=(2501,),
        epochs=1,
        batch_size=4,
        experiment_id="J343-mixed",
        train_seeds=depth_fit.TRAIN_SEEDS,
        train_modes=("j313", "mixed"),
    )

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["train_seeds"] == list(depth_fit.TRAIN_SEEDS)
    assert manifest["train_modes"] == ["j313", "mixed"]

    loaded = revision_fit.load_frozen(
        out_dir,
        experiment_id="J343-mixed",
        expected_batch_hash=b_hash,
        train_seeds=depth_fit.TRAIN_SEEDS,
        train_modes=("j313", "mixed"),
    )
    assert 2501 in loaded

    with pytest.raises(ValueError, match="train_seeds"):
        revision_fit.load_frozen(
            out_dir,
            experiment_id="J343-mixed",
            expected_batch_hash=b_hash,
            train_seeds=depth_fit.TRAIN_SEEDS[:-1],
            train_modes=("j313", "mixed"),
        )
    with pytest.raises(ValueError, match="train_modes"):
        revision_fit.load_frozen(
            out_dir,
            experiment_id="J343-mixed",
            expected_batch_hash=b_hash,
            train_seeds=depth_fit.TRAIN_SEEDS,
            train_modes=("j313", "timing"),
        )


def test_fit_aborts_on_nonzero_precheck(tmp_path: Path) -> None:
    cfg = depth_fit.config("mixed")
    params = cfg["initializer"](2501)
    batch = _make_mock_batch(n_examples=8, max_steps=3, seed=1402)
    exact_actions = _teacher_forced_actions(params, batch.observations)
    exact_batch = j264.TrainingBatch(
        observations=batch.observations,
        actions=exact_actions,
        valid=batch.valid,
        next_observations=batch.next_observations,
        predict=batch.predict,
        groups=batch.groups,
    )
    root = tmp_path / "abort"
    with pytest.raises(RuntimeError, match="Initial complete group"):
        depth_fit.fit(
            root,
            batch_fn=lambda arm: exact_batch,
            fit_seeds=(2501,),
            epochs=1,
            batch_size=4,
            precheck_offset=0,
            precheck_cases_per_seed=8,
            precheck_cases_per_group=4,
        )
    assert (root / "initial.json").is_file()
    assert not (root / "mixed").exists()


def test_fit_and_evaluate_with_mocks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(revision_fit, "FIT_SEEDS", (2501,))
    monkeypatch.setattr(revision_fit, "DEFAULT_EPOCHS", 1)
    monkeypatch.setattr(revision_fit, "DEFAULT_BATCH_SIZE", 4)
    monkeypatch.setattr(revision_fit, "TOTAL_TRAIN_EPISODES", 8)

    batches = {
        "mixed": _make_mock_batch(n_examples=8, max_steps=3, seed=1402),
        "timing": _make_mock_batch(n_examples=8, max_steps=3, seed=1403),
    }
    root = tmp_path / "run"
    manifests = depth_fit.fit(
        root,
        batch_fn=lambda arm: batches[arm],
        fit_seeds=(2501,),
        epochs=1,
        batch_size=4,
        precheck_offset=4,
        precheck_cases_per_seed=4,
        precheck_cases_per_group=4,
    )
    assert set(manifests.keys()) == {"mixed", "timing"}
    for arm in ("mixed", "timing"):
        assert (root / arm / "manifest.json").is_file()

    calls: List[Any] = []

    def _mock_double(fits: Any, out_dir: Path, **kwargs: Any) -> None:
        calls.append(("double", Path(out_dir).name, sorted(fits.keys()), kwargs))

    def _mock_single(fits: Any, out_dir: Path, **kwargs: Any) -> None:
        calls.append(("single", Path(out_dir).name, sorted(fits.keys()), kwargs))

    depth_fit.evaluate(
        root,
        batch_fn=lambda arm: batches[arm],
        seeds=(1402,),
        delay_pairs=((1, 1),),
        double_eval_fn=_mock_double,
        single_eval_fn=_mock_single,
    )
    assert [(c[0], c[1], c[2]) for c in calls] == [
        ("double", "double-mixed", [2501]),
        ("single", "single-mixed", [2501]),
        ("double", "double-timing", [2501]),
        ("single", "single-timing", [2501]),
    ]

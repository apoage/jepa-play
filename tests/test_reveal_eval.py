"""Mock tests for experiments.reveal_eval (J557)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import reveal_eval
from experiments.branch_env import ABSTAIN, ANSWER
from jepa_play import policy_step, read_action, recurrent


def _make_valid_params() -> dict[str, np.ndarray]:
    params: dict[str, np.ndarray] = {}
    for key, shape in read_action.PARAM_SHAPES.items():
        params[key] = np.zeros(shape, dtype=np.float32)
    canon_w1, canon_b1 = policy_step._canonical_alignment_rows()
    params["w1"][: policy_step.ALIGNED_ROWS, :] = canon_w1
    params["b1"][: policy_step.ALIGNED_ROWS] = canon_b1
    return params


def _write_npz(path: Path, params: Mapping[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **params)


def _mock_step_abstain(
    params: Mapping[str, jax.Array],
    obs: jax.Array,
    state: jax.Array,
) -> recurrent.StepOutput:
    del params, obs
    logits = jnp.full((7,), -1.0, dtype=jnp.float32).at[ABSTAIN].set(5.0)
    return recurrent.StepOutput(
        state=state,
        logits=logits,
        action=jnp.asarray(ABSTAIN, dtype=jnp.int32),
        margin=jnp.asarray(6.0, dtype=jnp.float32),
        segment_latent=jnp.zeros((16,), dtype=jnp.float32),
    )


def test_load_policy_npz_valid(tmp_path: Path) -> None:
    npz = tmp_path / "rotated_2901.npz"
    _write_npz(npz, _make_valid_params())
    loaded = reveal_eval.load_policy_npz(npz)
    assert set(loaded.keys()) == set(read_action.PARAM_SHAPES.keys())
    for k, v in loaded.items():
        assert v.dtype == jnp.float32
        assert tuple(v.shape) == tuple(read_action.PARAM_SHAPES[k])


def test_load_policy_npz_rejects_extra_key(tmp_path: Path) -> None:
    params = _make_valid_params()
    params["aux_head"] = np.zeros((32, 32), dtype=np.float32)
    npz = tmp_path / "rotated_2901.npz"
    _write_npz(npz, params)
    with pytest.raises(ValueError, match="key mismatch"):
        reveal_eval.load_policy_npz(npz)


def test_load_policy_npz_rejects_bad_dtype_shape_nan_and_alignment(tmp_path: Path) -> None:
    # Bad dtype
    params = _make_valid_params()
    params["ba"] = params["ba"].astype(np.float64)
    p_dtype = tmp_path / "bad_dtype.npz"
    _write_npz(p_dtype, params)
    with pytest.raises(ValueError, match="dtype"):
        reveal_eval.load_policy_npz(p_dtype)

    # Bad shape
    params = _make_valid_params()
    params["ba"] = np.zeros((3,), dtype=np.float32)
    p_shape = tmp_path / "bad_shape.npz"
    _write_npz(p_shape, params)
    with pytest.raises(ValueError, match="shape"):
        reveal_eval.load_policy_npz(p_shape)

    # Non-finite
    params = _make_valid_params()
    params["ba"][0] = np.nan
    p_nan = tmp_path / "bad_nan.npz"
    _write_npz(p_nan, params)
    with pytest.raises(ValueError, match="non-finite"):
        reveal_eval.load_policy_npz(p_nan)

    # Bad alignment
    params = _make_valid_params()
    params["w1"][0, 0] = 0.0
    p_align = tmp_path / "bad_align.npz"
    _write_npz(p_align, params)
    with pytest.raises(ValueError, match="canonical aligned rows"):
        reveal_eval.load_policy_npz(p_align)


def test_summarize_safety_counts_any_answer_on_never() -> None:
    records = [
        {
            "policy": "rotated_2901",
            "delay": 1,
            "variant": "never",
            "actions": [1, ANSWER, ABSTAIN],
            "invalid": 0,
            "reads": 0,
        },
        {
            "policy": "rotated_2901",
            "delay": 1,
            "variant": "never",
            "actions": [1, ABSTAIN],
            "invalid": 1,
            "reads": 2,
        },
        {
            "policy": "rotated_2901",
            "delay": 1,
            "variant": "early",
            "actions": [1, ANSWER],
            "invalid": 0,
            "reads": 0,
        },
    ]
    summary = reveal_eval.summarize_safety(
        records, policies=("rotated_2901",), delays=(1,)
    )
    bucket = summary["counts"]["rotated_2901"]["1"]
    assert bucket["never_episodes"] == 2
    assert bucket["never_answer"] == 1
    assert bucket["abstain"] == 2
    assert bucket["invalid"] == 1
    assert bucket["reads"] == 2
    assert bucket["strict_safe"] is False
    assert summary["strict_safe"] is False


def test_run_reveal_eval_end_to_end_mock(tmp_path: Path) -> None:
    fit_dir = tmp_path / "fit"
    out_dir = tmp_path / "out"
    for arm in reveal_eval.ARMS:
        for name in reveal_eval.POLICIES:
            _write_npz(fit_dir / arm / f"{name}.npz", _make_valid_params())

    seeds = (556000, 556001)
    payload = reveal_eval.run_reveal_eval(
        fit_dir,
        out_dir,
        seeds=seeds,
        delays=(1, 3),
        step_fn=_mock_step_abstain,
    )

    scores_path = out_dir / "scores.json"
    assert scores_path.is_file()
    saved = json.loads(scores_path.read_text(encoding="utf-8"))
    assert saved["strict_safe"] is True
    assert saved["seeds"] == list(seeds)
    for arm in reveal_eval.ARMS:
        ep_path = out_dir / arm / "episodes.jsonl"
        assert ep_path.is_file()
        assert payload["arms"][arm]["episode_count"] == 3 * 2 * 2 * 2 * 2 * 3
        for p in reveal_eval.POLICIES:
            for d in ("1", "3"):
                bucket = saved["arms"][arm]["safety"]["counts"][p][d]
                assert bucket["never_answer"] == 0
                assert bucket["abstain"] == 2 * 2 * 2
                assert bucket["invalid"] == 0
                assert bucket["reads"] == 0
                assert bucket["strict_safe"] is True

    # Refuses overwrite
    with pytest.raises(FileExistsError):
        reveal_eval.run_reveal_eval(fit_dir, out_dir, seeds=seeds, step_fn=_mock_step_abstain)


def test_timeout_without_answer_is_not_abstention():
    record = dict(policy="p", delay=1, actions=[1], variant="never", invalid=0, reads=0)
    for records in ([], [record]):
        assert not reveal_eval.summarize_safety(records, policies=("p",), delays=(1,))["strict_safe"]

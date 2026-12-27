"""CPU mock unit tests for J389-chain-shorten."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any, Dict, List

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import chain_shorten
from jepa_play import read_action


def _encode_frame(vec: np.ndarray) -> str:
    return np.asarray(vec, dtype=np.float32).tobytes().hex()


def _make_mock_frames(length: int, tag: float, obs_dim: int = chain_shorten.OBS_DIM) -> List[np.ndarray]:
    frames = []
    for t in range(length):
        v = np.zeros((obs_dim,), dtype=np.float32)
        v[0] = tag
        v[1] = float(t)
        frames.append(v)
    return frames


def _write_inputs(path: Path, entries: List[Dict[str, Any]]) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as gz:
        for entry in entries:
            gz.write(json.dumps(entry) + "\n")


def _dummy_params(seed: int) -> Dict[str, Any]:
    from experiments import memory_fit

    return memory_fit.init_memory_params(int(seed))


def test_phase_for_step_and_expert_actions():
    assert [chain_shorten.phase_for_step(t, 3) for t in range(7)] == [
        "root",
        "second_preview",
        "delay",
        "delay",
        "delay",
        "fork",
        "terminal",
    ]
    assert [chain_shorten.phase_for_step(t, 2) for t in range(6)] == [
        "root",
        "second_preview",
        "delay",
        "delay",
        "fork",
        "terminal",
    ]
    assert chain_shorten.expert_actions(3, 0, 1) == [1, 1, 1, 1, 1, 1, 5]
    assert chain_shorten.expert_actions(2, 1, 0) == [1, 1, 1, 1, 2, 4]


def test_apply_variant_preserves_other_frames_and_indices():
    e1 = _make_mock_frames(7, tag=1.0)
    e2 = _make_mock_frames(7, tag=2.0)

    o1, o2, d1, d2 = chain_shorten.apply_variant(e1, e2, 3, 3, "original")
    assert (d1, d2) == (3, 3)
    assert len(o1) == 7 and len(o2) == 7
    assert [f[1] for f in o1] == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    assert [f[1] for f in o2] == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]

    s1_e1, s1_e2, d1, d2 = chain_shorten.apply_variant(e1, e2, 3, 3, "short1")
    assert (d1, d2) == (2, 3)
    assert [f[1] for f in s1_e1] == [0.0, 1.0, 2.0, 3.0, 5.0, 6.0]
    assert [f[1] for f in s1_e2] == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]

    s2_e1, s2_e2, d1, d2 = chain_shorten.apply_variant(e1, e2, 3, 3, "short2")
    assert (d1, d2) == (3, 2)
    assert [f[1] for f in s2_e1] == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    assert [f[1] for f in s2_e2] == [0.0, 1.0, 2.0, 3.0, 5.0, 6.0]

    b_e1, b_e2, d1, d2 = chain_shorten.apply_variant(e1, e2, 3, 3, "both")
    assert (d1, d2) == (2, 2)
    assert [f[1] for f in b_e1] == [0.0, 1.0, 2.0, 3.0, 5.0, 6.0]
    assert [f[1] for f in b_e2] == [0.0, 1.0, 2.0, 3.0, 5.0, 6.0]

    with pytest.raises(ValueError):
        chain_shorten.apply_variant(e1[:6], e2[:5], 2, 1, "short1")


def test_evaluate_variant_first_error_and_exact_match():
    key = (0, 3, 3, 0, 1, 1, 0)
    e1 = _make_mock_frames(7, tag=1.0)
    e2 = _make_mock_frames(7, tag=2.0)

    def _always_exact(obs_vec, state):
        ep = int(round(float(obs_vec[0])))
        t = int(round(float(obs_vec[1])))
        exp = chain_shorten.expert_actions(3, 0, 1) if ep == 1 else chain_shorten.expert_actions(3, 1, 0)
        return state + 1.0, jnp.asarray(exp[t], dtype=jnp.int32), jnp.asarray(1.0, dtype=jnp.float32)

    row_ok = chain_shorten.evaluate_variant(
        "carry_1402", key, "original", e1, e2, _always_exact, jnp.asarray(0.0, dtype=jnp.float32)
    )
    assert row_ok == {
        "arm": "carry_1402",
        "key": [0, 3, 3, 0, 1, 1, 0],
        "variant": "original",
        "first_error": None,
    }

    def _fail_e2_fork(obs_vec, state):
        ep = int(round(float(obs_vec[0])))
        t = int(round(float(obs_vec[1])))
        if ep == 2 and t == 5:
            return state + 1.0, jnp.asarray(1, dtype=jnp.int32), jnp.asarray(0.5, dtype=jnp.float32)
        exp = chain_shorten.expert_actions(3, 0, 1) if ep == 1 else chain_shorten.expert_actions(3, 1, 0)
        return state + 1.0, jnp.asarray(exp[t], dtype=jnp.int32), jnp.asarray(1.0, dtype=jnp.float32)

    row_err = chain_shorten.evaluate_variant(
        "carry_1402", key, "short2", e1, e2, _fail_e2_fork, jnp.asarray(0.0, dtype=jnp.float32)
    )
    assert row_err["key"] == [0, 3, 3, 0, 1, 1, 0]
    assert row_err["variant"] == "short2"
    assert row_err["first_error"] == {
        "episode": 2,
        "t": 4,
        "phase": "fork",
        "expected": 2,
        "actual": 1,
    }


def test_run_shorten_fingerprint_check_and_output_contract(tmp_path: Path):
    params = {1402: _dummy_params(1402), 2402: _dummy_params(2402)}
    fps = {f"carry_{s}": read_action.param_fingerprint(p) for s, p in params.items()}

    summary_path = tmp_path / "summary.json"
    summary_path.write_text(json.dumps({"fingerprints": fps}), encoding="utf-8")

    inputs_path = tmp_path / "inputs.json.gz"
    _write_inputs(
        inputs_path,
        [
            {
                "key": [0, 2, 1, 0, 0, 1, 1],
                "frames": [
                    [_encode_frame(f) for f in _make_mock_frames(6, 1.0)],
                    [_encode_frame(f) for f in _make_mock_frames(5, 2.0)],
                ],
            },
            {
                "key": [0, 3, 3, 1, 0, 0, 1],
                "frames": [
                    [_encode_frame(f) for f in _make_mock_frames(7, 1.0)],
                    [_encode_frame(f) for f in _make_mock_frames(7, 2.0)],
                ],
            },
        ],
    )

    out_dir = tmp_path / "out"
    res = chain_shorten.run_shorten(
        inputs_path,
        tmp_path,
        summary_path,
        out_dir,
        fit_seeds=(1402, 2402),
        load_frozen_fn=lambda root, arm, seed: params[seed],
    )
    # (2,1) -> 1 variant * 2 seeds = 2; (3,3) -> 4 variants * 2 seeds = 8; total = 10
    assert res["num_rows"] == 10
    rows_path = out_dir / "rows.jsonl.gz"
    assert rows_path.exists()
    with gzip.open(rows_path, "rt", encoding="utf-8") as gz:
        rows = [json.loads(line) for line in gz if line.strip()]
    assert len(rows) == 10
    for row in rows:
        assert set(row.keys()) == {"arm", "key", "variant", "first_error"}
        assert row["arm"] in {"carry_1402", "carry_2402"}

    # Refuses overwrite
    with pytest.raises(FileExistsError):
        chain_shorten.run_shorten(
            inputs_path,
            tmp_path,
            summary_path,
            out_dir,
            fit_seeds=(1402, 2402),
            load_frozen_fn=lambda root, arm, seed: params[seed],
        )

    # Fails on fingerprint mismatch before reading inputs
    bad_summary = tmp_path / "bad_summary.json"
    bad_summary.write_text(json.dumps({"fingerprints": {"carry_1402": "deadbeef", "carry_2402": fps["carry_2402"]}}))
    with pytest.raises(ValueError, match="Fingerprint mismatch"):
        chain_shorten.run_shorten(
            tmp_path / "nonexistent_inputs.json.gz",
            tmp_path,
            bad_summary,
            tmp_path / "out2",
            fit_seeds=(1402, 2402),
            load_frozen_fn=lambda root, arm, seed: params[seed],
        )

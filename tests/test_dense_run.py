"""Tests for experiments.dense_run (DEV seeds 1402/1403, mocks only)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import dense_run

REQUIRED_KEYS = {
    "policy",
    "seed",
    "delay",
    "order",
    "goal",
    "mode",
    "view",
    "actions",
    "outcomes",
    "invalid",
    "reads",
    "scans",
    "at_goal",
    "success",
    "unsupported_answer",
    "states",
    "margins",
}


def _write_manifest(root: Path, *, identity: bool, frozen: bool = True, init_fp: str = "abc123") -> None:
    root.mkdir(parents=True, exist_ok=True)
    ckpts = {
        f"rotated_{s}": {
            "arm": "rotated",
            "fit_seed": s,
            "initial_fingerprint": f"{init_fp}_{s}",
            "fingerprint": f"fin_{identity}_{s}",
        }
        for s in dense_run.FIT_SEEDS
    }
    manifest = {
        "experiment": "J425-coordinate-fit",
        "frozen": frozen,
        "identity": identity,
        "checkpoints": ckpts,
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def _fake_load_all(root: Path):
    return {f"rotated_{s}": {"h0": jnp.zeros((32,), dtype=jnp.float32)} for s in dense_run.FIT_SEEDS}


def test_load_and_validate_roots_ok(tmp_path: Path) -> None:
    rot = tmp_path / "rot"
    ident = tmp_path / "id"
    _write_manifest(rot, identity=False)
    _write_manifest(ident, identity=True)

    policies = dense_run.load_and_validate_roots(rot, ident, load_all_fn=_fake_load_all)
    expected = {f"rotated_{s}" for s in dense_run.FIT_SEEDS} | {
        f"identity_{s}" for s in dense_run.FIT_SEEDS
    }
    assert set(policies.keys()) == expected


def test_load_and_validate_roots_rejects_bad_flags(tmp_path: Path) -> None:
    rot = tmp_path / "rot"
    ident = tmp_path / "id"
    _write_manifest(rot, identity=True)
    _write_manifest(ident, identity=True)
    with pytest.raises(ValueError, match="identity=False"):
        dense_run.load_and_validate_roots(rot, ident, load_all_fn=_fake_load_all)

    _write_manifest(rot, identity=False, frozen=False)
    with pytest.raises(ValueError, match="not marked frozen"):
        dense_run.load_and_validate_roots(rot, ident, load_all_fn=_fake_load_all)

    _write_manifest(rot, identity=False, frozen=True, init_fp="mismatch")
    with pytest.raises(ValueError, match="Initial fingerprint mismatch"):
        dense_run.load_and_validate_roots(rot, ident, load_all_fn=_fake_load_all)


def test_logit_margin() -> None:
    assert dense_run.logit_margin([1.0, 4.5, 2.0, -3.0]) == pytest.approx(2.5)
    with pytest.raises(ValueError):
        dense_run.logit_margin([1.0])


def test_run_eval_mock_dev_seeds(tmp_path: Path) -> None:
    out_file = tmp_path / "dense_rows.jsonl"
    policies = {
        "rotated_2901": {"h0": jnp.zeros((32,), dtype=jnp.float32)},
        "identity_2901": {"h0": jnp.zeros((32,), dtype=jnp.float32)},
    }
    apply_calls = []

    def mock_encode(obs, prev_action, arm):
        assert arm == "feedback"
        arr = np.zeros((78,), dtype=np.float32)
        n = min(len(obs), 78)
        arr[:n] = np.asarray(obs, dtype=np.float32)[:n]
        return arr

    def mock_matrix(seed):
        return np.eye(30, dtype=np.float32) * float(seed % 7 + 1)

    def mock_apply(enc, mat):
        apply_calls.append(float(mat[0, 0]))
        return np.asarray(enc, dtype=np.float32).copy()

    def mock_step(params, x, h):
        next_h = h + 0.1
        logits = jnp.array([0.0, 0.5, 1.5, 0.2, 0.1, 0.0, -0.5], dtype=jnp.float32)
        return SimpleNamespace(state=next_h, logits=logits, action=jnp.array(2, dtype=jnp.int32))

    count = dense_run.run_eval(
        policies,
        out_path=out_file,
        seeds=(1402, 1403),
        delays=(1,),
        orders=(0,),
        goals=(0,),
        modes=("clean",),
        views=("raw", "dense"),
        step_fn=mock_step,
        encode_fn=mock_encode,
        matrix_fn=mock_matrix,
        apply_fn=mock_apply,
    )
    assert count == 8
    assert len(apply_calls) > 0

    rows = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 8
    for row in rows:
        assert REQUIRED_KEYS.issubset(row.keys())
        assert row["view"] in ("raw", "dense")
        n_steps = len(row["actions"])
        assert n_steps >= 1
        assert len(row["outcomes"]) == n_steps
        assert len(row["states"]) == n_steps
        assert len(row["margins"]) == n_steps
        assert all(len(st) == 32 for st in row["states"])
        assert all(m == pytest.approx(1.0) for m in row["margins"])

    with pytest.raises(FileExistsError):
        dense_run.run_eval(
            policies,
            out_path=out_file,
            seeds=(1402,),
            delays=(1,),
            orders=(0,),
            goals=(0,),
            modes=("clean",),
            step_fn=mock_step,
            encode_fn=mock_encode,
            matrix_fn=mock_matrix,
            apply_fn=mock_apply,
        )

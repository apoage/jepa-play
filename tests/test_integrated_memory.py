"""DEV tests for J430-integrated-memory runner."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import answer_skip, feedback_batch, integrated_memory, memory_fit


def _make_aligned_params(seed: int) -> dict[str, jax.Array]:
    params = memory_fit.init_memory_params(seed)
    return {k: jnp.array(v, dtype=jnp.float32) for k, v in params.items()}


def test_refuse_overwrite(tmp_path: Path) -> None:
    out_file = tmp_path / "existing.jsonl"
    out_file.write_text("already here\n", encoding="utf-8")
    params = _make_aligned_params(1402)
    with pytest.raises(FileExistsError):
        integrated_memory.run_eval(
            {"rotated_2901": params},
            out_path=out_file,
            seeds=(1402,),
            delays=(1,),
            orders=(0,),
            goals=(0,),
            modes=("clean",),
            expected_policies=("rotated_2901",),
        )


def test_validate_manifest_identity_false(tmp_path: Path) -> None:
    root = tmp_path / "fits"
    root.mkdir()
    (root / "manifest.json").write_text(json.dumps({"identity": True}), encoding="utf-8")
    with pytest.raises(ValueError, match="identity=False"):
        integrated_memory._validate_manifest_identity_false(root)

    (root / "manifest.json").write_text(json.dumps({"identity": False}), encoding="utf-8")
    integrated_memory._validate_manifest_identity_false(root)


def test_validate_alignment_rejects_corrupted_rows(tmp_path: Path) -> None:
    params = _make_aligned_params(1402)
    bad_w1 = params["w1"].at[0, 0].add(1.0)
    bad_params = dict(params, w1=bad_w1)
    with pytest.raises(ValueError, match="canonical aligned rows"):
        integrated_memory.run_eval(
            {"rotated_2901": bad_params},
            out_path=tmp_path / "bad.jsonl",
            seeds=(1402,),
            delays=(1,),
            orders=(0,),
            goals=(0,),
            modes=("clean",),
            expected_policies=("rotated_2901",),
        )


def test_run_eval_all_variants_and_no_leakage(tmp_path: Path) -> None:
    p1 = _make_aligned_params(1402)
    p2 = _make_aligned_params(1403)
    policies = {
        "rotated_2901": p1,
        "rotated_2902": p2,
    }
    out_file = tmp_path / "mem.jsonl"
    seen_arms: list[str] = []

    def _spy_encode(obs, prev_action, arm):
        seen_arms.append(arm)
        return feedback_batch.encode(obs, prev_action, arm)

    count = integrated_memory.run_eval(
        policies,
        out_path=out_file,
        seeds=(1402, 1403),
        delays=(1,),
        orders=(0,),
        goals=(0,),
        modes=("clean", "conflict"),
        expected_policies=("rotated_2901", "rotated_2902"),
        encode_fn=_spy_encode,
    )
    # 2 policies * 3 variants * 2 seeds * 1 delay * 1 order * 1 goal * 2 modes = 24
    assert count == 24
    assert seen_arms
    assert all(a == "feedback" for a in seen_arms)

    rows = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 24
    variants_seen = {r["variant"] for r in rows}
    assert variants_seen == {"control", "constant", "aligned"}
    policies_seen = {r["policy"] for r in rows}
    assert policies_seen == {"rotated_2901", "rotated_2902"}
    for r in rows:
        assert "actions" in r and isinstance(r["actions"], list)
        assert "outcomes" in r and isinstance(r["outcomes"], list)
        assert "success" in r and isinstance(r["success"], bool)
        assert "unsupported_answer" in r and isinstance(r["unsupported_answer"], bool)


def test_make_variant_step_fn_matches_answer_skip() -> None:
    params = _make_aligned_params(1402)
    obs = jnp.zeros((78,), dtype=jnp.float32)
    obs = obs.at[0].set(1.0)
    state = params["h0"]
    for variant in integrated_memory.VARIANTS:
        jit_step = integrated_memory.make_variant_step_fn(variant)
        with jax.default_matmul_precision("highest"):
            out_jit = jit_step(params, obs, state)
            out_ref = answer_skip.step(params, obs, state, variant=variant)
        assert np.allclose(np.asarray(out_jit.logits), np.asarray(out_ref.logits), atol=1e-6)
        assert int(out_jit.action) == int(out_ref.action)


def test_cli_validates_manifest_and_calls_load_all(tmp_path: Path) -> None:
    root = tmp_path / "fits"
    root.mkdir()
    (root / "manifest.json").write_text(json.dumps({"identity": False}), encoding="utf-8")
    out_file = tmp_path / "out.jsonl"

    dummy_policies = {
        "rotated_2901": _make_aligned_params(1402),
        "rotated_2902": _make_aligned_params(1403),
        "rotated_2903": _make_aligned_params(1404),
    }

    class _FakeCoordFit:
        @staticmethod
        def load_all(r: Path):
            assert Path(r) == root
            return dummy_policies

    with patch.object(integrated_memory, "_get_coordinate_fit", return_value=_FakeCoordFit):
        with patch.object(integrated_memory, "run_eval", return_value=9) as mock_run:
            rc = integrated_memory.main(
                ["--root", str(root), "--out", str(out_file), "--held-out"]
            )
    assert rc == 0
    mock_run.assert_called_once()

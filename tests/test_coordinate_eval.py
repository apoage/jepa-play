"""Unit tests for J426-coordinate-eval (mocks only, no real fits or scoring)."""

from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Any, Dict, List

import jax.numpy as jnp
import pytest

from experiments import coordinate_eval


def _dummy_params(tag: float) -> Dict[str, Any]:
    return {"h0": jnp.array([tag], dtype=jnp.float32)}


def _install_revision_mocks(monkeypatch: pytest.MonkeyPatch) -> Dict[str, Any]:
    calls: List[Dict[str, Any]] = []

    revise_world_mod = types.SimpleNamespace(
        cases=lambda seed, n, delays: [((0, delays[0], 0, 0), {"seed": seed})],
        expert_actions=lambda d, s, kind: (1, 2),
    )

    def _fake_validate_cases(raw_cases, n, delays):
        return list(raw_cases)

    def _fake_rollout(
        world,
        d,
        kind,
        jit_step,
        h0,
        branch_clock_mod,
        branch_env_mod,
        expert,
        reset_after_return=False,
    ):
        calls.append({"h0": float(h0[0]), "d": d, "reset_after_return": reset_after_return})
        return {
            "actions": [1, 2],
            "outcomes": [1, 1],
            "ops": 2,
            "budget": 4,
            "raw_success": True,
            "efficient_success": True,
            "rejected_answer": False,
            "invalid": False,
            "read_failed": False,
            "timed_out": False,
            "exact": True,
            "first_deviation": None,
            "replay_ok": True,
        }

    def _fake_summarize(recs, delays, n):
        return {
            "total": len(recs),
            "replay_ok": sum(1 for r in recs if r["replay_ok"]),
            "efficient_success": sum(1 for r in recs if r["efficient_success"]),
        }

    revise_eval_mod = types.SimpleNamespace(
        _validate_cases=_fake_validate_cases,
        _rollout_neural_policy=_fake_rollout,
        _summarize_records=_fake_summarize,
    )
    branch_clock_mod = types.SimpleNamespace(pack=lambda obs: obs)
    branch_env_mod = types.SimpleNamespace(BranchEnv=object)
    chain_rollout_mod = types.SimpleNamespace(_make_jit_step=lambda params: params)
    memory_fit_mod = types.SimpleNamespace(init_memory_params=lambda s: _dummy_params(float(s)))

    monkeypatch.setattr(coordinate_eval, "_load_revise_world", lambda: revise_world_mod)
    monkeypatch.setattr(coordinate_eval, "_load_revise_eval", lambda: revise_eval_mod)
    monkeypatch.setattr(coordinate_eval, "_load_branch_clock", lambda: branch_clock_mod)
    monkeypatch.setattr(coordinate_eval, "_load_branch_env", lambda: branch_env_mod)
    monkeypatch.setattr(coordinate_eval, "_load_chain_rollout", lambda: chain_rollout_mod)
    monkeypatch.setattr(coordinate_eval, "_load_memory_fit", lambda: memory_fit_mod)
    return {"calls": calls}


def test_constants_match_protocol() -> None:
    assert coordinate_eval.MEMORY_HELD_OUT_SEEDS == tuple(range(426000, 426032))
    assert coordinate_eval.PAIRS_HELD_OUT_SEEDS == tuple(range(426100, 426132))
    assert coordinate_eval.REVISION_HELD_OUT_SEED == 426200
    assert coordinate_eval.REVISION_HELD_OUT_N == 32
    assert coordinate_eval.REVISION_HELD_OUT_DELAYS == (1, 2, 3)


def test_remap_feedback_only_filters_hidden_and_maps_rotated() -> None:
    base = {
        "hidden_2901": _dummy_params(0.0),
        "hidden_2902": _dummy_params(0.0),
        "hidden_2903": _dummy_params(0.0),
        "feedback_2901": _dummy_params(1.0),
        "feedback_2902": _dummy_params(2.0),
        "feedback_2903": _dummy_params(3.0),
    }
    internal, mapping = coordinate_eval.remap_feedback_only(base, source_prefix="feedback")
    assert sorted(internal.keys()) == ["feedback_2901", "feedback_2902", "feedback_2903"]
    assert mapping == {
        "feedback_2901": "feedback_2901",
        "feedback_2902": "feedback_2902",
        "feedback_2903": "feedback_2903",
    }

    rot = {
        "rotated_2901": _dummy_params(11.0),
        "rotated_2902": _dummy_params(12.0),
        "rotated_2903": _dummy_params(13.0),
    }
    rot_internal, rot_mapping = coordinate_eval.remap_feedback_only(rot, source_prefix="rotated")
    assert sorted(rot_internal.keys()) == ["feedback_2901", "feedback_2902", "feedback_2903"]
    assert float(rot_internal["feedback_2901"]["h0"][0]) == 11.0
    assert rot_mapping == {
        "feedback_2901": "rotated_2901",
        "feedback_2902": "rotated_2902",
        "feedback_2903": "rotated_2903",
    }

    with pytest.raises(ValueError, match="Missing required fit key"):
        coordinate_eval.remap_feedback_only({"rotated_2901": _dummy_params(1.0)}, source_prefix="rotated")


def test_evaluate_revision_feedback_only(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_state = _install_revision_mocks(monkeypatch)
    fits = {
        "feedback_2901": _dummy_params(1.0),
        "feedback_2902": _dummy_params(2.0),
        "feedback_2903": _dummy_params(3.0),
    }
    res = coordinate_eval.evaluate_revision(fits, seed=1402, n=1, delays=(1,))
    assert len(res["records"]) == 3
    assert len(mock_state["calls"]) == 3
    assert [r["policy"] for r in res["records"]] == [
        "feedback_2901",
        "feedback_2902",
        "feedback_2903",
    ]
    assert res["summary"]["fit_keys"] == ["feedback_2901", "feedback_2902", "feedback_2903"]


def test_run_coordinate_eval_layout_and_routing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_revision_mocks(monkeypatch)
    eval_calls: List[Dict[str, Any]] = []

    def _fake_run_eval(policies, *, out_dir, memory_seeds, pairs_seeds, delays):
        eval_calls.append(
            {
                "keys": sorted(policies.keys()),
                "out_dir": Path(out_dir),
                "memory_seeds": list(memory_seeds),
                "pairs_seeds": list(pairs_seeds),
                "delays": list(delays),
            }
        )
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "memory.jsonl").write_text('{"ok":true}\n', encoding="utf-8")
        (out_path / "pairs.jsonl").write_text('{"ok":true}\n', encoding="utf-8")
        return {"memory_rows": 1, "pairs_rows": 1}

    monkeypatch.setattr(
        coordinate_eval,
        "_load_feedback_eval",
        lambda: types.SimpleNamespace(run_eval=_fake_run_eval),
    )

    baseline = {
        "hidden_2901": _dummy_params(99.0),
        "hidden_2902": _dummy_params(99.0),
        "hidden_2903": _dummy_params(99.0),
        "feedback_2901": _dummy_params(1.0),
        "feedback_2902": _dummy_params(2.0),
        "feedback_2903": _dummy_params(3.0),
    }
    rotated = {
        "rotated_2901": _dummy_params(11.0),
        "rotated_2902": _dummy_params(12.0),
        "rotated_2903": _dummy_params(13.0),
    }

    out_dir = tmp_path / "out_j426"
    manifest = coordinate_eval.run_coordinate_eval(
        baseline,
        rotated,
        out_dir=out_dir,
        memory_seeds=(1402,),
        pairs_seeds=(1403,),
        revision_seed=1402,
        revision_n=1,
        delays=(1,),
        fingerprint_fn=lambda p: f"fp_{float(p['h0'][0]):.1f}",
    )

    assert len(eval_calls) == 2
    assert eval_calls[0]["keys"] == ["feedback_2901", "feedback_2902", "feedback_2903"]
    assert eval_calls[1]["keys"] == ["feedback_2901", "feedback_2902", "feedback_2903"]

    for arm in ("baseline", "rotated"):
        assert (out_dir / arm / "eval" / "memory.jsonl").is_file()
        assert (out_dir / arm / "eval" / "pairs.jsonl").is_file()
        assert (out_dir / arm / "revision" / "revision.jsonl").is_file()
        assert (out_dir / arm / "revision" / "summary.json").is_file()

    rot_summary = json.loads((out_dir / "rotated" / "revision" / "summary.json").read_text())
    assert rot_summary["key_mapping"]["feedback_2901"] == "rotated_2901"
    assert rot_summary["param_fingerprints"]["feedback_2901"] == "fp_11.0"
    assert (out_dir / "manifest.json").is_file()
    assert manifest["arms"]["baseline"]["param_fingerprints"]["feedback_2901"] == "fp_1.0"

    with pytest.raises(FileExistsError):
        coordinate_eval.run_coordinate_eval(
            baseline,
            rotated,
            out_dir=out_dir,
            memory_seeds=(1402,),
            pairs_seeds=(1403,),
            revision_seed=1402,
            revision_n=1,
            delays=(1,),
            fingerprint_fn=lambda p: "fp",
        )


def test_cli_wires_loaders(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _install_revision_mocks(monkeypatch)
    monkeypatch.setattr(
        coordinate_eval,
        "_load_feedback_fit",
        lambda: types.SimpleNamespace(
            load_all=lambda root: {
                "feedback_2901": _dummy_params(1.0),
                "feedback_2902": _dummy_params(2.0),
                "feedback_2903": _dummy_params(3.0),
            }
        ),
    )
    monkeypatch.setattr(
        coordinate_eval,
        "_load_coordinate_fit",
        lambda: types.SimpleNamespace(
            load_all=lambda root: {
                "rotated_2901": _dummy_params(11.0),
                "rotated_2902": _dummy_params(12.0),
                "rotated_2903": _dummy_params(13.0),
            }
        ),
    )
    monkeypatch.setattr(
        coordinate_eval,
        "_load_feedback_eval",
        lambda: types.SimpleNamespace(
            run_eval=lambda policies, *, out_dir, memory_seeds, pairs_seeds, delays: (
                Path(out_dir).mkdir(parents=True, exist_ok=True)
                or (Path(out_dir) / "memory.jsonl").write_text("", encoding="utf-8")
                or (Path(out_dir) / "pairs.jsonl").write_text("", encoding="utf-8")
                or {"memory_rows": 0, "pairs_rows": 0}
            )
        ),
    )
    monkeypatch.setattr(coordinate_eval.read_action, "param_fingerprint", lambda p: "mock_fp")

    out_dir = tmp_path / "cli_out"
    rc = coordinate_eval.main(
        [
            "--baseline",
            str(tmp_path / "base"),
            "--root",
            str(tmp_path / "rot"),
            "--out",
            str(out_dir),
            "--held-out",
        ]
    )
    assert rc == 0
    assert (out_dir / "manifest.json").is_file()

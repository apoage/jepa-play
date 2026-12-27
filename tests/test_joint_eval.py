"""CPU-only unit tests for experiments.joint_eval (DEV/mock fixtures only)."""

from __future__ import annotations

import json
import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict

import pytest

from experiments import joint_eval


def _fake_fits() -> Dict[str, Dict[str, int]]:
    return {k: {"dummy": idx} for idx, k in enumerate(joint_eval.expected_fit_keys())}


def _write_fake_memory_trace(path: Path, *, complete_read: int = 0) -> None:
    rows = [
        {"variant": "selective", "mode": "offline_complete", "reads": 5, "scans": 0},
        {"variant": "main", "mode": "offline_complete", "reads": complete_read, "scans": 0},
        {"variant": "main", "mode": "online_complete", "reads": 0, "scans": 0},
        {"variant": "main", "mode": "offline_gap", "reads": 0, "scans": 0},
        {"variant": "main", "mode": "clean", "reads": 1, "scans": 8},
        {"variant": "main", "mode": "absent", "reads": 1, "scans": 8},
        {"variant": "main", "mode": "conflict", "reads": 1, "scans": 8},
        {"variant": "main", "mode": "spoof", "reads": 1, "scans": 8},
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def test_no_j406_to_j409_imports_at_module_load() -> None:
    for node in ast.parse(Path(joint_eval.__file__).read_text()).body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            assert "joint_" not in ast.unparse(node)


def test_validate_fit_keys() -> None:
    fits = _fake_fits()
    assert joint_eval.validate_fit_keys(fits) == joint_eval.expected_fit_keys()

    missing = dict(fits)
    missing.pop("plain_2901")
    with pytest.raises(ValueError, match="missing"):
        joint_eval.validate_fit_keys(missing)

    extra = dict(fits)
    extra["other_1"] = {}
    with pytest.raises(ValueError, match="extra"):
        joint_eval.validate_fit_keys(extra)


def test_audit_memory_trace_reads(tmp_path: Path) -> None:
    ok_trace = tmp_path / "ok.jsonl"
    _write_fake_memory_trace(ok_trace, complete_read=0)
    ok_audit = joint_eval.audit_memory_trace_reads(ok_trace)
    assert ok_audit["main_episodes"] == 7
    assert ok_audit["total_reads"] == 4
    assert ok_audit["total_scans"] == 32
    assert ok_audit["complete_case_reads"] == 0
    assert ok_audit["zero_complete_case_reads"] is True
    assert ok_audit["reads_by_mode"]["clean"] == 1
    assert ok_audit["reads_by_mode"]["offline_complete"] == 0

    bad_trace = tmp_path / "bad.jsonl"
    _write_fake_memory_trace(bad_trace, complete_read=1)
    bad_audit = joint_eval.audit_memory_trace_reads(bad_trace)
    assert bad_audit["complete_case_reads"] == 1
    assert bad_audit["zero_complete_case_reads"] is False


def test_evaluate_and_write_mocks_and_gates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fits = _fake_fits()
    hashes = {k: f"sha256_{k}" for k in fits}

    def fake_rev_evaluate(**kwargs: Any) -> Dict[str, Any]:
        return {
            "summary": {
                "experiment_id": "J396-revise-eval",
                "seed": kwargs["seed"],
                "n": kwargs["n"],
                "delays": list(kwargs["delays"]),
                "fingerprints": {"inputs_sha256": "fake_inputs_sha"},
                "gate": {
                    "plain": {
                        "passed": True,
                        "fits": {f"plain_{s}": {"passed": True} for s in kwargs["fit_seeds"]},
                    },
                    "stable": {
                        "passed": True,
                        "fits": {f"stable_{s}": {"passed": True} for s in kwargs["fit_seeds"]},
                    },
                },
            },
            "traces": [],
            "inputs": [],
        }

    def fake_rev_write(out_dir: Path, result: Dict[str, Any]) -> None:
        out_dir.mkdir(parents=True, exist_ok=False)
        (out_dir / "summary.json").write_text(
            json.dumps(result["summary"]), encoding="utf-8"
        )
        (out_dir / "traces.jsonl.gz").write_bytes(b"")
        (out_dir / "inputs.jsonl.gz").write_bytes(b"")

    def fake_mem_evaluate(*, params: Any, seeds: Any, trace_file: Path) -> Dict[str, Any]:
        complete_read = 1 if params["dummy"] == 0 else 0  # plain_2901 fails zero-read check
        from itertools import product
        from experiments.memory_world import MODES
        with trace_file.open("x") as f:
            for seed, delay, order, goal, mode in product(seeds, (1, 2, 3), (0, 1), (0, 1), MODES):
                n = complete_read if mode == "offline_complete" else 0
                print(json.dumps(dict(variant="main", mode=mode, seed=seed, delay=delay,
                      order=order, goal=goal, reads=n, scans=0, actions=[6]*n)), file=f)
        return {
            "seeds": list(seeds),
            "verdict": {"pass": True, "ceiling_perfect": True},
        }

    def fake_stream_audit(params: Any, *, seed: int) -> Dict[str, Any]:
        return {"passed": True, "seed": seed, "dummy": params["dummy"]}

    monkeypatch.setattr(
        joint_eval,
        "_load_revise_eval",
        lambda: SimpleNamespace(evaluate=fake_rev_evaluate, _write_outputs=fake_rev_write),
    )
    monkeypatch.setattr(
        joint_eval,
        "_load_memory_eval",
        lambda: SimpleNamespace(evaluate=fake_mem_evaluate),
    )
    monkeypatch.setattr(
        joint_eval,
        "_load_joint_stream",
        lambda: SimpleNamespace(audit=fake_stream_audit),
    )

    out_dir = tmp_path / "out"
    summary = joint_eval.evaluate_and_write(
        fits=fits,
        out_dir=out_dir,
        hashes=hashes,
        revision_seed=1402,
        revision_n=2,
        revision_delays=(1, 2, 3),
        memory_seeds=(1402, 1403),
        stream_seed=1402,
    )

    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "revision" / "summary.json").is_file()
    assert (out_dir / "revision" / "traces.jsonl.gz").is_file()
    assert (out_dir / "revision" / "inputs.jsonl.gz").is_file()
    for key in fits:
        assert (out_dir / "memory" / f"{key}.jsonl").is_file()
        assert (out_dir / "memory" / f"{key}.json").is_file()
        assert (out_dir / "stream" / f"{key}.json").is_file()

    assert summary["gate"]["plain"]["passed"] is False
    assert summary["gate"]["plain"]["zero_complete_case_reads"] is False
    assert summary["gate"]["stable"]["passed"] is True
    assert summary["recommendation"] == "prioritize_stable"

    # Refuse overwrite
    with pytest.raises(FileExistsError):
        joint_eval.evaluate_and_write(fits=fits, out_dir=out_dir, hashes=hashes)

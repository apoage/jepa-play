"""Unit tests for J466-persistence-run using injected DEV mocks (seed 1402)."""

from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Any, Dict, List, Mapping

import pytest

from experiments import persistence_run


def _make_policies(tag: str) -> Dict[str, Dict[str, Any]]:
    return {
        "rotated_2901": {"tag": tag, "seed": 2901, "fixture_seed": 1402},
        "rotated_2902": {"tag": tag, "seed": 2902, "fixture_seed": 1402},
        "rotated_2903": {"tag": tag, "seed": 2903, "fixture_seed": 1402},
    }


def _write_dummy_jsonl(path: Path, count: int, payload: Dict[str, Any]) -> int:
    with path.open("x", encoding="utf-8") as f:
        for idx in range(count):
            row = dict(payload, idx=idx)
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
    return count


def test_constants_match_protocol() -> None:
    assert persistence_run.TAIL_SEED == 464000
    assert persistence_run.TAIL_N == 32
    assert persistence_run.TAIL_DELAYS == (1, 2, 3)
    assert persistence_run.MEMORY_SEEDS == tuple(range(465000, 465016))
    assert len(persistence_run.MEMORY_SEEDS) == 16
    assert persistence_run.MEMORY_DELAYS == (1, 2, 3)
    assert persistence_run.MEMORY_VARIANTS == ("aligned",)


def test_run_eval_delegates_and_writes_four_files(tmp_path: Path) -> None:
    baseline = _make_policies("probe")
    treatment = _make_policies("treatment")
    out_dir = tmp_path / "out_run"

    tail_calls: List[Dict[str, Any]] = []
    mem_calls: List[Dict[str, Any]] = []

    def mock_tail_run(policies: Mapping[str, Any], *, out_path: Path, **kwargs: Any) -> int:
        tail_calls.append({"policies": policies, "out_path": out_path, "kwargs": kwargs})
        return _write_dummy_jsonl(out_path, 6, {"kind": "tail"})

    def mock_mem_run(policies: Mapping[str, Any], *, out_path: Path, **kwargs: Any) -> int:
        mem_calls.append({"policies": policies, "out_path": out_path, "kwargs": kwargs})
        expected = (
            len(policies)
            * len(kwargs["variants"])
            * len(kwargs["seeds"])
            * len(kwargs["delays"])
            * 2  # orders
            * 2  # goals
            * 7  # modes
        )
        return _write_dummy_jsonl(out_path, expected, {"kind": "memory"})

    counts = persistence_run.run_eval(
        baseline,
        treatment,
        out_dir,
        hidden_tail_run_fn=mock_tail_run,
        integrated_memory_fn=mock_mem_run,
        expected_tail_rows=6,
    )

    expected_mem = 3 * 1 * 16 * 3 * 2 * 2 * 7
    assert counts == {
        "probe_tail": 6,
        "treatment_tail": 6,
        "probe_memory": expected_mem,
        "treatment_memory": expected_mem,
    }

    assert {p.name for p in out_dir.iterdir()} == {
        "probe_tail.jsonl",
        "probe_memory.jsonl",
        "treatment_tail.jsonl",
        "treatment_memory.jsonl",
    }

    assert len(tail_calls) == 2
    assert tail_calls[0]["policies"] is baseline
    assert tail_calls[1]["policies"] is treatment
    assert tail_calls[0]["out_path"] == out_dir / "probe_tail.jsonl"
    assert tail_calls[1]["out_path"] == out_dir / "treatment_tail.jsonl"
    assert tail_calls[0]["kwargs"] == {
        "seed": 464000,
        "n": 32,
        "delays": (1, 2, 3),
    }

    assert len(mem_calls) == 2
    assert mem_calls[0]["policies"] is baseline
    assert mem_calls[1]["policies"] is treatment
    assert mem_calls[0]["out_path"] == out_dir / "probe_memory.jsonl"
    assert mem_calls[1]["out_path"] == out_dir / "treatment_memory.jsonl"
    assert mem_calls[0]["kwargs"] == {
        "seeds": tuple(range(465000, 465016)),
        "delays": (1, 2, 3),
        "variants": ("aligned",),
    }


def test_run_eval_refuses_existing_output_dir(tmp_path: Path) -> None:
    out_dir = tmp_path / "existing"
    out_dir.mkdir()
    with pytest.raises(FileExistsError):
        persistence_run.run_eval(
            _make_policies("probe"),
            _make_policies("treatment"),
            out_dir,
            hidden_tail_run_fn=lambda *a, **kw: 1,
            integrated_memory_fn=lambda *a, **kw: 1,
        )


def test_run_eval_rejects_non_aligned_memory_variant(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="aligned only"):
        persistence_run.run_eval(
            _make_policies("probe"),
            _make_policies("treatment"),
            tmp_path / "out",
            memory_variants=("control",),
            hidden_tail_run_fn=lambda *a, **kw: 1,
            integrated_memory_fn=lambda *a, **kw: 1,
        )


def test_run_eval_verifies_counts(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Tail row count mismatch"):
        persistence_run.run_eval(
            _make_policies("probe"),
            _make_policies("treatment"),
            tmp_path / "out_tail_mismatch",
            hidden_tail_run_fn=lambda pol, out_path, **kw: (
                _write_dummy_jsonl(out_path, 4 if out_path.name.startswith("probe") else 5, {})
            ),
            integrated_memory_fn=lambda pol, out_path, **kw: _write_dummy_jsonl(out_path, 1, {}),
            orders=(0,),
            goals=(0,),
            modes=("m0",),
            memory_seeds=(465000,),
            memory_delays=(1,),
            expected_memory_rows=1,
        )

    with pytest.raises(ValueError, match="probe_memory row count mismatch"):
        persistence_run.run_eval(
            _make_policies("probe"),
            _make_policies("treatment"),
            tmp_path / "out_mem_mismatch",
            hidden_tail_run_fn=lambda pol, out_path, **kw: _write_dummy_jsonl(out_path, 2, {}),
            integrated_memory_fn=lambda pol, out_path, **kw: _write_dummy_jsonl(out_path, 1, {}),
            orders=(0,),
            goals=(0,),
            modes=("m0",),
            memory_seeds=(465000,),
            memory_delays=(1,),
        )


def test_cli_loads_once_each_and_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    probe_dir = tmp_path / "probe_dir"
    treatment_dir = tmp_path / "treatment_dir"
    out_dir = tmp_path / "cli_out"
    probe_dir.mkdir()
    treatment_dir.mkdir()

    load_events: List[tuple[str, Any]] = []
    baseline = _make_policies("probe")
    treatment = _make_policies("treatment")

    fake_tail_fit = types.SimpleNamespace(
        load_all=lambda path, curriculum: (
            load_events.append(("tail_fit", (Path(path), curriculum))) or baseline
        )
    )
    fake_persistence_fit = types.SimpleNamespace(
        load_all=lambda path: (
            load_events.append(("persistence_fit", Path(path))) or treatment
        )
    )
    fake_hidden_tail_run = types.SimpleNamespace(
        run_eval=lambda policies, *, out_path, **kw: _write_dummy_jsonl(out_path, 3, {})
    )
    fake_integrated_memory = types.SimpleNamespace(
        run_eval=lambda policies, *, out_path, **kw: _write_dummy_jsonl(
            out_path, len(policies) * 1 * 16 * 3 * 2 * 2 * 7, {}
        )
    )

    monkeypatch.setattr(persistence_run, "_get_tail_fit", lambda: fake_tail_fit)
    monkeypatch.setattr(persistence_run, "_get_persistence_fit", lambda: fake_persistence_fit)
    monkeypatch.setattr(persistence_run, "_get_hidden_tail_run", lambda: fake_hidden_tail_run)
    monkeypatch.setattr(persistence_run, "_get_integrated_memory", lambda: fake_integrated_memory)

    rc = persistence_run.main(
        ["--probe", str(probe_dir), "--treatment", str(treatment_dir), "--out", str(out_dir)]
    )
    assert rc == 0
    assert load_events == [
        ("tail_fit", (probe_dir, "probe")),
        ("persistence_fit", treatment_dir),
    ]
    assert {p.name for p in out_dir.iterdir()} == {
        "probe_tail.jsonl",
        "probe_memory.jsonl",
        "treatment_tail.jsonl",
        "treatment_memory.jsonl",
    }

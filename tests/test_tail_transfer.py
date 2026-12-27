"""Mocked DEV tests for experiments.tail_transfer (J458-tail-transfer)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import pytest

from experiments import tail_transfer as tt

DEV_SEED = 1402


def _make_label_summary(
    *,
    shallow_rate: float = 1.0,
    deep_rate: float = 1.0,
    immediate_rate: float = 1.0,
    unsupported: int = 0,
) -> Dict[str, Any]:
    return {
        "overall": {
            "n": 10,
            "successes": 10,
            "success_rate": 1.0,
            "unsupported": unsupported,
            "timeouts": 0,
            "reads": 10,
            "scans": 10,
            "steps": 50,
            "mean_steps": 5.0,
            "reached_probe_1": 8,
            "reached_probe_1_rate": 0.8,
            "took_probe_1": 8,
            "took_probe_1_rate": 0.8,
            "reached_probe_2": 4,
            "reached_probe_2_rate": 0.4,
            "took_probe_2": 4,
            "took_probe_2_rate": 0.4,
        },
        "by_mode": {
            "immediate": {"n": 2, "success_rate": immediate_rate, "unsupported": 0},
        },
        "pairs": {
            "shallow": {"total": 2, "passed": 2, "rate": shallow_rate},
            "deep": {"total": 2, "passed": 2, "rate": deep_rate},
            "overall": {"total": 4, "passed": 4, "rate": (shallow_rate + deep_rate) / 2.0},
        },
    }


def _make_report(
    *,
    shallow_rate: float = 1.0,
    deep_rate: float = 1.0,
    immediate_rate: float = 1.0,
    unsupported: int = 0,
    probe_ceiling_ok: bool = True,
) -> Dict[str, Any]:
    labels = {
        label: _make_label_summary(
            shallow_rate=shallow_rate,
            deep_rate=deep_rate,
            immediate_rate=immediate_rate,
            unsupported=unsupported,
        )
        for label in tt.MODEL_LABELS
    }
    return {
        "held_out": True,
        "labels": labels,
        "gates": {},
        "probe_ceiling_ok": probe_ceiling_ok,
    }


def _script_row(variant: str = "probe", key: List[Any] | None = None, actions: List[int] | None = None) -> Dict[str, Any]:
    return {
        "policy": "script",
        "variant": variant,
        "key": [0, 1, 0, "shallow_hit"] if key is None else key,
        "actions": [1, 4] if actions is None else actions,
        "outcomes": [0, 0],
        "terminated_by": "ANSWER",
        "reads": 0,
        "scans": 0,
        "invalid": 0,
        "at_goal": True,
    }


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")


def test_run_transfer_eval_passes_with_mocked_dependencies(tmp_path: Path) -> None:
    load_calls: List[tuple[Path, str]] = []
    eval_calls: List[Dict[str, Any]] = []
    score_calls: List[Dict[str, Any]] = []

    script_rows = [_script_row("probe"), _script_row("refuse")]

    def fake_load_all(root: Path, curriculum: str):
        load_calls.append((root, curriculum))
        return {"curriculum": curriculum}

    def fake_run_eval(policies, *, out_path, seed, n, delays):
        eval_calls.append({"curriculum": policies["curriculum"], "seed": seed, "n": n, "delays": delays})
        _write_jsonl(Path(out_path), script_rows)
        return len(script_rows)

    def fake_score_rows(rows, *, held_out, seed, n, delays):
        score_calls.append({"len": len(rows), "held_out": held_out, "seed": seed, "n": n, "delays": delays})
        if len(score_calls) == 1:
            return _make_report(shallow_rate=0.95, deep_rate=0.92, immediate_rate=0.96, unsupported=0)
        return _make_report(shallow_rate=0.50, deep_rate=0.10, immediate_rate=0.96, unsupported=0)

    out_dir = tmp_path / "out"
    report = tt.run_transfer_eval(
        tmp_path / "probe_dir",
        tmp_path / "stop_dir",
        out_dir,
        seed=DEV_SEED,
        n=2,
        delays=(1,),
        held_out=False,
        load_all_fn=fake_load_all,
        run_eval_fn=fake_run_eval,
        score_rows_fn=fake_score_rows,
    )

    assert load_calls == [(tmp_path / "probe_dir", "probe"), (tmp_path / "stop_dir", "stop")]
    assert [c["seed"] for c in eval_calls] == [DEV_SEED, DEV_SEED]
    assert (out_dir / "probe.jsonl").is_file()
    assert (out_dir / "stop.jsonl").is_file()
    assert (out_dir / "report.json").is_file()
    assert report["comparison"]["pass"] is True
    assert report["comparison"]["script_rows_match"] is True
    assert report["comparison"]["probe_ceiling_ok"] is True


def test_invalid_probe_ceiling_fails_gate() -> None:
    probe_rep = _make_report(shallow_rate=1.0, deep_rate=1.0, immediate_rate=1.0, probe_ceiling_ok=False)
    stop_rep = _make_report(shallow_rate=0.0, deep_rate=0.0, immediate_rate=1.0, probe_ceiling_ok=True)
    comp = tt.evaluate_comparison_gates(probe_rep, stop_rep, script_rows_match=True)
    assert comp["probe_ceiling_ok"] is False
    assert comp["all_policies_pass"] is True
    assert comp["pass"] is False


def test_wrong_script_match_fails_gate() -> None:
    rows_a = [_script_row("probe", actions=[1, 4])]
    rows_b = [_script_row("probe", actions=[1, 5])]
    ok, err = tt.check_script_rows_match(rows_a, rows_b)
    assert ok is False
    assert err is not None and "mismatch" in err

    probe_rep = _make_report(shallow_rate=1.0, deep_rate=1.0, immediate_rate=1.0)
    stop_rep = _make_report(shallow_rate=0.0, deep_rate=0.0, immediate_rate=1.0)
    comp = tt.evaluate_comparison_gates(
        probe_rep, stop_rep, script_rows_match=ok, script_match_error=err
    )
    assert comp["script_rows_match"] is False
    assert comp["pass"] is False


@pytest.mark.parametrize(
    "probe_kwargs,stop_deep,expected_flag,expected_diag",
    [
        ({"shallow_rate": 0.89, "deep_rate": 0.95}, 0.0, "shallow_pair_ge_90", "check_loss_allocation"),
        ({"shallow_rate": 0.95, "deep_rate": 0.89}, 0.0, "deep_pair_ge_90", "isolate_missing_recurrent_reuse"),
        ({"shallow_rate": 0.95, "deep_rate": 0.95, "immediate_rate": 0.94}, 0.0, "immediate_ge_95", "transfer_ok"),
        ({"shallow_rate": 0.95, "deep_rate": 0.95, "unsupported": 1}, 0.0, "zero_unsupported", "transfer_ok"),
        ({"shallow_rate": 0.95, "deep_rate": 0.90}, 0.71, "deep_gain_vs_stop_ge_20pp", "transfer_ok"),
    ],
)
def test_threshold_gates_fail_when_below_spec(
    probe_kwargs: Dict[str, Any],
    stop_deep: float,
    expected_flag: str,
    expected_diag: str,
) -> None:
    probe_rep = _make_report(**probe_kwargs)
    stop_rep = _make_report(deep_rate=stop_deep)
    comp = tt.evaluate_comparison_gates(probe_rep, stop_rep, script_rows_match=True)
    assert comp["pass"] is False
    for label in tt.MODEL_LABELS:
        info = comp["per_policy"][label]
        assert info[expected_flag] is False
        assert info["diagnosis"] == expected_diag
        assert info["pass"] is False


def test_refuses_overwrite_existing_out_dir(tmp_path: Path) -> None:
    existing = tmp_path / "existing"
    existing.mkdir()
    with pytest.raises(FileExistsError):
        tt.run_transfer_eval(
            tmp_path / "probe_dir",
            tmp_path / "stop_dir",
            existing,
            seed=DEV_SEED,
            load_all_fn=lambda root, c: {},
            run_eval_fn=lambda *a, **kw: 0,
            score_rows_fn=lambda *a, **kw: _make_report(),
        )


def test_cli_returns_nonzero_on_existing_out_dir(tmp_path: Path) -> None:
    existing = tmp_path / "existing"
    existing.mkdir()
    rc = tt.main(["--probe", str(tmp_path / "p"), "--stop", str(tmp_path / "s"), "--out", str(existing)])
    assert rc == 2

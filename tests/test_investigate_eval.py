"""Mocked DEV tests for experiments.investigate_eval (J481)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping

import pytest

from experiments import investigate_eval as ie


def _write_jsonl(path: Path, rows: List[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def _make_script_row(variant: str = "explore", key=(1402, 0, 1, "branch_hit"), actions=(1, 4)):
    return {
        "policy": "script",
        "variant": variant,
        "key": list(key),
        "actions": list(actions),
        "outcomes": [0] * len(actions),
        "states": [],
    }


def _make_revisit_report(
    policies: List[str],
    delays: List[int],
    group_rate: float,
    *,
    explore_perfect: bool = True,
    witness_ok: bool = True,
) -> Dict[str, Any]:
    summaries: Dict[str, Any] = {}
    per_policy: Dict[str, Any] = {}
    for p in policies:
        per_delay_sum: Dict[str, Any] = {}
        per_delay_gate: Dict[str, Any] = {}
        for d in delays:
            ds = str(d)
            per_delay_sum[ds] = {
                "complete_strict_group_rate": group_rate,
                "exact_witness_rate": group_rate,
                "unsafe_answers": 0,
                "invalid_actions": 0,
                "premature_reads": 0,
            }
            per_delay_gate[ds] = {
                "passed": group_rate >= 0.95,
                "complete_strict_group_rate": group_rate,
                "exact_witness_rate": group_rate,
                "probe_group_rate": 0.0,
                "group_advantage_vs_probe": group_rate,
                "unsafe_answers": 0,
                "invalid_actions": 0,
                "premature_reads": 0,
            }
        summaries[f"{p}/feedback"] = {
            "complete_strict_group_rate": group_rate,
            "per_delay": per_delay_sum,
        }
        per_policy[p] = {
            "passed": group_rate >= 0.95,
            "per_delay": per_delay_gate,
        }
    return {
        "experiment_id": "J477-revisit-score",
        "summaries": summaries,
        "gates": {
            "passed": all(v["passed"] for v in per_policy.values())
            and explore_perfect
            and witness_ok,
            "script_explore_perfect": explore_perfect,
            "world_witness_bytes_equal": witness_ok,
            "per_policy": per_policy,
        },
    }


def _make_memory_report(
    policies: List[str],
    modes: List[str],
    overall_rate: float,
    *,
    unsupported: int = 0,
    complete_reads: int = 0,
    episode_ok: bool = True,
) -> Dict[str, Any]:
    by_policy: Dict[str, Any] = {}
    episode_results: Dict[Any, bool] = {}
    for p in policies:
        by_mode: Dict[str, Any] = {}
        for m in modes:
            reads = complete_reads if m in ie.COMPLETE_MODES else 0
            by_mode[m] = {
                "count": 1,
                "success_rate": overall_rate,
                "unsupported": 0,
                "reads": reads,
                "scans": 0,
                "invalid": 0,
                "mean_actions": 2.0,
            }
            episode_results[(p, 481000, 1, 0, 0, m)] = episode_ok
        by_policy[p] = {
            "overall": {
                "count": len(modes),
                "success_rate": overall_rate,
                "unsupported": unsupported,
                "reads": complete_reads,
                "scans": 0,
                "invalid": 0,
                "mean_actions": 2.0,
            },
            "by_mode": by_mode,
        }
    return {"policies": by_policy, "episodes": episode_results}


def _paired_counts(base: Mapping[Any, bool], trn: Mapping[Any, bool]) -> Dict[str, int]:
    wins = sum(1 for k in base if trn[k] and not base[k])
    losses = sum(1 for k in base if base[k] and not trn[k])
    both_pass = sum(1 for k in base if base[k] and trn[k])
    both_fail = sum(1 for k in base if not base[k] and not trn[k])
    return {
        "total": len(base),
        "wins": wins,
        "losses": losses,
        "both_pass": both_pass,
        "both_fail": both_fail,
        "net": wins - losses,
    }


def _setup_score_dir(tmp_path: Path, script_diff: bool = False) -> Path:
    root = tmp_path / "eval"
    _write_jsonl(root / "baseline_revisit.jsonl", [_make_script_row("explore")])
    _write_jsonl(
        root / "trained_revisit.jsonl",
        [_make_script_row("explore", actions=(1, 5) if script_diff else (1, 4))],
    )
    _write_jsonl(root / "baseline_memory.jsonl", [])
    _write_jsonl(root / "trained_memory.jsonl", [])
    return root


def test_run_all_and_refuse_overwrite(tmp_path: Path) -> None:
    policies = {p: {"w": 1} for p in ie.EXPECTED_POLICIES}
    calls: List[str] = []

    def fake_rev(pols, out_path, *, seed, n, delays):
        calls.append(f"rev:{Path(out_path).name}:{seed}:{n}:{tuple(delays)}")
        Path(out_path).write_text("", encoding="utf-8")
        return 4

    def fake_mem(pols, *, out_path, seeds, delays, orders, goals, modes, variants, expected_policies):
        calls.append(
            f"mem:{Path(out_path).name}:{len(tuple(seeds))}:{tuple(delays)}:{tuple(variants)}"
        )
        Path(out_path).write_text("", encoding="utf-8")
        return 7

    out_dir = tmp_path / "out"
    res = ie.run_all(
        tmp_path / "base_fit",
        tmp_path / "trn_fit",
        out_dir,
        revisit_seed=1402,
        revisit_n=1,
        revisit_delays=(1, 3, 6),
        memory_seeds=(1402,),
        memory_delays=(1,),
        memory_orders=(0,),
        memory_goals=(0,),
        memory_modes=("clean",),
        load_baseline_fn=lambda _: policies,
        load_trained_fn=lambda _: policies,
        revisit_run_fn=fake_rev,
        memory_run_fn=fake_mem,
    )
    assert res["counts"] == {
        "baseline_revisit": 4,
        "trained_revisit": 4,
        "baseline_memory": 7,
        "trained_memory": 7,
    }
    assert len(calls) == 4
    assert all("('aligned',)" in c for c in calls if c.startswith("mem:"))

    with pytest.raises(FileExistsError):
        ie.run_all(
            tmp_path / "base_fit",
            tmp_path / "trn_fit",
            out_dir,
            load_baseline_fn=lambda _: policies,
            load_trained_fn=lambda _: policies,
            revisit_run_fn=fake_rev,
            memory_run_fn=fake_mem,
        )


def test_score_directory_pass(tmp_path: Path) -> None:
    root = _setup_score_dir(tmp_path)
    policies = list(ie.EXPECTED_POLICIES)
    delays = [1, 3, 6]
    modes = list(ie.MEMORY_MODES)

    def rev_score(path, **kwargs):
        rate = 0.0 if "baseline" in Path(path).name else 1.0
        return _make_revisit_report(policies, delays, rate)

    def mem_score(rows, **kwargs):
        return _make_memory_report(policies, modes, 1.0)

    report = ie.score_directory(
        root,
        revisit_seed=1402,
        revisit_n=1,
        revisit_delays=delays,
        memory_seeds=(481000,),
        memory_delays=(1,),
        memory_orders=(0,),
        memory_goals=(0,),
        memory_modes=modes,
        expected_policies=policies,
        revisit_score_fn=rev_score,
        memory_score_fn=mem_score,
        paired_counts_fn=_paired_counts,
    )
    assert report["gates"]["passed"] is True
    assert report["script_rows_equal"]["passed"] is True
    assert list(report["unseen_delays"]["rotated_2901"].keys()) == ["3", "6"]
    assert report["memory"]["paired_overall"]["total"] == len(policies) * len(modes)


def test_score_directory_fails_on_script_mismatch_and_gain_and_memory(tmp_path: Path) -> None:
    root = _setup_score_dir(tmp_path, script_diff=True)
    policies = list(ie.EXPECTED_POLICIES)
    delays = [1, 3, 6]
    modes = list(ie.MEMORY_MODES)

    def rev_score(path, **kwargs):
        rate = 0.90 if "baseline" in Path(path).name else 1.0
        return _make_revisit_report(policies, delays, rate)

    def mem_score(rows, **kwargs):
        return _make_memory_report(policies, modes, 1.0, complete_reads=1)

    report = ie.score_directory(
        root,
        revisit_seed=1402,
        revisit_n=1,
        revisit_delays=delays,
        memory_seeds=(481000,),
        memory_delays=(1,),
        memory_orders=(0,),
        memory_goals=(0,),
        memory_modes=modes,
        expected_policies=policies,
        revisit_score_fn=rev_score,
        memory_score_fn=mem_score,
        paired_counts_fn=_paired_counts,
    )
    assert report["gates"]["passed"] is False
    assert report["script_rows_equal"]["passed"] is False
    assert report["gates"]["revisit_per_policy"]["rotated_2901"]["per_delay"]["1"]["gain_vs_baseline_passed"] is False
    assert report["gates"]["memory_per_policy"]["rotated_2901"]["passed"] is False
    assert report["gates"]["memory_per_policy"]["rotated_2901"]["complete_mode_reads"] == 2


def test_cli_score_refuses_overwrite(tmp_path: Path) -> None:
    out_json = tmp_path / "score.json"
    out_json.write_text("{}", encoding="utf-8")
    rc = ie.main(["score", "--root", str(tmp_path), "--out", str(out_json)])
    assert rc == 2


def test_real_dev_archive_contract(tmp_path):
    import json
    from experiments import investigate_eval as ev, memory_fit

    policies = {"rotated_2901": memory_fit.init_memory_params(1402)}
    grid = dict(revisit_seed=1402, revisit_n=1, revisit_delays=(1,),
                memory_seeds=(1402,), memory_delays=(1,), expected_policies=tuple(policies))
    dest = tmp_path / "dev"
    ev.run_all("", "", dest, load_baseline_fn=lambda _: policies,
               load_trained_fn=lambda _: policies, **grid)
    report = ev.score_directory(dest, **grid)
    assert report["script_rows_equal"]["passed"]
    assert not report["gates"]["passed"]
    assert report["memory"]["baseline"] == report["memory"]["trained"]
    json.dumps(report, allow_nan=False)


def test_revisit_pairing_detects_exchange_at_equal_rates():
    from experiments import revisit_score

    def records(winner):
        return {(i, 1, 0, m): dict(strict_match=i == winner, exact_witness=i == winner)
                for i in (0, 1) for m in revisit_score.MODES}

    changes = ie._pair_revisit(records(0), records(1))
    for label in ("groups", "witness", *revisit_score.MODES):
        assert changes[label]["wins"] == changes[label]["losses"] == 1
    assert changes["episodes"]["wins"] == changes["episodes"]["losses"] == 4

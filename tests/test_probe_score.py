"""DEV tests for experiments/probe_score.py (J350-probe-score).

Uses DEV seed 1402 only and temporary fixtures. No neural imports.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import pytest

from experiments import probe_score

DEV_SEED = 1402
FIT_SEEDS = (2501, 2502, 2503)


def _make_fixture(
    tmp_path: Path,
    *,
    seeds: Sequence[int] = (DEV_SEED,),
    fit_seeds: Sequence[int] = FIT_SEEDS,
    override_action: Dict[Tuple[str, int, int, int, int, int], List[int]] | None = None,
    mutate_meta: Any = None,
    mutate_traces: Any = None,
) -> Path:
    out_dir = tmp_path / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    obs = [f"observed-{s}" for s in fit_seeds]
    shf = [f"shuffled-{s}" for s in fit_seeds]
    rst = [f"reset-{s}" for s in fit_seeds]
    policies = obs + shf + rst + ["script", "repeat"]
    fp = {p: f"fp-{p}" for p in obs + shf}

    traces: List[Dict[str, Any]] = []
    override_action = override_action or {}

    for p in policies:
        for seed in seeds:
            for o1 in (0, 1):
                for g1 in (0, 1):
                    for o2 in (0, 1):
                        for g2 in (0, 1):
                            key = (p, seed, o1, g1, o2, g2)
                            a1 = probe_score.expected_action(o1, g1)
                            a2 = probe_score.expected_action(o2, g2)
                            if key in override_action:
                                acts = list(override_action[key])
                            elif p == "repeat":
                                acts = [a1, a1]
                            elif p.startswith("shuffled-"):
                                # Always miss on stage 1 so shuffled scores 0 groups
                                acts = [3]
                            else:
                                acts = [a1, a2]

                            p0 = probe_score.expected_packet(o1, g1, acts[0])
                            if p0 == 0:
                                acts = [acts[0]]
                                pkts = [0]
                            else:
                                pkts = [1, probe_score.expected_packet(o2, g2, acts[1])]

                            margins = None if p in ("script", "repeat") else [0.5] * len(acts)
                            traces.append(
                                {
                                    "policy": p,
                                    "seed": seed,
                                    "order1": o1,
                                    "goal1": g1,
                                    "order2": o2,
                                    "goal2": g2,
                                    "actions": acts,
                                    "packets": pkts,
                                    "margins": margins,
                                }
                            )

    if mutate_traces is not None:
        mutate_traces(traces)

    meta: Dict[str, Any] = {
        "fingerprints_before": dict(fp),
        "fingerprints_after": dict(fp),
        "seeds": list(seeds),
        "policies": list(policies),
        "total_traces": len(traces),
    }
    if mutate_meta is not None:
        mutate_meta(meta)

    (out_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with (out_dir / "traces.jsonl").open("w", encoding="utf-8") as fh:
        for rec in traces:
            fh.write(json.dumps(rec) + "\n")
    return out_dir


def test_pass_dev_seed_and_diagnostics(tmp_path: Path) -> None:
    out_dir = _make_fixture(tmp_path)
    report = probe_score.score_dir(
        out_dir,
        seeds=(DEV_SEED,),
        min_groups=1,
        min_side_rate=0.90,
        min_margin_groups=1,
    )
    assert report["overall_pass"] is True
    assert report["decision"] == "pass"
    assert report["num_seeds"] == 1
    assert report["total_traces"] == 1 * 16 * 11

    obs_m = report["metrics"]["observed-2501"]
    assert obs_m["groups_passed"] == 1
    assert obs_m["same_side_rate"] == 1.0
    assert obs_m["changed_side_rate"] == 1.0
    assert obs_m["first_rate"] == 1.0
    assert obs_m["second_rate"] == 1.0
    assert obs_m["second_conditional_rate"] == 1.0
    assert obs_m["second_wrong_repeating_first"] == 0
    assert obs_m["repeat_count"] == 8
    assert obs_m["changed_count"] == 8
    assert obs_m["invalid_actions"] == 0
    assert obs_m["total_calls"] == 32

    rep_m = report["metrics"]["repeat"]
    assert rep_m["groups_passed"] == 0
    assert rep_m["second_wrong_repeating_first"] == 8


def test_threshold_boundary_and_decisions(tmp_path: Path) -> None:
    # Fail observed_beats_repeat when min_margin_groups=2 (1 - 0 < 2)
    out_dir = _make_fixture(tmp_path / "m")
    report = probe_score.score_dir(
        out_dir,
        seeds=(DEV_SEED,),
        min_groups=1,
        min_side_rate=0.90,
        min_margin_groups=2,
    )
    assert report["overall_pass"] is False
    assert report["gates"]["observed_beats_repeat"] is False
    assert report["gates"]["reset_min_groups"] is True
    assert report["decision"] == "fail_with_reset_success"

    # Fail reset_min_groups -> reset_failed_unresolved
    report2 = probe_score.score_dir(
        out_dir,
        seeds=(DEV_SEED,),
        min_groups=2,
        min_side_rate=0.90,
        min_margin_groups=1,
    )
    assert report2["overall_pass"] is False
    assert report2["gates"]["reset_min_groups"] is False
    assert report2["decision"] == "reset_failed_unresolved"


def test_no_neural_imports() -> None:
    code = (
        "import sys; import experiments.probe_score; "
        "bad = [m for m in ('jax', 'equinox', 'optax', 'numpy', 'torch') if m in sys.modules]; "
        "assert not bad, f'unexpected imports: {bad}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_standalone_script_and_module_error_on_bad_dir(tmp_path: Path) -> None:
    bad = tmp_path / "empty"
    bad.mkdir()
    p1 = subprocess.run(
        [sys.executable, "experiments/probe_score.py", str(bad)],
        capture_output=True,
        text=True,
        check=False,
    )
    p2 = subprocess.run(
        [sys.executable, "-m", "experiments.probe_score", str(bad)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p1.returncode != 0
    assert p2.returncode != 0


def test_meta_fingerprint_mismatch(tmp_path: Path) -> None:
    def corrupt(meta: Dict[str, Any]) -> None:
        meta["fingerprints_after"]["observed-2501"] = "different"

    out_dir = _make_fixture(tmp_path, mutate_meta=corrupt)
    with pytest.raises(probe_score.VerificationError, match="fingerprints"):
        probe_score.score_dir(out_dir, seeds=(DEV_SEED,))


def test_meta_extra_fingerprint_key(tmp_path: Path) -> None:
    def corrupt(meta: Dict[str, Any]) -> None:
        meta["fingerprints_before"]["reset-2501"] = "bad"
        meta["fingerprints_after"]["reset-2501"] = "bad"

    out_dir = _make_fixture(tmp_path, mutate_meta=corrupt)
    with pytest.raises(probe_score.VerificationError, match="keys mismatch"):
        probe_score.score_dir(out_dir, seeds=(DEV_SEED,))


def test_duplicate_trace(tmp_path: Path) -> None:
    def corrupt(traces: List[Dict[str, Any]]) -> None:
        traces.append(dict(traces[0]))

    out_dir = _make_fixture(tmp_path, mutate_traces=corrupt)
    with pytest.raises(probe_score.VerificationError, match="total_traces|duplicate"):
        probe_score.score_dir(out_dir, seeds=(DEV_SEED,))


def test_wrong_parity_packet(tmp_path: Path) -> None:
    def corrupt(traces: List[Dict[str, Any]]) -> None:
        traces[0]["packets"][0] = 1 - traces[0]["packets"][0]

    out_dir = _make_fixture(tmp_path, mutate_traces=corrupt)
    with pytest.raises(probe_score.VerificationError, match="packet"):
        probe_score.score_dir(out_dir, seeds=(DEV_SEED,))


def test_first_miss_must_terminate(tmp_path: Path) -> None:
    def corrupt(traces: List[Dict[str, Any]]) -> None:
        for rec in traces:
            if rec["policy"] == "shuffled-2501":
                rec["actions"] = [3, 1]
                rec["packets"] = [0, 0]
                rec["margins"] = [0.1, 0.2]
                break

    out_dir = _make_fixture(tmp_path, mutate_traces=corrupt)
    with pytest.raises(probe_score.VerificationError, match="terminate"):
        probe_score.score_dir(out_dir, seeds=(DEV_SEED,))


def test_non_finite_margin(tmp_path: Path) -> None:
    def corrupt(traces: List[Dict[str, Any]]) -> None:
        traces[0]["margins"][0] = float("nan")

    out_dir = _make_fixture(tmp_path, mutate_traces=corrupt)
    with pytest.raises(probe_score.VerificationError, match="finite"):
        probe_score.score_dir(out_dir, seeds=(DEV_SEED,))


def test_script_margins_must_be_null(tmp_path: Path) -> None:
    def corrupt(traces: List[Dict[str, Any]]) -> None:
        for rec in traces:
            if rec["policy"] == "script":
                rec["margins"] = [1.0, 1.0]
                break

    out_dir = _make_fixture(tmp_path, mutate_traces=corrupt)
    with pytest.raises(probe_score.VerificationError, match="null"):
        probe_score.score_dir(out_dir, seeds=(DEV_SEED,))


def test_first_action_depends_on_hidden_second_factor(tmp_path: Path) -> None:
    # For observed-2501, change first action only when (o2=1, g2=1)
    overrides = {
        ("observed-2501", DEV_SEED, 0, 0, 1, 1): [2, 1],
    }
    out_dir = _make_fixture(tmp_path, override_action=overrides)
    with pytest.raises(probe_score.VerificationError, match="hidden second"):
        probe_score.score_dir(out_dir, seeds=(DEV_SEED,))


def test_reset_second_depends_on_first_factor(tmp_path: Path) -> None:
    # For reset-2501, when (o2=0, g2=0), pick different action for (o1=0,g1=0) vs (o1=1,g1=0)
    overrides = {
        ("reset-2501", DEV_SEED, 0, 0, 0, 0): [1, 2],
    }
    out_dir = _make_fixture(tmp_path, override_action=overrides)
    with pytest.raises(probe_score.VerificationError, match="Reset second action"):
        probe_score.score_dir(out_dir, seeds=(DEV_SEED,))

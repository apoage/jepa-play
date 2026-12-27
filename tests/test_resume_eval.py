"""Tests for J382-resume-eval using DEV 1402 and mocks only."""

from __future__ import annotations

import gzip
from copy import deepcopy
import numpy as np
import json
from pathlib import Path
from typing import Any, Dict

import pytest

from experiments import branch_rearm, rearm_world
from experiments import resume_eval as j382


def _mock_loader(root: Path, arm: str, seed: int, *, initial: bool = False) -> Dict[str, Any]:
    """Return mock params derived from branch_rearm without touching disk or fitting."""
    if arm == "true" and not initial:
        return branch_rearm.build(edited=True)
    return branch_rearm.build(edited=False)


def test_dev_evaluate_with_mock_loader(tmp_path: Path, monkeypatch) -> None:
    def unexpected_loader(*args, **kwargs):
        pytest.fail("Mock evaluation called the real loader")

    monkeypatch.setattr(j382, "_default_load_frozen", unexpected_loader)
    out_dir = tmp_path / "dev_out"
    summary = j382.evaluate(
        root=tmp_path / "unused_root",
        out=out_dir,
        held_out=False,
        loader=_mock_loader,
        seed=j382.DEV_SEED,
        n=j382.DEV_N,
        fit_seeds=(2801,),
        branch_rearm_mod=branch_rearm,
        rearm_world_mod=rearm_world,
    )

    assert (out_dir / "summary.json").exists()
    assert (out_dir / "traces.jsonl.gz").exists()
    assert summary["experiment_id"] == "J382-resume-eval"
    assert summary["seed"] == 1402
    assert summary["partner_seed"] == 2402
    assert summary["n"] == 2
    assert summary["cases_per_arm"] == 96


    for path, value in [
        ("fits", {}), ("experiment_id", "other"), ("cases_per_arm", 1),
        ("controls.edited.invalid_ops", -1), ("controls.edited.joint_rate", 0.125),
        ("controls.edited.by_stratum", {}), ("fits.2801.gain_vs_initial_groups", 999),
        ("all_primary_passed", not summary["all_primary_passed"]),
    ]:
        broken = deepcopy(summary)
        obj = broken
        *parents, field = path.split(".")
        for parent in parents:
            obj = obj[parent]
        obj[field] = value
        with pytest.raises(ValueError):
            j382.validate_summary(broken)

    for mutation in ("duplicate", "absent", "outside"):
        broken = deepcopy(summary)
        cases = broken["alias_vectors"]["cases"]
        if mutation == "duplicate":
            cases[1] = deepcopy(cases[0])
        elif mutation == "absent":
            cases.pop()
        else:
            cases[0]["key"][0] = 9999
        with pytest.raises(ValueError):
            j382.validate_summary(broken)
    for field, corrupt in (("sha256", "z" * 64), ("shapes", {}), ("dtypes", {})):
        broken = deepcopy(summary)
        broken["policy_fingerprints"]["fit_2801_true"][field] = corrupt
        with pytest.raises(ValueError, match="Malformed policy fingerprint"):
            j382.validate_summary(broken)

    # Alias vectors derived from actual worlds
    assert summary["alias_vectors"]["total_cases"] == 96
    assert summary["alias_vectors"]["all_exact_match"] is True

    # Policy fingerprints present for controls and fit policies
    fps = summary["policy_fingerprints"]
    for pid in ("edited", "original", "fit_2801_initial", "fit_2801_true", "fit_2801_shuffled", "fit_2801_true_return_reset"):
        assert pid in fps
        assert len(fps[pid]["sha256"]) == 64

    # Check streamed traces.jsonl.gz contains unique policy IDs and replay_ok
    expected_policies = {
        "edited",
        "original",
        "external_reset",
        "edited_return_reset",
        "scripted",
        "fixed_left",
        "fit_2801_initial",
        "fit_2801_true",
        "fit_2801_shuffled",
        "fit_2801_true_return_reset",
    }
    counts: Dict[str, int] = {}
    with gzip.open(out_dir / "traces.jsonl.gz", "rt", encoding="utf-8") as tf:
        for line in tf:
            rec = json.loads(line)
            arm = rec["arm"]
            counts[arm] = counts.get(arm, 0) + 1
            assert rec["replay_ok"] is True

    assert set(counts.keys()) == expected_policies
    assert all(c == 96 for c in counts.values())

    # Validate summary on disk
    loaded = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    j382.validate_summary(loaded)


def test_refuses_overwrite_and_held_out_overrides(tmp_path: Path) -> None:
    existing = tmp_path / "exists"
    existing.mkdir()
    with pytest.raises(FileExistsError):
        j382.evaluate(root=tmp_path, out=existing, loader=_mock_loader)

    with pytest.raises(ValueError, match="disallows"):
        j382.evaluate(root=tmp_path, out=tmp_path / "new", held_out=True, seed=1402, loader=_mock_loader)

    with pytest.raises(ValueError, match="disallows"):
        j382.evaluate(root=tmp_path, out=tmp_path / "new2", held_out=True, n=2, loader=_mock_loader)


def test_rejects_incomplete_case_grid(tmp_path: Path) -> None:
    class _TruncatedWorld:
        pack_next = staticmethod(rearm_world.pack_next)

        @staticmethod
        def cases(seed: int, n: int):
            all_cases = list(rearm_world.cases(seed, n))
            return iter(all_cases[:-1])

    with pytest.raises(ValueError, match="Incomplete or duplicated"):
        j382.evaluate(
            root=tmp_path,
            out=tmp_path / "bad_grid",
            loader=_mock_loader,
            seed=j382.DEV_SEED,
            n=j382.DEV_N,
            fit_seeds=(2801,),
            branch_rearm_mod=branch_rearm,
            rearm_world_mod=_TruncatedWorld,
        )


def test_validate_summary_rejects_malformed() -> None:
    with pytest.raises(ValueError, match="missing top-level key"):
        j382.validate_summary({})

    bad_arm = {k: 0 for k in j382.REQUIRED_ARM_KEYS}
    bad_arm["cases"] = 10
    bad_arm["groups_total"] = 2
    bad_arm["groups_all_correct"] = 3  # invalid: > groups_total
    bad_arm["joint_correct"] = 5
    bad_arm["joint_rate"] = 0.5
    with pytest.raises(ValueError, match="groups_all_correct > groups_total"):
        j382._validate_arm_summary("edited", bad_arm)


@pytest.mark.parametrize("defect", ["missing", "shape", "range", "dtype"])
def test_bad_parameters_rejected_before_cases(tmp_path, monkeypatch, defect):
    def loader(*args, **kwargs):
        p = dict(branch_rearm.build())
        if defect == "missing":
            p.pop("w1")
        elif defect == "shape":
            p["h0"] = np.zeros(1, dtype=np.float32)
        elif defect == "range":
            p["h0"] = np.full(32, 2, dtype=np.float32)
        else:
            p["h0"] = np.zeros(32, dtype=np.float64)
        return p

    def unexpected_cases(*args):
        pytest.fail("Generated cases before validating parameters")

    monkeypatch.setattr(rearm_world, "cases", unexpected_cases)
    with pytest.raises(ValueError):
        j382.evaluate(root=tmp_path, out=tmp_path / "out", loader=loader)

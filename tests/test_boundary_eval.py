"""Tests for experiments.boundary_eval (J353-boundary-eval)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import boundary_eval as be
from experiments import probe_pair as pp
from experiments import probe_score as ps
from experiments import sensor_world as sw
from jepa_play import read_action

DEV_SEEDS: Tuple[int, ...] = (1402,)
DEV_FIT_SEEDS: Tuple[int, ...] = (2501, 2502)


def _make_fake_params(seed: int) -> Dict[str, jax.Array]:
    rng = np.random.default_rng(seed)
    params: Dict[str, jax.Array] = {}
    for key, shape in read_action.PARAM_SHAPES.items():
        if key == "h0":
            arr = rng.uniform(-0.2, 0.2, size=shape).astype(np.float32)
        elif key == "read_b":
            arr = np.array([-5.0], dtype=np.float32)
        else:
            arr = (rng.standard_normal(shape) * 0.05).astype(np.float32)
        params[key] = jnp.asarray(arr, dtype=jnp.float32)
    read_action.validate_params(params)
    return params


class _MockBoundaryFit:
    def __init__(self, fit_seeds: Tuple[int, ...] = DEV_FIT_SEEDS) -> None:
        self.arms: Dict[str, Dict[int, Dict[str, jax.Array]]] = {
            "carry": {s: _make_fake_params(100 + s) for s in fit_seeds},
            "restart": {s: _make_fake_params(200 + s) for s in fit_seeds},
        }
        self.calls: List[Tuple[Path, str]] = []

    def load_frozen(self, root: Path, arm: str) -> Dict[int, Dict[str, jax.Array]]:
        self.calls.append((Path(root), arm))
        return self.arms[arm]


def _write_synthetic_run(
    out_dir: Path,
    *,
    seeds: Tuple[int, ...] = DEV_SEEDS,
    fit_seeds: Tuple[int, ...] = DEV_FIT_SEEDS,
    carry_fail_first_seeds: Dict[int, int] | None = None,
    carry_fail_second_seeds: Dict[int, int] | None = None,
    restart_fail_first_seeds: Dict[int, int] | None = None,
    restart_fail_second_seeds: Dict[int, int] | None = None,
    reset_always_miss: bool = False,
) -> Path:
    """Write a valid synthetic OUT directory for threshold and invariant tests."""
    out_dir.mkdir(parents=True, exist_ok=True)
    carry_p, restart_p, reset_carry_p, reset_restart_p, all_policies = (
        be._expected_policy_names(fit_seeds)
    )
    fp = {p: f"fp-{p}" for p in (carry_p + restart_p)}

    carry_ff = carry_fail_first_seeds or {}
    carry_fs = carry_fail_second_seeds or {}
    restart_ff = restart_fail_first_seeds or {}
    restart_fs = restart_fail_second_seeds or {}

    traces = []
    for p in all_policies:
        for s_idx, s in enumerate(seeds):
            for o1 in (0, 1):
                for g1 in (0, 1):
                    for o2 in (0, 1):
                        for g2 in (0, 1):
                            exp1 = ps.expected_action(o1, g1)
                            exp2 = ps.expected_action(o2, g2)
                            wrong1 = 1 if exp1 == 2 else 2
                            wrong2 = 1 if exp2 == 2 else 2

                            a1 = exp1
                            a2 = exp2
                            is_neural = p not in ("script", "repeat")

                            if p == "repeat":
                                a2 = exp1
                            elif p.startswith("carry-"):
                                fs = int(p.split("-")[1])
                                if s_idx < carry_ff.get(fs, 0) and (o1, g1) == (0, 0):
                                    a1 = wrong1
                                elif s_idx < carry_fs.get(fs, 0) and (o2, g2) == (0, 0):
                                    a2 = wrong2
                            elif p.startswith("restart-"):
                                fs = int(p.split("-")[1])
                                if s_idx < restart_ff.get(fs, 0) and (o1, g1) == (0, 0):
                                    a1 = wrong1
                                elif s_idx < restart_fs.get(fs, 0) and (o2, g2) == (0, 0):
                                    a2 = wrong2
                            elif p.startswith("reset-carry-"):
                                fs = int(p.split("-")[2])
                                if s_idx < carry_ff.get(fs, 0) and (o1, g1) == (0, 0):
                                    a1 = wrong1
                                if reset_always_miss:
                                    a2 = wrong2
                            elif p.startswith("reset-restart-"):
                                fs = int(p.split("-")[2])
                                if s_idx < restart_ff.get(fs, 0) and (o1, g1) == (0, 0):
                                    a1 = wrong1
                                if reset_always_miss:
                                    a2 = wrong2

                            pkt1 = ps.expected_packet(o1, g1, a1)
                            if pkt1 == 1:
                                pkt2 = ps.expected_packet(o2, g2, a2)
                                actions = [a1, a2]
                                packets = [1, pkt2]
                                margins = [1.0, 1.0] if is_neural else None
                            else:
                                actions = [a1]
                                packets = [0]
                                margins = [0.5] if is_neural else None

                            traces.append(
                                {
                                    "policy": p,
                                    "seed": s,
                                    "order1": o1,
                                    "goal1": g1,
                                    "order2": o2,
                                    "goal2": g2,
                                    "actions": actions,
                                    "packets": packets,
                                    "margins": margins,
                                }
                            )

    meta = {
        "fingerprints_before": fp,
        "fingerprints_after": dict(fp),
        "seeds": list(seeds),
        "policies": list(all_policies),
        "total_traces": len(traces),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with (out_dir / "traces.jsonl").open("w", encoding="utf-8") as fh:
        for tr in traces:
            fh.write(json.dumps(tr) + "\n")
    return out_dir


def test_evaluate_dev_fixture_with_mock_loader(tmp_path: Path) -> None:
    mock_bf = _MockBoundaryFit(DEV_FIT_SEEDS)
    out_dir = tmp_path / "out"
    root = tmp_path / "root"

    summary = be.evaluate(
        root,
        out_dir,
        seeds=DEV_SEEDS,
        fit_seeds=DEV_FIT_SEEDS,
        probe_pair=pp,
        boundary_fit=mock_bf,
        sensor_world=sw,
    )

    assert mock_bf.calls == [(root, "carry"), (root, "restart")]
    assert (out_dir / "meta.json").is_file()
    assert (out_dir / "traces.jsonl").is_file()
    assert (out_dir / "summary.json").is_file()

    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    expected_policies = {
        "carry-2501",
        "restart-2501",
        "reset-carry-2501",
        "reset-restart-2501",
        "carry-2502",
        "restart-2502",
        "reset-carry-2502",
        "reset-restart-2502",
        "script",
        "repeat",
    }
    assert set(meta["policies"]) == expected_policies
    assert meta["fingerprints_before"] == meta["fingerprints_after"]
    assert set(meta["fingerprints_before"].keys()) == {
        "carry-2501",
        "restart-2501",
        "carry-2502",
        "restart-2502",
    }
    assert meta["total_traces"] == len(DEV_SEEDS) * 16 * len(expected_policies)

    assert summary["metrics"]["script"]["groups_passed"] == len(DEV_SEEDS)
    assert summary["metrics"]["repeat"]["groups_passed"] == 0
    assert summary["gates"]["script_perfect"] is True
    assert summary["gates"]["repeat_zero"] is True
    for key in (
        "second_conditional_rate",
        "second_wrong_repeating_first",
        "total_calls",
        "non_probe_actions",
    ):
        assert key in summary["metrics"]["carry-2501"]

    with pytest.raises(FileExistsError):
        be.evaluate(
            root,
            out_dir,
            seeds=DEV_SEEDS,
            fit_seeds=DEV_FIT_SEEDS,
            probe_pair=pp,
            boundary_fit=mock_bf,
            sensor_world=sw,
        )


def test_reject_empty_and_duplicate_factors(tmp_path: Path) -> None:
    mock_bf = _MockBoundaryFit(DEV_FIT_SEEDS)
    with pytest.raises(ValueError, match="seeds"):
        be.evaluate(tmp_path / "r", tmp_path / "o1", seeds=(), fit_seeds=DEV_FIT_SEEDS, boundary_fit=mock_bf)
    with pytest.raises(ValueError, match="fit_seeds"):
        be.evaluate(tmp_path / "r", tmp_path / "o2", seeds=DEV_SEEDS, fit_seeds=(), boundary_fit=mock_bf)
    with pytest.raises(ValueError, match="seeds"):
        be.evaluate(tmp_path / "r", tmp_path / "o3", seeds=(1402, 1402), fit_seeds=DEV_FIT_SEEDS, boundary_fit=mock_bf)
    with pytest.raises(be.VerificationError, match="fit_seeds"):
        be.score_dir(tmp_path / "nonexistent", seeds=DEV_SEEDS, fit_seeds=())
    with pytest.raises(be.VerificationError, match="seeds"):
        be.score_dir(tmp_path / "nonexistent", seeds=(), fit_seeds=DEV_FIT_SEEDS)


def test_threshold_boundaries_absolute_and_relative_gates(tmp_path: Path) -> None:
    seeds = tuple(351800 + 2 * i for i in range(4))
    fit_seeds = (2501,)

    # Pass both gates even when reset policies miss everything (reset is descriptive only).
    pass_dir = _write_synthetic_run(
        tmp_path / "pass",
        seeds=seeds,
        fit_seeds=fit_seeds,
        restart_fail_second_seeds={2501: 2},
        reset_always_miss=True,
    )
    report = be.score_dir(
        pass_dir,
        seeds=seeds,
        fit_seeds=fit_seeds,
        min_groups=4,
        min_side_rate=0.90,
        min_first_rate=0.99,
        min_margin_groups=2,
        max_first_drop=1,
    )
    assert report["gates"]["absolute_gate"] is True
    assert report["gates"]["relative_gate"] is True
    assert report["overall_pass"] is True

    # Fail relative gate when carry margin over restart is below min_margin_groups.
    rel_fail = be.score_dir(
        pass_dir,
        seeds=seeds,
        fit_seeds=fit_seeds,
        min_groups=4,
        min_side_rate=0.90,
        min_first_rate=0.99,
        min_margin_groups=3,
        max_first_drop=1,
    )
    assert rel_fail["gates"]["absolute_gate"] is True
    assert rel_fail["gates"]["carry_beats_restart"] is False
    assert rel_fail["gates"]["relative_gate"] is False
    assert rel_fail["overall_pass"] is False

    # Fail absolute gate on first_rate while relative gate still passes.
    first_drop_dir = _write_synthetic_run(
        tmp_path / "first_drop",
        seeds=seeds,
        fit_seeds=fit_seeds,
        carry_fail_first_seeds={2501: 1},
        restart_fail_first_seeds={2501: 1},
        restart_fail_second_seeds={2501: 3},
    )
    abs_fail = be.score_dir(
        first_drop_dir,
        seeds=seeds,
        fit_seeds=fit_seeds,
        min_groups=3,
        min_side_rate=0.50,
        min_first_rate=0.99,
        min_margin_groups=2,
        max_first_drop=0,
    )
    assert abs_fail["gates"]["carry_first_rate"] is False
    assert abs_fail["gates"]["absolute_gate"] is False
    assert abs_fail["gates"]["relative_gate"] is True
    assert abs_fail["overall_pass"] is False


def test_malformed_traces_and_reset_invariant_rejected(tmp_path: Path) -> None:
    fit_seeds = (2501,)
    base_dir = _write_synthetic_run(tmp_path / "bad_reset", seeds=DEV_SEEDS, fit_seeds=fit_seeds)
    traces_path = base_dir / "traces.jsonl"
    rows = [json.loads(line) for line in traces_path.read_text(encoding="utf-8").splitlines()]

    # Corrupt reset-carry-2501 first action for one prefix (o1=0, g1=0) while keeping parity valid.
    for row in rows:
        if row["policy"] == "reset-carry-2501" and row["order1"] == 0 and row["goal1"] == 0:
            row["actions"] = [2]
            row["packets"] = [0]
            row["margins"] = [0.1]
    traces_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    with pytest.raises(be.VerificationError, match="Reset first action mismatch"):
        be.score_dir(base_dir, seeds=DEV_SEEDS, fit_seeds=fit_seeds)

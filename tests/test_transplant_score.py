"""Unit tests for experiments.transplant_score (J331)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pytest

from experiments import memory_fit
from experiments import revision_eval
from experiments import revision_fit
from experiments import revision_world
from experiments import transplant_score as ts


def _write_arm_dir(
    out_dir: Path,
    *,
    fit_seeds: Tuple[int, ...],
    seeds: Tuple[int, ...],
    delay_pairs: Tuple[Tuple[int, int], ...],
    fit_exact_mask: Dict[Tuple[int, int, int, int], bool] | None = None,
    fingerprint_unchanged: bool = True,
    unsupported_key: Tuple[str, int, int, int, int, int, str] | None = None,
    wrong_action_key: Tuple[str, int, int, int, int, int, str] | None = None,
    script_exact: bool = True,
    keep_initial_exact: bool = False,
    duplicate_first: bool = False,
    drop_last: bool = False,
    bad_action_domain: bool = False,
    faulty_read_key: Tuple[str, int, int, int, int, int, str] | None = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    records: List[dict] = []
    policies = [f"fit_{s}" for s in fit_seeds] + list(revision_eval.SCRIPT_VARIANTS)

    for pname in policies:
        for seed in seeds:
            for d1, d2 in delay_pairs:
                for order in ts.ORDERS:
                    for goal in ts.GOALS:
                        for mode in ts.MODES:
                            demo = list(revision_world.demo_actions(d1, d2, order, goal, mode))
                            reads = 1 if mode in revision_eval.READ_REQUIRED_MODES else 0
                            if pname.startswith("fit_"):
                                fs = int(pname.split("_")[1])
                                ok = (
                                    True
                                    if fit_exact_mask is None
                                    else bool(fit_exact_mask.get((fs, seed, d1, d2), True))
                                )
                                acts = demo if ok else [0]
                            elif pname == "script":
                                ok = script_exact
                                acts = demo if ok else [0]
                            elif pname == "keep_initial":
                                ok = keep_initial_exact
                                acts = demo if ok else [0]
                            else:
                                ok = False
                                acts = [0]

                            key = (pname, seed, d1, d2, order, goal, mode)
                            if wrong_action_key == key:
                                acts = list(demo)
                                acts[-1] = (acts[-1] + 1) % 7
                                ok = True  # success=True but action list != demo_actions
                            if bad_action_domain:
                                acts = [99]
                                bad_action_domain = False
                            if faulty_read_key == key:
                                reads = 2 if mode in revision_eval.READ_REQUIRED_MODES else 1

                            rec = {
                                "policy": pname,
                                "seed": seed,
                                "d1": d1,
                                "d2": d2,
                                "order": order,
                                "goal": goal,
                                "mode": mode,
                                "actions": acts,
                                "outcomes": [0] * len(acts),
                                "success": ok,
                                "unsupported": unsupported_key == key,
                                "reads": reads,
                                "scans": 0,
                                "invalid": 0,
                                "termination": "ANSWER",
                                "at_goal": ok,
                                "fork_choice": 0,
                            }
                            records.append(rec)

    if duplicate_first:
        records.append(dict(records[0]))
    if drop_last:
        records.pop()

    with (out_dir / "traces.jsonl").open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")

    fp_before = {str(s): f"fp_{s}" for s in fit_seeds}
    fp_after = dict(fp_before)
    if not fingerprint_unchanged:
        fp_after[str(fit_seeds[0])] = "fp_changed"

    summary = {
        "seeds": list(seeds),
        "delay_pairs": [list(p) for p in delay_pairs],
        "fingerprints": {
            "before": fp_before,
            "after": fp_after,
            "unchanged": fingerprint_unchanged,
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary) + "\n", encoding="utf-8")
    return out_dir


def test_precheck_dev_seed_1402() -> None:
    batch = revision_fit.training_batch(seeds=(1402,))
    params = memory_fit.init_memory_params(17)
    count = ts.precheck(params, batch)
    assert isinstance(count, int)
    assert count == 0


def test_precheck_rejects_bad_group_order() -> None:
    batch = revision_fit.training_batch(seeds=(1402,))
    bad_groups = np.zeros_like(batch.groups)
    bad_groups[0] = 1
    bad_batch = dataclasses.replace(batch, groups=bad_groups)
    with pytest.raises(ValueError, match="groups"):
        ts.precheck(memory_fit.init_memory_params(17), bad_batch)


def test_score_gate_pass_and_boundaries(tmp_path: Path) -> None:
    fit_seeds = (2501, 2502)
    seeds = (1402, 1403)
    pairs = ((1, 1), (1, 2))
    # transfer: all 8 groups exact; aligned/sham: 0 groups exact -> delta=8
    zero_mask = {(fs, s, d1, d2): False for fs in fit_seeds for s in seeds for d1, d2 in pairs}
    paths = {
        "transfer": _write_arm_dir(tmp_path / "transfer", fit_seeds=fit_seeds, seeds=seeds, delay_pairs=pairs),
        "aligned": _write_arm_dir(tmp_path / "aligned", fit_seeds=fit_seeds, seeds=seeds, delay_pairs=pairs, fit_exact_mask=zero_mask),
        "sham": _write_arm_dir(tmp_path / "sham", fit_seeds=fit_seeds, seeds=seeds, delay_pairs=pairs, fit_exact_mask=zero_mask),
    }
    res = ts.score(
        paths,
        fresh=False,
        fit_seeds=fit_seeds,
        delay_pairs=pairs,
        expected_seeds=seeds,
        min_groups_per_pair=2,
        advantage_threshold=8,
    )
    assert res["gate"] is True
    assert res["paired_wins_losses"]["transfer_vs_aligned"]["delta"] == 8
    assert res["paired_wins_losses"]["transfer_vs_sham"]["delta"] == 8
    assert res["unsupported"] == {"aligned": 0, "transfer": 0, "sham": 0}

    # Exact threshold boundary: advantage_threshold=9 must fail.
    res_fail = ts.score(
        paths,
        fresh=False,
        fit_seeds=fit_seeds,
        delay_pairs=pairs,
        expected_seeds=seeds,
        min_groups_per_pair=2,
        advantage_threshold=9,
    )
    assert res_fail["gate"] is False
    assert any("delta=8<9" in f for f in res_fail["failures"])


def test_score_exact_vs_success_and_unsupported_and_reads(tmp_path: Path) -> None:
    fit_seeds = (2501,)
    seeds = (1402,)
    pairs = ((1, 1),)
    wrong_key = ("fit_2501", 1402, 1, 1, 0, 0, "flip")
    paths = {
        "transfer": _write_arm_dir(
            tmp_path / "transfer",
            fit_seeds=fit_seeds,
            seeds=seeds,
            delay_pairs=pairs,
            wrong_action_key=wrong_key,
            unsupported_key=wrong_key,
            faulty_read_key=wrong_key,
        ),
        "aligned": _write_arm_dir(tmp_path / "aligned", fit_seeds=fit_seeds, seeds=seeds, delay_pairs=pairs),
        "sham": _write_arm_dir(tmp_path / "sham", fit_seeds=fit_seeds, seeds=seeds, delay_pairs=pairs),
    }
    res = ts.score(
        paths,
        fresh=False,
        fit_seeds=fit_seeds,
        delay_pairs=pairs,
        expected_seeds=seeds,
        min_groups_per_pair=1,
        advantage_threshold=0,
    )
    assert res["gate"] is False
    assert res["arms"]["transfer"]["total_exact_groups"] == 0
    assert res["unsupported"]["transfer"] == 1
    assert res["faulty_reads"]["transfer"] == 1


def test_score_invalid_coverage_duplicates_domain_and_fingerprints(tmp_path: Path) -> None:
    fit_seeds = (2501,)
    seeds = (1402,)
    pairs = ((1, 1),)

    base_a = _write_arm_dir(tmp_path / "a", fit_seeds=fit_seeds, seeds=seeds, delay_pairs=pairs)
    base_s = _write_arm_dir(tmp_path / "s", fit_seeds=fit_seeds, seeds=seeds, delay_pairs=pairs)

    dup = _write_arm_dir(tmp_path / "dup", fit_seeds=fit_seeds, seeds=seeds, delay_pairs=pairs, duplicate_first=True)
    with pytest.raises(ValueError, match="Duplicate"):
        ts.score({"transfer": dup, "aligned": base_a, "sham": base_s}, fit_seeds=fit_seeds, delay_pairs=pairs, expected_seeds=seeds)

    miss = _write_arm_dir(tmp_path / "miss", fit_seeds=fit_seeds, seeds=seeds, delay_pairs=pairs, drop_last=True)
    with pytest.raises(ValueError, match="coverage"):
        ts.score({"transfer": miss, "aligned": base_a, "sham": base_s}, fit_seeds=fit_seeds, delay_pairs=pairs, expected_seeds=seeds)

    bad_dom = _write_arm_dir(tmp_path / "dom", fit_seeds=fit_seeds, seeds=seeds, delay_pairs=pairs, bad_action_domain=True)
    with pytest.raises(ValueError, match="domain"):
        ts.score({"transfer": bad_dom, "aligned": base_a, "sham": base_s}, fit_seeds=fit_seeds, delay_pairs=pairs, expected_seeds=seeds)

    bad_fp = _write_arm_dir(tmp_path / "fp", fit_seeds=fit_seeds, seeds=seeds, delay_pairs=pairs, fingerprint_unchanged=False)
    res = ts.score(
        {"transfer": bad_fp, "aligned": base_a, "sham": base_s},
        fit_seeds=fit_seeds,
        delay_pairs=pairs,
        expected_seeds=seeds,
        min_groups_per_pair=1,
        advantage_threshold=0,
    )
    assert res["gate"] is False
    assert "transfer:fingerprints_changed" in res["failures"]


def test_abort_before_fit(monkeypatch, tmp_path):
    from experiments import transplant_run as run

    monkeypatch.setattr(run.revision_fit, "FIT_SEEDS", (17,))
    monkeypatch.setattr(run.revision_fit, "training_batch", lambda: None)
    monkeypatch.setattr(run.revision_fit, "run_fit", lambda *a, **k: pytest.fail("unexpected fit"))
    checks = iter((0, 0, 1))
    monkeypatch.setattr(ts, "precheck", lambda *args: next(checks))
    with pytest.raises(RuntimeError, match="Initial complete"):
        run.fit(tmp_path / "abort")


def test_wrong_delay_order_within_one_seed():
    batch = revision_fit.training_batch(seeds=(1402,))
    with pytest.raises(ValueError, match="demonstration order"):
        ts.precheck(memory_fit.init_memory_params(17), dataclasses.replace(
            batch, actions=np.roll(batch.actions, 24, axis=0)))


def test_fresh_refuses_failed_acquisition(monkeypatch, tmp_path):
    from experiments import transplant_fresh

    monkeypatch.setattr(ts, "score", lambda *a, **k: {"gate": False})
    with pytest.raises(RuntimeError, match="Acquisition"):
        transplant_fresh.run(tmp_path)
    assert not (tmp_path / "fresh").exists()

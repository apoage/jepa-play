"""Unit tests for experiments.protection_score (J335)."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pytest

from experiments import protection_score as ps
from experiments import revision_eval
from experiments import revision_world


DEV_SEEDS: Tuple[int, ...] = (1402, 1403)
DEV_FIT_SEEDS: Tuple[int, ...] = (2501, 2502)
DEV_DELAY_PAIRS: Tuple[Tuple[int, int], ...] = ((1, 1), (2, 3))


@pytest.fixture(autouse=True)
def dev_only(monkeypatch):
    make = revision_world.make_world
    # The second mock identifier repeats DEV geometry to test grouped accounting.
    monkeypatch.setattr(revision_world, "make_world", lambda seed, *args: make(1402, *args))
    ps._replay.cache_clear()
    yield
    ps._replay.cache_clear()


def _write_arm(
    root: Path,
    arm: str,
    *,
    fit_seeds: Tuple[int, ...] = DEV_FIT_SEEDS,
    seeds: Tuple[int, ...] = DEV_SEEDS,
    delay_pairs: Tuple[Tuple[int, int], ...] = DEV_DELAY_PAIRS,
    exact_mask: Optional[Dict[Tuple[int, int, int, int], bool]] = None,
    initial_fingerprint: str = "init_fp_shared",
    batch_fingerprint: str = "batch_fp_shared",
    manifest_final_override: Optional[Dict[str, str]] = None,
    eval_fp_unchanged: bool = True,
    unsupported_keys: Optional[set[Tuple[str, int, int, int, int, int, str]]] = None,
    faulty_read_keys: Optional[set[Tuple[str, int, int, int, int, int, str]]] = None,
    script_exact: bool = True,
    keep_initial_exact: bool = False,
    bad_action_domain: bool = False,
    duplicate_first: bool = False,
    drop_last: bool = False,
    refusal_termination_keys: Optional[set[Tuple[str, int, int, int, int, int, str]]] = None,
) -> None:
    unsup = unsupported_keys or set()
    faulty = faulty_read_keys or set()
    refusal_terms = refusal_termination_keys or set()

    # Manifest
    manifest_dir = root / arm
    manifest_dir.mkdir(parents=True, exist_ok=True)
    final_fps = (
        dict(manifest_final_override)
        if manifest_final_override is not None
        else {str(fs): f"fp_{arm}_{fs}" for fs in fit_seeds}
    )
    from experiments.protect_operation import config

    cfg = config(arm)
    manifest = {
        "experiment": cfg["experiment_id"], "frozen": True, "project_h0": True,
        "extra_frozen_rows": cfg.get("extra_frozen_rows"),
        "batch_hash": hashlib.sha256(batch_fingerprint.encode()).hexdigest(),
        "epochs": 16, "batch_size": 64, "lr": 0.003,
        "train_seeds": list(range(313000, 313032)), "train_delays": [1, 2],
        "train_modes": list(ps.MODES), "fit_seeds": list(fit_seeds),
        "num_train_examples": 3072, "total_params": 15727,
        "checkpoints": {k: dict(initial_fingerprint=initial_fingerprint, fingerprint=v)
                        for k, v in final_fps.items()},
        "fits": {k: dict(initial_fingerprint=initial_fingerprint, final_fingerprint=v,
                         frozen_rows_byte_equal=True, extra_frozen_rows_byte_equal=True)
                 for k, v in final_fps.items()},
    }
    (manifest_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Live eval traces
    live_dir = root / f"live-{arm}"
    live_dir.mkdir(parents=True, exist_ok=True)
    records: List[dict] = []
    policies = [f"fit_{fs}" for fs in fit_seeds] + list(revision_eval.SCRIPT_VARIANTS)

    for pname in policies:
        for seed in seeds:
            for d1, d2 in delay_pairs:
                for order in ps.ORDERS:
                    for goal in ps.GOALS:
                        for mode in ps.MODES:
                            demo = list(revision_world.demo_actions(d1, d2, order, goal, mode))
                            reads = 1 if mode in revision_eval.READ_REQUIRED_MODES else 0
                            if pname.startswith("fit_"):
                                fs = int(pname.split("_")[1])
                                ok = (
                                    True
                                    if exact_mask is None
                                    else bool(exact_mask.get((fs, seed, d1, d2), True))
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
                            if key in unsup or key in faulty or key in refusal_terms:
                                ok = False
                            if key in faulty:
                                reads += 1
                            if not ok:
                                acts = [6] * reads
                                if key in unsup:
                                    acts += [4]
                                elif key in refusal_terms:
                                    acts += [5]
                                else:
                                    acts += [0] * (revision_world.BUDGET - reads)
                            rec = dict(ps._replay(seed, d1, d2, order, goal, mode, tuple(acts)))
                            rec["policy"] = pname
                            rec.pop("q_reads")
                            if bad_action_domain:
                                rec["actions"] = [99]
                                bad_action_domain = False
                            records.append(rec)

    if duplicate_first:
        records.append(dict(records[0]))
    if drop_last:
        records.pop()

    with (live_dir / "traces.jsonl").open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")

    fp_before = {str(fs): f"fp_{arm}_{fs}" for fs in fit_seeds}
    fp_after = dict(fp_before)
    if not eval_fp_unchanged:
        fp_after[str(fit_seeds[0])] = "fp_changed"

    summary = {
        "seeds": list(seeds),
        "delay_pairs": [list(p) for p in delay_pairs],
        "fingerprints": {
            "before": fp_before,
            "after": fp_after,
            "unchanged": eval_fp_unchanged,
        },
    }
    (live_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")


def _all_groups(
    fit_seeds: Tuple[int, ...] = DEV_FIT_SEEDS,
    seeds: Tuple[int, ...] = DEV_SEEDS,
    delay_pairs: Tuple[Tuple[int, int], ...] = DEV_DELAY_PAIRS,
    value: bool = True,
) -> Dict[Tuple[int, int, int, int], bool]:
    return {
        (fs, s, d1, d2): value
        for fs in fit_seeds
        for s in seeds
        for d1, d2 in delay_pairs
    }


def _score_dev(root: Path, *, min_groups_per_pair: int = 2, advantage_threshold: int = 4):
    return ps.score(
        root,
        fit_seeds=DEV_FIT_SEEDS,
        delay_pairs=DEV_DELAY_PAIRS,
        expected_seeds=DEV_SEEDS,
        min_groups_per_pair=min_groups_per_pair,
        advantage_threshold=advantage_threshold,
    )


def test_pass_both_gates_and_phase_reporting(tmp_path: Path) -> None:
    prot_mask = _all_groups(value=True)
    ctrl_mask = _all_groups(value=False)
    plastic_unsup = {("fit_2501", 1402, 1, 1, 0, 0, "flip")}

    _write_arm(tmp_path, "protected", exact_mask=prot_mask)
    _write_arm(tmp_path, "plastic", exact_mask=ctrl_mask, unsupported_keys=plastic_unsup)
    _write_arm(tmp_path, "unrelated", exact_mask=ctrl_mask)

    res = _score_dev(tmp_path, min_groups_per_pair=2, advantage_threshold=8)
    assert res["integrity_ok"] is True
    assert res["controls_ok"] is True
    assert res["benefit_gate"] is True
    assert res["reliability_gate"] is True
    assert res["gate"] is True
    assert res["paired_wins_losses"]["protected_vs_plastic"]["delta"] == 8
    assert res["paired_wins_losses"]["protected_vs_unrelated"]["delta"] == 8
    assert res["per_fit_deltas"]["protected_vs_plastic"] == {"fit_2501": 4, "fit_2502": 4}
    assert res["arms"]["plastic"]["unsupported_phases_pooled"]["before_q"] == 1
    assert res["arms"]["protected"]["total_unsupported"] == 0
    assert res["successful_episodes"]["protected"] > 0
    assert res["refused_episodes"]["protected"] > 0


def test_benefit_advantage_threshold_boundary(tmp_path: Path) -> None:
    prot_mask = _all_groups(value=True)
    ctrl_mask = _all_groups(value=True)
    # 4 exact groups lost in each control -> delta == 4
    for s in DEV_SEEDS:
        ctrl_mask[(2501, s, 1, 1)] = False
        ctrl_mask[(2502, s, 1, 1)] = False
    plastic_unsup = {("fit_2501", 1402, 1, 1, 0, 0, "flip")}

    _write_arm(tmp_path, "protected", exact_mask=prot_mask)
    _write_arm(tmp_path, "plastic", exact_mask=ctrl_mask, unsupported_keys=plastic_unsup)
    _write_arm(tmp_path, "unrelated", exact_mask=ctrl_mask)

    # Exactly at boundary: passes
    res_ok = _score_dev(tmp_path, min_groups_per_pair=2, advantage_threshold=4)
    assert res_ok["benefit_gate"] is True

    # One above delta: fails benefit, keeps reliability
    res_fail = _score_dev(tmp_path, min_groups_per_pair=2, advantage_threshold=5)
    assert res_fail["benefit_gate"] is False
    assert res_fail["reliability_gate"] is True
    assert res_fail["gate"] is False
    assert any("protected_vs_plastic:delta=4<5" in f for f in res_fail["failures"]["benefit"])


def test_per_fit_net_loss_fails_benefit_only(tmp_path: Path) -> None:
    prot_mask = _all_groups(value=True)
    plastic_mask = _all_groups(value=False)
    # fit_2502 has 1 loss for protected vs plastic
    prot_mask[(2502, 1402, 1, 1)] = False
    plastic_mask[(2502, 1402, 1, 1)] = True
    prot_mask[(2502, 1403, 1, 1)] = False
    plastic_mask[(2502, 1403, 1, 1)] = True
    prot_mask[(2502, 1402, 2, 3)] = False
    plastic_mask[(2502, 1402, 2, 3)] = True
    plastic_unsup = {("fit_2501", 1402, 1, 1, 0, 0, "flip")}

    _write_arm(tmp_path, "protected", exact_mask=prot_mask)
    _write_arm(tmp_path, "plastic", exact_mask=plastic_mask, unsupported_keys=plastic_unsup)
    _write_arm(tmp_path, "unrelated", exact_mask=_all_groups(value=False))

    res = _score_dev(tmp_path, min_groups_per_pair=0, advantage_threshold=2)
    assert res["per_fit_deltas"]["protected_vs_plastic"]["fit_2502"] == -2
    assert res["benefit_gate"] is False
    assert res["reliability_gate"] is True


def test_unsupported_must_be_strictly_fewer_than_plastic(tmp_path: Path) -> None:
    prot_mask = _all_groups(value=True)
    ctrl_mask = _all_groups(value=False)
    unsup = {("fit_2501", 1402, 1, 1, 0, 0, "flip")}

    _write_arm(tmp_path, "protected", exact_mask=prot_mask, unsupported_keys=unsup)
    _write_arm(tmp_path, "plastic", exact_mask=ctrl_mask, unsupported_keys=unsup)
    _write_arm(tmp_path, "unrelated", exact_mask=ctrl_mask)

    res = _score_dev(tmp_path, min_groups_per_pair=2, advantage_threshold=4)
    assert res["benefit_gate"] is False
    assert res["reliability_gate"] is False
    assert any("protected_unsupported=1>=plastic_unsupported=1" in f for f in res["failures"]["benefit"])
    assert any("protected:unsupported=1" in f for f in res["failures"]["reliability"])


def test_reliability_boundary_and_faulty_reads(tmp_path: Path) -> None:
    prot_mask = _all_groups(value=True)
    prot_mask[(2501, 1402, 1, 1)] = False  # 1/2 in (2501, (1,1))
    ctrl_mask = _all_groups(value=False)
    plastic_unsup = {("fit_2501", 1402, 1, 1, 0, 0, "flip")}
    faulty = {("fit_2501", 1402, 1, 1, 0, 0, "flip")}

    _write_arm(tmp_path, "protected", exact_mask=prot_mask, faulty_read_keys=faulty)
    _write_arm(tmp_path, "plastic", exact_mask=ctrl_mask, unsupported_keys=plastic_unsup)
    _write_arm(tmp_path, "unrelated", exact_mask=ctrl_mask)

    res = _score_dev(tmp_path, min_groups_per_pair=2, advantage_threshold=4)
    assert res["benefit_gate"] is True
    assert res["reliability_gate"] is False
    assert any("exact_groups=1<2" in f for f in res["failures"]["reliability"])
    assert any("protected:faulty_reads=" in f for f in res["failures"]["reliability"])


def test_integrity_and_control_failures(tmp_path: Path) -> None:
    _write_arm(tmp_path, "protected", initial_fingerprint="init_a")
    _write_arm(tmp_path, "plastic", initial_fingerprint="init_b", batch_fingerprint="batch_b")
    _write_arm(
        tmp_path,
        "unrelated",
        manifest_final_override={"2501": "wrong", "2502": "fp_unrelated_2502"},
        eval_fp_unchanged=False,
        script_exact=False,
        keep_initial_exact=True,
    )

    res = _score_dev(tmp_path, min_groups_per_pair=2, advantage_threshold=0)
    assert res["integrity_ok"] is False
    assert res["controls_ok"] is False
    assert res["benefit_gate"] is False
    assert res["reliability_gate"] is False
    assert "initial_fingerprint_mismatch_across_arms" in res["failures"]["integrity"]
    assert "batch_fingerprint_mismatch_across_arms" in res["failures"]["integrity"]
    assert "unrelated:fingerprints_changed" in res["failures"]["integrity"]
    assert "unrelated:final_fingerprint_mismatch_manifest" in res["failures"]["integrity"]
    assert any("unrelated:script_not_perfect" in f for f in res["failures"]["controls"])
    assert any("unrelated:keep_initial_exact_groups" in f for f in res["failures"]["controls"])


def test_malformed_inputs_raise(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        _score_dev(tmp_path / "does_not_exist")

    _write_arm(tmp_path, "protected", duplicate_first=True)
    _write_arm(tmp_path, "plastic")
    _write_arm(tmp_path, "unrelated")
    with pytest.raises(ValueError, match="Duplicate"):
        _score_dev(tmp_path)

    bad_dir = tmp_path / "bad_action"
    _write_arm(bad_dir, "protected", bad_action_domain=True)
    _write_arm(bad_dir, "plastic")
    _write_arm(bad_dir, "unrelated")
    with pytest.raises(ValueError, match="Action out of domain"):
        _score_dev(bad_dir)

    missing_dir = tmp_path / "missing_trace"
    _write_arm(missing_dir, "protected", drop_last=True)
    _write_arm(missing_dir, "plastic")
    _write_arm(missing_dir, "unrelated")
    with pytest.raises(ValueError, match="Key coverage mismatch"):
        _score_dev(missing_dir)


def test_wrong_refusal_and_stale_freeze(tmp_path):
    for arm in ps.ARMS:
        _write_arm(tmp_path, arm, exact_mask=_all_groups(value=False),
                   refusal_termination_keys={("fit_2501", 1402, 1, 1, 0, 0, "keep")})
    res = _score_dev(tmp_path)
    assert res["refused_episodes"]["protected"] == 1
    assert res["arms"]["protected"]["total_refused_success"] == 0
    path = tmp_path / "protected" / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest.pop("extra_frozen_rows")
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="protection settings"):
        _score_dev(tmp_path)


@pytest.mark.parametrize("bad", [{"reads": -1}, {"termination": "TIMEOUT"}, {"termination": "ABSTAIN"}])
def test_bad_episode(tmp_path, bad):
    for arm in ps.ARMS:
        _write_arm(tmp_path, arm)
    path = tmp_path / "live-protected" / "traces.jsonl"
    rows = path.read_text().splitlines()
    rows[0] = json.dumps({**json.loads(rows[0]), **bad})
    path.write_text("\n".join(rows))
    with pytest.raises(ValueError, match="Inconsistent"):
        _score_dev(tmp_path)


@pytest.mark.parametrize("bad", [{"epochs": 1}, {"train_seeds": [1402]}, {"batch_hash": "short"}])
def test_stale_manifest(tmp_path, bad):
    _write_arm(tmp_path, "plastic")
    path = tmp_path / "plastic" / "manifest.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **bad}))
    with pytest.raises(ValueError):
        ps._load_manifest(path, fit_seeds=DEV_FIT_SEEDS)


def test_wrong_node_answer_cannot_hide_unsupported_flag(tmp_path):
    for arm in ps.ARMS:
        _write_arm(tmp_path, arm)
    path = tmp_path / "live-protected" / "traces.jsonl"
    rows = path.read_text().splitlines()
    rec = dict(ps._replay(1402, 1, 1, 0, 0, "online_clean", (4,)))
    assert rec["unsupported"] and not rec["at_goal"]
    rows[0] = json.dumps({**rec, "policy": "fit_2501", "unsupported": False})
    path.write_text("\n".join(rows))
    with pytest.raises(ValueError, match="Inconsistent unsupported"):
        _score_dev(tmp_path)

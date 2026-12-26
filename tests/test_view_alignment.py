"""CPU tests for J189 training-only orthogonal view alignment probe."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest

from experiments import view_alignment as va


def _random_orthogonal(rng: np.random.Generator, dim: int, det_sign: float = 1.0) -> np.ndarray:
    q, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    if np.linalg.det(q) * det_sign < 0.0:
        q[:, 0] *= -1.0
    return q.astype(np.float64)


def _independent_gate_check(payload: dict) -> bool:
    """Replay J189 predeclared PASS gate independently without calling producer helpers."""
    assert payload["experiment"] == "J189-view-alignment"
    frozen = payload["frozen_j188_check"]
    if not (frozen["files_byte_identical"] is True and frozen["j188_replay_valid"] is True):
        return False
    seeds = payload["seeds"]
    if [r["seed"] for r in seeds] != [199, 200, 201]:
        return False
    for r in seeds:
        checks = r["data_checks"]
        if not all(checks[k] is True for k in ("split_match", "ranks_match", "hidden_plans_match")):
            return False
        # Independently enforce the half-unit rounding bound on eight-decimal inputs.
        if not all(0 <= checks[k] <= 5.00001e-9 for k in ("max_diag_rms_err", "max_true_sq_err")):
            return False
        if r["data_checks"]["passed"] is not True:
            return False
        for cond in ("nominal", "shifted"):
            pw = r["pairwise_max_disc_before_alignment"][cond]
            if not (isinstance(pw, (int, float)) and math.isfinite(pw) and 0.0 <= pw <= 2e-5):
                return False
            for arm in ("learned", "identity", "permuted", "pca"):
                m = r["conditions"][cond][arm]
                for k in ("rms_l2", "max_l2", "orthogonality_error"):
                    v = m[k]
                    if not (isinstance(v, (int, float)) and math.isfinite(v) and v >= 0.0):
                        return False
                if m["orthogonality_error"] > 1e-10:
                    return False
                if arm == "learned" and m["max_l2"] > 1e-5:
                    return False
                if arm in ("identity", "permuted", "pca") and m["rms_l2"] <= 0.1:
                    return False
    return True


def _synthetic_passing_payload() -> dict:
    seeds = []
    for seed in va.SEEDS:
        conds = {}
        for cond in va.CONDITIONS:
            conds[cond] = {
                "learned": {"rms_l2": 1e-7, "max_l2": 5e-7, "orthogonality_error": 1e-14},
                "identity": {"rms_l2": 1.2, "max_l2": 2.0, "orthogonality_error": 0.0},
                "permuted": {"rms_l2": 1.1, "max_l2": 1.9, "orthogonality_error": 1e-14},
                "pca": {"rms_l2": 0.9, "max_l2": 1.5, "orthogonality_error": 1e-14},
            }
        seeds.append({
            "seed": seed,
            "data_checks": {"passed": True, "split_match": True, "ranks_match": True,
                            "hidden_plans_match": True, "max_diag_rms_err": 0., "max_true_sq_err": 0.},
            "pairwise_max_disc_before_alignment": {"nominal": 1e-6, "shifted": 2e-6},
            "conditions": conds,
        })
    return {
        "experiment": va.EXPERIMENT_NAME,
        "config": va.protocol_config(),
        "frozen_j188_check": {"files_byte_identical": True, "j188_replay_valid": True},
        "seeds": seeds,
    }


@pytest.mark.parametrize("det_sign", [1.0, -1.0])
def test_synthetic_rotation_and_reflection(det_sign: float) -> None:
    rng = np.random.default_rng(101)
    n, d = 64, 8
    src = rng.standard_normal((n, d))
    true_r = _random_orthogonal(rng, d, det_sign=det_sign)
    tgt = src @ true_r

    fitted = va.fit_orthogonal_procrustes(src, tgt)
    assert va.orthogonality_error(fitted) <= 1e-12
    stats = va.row_l2_stats(src @ fitted, tgt)
    assert stats["max_l2"] <= 1e-11
    assert np.max(np.abs(fitted - true_r)) <= 1e-11


def test_rank_deficiency_alignment_and_orthogonality() -> None:
    rng = np.random.default_rng(202)
    n, r_dim, amb_dim = 120, 4, 64
    basis, _ = np.linalg.qr(rng.standard_normal((amb_dim, r_dim)))
    latent = rng.standard_normal((n, r_dim))
    tgt = latent @ basis.T
    true_r = _random_orthogonal(rng, amb_dim, det_sign=-1.0)
    src = tgt @ true_r.T

    fitted = va.fit_orthogonal_procrustes(src, tgt)
    assert va.orthogonality_error(fitted) <= 1e-11
    stats = va.row_l2_stats(src @ fitted, tgt)
    assert stats["max_l2"] <= 1e-11
    # Nullspace nonuniqueness: src @ fitted matches tgt on occupied span even if fitted != true_r
    assert np.linalg.matrix_rank(src, tol=1e-8) == r_dim


def test_scaling_fails_orthogonal_alignment() -> None:
    rng = np.random.default_rng(303)
    src = rng.standard_normal((80, 12))
    true_r = _random_orthogonal(rng, 12)
    tgt = 1.5 * (src @ true_r)

    fitted = va.fit_orthogonal_procrustes(src, tgt)
    assert va.orthogonality_error(fitted) <= 1e-12
    stats = va.row_l2_stats(src @ fitted, tgt)
    assert stats["rms_l2"] > 0.5


def test_pairing_controls_fail_to_align() -> None:
    rng = np.random.default_rng(404)
    src = rng.standard_normal((200, 16))
    true_r = _random_orthogonal(rng, 16)
    tgt = src @ true_r

    id_stats = va.row_l2_stats(src, tgt)
    perm = rng.permutation(src.shape[0])
    perm_r = va.fit_orthogonal_procrustes(src, tgt[perm])
    perm_stats = va.row_l2_stats(src @ perm_r, tgt)

    assert id_stats["rms_l2"] > 0.1
    assert perm_stats["rms_l2"] > 0.1


def test_fit_is_independent_of_test_data(monkeypatch) -> None:
    # Intercept the production path on a synthetic world before any scoring.
    path = Path(__file__).resolve().parents[1] / "notes/results/paired-views.json"
    reference = json.loads(path.read_text())["seeds"][0]
    simulate = va.j183.rollout_all_plans_angles
    encoder = va.j188.fit_paired_view_encoder
    captured = []
    held_out = []

    class EndOfFits(Exception):
        pass

    def change_test(x, y):
        xs, ys = simulate(x + shift, y - shift)
        held_out.append(xs.copy())
        return xs, ys

    def record_encoder(a, b):
        captured.append((a.copy(), b.copy()))
        return encoder(a, b)

    def record_alignment(a, b):
        captured.append((a.copy(), b.copy()))
        if len(captured) % 4 == 0:
            raise EndOfFits
        return np.eye(64)

    monkeypatch.setattr(va.j183, "rollout_all_plans_angles", change_test)
    monkeypatch.setattr(va.j188, "fit_paired_view_encoder", record_encoder)
    monkeypatch.setattr(va, "fit_orthogonal_procrustes", record_alignment)
    for shift in (0., 0.75):
        with pytest.raises(EndOfFits):
            va.evaluate_seed(505, reference)
    assert not np.array_equal(*held_out)
    assert len(captured) == 8
    for first, second in zip(captured[:4], captured[4:], strict=True):
        for a, b in zip(first, second, strict=True):
            assert a.shape[0] == 5120
            np.testing.assert_array_equal(a, b)


def test_pairwise_distance_matches_direct_computation() -> None:
    rng = np.random.default_rng(606)
    a = rng.standard_normal((75, 16))
    rot = _random_orthogonal(rng, 16)
    b = a @ rot + rng.normal(0.0, 1e-3, size=a.shape)

    chunked = va.max_pairwise_distance_discrepancy(a, b, chunk_size=17)
    da = np.linalg.norm(a[:, None, :] - a[None, :, :], axis=-1)
    db = np.linalg.norm(b[:, None, :] - b[None, :, :], axis=-1)
    direct = float(np.max(np.abs(da - db)))
    assert abs(chunked - direct) <= 1e-13


def test_independent_gate_replay_on_synthetic_and_saved() -> None:
    synth = _synthetic_passing_payload()
    assert _independent_gate_check(synth) is True
    assert va.evaluate_gates(synth)["overall_pass"] is True

    saved_path = Path(__file__).resolve().parent.parent / "notes" / "results" / "view-alignment.json"
    saved = json.loads(saved_path.read_text())
    assert _independent_gate_check(saved) == saved["gates"]["overall_pass"]
    assert va.evaluate_gates(saved) == saved["gates"]
    assert va.compute_aggregates(saved["seeds"]) == saved["aggregates"]
    source, frozen = va.verify_frozen_j188(saved_path.parent)
    assert frozen == saved["frozen_j188_check"]
    for row, original in zip(saved["seeds"], source["seeds"], strict=True):
        assert row["seed"] == original["seed"]
        for k in ("obs_rank", "diff_rank", "bottleneck_rank", "projected_rank"):
            assert row["ranks"][k] == original["diagnostics"][k]
        for arms in row["conditions"].values():
            assert row["orthogonality_errors"] == {k: v["orthogonality_error"] for k, v in arms.items()}


@pytest.mark.parametrize("damage", [
    lambda d: d.pop("max_true_sq_err"),
    lambda d: d.update(max_diag_rms_err=float("nan")),
    lambda d: d.update(ranks_match=False),
    lambda d: d.update(max_true_sq_err=5.1e-9),
])
def test_bad_reproduction_evidence(damage):
    payload = _synthetic_passing_payload()
    damage(payload["seeds"][0]["data_checks"])
    with pytest.raises(ValueError):
        va.evaluate_gates(payload)


def test_mutation_rejection() -> None:
    base = _synthetic_passing_payload()

    # Nonfinite value rejected
    bad_nan = copy.deepcopy(base)
    bad_nan["seeds"][0]["conditions"]["nominal"]["learned"]["max_l2"] = float("nan")
    with pytest.raises(ValueError):
        va.evaluate_gates(bad_nan)

    # Missing arm rejected
    bad_arm = copy.deepcopy(base)
    del bad_arm["seeds"][1]["conditions"]["shifted"]["pca"]
    with pytest.raises(ValueError):
        va.evaluate_gates(bad_arm)

    # Incomplete seeds rejected
    bad_seeds = copy.deepcopy(base)
    bad_seeds["seeds"] = bad_seeds["seeds"][:2]
    with pytest.raises(ValueError):
        va.evaluate_gates(bad_seeds)

    # Gate fails on bad orthogonality
    bad_ortho = copy.deepcopy(base)
    bad_ortho["seeds"][0]["conditions"]["nominal"]["learned"]["orthogonality_error"] = 1e-9
    assert va.evaluate_gates(bad_ortho)["overall_pass"] is False

    # Gate fails on high learned max L2
    bad_l2 = copy.deepcopy(base)
    bad_l2["seeds"][2]["conditions"]["shifted"]["learned"]["max_l2"] = 2e-5
    assert va.evaluate_gates(bad_l2)["overall_pass"] is False

    # Gate fails on high pairwise discrepancy
    bad_pw = copy.deepcopy(base)
    bad_pw["seeds"][0]["pairwise_max_disc_before_alignment"]["shifted"] = 3e-5
    assert va.evaluate_gates(bad_pw)["overall_pass"] is False

    # Gate fails on low control RMS L2
    bad_ctrl = copy.deepcopy(base)
    bad_ctrl["seeds"][1]["conditions"]["nominal"]["permuted"]["rms_l2"] = 0.05
    assert va.evaluate_gates(bad_ctrl)["overall_pass"] is False

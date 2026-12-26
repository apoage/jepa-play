"""CPU tests for J181 angular error decomposition, unit-radius correction, replay, and tamper rejection."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import angle_error as ae
from experiments import latent_time as j171


def _make_ortho_q(seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(ae.STATE_DIM, 4)))
    return q.T.astype(np.float64)


def test_pure_radial_error() -> None:
    q = _make_ortho_q()
    u_true = np.array([[1.0, 0.0, 0.0, 1.0]], dtype=np.float64)
    u_pred = np.array([[2.0, 0.0, 0.0, 0.5]], dtype=np.float64)
    target = u_true @ q
    pred = u_pred @ q

    comps, p_unit, recon_err = ae.decompose_and_correct(pred, target, q)
    assert recon_err <= ae.RECON_TOL
    assert np.isclose(comps["radial"][0], (2.0 - 1.0) ** 2 + (0.5 - 1.0) ** 2, atol=1e-12)
    assert np.isclose(comps["angular"][0], 0.0, atol=1e-12)
    assert np.isclose(comps["off_span"][0], 0.0, atol=1e-12)
    assert np.allclose(p_unit, target, atol=1e-12)


def test_pure_angular_error() -> None:
    q = _make_ortho_q()
    u_true = np.array([[1.0, 0.0, 1.0, 0.0]], dtype=np.float64)
    u_pred = np.array([[0.0, 1.0, 1.0, 0.0]], dtype=np.float64)  # 90 deg rotation on pair 0
    target = u_true @ q
    pred = u_pred @ q

    comps, p_unit, recon_err = ae.decompose_and_correct(pred, target, q)
    assert recon_err <= ae.RECON_TOL
    assert np.isclose(comps["radial"][0], 0.0, atol=1e-12)
    assert np.isclose(comps["angular"][0], 2.0, atol=1e-12)
    assert np.isclose(comps["off_span"][0], 0.0, atol=1e-12)
    # Unit-radius correction preserves direction so it stays equal to pred
    assert np.allclose(p_unit, pred, atol=1e-12)


def test_pure_off_span_error() -> None:
    q = _make_ortho_q()
    u_true = np.array([[1.0, 0.0, 0.0, 1.0]], dtype=np.float64)
    target = u_true @ q
    # Construct unit vector orthogonal to Q
    v = np.zeros(ae.STATE_DIM, dtype=np.float64)
    v[0] = 1.0
    v = v - (v @ q.T) @ q
    v = v / np.linalg.norm(v)
    pred = target + 3.0 * v[None, :]

    comps, p_unit, recon_err = ae.decompose_and_correct(pred, target, q)
    assert recon_err <= ae.RECON_TOL
    assert np.isclose(comps["radial"][0], 0.0, atol=1e-12)
    assert np.isclose(comps["angular"][0], 0.0, atol=1e-12)
    assert np.isclose(comps["off_span"][0], 9.0, atol=1e-12)
    # Preserves off-span residual
    assert np.allclose(p_unit, pred, atol=1e-12)


def test_degenerate_pair_rejected() -> None:
    q = _make_ortho_q()
    u_true = np.array([[1.0, 0.0, 0.0, 1.0]], dtype=np.float64)
    u_pred = np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float64)
    with pytest.raises(ValueError, match="degenerate"):
        ae.decompose_and_correct(u_pred @ q, u_true @ q, q)


def test_shuffled_true_slot_mapping() -> None:
    rng = np.random.default_rng(123)
    start_ids = np.repeat(np.arange(ae.N_STARTS, dtype=np.int32), ae.N_BRANCHES)
    correct_slots = np.concatenate(
        [rng.permutation(ae.N_BRANCHES) for _ in range(ae.N_STARTS)]
    ).astype(np.int32)
    # Build synthetic per-branch angular values: unique per (start, slot)
    branch_ang = np.arange(ae.N_QUERIES, dtype=np.float64)
    flat_idx = start_ids * ae.N_BRANCHES + correct_slots
    mapped = branch_ang[flat_idx]
    for q_idx in range(ae.N_QUERIES):
        assert mapped[q_idx] == branch_ang[start_ids[q_idx] * 4 + correct_slots[q_idx]]


def _make_synthetic_payload() -> dict:
    rng = np.random.default_rng(42)
    seeds = []
    for idx, seed in enumerate(ae.SEEDS):
        start_ids = []
        correct_slots = []
        for s in range(ae.N_STARTS):
            perm = rng.permutation(ae.N_BRANCHES)
            for slot in perm:
                start_ids.append(int(s))
                correct_slots.append(int(slot))

        def make_dists(miss_count: int) -> list[list[float]]:
            rows = []
            for q, slot in enumerate(correct_slots):
                row = [1.0, 1.0, 1.0, 1.0]
                if q < miss_count:
                    row[(slot + 1) % ae.N_BRANCHES] = 0.0
                else:
                    row[slot] = 0.0
                rows.append(row)
            return rows

        sq_dists = {
            "feedback": make_dists(40),
            "unit_radius": make_dists(35),  # rescues 5 of 40 = 12.5% <= 25%
            "oracle": make_dists(0),
        }
        for row, slot in zip(sq_dists["feedback"], correct_slots, strict=True):
            if row[slot] == 0:
                row[:] = [2.0] * 4
                row[slot] = 1.0
        radial = [0.1] * ae.N_QUERIES
        angular = [0.8] * ae.N_QUERIES
        off_span = [0.1] * ae.N_QUERIES
        total = [1.0] * ae.N_QUERIES
        seeds.append({
            "seed": seed,
            "trainable_param_count": 16704,
            "predictor_fingerprint": f"{idx + 1:064x}",
            "fitted_rank": 4,
            "explained_energy": 0.999999,
            "final_train_mse": 0.001,
            "mean_last_50_train_mse": 0.001,
            "leakage": {
                "tolerance": j171.LEAK_TOL,
                "min_train_test_linf": 0.05,
                "min_test_start_dup_linf": 0.05,
                "min_train_start_dup_linf": 0.05,
                "passed": True,
            },
            "identity_check": {
                "dense_rand_max_abs_state_delta": 1e-6,
                "tolerance": ae.IDENTITY_TOL,
                "passed": True,
            },
            "recon_check": {
                "max_abs_error": 1e-12,
                "tolerance": ae.RECON_TOL,
                "passed": True,
            },
            "start_ids": start_ids,
            "correct_slots": correct_slots,
            "sq_dists": sq_dists,
            "components": {
                "radial": radial,
                "angular": angular,
                "off_span": off_span,
                "total": total,
            },
        })
    return {"experiment": "J181-angle-error", "config": ae.protocol_config(), "seeds": seeds}


def test_tamper_rejection() -> None:
    base = _make_synthetic_payload()

    # Missing seed
    p = copy.deepcopy(base)
    p["seeds"] = p["seeds"][:-1]
    with pytest.raises(ValueError):
        ae.validate_payload(p)

    # Missing method
    p = copy.deepcopy(base)
    del p["seeds"][0]["sq_dists"]["unit_radius"]
    with pytest.raises(ValueError):
        ae.validate_payload(p)

    # Unbalanced group
    p = copy.deepcopy(base)
    p["seeds"][0]["correct_slots"][1] = p["seeds"][0]["correct_slots"][0]
    with pytest.raises(ValueError):
        ae.validate_payload(p)

    # Nonfinite distance
    p = copy.deepcopy(base)
    p["seeds"][0]["sq_dists"]["feedback"][0][0] = float("nan")
    with pytest.raises(ValueError):
        ae.validate_payload(p)

    # Negative distance
    p = copy.deepcopy(base)
    p["seeds"][0]["sq_dists"]["feedback"][0][0] = -1e-4
    with pytest.raises(ValueError):
        ae.validate_payload(p)

    # Component sum mismatch
    p = copy.deepcopy(base)
    p["seeds"][0]["components"]["angular"][0] += 0.01
    with pytest.raises(ValueError):
        ae.validate_payload(p)

    # Duplicate fingerprints fail distinct_fits gate
    p = copy.deepcopy(base)
    p["seeds"][1]["predictor_fingerprint"] = p["seeds"][0]["predictor_fingerprint"]
    summary = ae.summarize_and_gate(p)
    assert summary["gates"]["distinct_fits"] is False
    assert summary["overall_pass"] is False


@pytest.mark.parametrize("suffix", ["", "-repeat"])
def test_saved_replay_independent(suffix) -> None:
    path = Path(__file__).resolve().parents[1] / "notes" / "results" / f"angle-error{suffix}.json"
    payload = json.loads(path.read_text())
    ae.validate_payload(payload)
    summary = payload["summary"]
    rows = payload["seeds"]
    assert [r["seed"] for r in rows] == [184, 185, 186]
    assert len({r["predictor_fingerprint"] for r in rows}) == 3

    passed_flags = []
    too_few_flags = []
    tot_miss = 0
    tot_resc = 0
    tot_regr = 0
    pooled_ang = {"missed_true": 0.0, "hit_true": 0.0, "all": 0.0}
    pooled_tot = {"missed_true": 0.0, "hit_true": 0.0, "all": 0.0}

    for row, rep in zip(rows, summary["per_seed"], strict=True):
        ids = np.asarray(row["start_ids"])
        truth = np.asarray(row["correct_slots"])
        assert np.array_equal(ids, np.repeat(np.arange(128), 4))
        assert np.all(np.sort(truth.reshape(-1, 4), axis=1) == np.arange(4))

        hits = {}
        for m in ("feedback", "unit_radius", "oracle"):
            d = np.asarray(row["sq_dists"][m], dtype=np.float64)
            assert d.shape == (512, 4) and np.isfinite(d).all() and (d >= 0).all()
            mins = d.min(axis=1, keepdims=True)
            is_min = d == mins
            pred = np.where(is_min.sum(axis=1) == 1, np.argmax(is_min, axis=1), -1)
            ok = pred == truth
            hits[m] = ok
            assert rep["methods"][m]["starts_all_four"] == ok.reshape(128, 4).all(axis=1).sum()
            assert rep["methods"][m]["ties"] == (pred == -1).sum()
            assert rep["methods"][m]["exact"] == int(ok.sum())
            assert rep["methods"][m]["total"] == 512

        miss = ~hits["feedback"]
        hit = hits["feedback"]
        n_miss = int(miss.sum())
        n_resc = int((miss & hits["unit_radius"]).sum())
        n_regr = int((hit & ~hits["unit_radius"]).sum())
        assert rep["paired_unit_vs_feedback"]["original_misses"] == n_miss
        assert rep["paired_unit_vs_feedback"]["rescued"] == n_resc
        assert rep["paired_unit_vs_feedback"]["regressed"] == n_regr
        tot_miss += n_miss
        tot_resc += n_resc
        tot_regr += n_regr

        r_arr = np.asarray(row["components"]["radial"], dtype=np.float64)
        a_arr = np.asarray(row["components"]["angular"], dtype=np.float64)
        o_arr = np.asarray(row["components"]["off_span"], dtype=np.float64)
        t_arr = np.asarray(row["components"]["total"], dtype=np.float64)
        # Different serialization precision for distances (10) and components (12).
        true_distances = np.asarray(row["sq_dists"]["feedback"])[np.arange(512), truth]
        np.testing.assert_allclose(true_distances, t_arr, atol=5.1e-11, rtol=0)
        assert np.max(np.abs((r_arr + a_arr + o_arr) - t_arr)) <= 1e-9

        for name, mask in (("missed_true", miss), ("hit_true", hit), ("all", np.ones(512, bool))):
            sa = float(a_arr[mask].sum())
            st = float(t_arr[mask].sum())
            for key, values in zip(("radial", "angular", "off_span", "total"),
                                   (r_arr, a_arr, o_arr, t_arr), strict=True):
                assert rep["errors"][name]["sum_" + key] == pytest.approx(values[mask].sum())
            pooled_ang[name] += sa
            pooled_tot[name] += st
            assert rep["errors"][name]["count"] == int(mask.sum())
            expected_share = (sa / st) if st > 0 else 0.0
            assert np.isclose(rep["errors"][name]["angular_share"], expected_share, atol=1e-12)

        leak = row["leakage"]
        leak_ok = min(leak[k] for k in ("min_train_test_linf", "min_train_start_dup_linf",
                                        "min_test_start_dup_linf")) >= 1e-6
        id_ok = row["identity_check"]["dense_rand_max_abs_state_delta"] <= 1e-4
        rec_ok = row["recon_check"]["max_abs_error"] <= 1e-9
        ora_ok = bool(hits["oracle"].all())
        min_m_ok = n_miss >= 20
        ang_ok = rep["errors"]["missed_true"]["angular_share"] >= 0.75
        resc_ok = ((n_resc / n_miss) if n_miss > 0 else 0.0) <= 0.25
        seed_pass = all((leak_ok, id_ok, rec_ok, ora_ok, min_m_ok, ang_ok, resc_ok))
        assert rep["gates"]["passed"] is seed_pass
        passed_flags.append(seed_pass)
        too_few_flags.append(not min_m_ok)

    pp = summary["pooled"]["paired_unit_vs_feedback"]
    assert (pp["original_misses"], pp["rescued"], pp["regressed"]) == (tot_miss, tot_resc, tot_regr)
    for name in ("missed_true", "hit_true", "all"):
        expected = (pooled_ang[name] / pooled_tot[name]) if pooled_tot[name] > 0 else 0.0
        assert np.isclose(summary["pooled"]["errors"][name]["angular_share"], expected, atol=1e-12)
    assert summary["overall_pass"] is all(passed_flags)
    assert summary["gates"]["too_few_misses_inconclusive"] is any(too_few_flags)

@pytest.mark.parametrize("change", [
    lambda p: p.pop("config"),
    lambda p: p["config"].update(horizon=15),
    lambda p: p["seeds"][0].pop("trainable_param_count"),
    lambda p: p["seeds"][0].update(trainable_param_count=1),
    lambda p: p["seeds"][0].update(fitted_rank=0),
    lambda p: p["seeds"][0].update(explained_energy=1.1),
    lambda p: p["seeds"][0].update(final_train_mse=float("nan")),
])
def test_bad_protocol(change):
    payload = _make_synthetic_payload()
    change(payload)
    with pytest.raises(ValueError):
        ae.summarize_and_gate(payload)


def test_wrong_component_mapping():
    payload = _make_synthetic_payload()
    assert ae.summarize_and_gate(payload)["overall_pass"]
    for field in payload["seeds"][0]["components"].values():
        field[:] = [2 * x for x in field]
    with pytest.raises(ValueError, match="true-slot"):
        ae.summarize_and_gate(payload)
    payload = _make_synthetic_payload()
    slots = payload["seeds"][0]["correct_slots"]
    slots[40], slots[41] = slots[41], slots[40]
    with pytest.raises(ValueError, match="true-slot"):
        ae.summarize_and_gate(payload)

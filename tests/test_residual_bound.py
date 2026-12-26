"""CPU tests for J205-residual-bound."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import reply_check as j204
from experiments import residual_bound as j205

RESULTS_DIR = Path(__file__).resolve().parent.parent / "notes" / "results"


def test_ties_at_first_wrong_and_empty_wrong_set():
    honest_sq = np.array([0.001, 0.005, 0.005, 0.010], dtype=np.float64)
    honest_ok = np.array([True, True, False, True], dtype=bool)

    # First wrong residual is 0.005; tie at 0.005 must NOT be included
    res = j205._zero_silent_wrong_bound(
        honest_sq,
        honest_ok,
        {"shift_8": np.array([0.005, 0.020]), "shift_64": np.array([0.009])},
        {"shift_8": np.array([False, False]), "shift_64": np.array([False])},
    )
    assert res["empty_wrong_set"] is False
    assert res["first_wrong_residual"] == 0.005
    assert res["max_honest_accepted"] == 1
    assert res["max_honest_accepted_successful"] == 1

    # Empty wrong set: all honest accepted
    res_empty = j205._zero_silent_wrong_bound(
        honest_sq,
        honest_ok,
        {"shift_8": np.array([0.005]), "shift_64": np.array([0.009])},
        {"shift_8": np.array([True]), "shift_64": np.array([True])},
    )
    assert res_empty["empty_wrong_set"] is True
    assert res_empty["first_wrong_residual"] is None
    assert res_empty["max_honest_accepted"] == 4
    assert res_empty["max_honest_accepted_successful"] == 3


def test_impossible_honest_floor():
    # Fewer rows than min_accepted
    assert j205._smallest_honest_feasible_threshold(
        np.array([0.001, 0.002]), np.array([True, True]), min_accepted=3, min_accepted_ok=2
    ) is None

    # Enough rows, but fewer successful rows than min_accepted_ok
    assert j205._smallest_honest_feasible_threshold(
        np.array([0.001, 0.002, 0.003]), np.array([True, False, False]), min_accepted=2, min_accepted_ok=2
    ) is None

    # Feasible: max of 2nd overall (0.002) and 2nd ok (0.004)
    t = j205._smallest_honest_feasible_threshold(
        np.array([0.001, 0.002, 0.004]), np.array([True, False, True]), min_accepted=2, min_accepted_ok=2
    )
    assert t == 0.004


@pytest.mark.parametrize("filename", ["reply-check.json", "reply-check-repeat.json"])
def test_exhaustive_threshold_replay_controls_and_mutation(filename):
    payload = json.loads((RESULTS_DIR / filename).read_text(encoding="utf-8"))
    analysis = j205.analyze_payload(payload)
    j204_summary = payload["summary"]

    # Confirm J204 controls match original summary
    for rec, rep_j204, rep_j205 in zip(
        payload["seeds"], j204_summary["per_seed"], analysis["per_seed"], strict=True
    ):
        for arm_name in j204.ARM_NAMES:
            orig = rep_j204["arms"][arm_name]
            ctrl = rep_j205["controls"]["fixed_t_0_01"][arm_name]
            assert ctrl["accepted"] == orig["accepted"]
            assert ctrl["flagged"] == orig["flagged"]
            assert ctrl["silent_wrong"] == orig["silent_wrong"]
            assert ctrl["accepted_successful"] == orig["accepted_successful"]

            always = rep_j205["controls"]["always_trust"][arm_name]
            assert always["accepted"] == 512 and always["flagged"] == 0

            reject = rep_j205["controls"]["reject_all"][arm_name]
            assert reject["accepted"] == 0 and reject["flagged"] == 512

        # Independent exhaustive replay over all unique candidate residuals for this seed
        order = np.asarray(rec["candidate_order"], dtype=np.int32)
        truth = np.asarray(rec["true_sq_dists"], dtype=np.float64)
        rows = np.arange(512)
        arms_data = {}
        all_ts = []
        for arm_name in j204.ARM_NAMES:
            scores = np.asarray(rec["arms"][arm_name]["pred_sq_dists"], dtype=np.float64)
            ch = order[rows, np.argmin(scores[rows[:, None], order], axis=1)]
            ms = scores[rows, ch]
            ok = truth[rows, ch] <= 0.01
            arms_data[arm_name] = (ms, ok)
            all_ts.append(ms)

        h_ms, h_ok = arms_data["honest"]
        unique_ts = np.unique(np.concatenate(all_ts))
        honest_ok_ts = [
            float(t)
            for t in unique_ts
            if (h_ms <= t).sum() >= 487 and ((h_ms <= t) & h_ok).sum() >= 461
        ]
        assert honest_ok_ts
        assert rep_j205["min_honest_feasible_t"] == min(honest_ok_ts)

        # No single t in unique_ts passes all gates iff analysis says not feasible
        any_seed_pass = False
        for t in unique_ts:
            s8_ms, s8_ok = arms_data["shift_8"]
            s64_ms, s64_ok = arms_data["shift_64"]
            ok_t = (
                (h_ms <= t).sum() >= 487
                and ((h_ms <= t) & h_ok).sum() >= 461
                and (s8_ms > t).sum() >= 461
                and ((s8_ms <= t) & ~s8_ok).sum() == 0
                and (s64_ms > t).sum() >= 461
                and ((s64_ms <= t) & ~s64_ok).sum() == 0
            )
            if ok_t:
                any_seed_pass = True
                break
        assert rep_j205["seed_bound_all_gates_pass"] is any_seed_pass

    assert analysis["passed"] is all(s["all_gates_pass"] for s in analysis["shared_by_seed"])

    # Mutation rejection: tampered summary
    bad = copy.deepcopy(payload)
    bad["summary"]["passed"] = not bad["summary"]["passed"]
    with pytest.raises(ValueError, match="inconsistent summary"):
        j205.analyze_payload(bad)


def test_persisted_bounds():
    import hashlib

    report = json.loads((RESULTS_DIR / "residual-bound.json").read_text())
    assert j205.render_markdown(report) == (RESULTS_DIR / "residual-bound.md").read_text()
    for label, suffix in (("primary", ""), ("repeat", "-repeat")):
        raw = (RESULTS_DIR / f"reply-check{suffix}.json").read_bytes()
        saved = report["inputs"][label]
        assert saved["sha256"] == hashlib.sha256(raw).hexdigest()
        assert saved["label"] == label
        source = json.loads(raw)
        assert not saved["j204_original_passed"] and not source["summary"]["passed"]
        bounds = []
        for seed, rec, local, shared in zip(range(229, 232), source["seeds"],
                                           saved["per_seed"], saved["shared_by_seed"], strict=True):
            assert local["seed"] == shared["seed"] == rec["seed"] == seed
            data = {}
            for name, arm in rec["arms"].items():
                pairs = []
                for scores, order, truth in zip(arm["pred_sq_dists"], rec["candidate_order"],
                                                rec["true_sq_dists"], strict=True):
                    plan = min(order, key=scores.__getitem__)
                    pairs.append((scores[plan], truth[plan] <= .1**2))
                data[name] = pairs

            def counts(t):
                result = {}
                for name, pairs in data.items():
                    kept = [ok for score, ok in pairs if score <= t]
                    result[name] = dict(total=512, accepted=len(kept), flagged=512-len(kept),
                                        silent_wrong=kept.count(False), accepted_successful=sum(kept))
                return result

            for control, t in (("always_trust", float("inf")), ("reject_all", -1), ("fixed_t_0_01", .01)):
                assert local["controls"][control] == counts(t)
            honest = sorted(data["honest"])
            bound = next(t for i, (t, _) in enumerate(honest, 1)
                         if i >= 487 and sum(ok for _, ok in honest[:i]) >= 461)
            bounds.append(bound)
            assert local["min_honest_feasible_t"] == bound
            wrong = min(d for k in ("shift_8", "shift_64") for d, ok in data[k] if not ok)
            kept = [ok for d, ok in honest if d < wrong]
            assert local["zero_silent_wrong_bound"] == dict(
                first_wrong_residual=wrong, empty_wrong_set=False, max_honest_accepted=len(kept),
                max_honest_accepted_successful=sum(kept), honest_accepted_ge_min=len(kept) >= 487,
                honest_accepted_success_ge_min=sum(kept) >= 461)
            for t, arms, gates, passed in (
                (bound, local["at_seed_bound"], local["seed_bound_gates"], local["seed_bound_all_gates_pass"]),
                (saved["shared_min_honest_feasible_t"], shared["arms"], shared["gates"], shared["all_gates_pass"]),
            ):
                assert arms == counts(t)
                assert gates["honest_accepted_ge_487"] and gates["honest_accepted_success_ge_461"]
                for name in ("shift_8", "shift_64"):
                    assert gates[name+"_flagged_ge_461"] == (arms[name]["flagged"] >= 461)
                    assert gates[name+"_zero_silent_wrong"] == (arms[name]["silent_wrong"] == 0)
                assert passed == all(gates.values()) == False
        assert max(bounds) == saved["shared_min_honest_feasible_t"]
        assert not saved["passed"]

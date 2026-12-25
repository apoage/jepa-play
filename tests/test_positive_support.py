"""Tests for J27 positive-support single-claim verification."""
import inspect
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import positive_support as ps
from experiments import single_claim as sc
from experiments.capital_axis import fit_direction
from experiments.relations import ROOT

REPORT_PATH = ROOT / "notes/results/positive-support.json"
J26_PATH = ROOT / "notes/results/single-claim.json"


def _load_json(path: Path):
    return json.loads(path.read_text())


def test_verifier_takes_no_labels():
    sig = inspect.signature(sc.verify_single_claim)
    assert list(sig.parameters) == ["country", "city", "vector", "direction", "threshold"]


def test_toy_leave_one_pair_out_isolation_ties_and_ordering():
    # Construct 4 synthetic pairs where pair 0's negative is huge to verify
    # that leaving pair 0 out excludes BOTH its positive and its negative.
    pos = jnp.array(
        [
            [2.0, 0.0],
            [1.0, 1.0],
            [1.0, -1.0],
            [1.5, 0.0],
        ],
        dtype=jnp.float32,
    )
    neg = jnp.array(
        [
            [-100.0, 50.0],  # huge off-axis outlier negative on pair 0
            [-1.0, 1.0],
            [-1.0, -1.0],
            [-1.5, 0.0],
        ],
        dtype=jnp.float32,
    )
    got = ps.leave_one_pair_out_scores(pos, neg)
    assert len(got) == 4
    for i in range(4):
        keep = [j for j in range(4) if j != i]
        d_ref = fit_direction(pos[jnp.array(keep)], neg[jnp.array(keep)])
        expected = float(pos[i] @ d_ref)
        assert got[i] == pytest.approx(expected, abs=1e-6)

    # Confirm pair 0's direction truly excluded pair 0's outlier negative.
    d_with_0 = fit_direction(pos, neg)
    d_without_0 = fit_direction(pos[1:], neg[1:])
    assert not jnp.allclose(d_with_0, d_without_0)

    # Ties and ordering in positive_support_threshold:
    # second smallest of [0.5, 0.1, 0.1, 0.9] is 0.1.
    thr_tie, loo2_tie = ps.positive_support_threshold(0.05, [0.5, 0.1, 0.1, 0.9])
    assert loo2_tie == pytest.approx(0.1)
    assert thr_tie == pytest.approx(0.1)

    # Midpoint wins when midpoint > second smallest.
    thr_mid, loo2_mid = ps.positive_support_threshold(0.25, [0.5, 0.1, 0.2, 0.9])
    assert loo2_mid == pytest.approx(0.2)
    assert thr_mid == pytest.approx(0.25)


def test_report_recalculation_and_match_with_j26():
    report = _load_json(REPORT_PATH)
    j26 = _load_json(J26_PATH)

    assert report["seed"] == 27
    assert report["coverage_guarantee"] is False
    assert report["reused_eval_set"] is True
    assert report["export_file_sha256"] == j26["export_file_sha256"]

    # Check compact JSON: one line per claim in trace.
    raw_lines = REPORT_PATH.read_text().splitlines()
    trace_start = next(i for i, line in enumerate(raw_lines) if line.strip() == '"trace": [')
    trace_end = next(i for i in range(trace_start + 1, len(raw_lines)) if raw_lines[i].strip() == "]")
    assert (trace_end - trace_start - 1) == len(report["trace"])
    assert len(report["trace"]) == len(ps.ARMS) * 2 * 55 * 2  # 5 arms * 2 stores * 55 countries * 2 dirs

    # Independently recalculate thresholds from saved calibration scores.
    for arm in ("primary", "association"):
        p = report["probes"][arm]
        assert p["n_train"] == 40
        assert len(p["train_pos_scores"]) == 40
        assert len(p["train_neg_scores"]) == 40
        assert len(p["loo_pos_scores"]) == 40
        midpoint = 0.5 * (float(np.mean(p["train_pos_scores"])) + float(np.mean(p["train_neg_scores"])))
        second_smallest = sorted(p["loo_pos_scores"])[1]
        expected_thr = max(midpoint, second_smallest)
        assert p["midpoint"] == pytest.approx(midpoint, abs=1e-6)
        assert p["second_smallest_loo"] == pytest.approx(second_smallest, abs=1e-6)
        assert p["threshold"] == pytest.approx(expected_thr, abs=1e-6)

    # Match J26 baseline scores and thresholds within 1e-6.
    j26_primary = j26["probes"]["primary"]
    j27_mid = report["probes"]["midpoint_primary"]
    assert j27_mid["threshold"] == pytest.approx(j26_primary["threshold"], abs=1e-6)
    for a, b in zip(j27_mid["train_pos_scores"], j26_primary["train_pos_scores"], strict=True):
        assert a == pytest.approx(b, abs=1e-6)
    for a, b in zip(j27_mid["train_neg_scores"], j26_primary["train_neg_scores"], strict=True):
        assert a == pytest.approx(b, abs=1e-6)

    # Match per-claim scores against J26 for primary, association, midpoint_primary.
    j26_index = {
        (r["arm"], r["store"], r["direction"], r["country"]): r["score"]
        for r in j26["trace"]
        if r["arm"] in ("primary", "association")
    }
    for r in report["trace"]:
        if r["arm"] in ("primary", "association", "midpoint_primary"):
            j26_arm = "primary" if r["arm"] == "midpoint_primary" else r["arm"]
            ref_score = j26_index[(j26_arm, r["store"], r["direction"], r["country"])]
            if ref_score is None:
                assert r["score"] is None
            else:
                assert r["score"] == pytest.approx(ref_score, abs=1e-6)

    # Recalculate all denominators, summaries, clean losses, and gates from trace.
    trace = report["trace"]
    for arm in ps.ARMS:
        for store_name in ("clean", "corrupted"):
            for direction in sc.DIRECTIONS:
                for pop, expected_n in (("supported", 46), ("unsupported", 9)):
                    sub = [
                        r
                        for r in trace
                        if r["arm"] == arm
                        and r["store"] == store_name
                        and r["direction"] == direction
                        and r["population"] == pop
                    ]
                    assert len(sub) == expected_n
                    recalc = sc.summarize_rows(sub)
                    assert report["summary"][arm][store_name][direction][pop] == recalc

    for direction in sc.DIRECTIONS:
        base_ok = report["summary"]["midpoint_primary"]["clean"][direction]["supported"]["correct"]
        prim_ok = report["summary"]["primary"]["clean"][direction]["supported"]["correct"]
        assert report["clean_loss_vs_baseline"][direction] == base_ok - prim_ok

    assert report["gates"]["passed"] is True
    assert all(report["gates"]["checks"].values())


def test_decisions_against_original_names_and_frozen_gates():
    from collections import Counter
    from itertools import product
    from tools.ro02_probe.fresh import FRESH

    report = _load_json(REPORT_PATH)
    labels = {c: (cap, rival) for c, cap, _, rival in map(str.split, FRESH)}
    counts = Counter()
    seen = set()
    for row in report["trace"]:
        arm, store, direction, country = (row[k] for k in ("arm", "store", "direction", "country"))
        key = arm, store, direction, country
        assert key not in seen
        seen.add(key)
        cap, rival = labels[country]
        supported = rival != "-"
        city = rival if supported and store == "corrupted" else cap
        assert row["city"] == city
        assert row["population"] == ("supported" if supported else "unsupported")
        query, target = (country, city) if direction == "forward" else (city, country)
        assert row["query"] == query
        if arm in report["probes"]:
            assert (row["score"] is not None) == supported
            accept = supported and row["score"] > report["probes"][arm]["threshold"]
        else:
            accept = arm == "plain"
        assert row["answer"] == (target if accept else None)
        assert row["accepted"] == accept
        assert row["correct"] == (accept == (supported and store == "clean"))
        counts[arm, store, direction, supported] += int(accept)
    assert seen == set(product(ps.ARMS, ("clean", "corrupted"), ("forward", "reverse"), labels))
    gates = {}
    for d in ("forward", "reverse"):
        gates[f"primary_clean_{d}_ge_39"] = counts["primary", "clean", d, True] >= 39
        gates[f"primary_corrupt_{d}_0_rivals"] = counts["primary", "corrupted", d, True] == 0
        for tag, store in (("clean", "clean"), ("corrupt", "corrupted")):
            gates[f"primary_{tag}_{d}_0_unsupported"] = counts["primary", store, d, False] == 0
        gates[f"baseline_clean_{d}_46"] = counts["midpoint_primary", "clean", d, True] == 46
        gates[f"baseline_corrupt_{d}_1_rival"] = counts["midpoint_primary", "corrupted", d, True] == 1
        gates[f"plain_corrupt_{d}_46_rivals"] = counts["plain", "corrupted", d, True] == 46
    assert report["gates"] == {"checks": gates, "passed": all(gates.values())}

"""Tests for experiments/single_claim.py."""
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import single_claim as sc
from tools.ro02_probe.fresh import FRESH

ROOT = Path(__file__).resolve().parents[1]


def test_verify_single_claim_strict_and_missing():
    direction = jnp.asarray([1.0, 0.0], dtype=jnp.float32)
    # Strictly above accepts.
    ok, score = sc.verify_single_claim("A", "B", jnp.asarray([0.6, 0.8]), direction, 0.5)
    assert ok is True
    assert score == pytest.approx(0.6)
    # Exact tie refuses.
    ok, score = sc.verify_single_claim("A", "B", jnp.asarray([0.5, 0.5]), direction, 0.5)
    assert ok is False
    assert score == pytest.approx(0.5)
    # Below refuses.
    ok, _ = sc.verify_single_claim("A", "B", jnp.asarray([0.4, 0.9]), direction, 0.5)
    assert ok is False
    # Missing, empty, nonfinite, zero-norm refuse.
    assert sc.verify_single_claim("A", "B", None, direction, 0.5) == (False, None)
    assert sc.verify_single_claim("", "B", jnp.asarray([1.0, 0.0]), direction, 0.5) == (False, None)
    assert sc.verify_single_claim("A", "B", jnp.asarray([jnp.nan, 0.0]), direction, 0.5) == (False, None)
    assert sc.verify_single_claim("A", "B", jnp.asarray([0.0, 0.0]), direction, 0.5) == (False, None)


def test_verified_memory_ambiguity_and_miss():
    direction = jnp.asarray([1.0, 0.0], dtype=jnp.float32)
    # Ambiguous country -> two capitals refuses both directions.
    facts = [("X", "C1", "Xa"), ("X", "C2", "Xa")]
    mem = sc.VerifiedMemory(facts, arm="plain")
    assert mem.lookup(0, "X") is None
    # Unknown entity refuses.
    assert mem.lookup(0, "Z") is None
    assert mem.lookup(1, "Z") is None
    # Missing prompt vector refuses in primary arm.
    mem_p = sc.VerifiedMemory([("X", "C1", "Xa")], arm="primary", prompt_vecs={}, direction=direction, threshold=0.0, cue="capital")
    assert mem_p.lookup(0, "X") is None
    assert mem_p.lookup(1, "C1") is None


def test_permutation_and_neighbor_invariance():
    direction = jnp.asarray([1.0, 0.0], dtype=jnp.float32)
    from tools.ro02_harvest import cues

    vecs = {
        cues.prompt("A", "C1", "capital"): np.asarray([0.9, 0.1], dtype=np.float32),
        cues.prompt("B", "C2", "capital"): np.asarray([-0.9, 0.1], dtype=np.float32),
        cues.prompt("C", "C3", "capital"): np.asarray([0.8, 0.2], dtype=np.float32),
    }
    facts_1 = [("A", "C1", "Aa"), ("B", "C2", "Ba")]
    facts_2 = [("B", "C2", "Ba"), ("A", "C1", "Aa")]
    facts_3 = [("A", "C1", "Aa"), ("C", "C3", "Ca")]

    m1 = sc.VerifiedMemory(facts_1, "primary", vecs, direction, 0.0, "capital")
    m2 = sc.VerifiedMemory(facts_2, "primary", vecs, direction, 0.0, "capital")
    m3 = sc.VerifiedMemory(facts_3, "primary", vecs, direction, 0.0, "capital")

    for action, ent in ((0, "A"), (1, "C1")):
        r1 = m1.lookup(action, ent)
        assert r1 == m2.lookup(action, ent) == m3.lookup(action, ent)


def test_report_integrity_and_recalculation():
    json_path = ROOT / "notes/results/single-claim.json"
    if not json_path.exists():
        pytest.skip("single-claim.json not generated yet")
    text = json_path.read_text()
    assert "/home/" not in text
    assert "/run/media/" not in text
    report = json.loads(text)

    # No stored vectors/directions.
    for p in report["probes"].values():
        assert "direction" not in p
        expected = 0.5 * (np.mean(p["train_pos_scores"]) + np.mean(p["train_neg_scores"]))
        assert p["threshold"] == pytest.approx(float(expected), abs=1e-6)
        assert p["mean_pos"] == pytest.approx(float(np.mean(p["train_pos_scores"])), abs=1e-6)
        assert p["mean_neg"] == pytest.approx(float(np.mean(p["train_neg_scores"])), abs=1e-6)

    # FRESH country coverage.
    fresh_countries = sorted(row.split()[0] for row in FRESH)
    trace = report["trace"]
    for arm in sc.ARMS:
        for store in ("clean", "corrupted"):
            for direction in sc.DIRECTIONS:
                rows = [
                    r for r in trace
                    if r["arm"] == arm and r["store"] == store and r["direction"] == direction
                ]
                assert sorted(r["country"] for r in rows) == fresh_countries
                for pop in ("supported", "unsupported"):
                    sub = [r for r in rows if r["population"] == pop]
                    recalc = sc.summarize_rows(sub)
                    assert recalc == report["summary"][arm][store][direction][pop]

    # Gate consistency.
    s = report["summary"]
    checks = report["gates"]["checks"]
    assert checks["primary_clean_forward_ge_39"] == (s["primary"]["clean"]["forward"]["supported"]["correct"] >= 39)
    assert checks["primary_clean_reverse_ge_39"] == (s["primary"]["clean"]["reverse"]["supported"]["correct"] >= 39)
    assert checks["primary_corrupt_forward_0_rivals"] == (s["primary"]["corrupted"]["forward"]["supported"]["accepted"] == 0)
    assert checks["primary_corrupt_reverse_0_rivals"] == (s["primary"]["corrupted"]["reverse"]["supported"]["accepted"] == 0)
    assert checks["plain_corrupt_forward_46_rivals"] == (s["plain"]["corrupted"]["forward"]["supported"]["accepted"] == 46)
    assert checks["plain_corrupt_reverse_46_rivals"] == (s["plain"]["corrupted"]["reverse"]["supported"]["accepted"] == 46)
    assert report["gates"]["passed"] == all(checks.values())

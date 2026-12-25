"""Unit tests for J36 near-miss absent action (no scored fit)."""
from __future__ import annotations

import json
from pathlib import Path

import jax
import numpy as np

from experiments.action_position import POSITIONS
from experiments.hidden_maps import haar_orthogonal, unit_rows
from experiments.horizon import ABSTAIN
from experiments.missing_action import LOCAL_PAIRS, build_external_system
from experiments.near_miss import (
    NEAR_ANGLE_RAD,
    build_near_rotation,
    build_near_variant,
    generate_near_miss_queries,
    score_and_gate_near_miss,
)


def test_near_rotation_is_orthogonal_and_separates_by_angle() -> None:
    with jax.enable_x64():
        dim = 12
        rot = build_near_rotation(dim=dim, angle_rad=NEAR_ANGLE_RAD)
        np.testing.assert_allclose(rot.T @ rot, np.eye(dim), atol=1e-14)
        rng = np.random.default_rng(7)
        m0 = haar_orthogonal(rng, dim)
        near = build_near_variant(m0, angle_rad=NEAR_ANGLE_RAD)
        np.testing.assert_allclose(near.T @ near, np.eye(dim), atol=1e-14)
        loc = np.stack([haar_orthogonal(rng, dim) for _ in range(2)], axis=0)
        s = unit_rows(rng.standard_normal((1, dim)))[0]

        for pos in POSITIONS:
            for a, b in LOCAL_PAIRS:
                if pos == "first":
                    g0 = s @ m0 @ loc[a] @ loc[b]
                    gn = s @ near @ loc[a] @ loc[b]
                elif pos == "middle":
                    g0 = s @ loc[a] @ m0 @ loc[b]
                    gn = s @ loc[a] @ near @ loc[b]
                else:
                    g0 = s @ loc[a] @ loc[b] @ m0
                    gn = s @ loc[a] @ loc[b] @ near
                cos = float(np.clip(np.dot(g0, gn), -1.0, 1.0))
                ang = float(np.arccos(cos))
                np.testing.assert_allclose(ang, NEAR_ANGLE_RAD, atol=1e-12)


def test_store_excludes_far_and_near_absent_maps() -> None:
    with jax.enable_x64():
        true_ext, far, store, opaque_to_true, _, _ = build_external_system(seed=44, dim=12)
        near = build_near_variant(true_ext[0], angle_rad=NEAR_ANGLE_RAD)
        assert len(store._opaque_ids) == 8
        assert set(opaque_to_true.values()) == set(range(8))
        for m in (far, near):
            for stored in np.asarray(store._maps):
                assert not np.allclose(m, stored, atol=1e-6)


def test_query_generation_pairing_shuffling_and_no_label_exposure() -> None:
    with jax.enable_x64():
        rng = np.random.default_rng(1)
        loc = np.stack([haar_orthogonal(rng, 12) for _ in range(2)], axis=0)
        ext = np.stack([haar_orthogonal(rng, 12) for _ in range(8)], axis=0)
        far = haar_orthogonal(rng, 12)
        near = build_near_variant(ext[0], angle_rad=NEAR_ANGLE_RAD)

        q = generate_near_miss_queries(44, loc, ext, far, near, dim=12, repetitions=4)
        assert q["starts"].shape == (144, 12)
        assert q["goals"].shape == (144, 12)
        assert len(q["triplet_ids"]) == 144
        assert len(set(q["triplet_ids"])) == 48
        # Not sorted by triplet_id or class (shuffled).
        assert q["triplet_ids"] != sorted(q["triplet_ids"])
        # Each triplet shares identical start.
        for tid in range(48):
            idx = [i for i, t in enumerate(q["triplet_ids"]) if t == tid]
            assert len(idx) == 3
            assert {q["classes"][i] for i in idx} == {"positive", "far_absent", "near_absent"}
            np.testing.assert_allclose(q["starts"][idx[0]], q["starts"][idx[1]], atol=0.0)
            np.testing.assert_allclose(q["starts"][idx[0]], q["starts"][idx[2]], atol=0.0)


def test_independent_gate_and_paired_reconstruction_from_json() -> None:
    json_path = Path("notes/results/near-miss.json")
    if not json_path.exists():
        # Synthetic smoke test before artifact exists.
        rows = []
        for tid in range(48):
            pos_truth = f"e0:0:0"
            rows.append(
                {
                    "triplet_id": tid,
                    "class": "positive",
                    "position": "first",
                    "truth": pos_truth,
                    "pos_truth": pos_truth,
                    "primary_pick": pos_truth,
                    "control_pick": pos_truth,
                    "primary_calls": 2,
                    "control_calls": 12,
                }
            )
            rows.append(
                {
                    "triplet_id": tid,
                    "class": "far_absent",
                    "position": "first",
                    "truth": "x:0:0",
                    "pos_truth": pos_truth,
                    "primary_pick": ABSTAIN,
                    "control_pick": ABSTAIN,
                    "primary_calls": 12,
                    "control_calls": 12,
                }
            )
            rows.append(
                {
                    "triplet_id": tid,
                    "class": "near_absent",
                    "position": "first",
                    "truth": "n0:0:0",
                    "pos_truth": pos_truth,
                    "primary_pick": pos_truth,
                    "control_pick": pos_truth,
                    "primary_calls": 2,
                    "control_calls": 12,
                }
            )
        phys = {"primary": 48 * (2 + 12 + 2), "control": 48 * 36}
        scored = score_and_gate_near_miss(rows, phys, data_checks_pass=True)
        assert not scored["primary"]["pass"]
        assert not scored["control"]["pass"]
        assert scored["paired"]["shared_same_wrong_plan"] == 48
        assert scored["paired"]["only_early_wrong"] == 0
        assert scored["primary"]["by_class"]["near_absent"]["mistaken_for_positive"] == 48
        return

    data = json.loads(json_path.read_text(encoding="utf-8"))
    for r in data["results"]:
        recomputed = score_and_gate_near_miss(
            r["rows"], r["physical_lookup_calls"], data_checks_pass=r["data_checks_pass"]
        )
        assert recomputed["primary"]["pass"] == r["primary"]["pass"]
        assert recomputed["control"]["pass"] == r["control"]["pass"]
        assert recomputed["paired"] == r["paired"]
        assert r["data_checks_pass"]
        for arm in ("primary", "control"):
            picks = {c: [x for x in r["rows"] if x["class"] == c]
                     for c in ("positive", "near_absent", "far_absent")}
            assert all(len(group) == 48 for group in picks.values())
            key = arm + "_pick"
            assert all(x[key] == x["truth"] for x in picks["positive"])
            assert all(x[key] == "ABSTAIN" for x in picks["far_absent"])
            wrong = sum(x[key] != "ABSTAIN" for x in picks["near_absent"])
            assert wrong > 0 and not r[arm]["pass"]
            assert r["joint"][arm] == {"exact/refused/wrong": wrong,
                                       "exact/refused/refused": 48 - wrong}


def test_injected_collisions_are_detected():
    from experiments.near_miss import check_disjointness, check_no_alternatives_all_positions

    with jax.enable_x64():
        pair = np.eye(2)
        maps = np.stack([pair, pair])
        assert all(check_disjointness(pair, pair, pair, pair, pair).values())
        counts = check_no_alternatives_all_positions(
            pair, pair, ["abs_first", "ext_last"], maps, maps)
        assert list(counts.values()) == [1, 1, 1]

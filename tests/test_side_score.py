"""DEV unit tests for experiments/side_score.py using injected synthetic fixtures only."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

from experiments import side_score as ss


def _sha256_label(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _vec(seed: int, offset: float = 0.0) -> List[float]:
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(ss.STATE_DIM).astype(np.float32) + np.float32(offset)).tolist()


def _build_fixture_rows(
    *,
    n: int = 1,
    policies: tuple[str, ...] = ("dev_policy",),
    mode: str = "semantic",
    seed: int = 1402,
    zero_breaks: bool = False,
    prefix_fail_first: bool = False,
    donor_fail_first: bool = False,
) -> List[Dict[str, Any]]:
    """Build synthetic J510 rows with deterministic injected vectors."""
    rows: List[Dict[str, Any]] = []
    for p_idx, policy in enumerate(policies):
        for family in ss.FAMILIES:
            for i in range(n):
                for delay in ss.DELAYS:
                    for side in ss.SIDES:
                        base_seed = seed + p_idx * 1000 + i * 100 + delay * 10 + side
                        h0 = _vec(seed + p_idx)
                        r = _vec(base_seed + 2)
                        donor = base_seed - side + (10 if family == "memory" else 0)
                        other = base_seed - side + (10 if family == "old" else 0)
                        w_side, w_other = _vec(donor + side), _vec(donor + 1 - side)
                        c_side, c_other = _vec(other + side), _vec(other + 1 - side)

                        orig = ss.original_branch_side(family, side)
                        flipped = 1 - orig

                        prefix_ok = not (prefix_fail_first and i == 0 and side == 0 and delay == 1 and family == "old")
                        if prefix_ok:
                            prefix = [ss.INSPECT_0] * ss.prefix_len(family)
                        else:
                            prefix = [ss.INSPECT_1]

                        mid = ss.expected_mid_actions(family, delay)
                        mid_hashes = [_sha256_label(f"{family}|{i}|{delay}|m{k}") for k in range(len(mid))]
                        # Identical proposal hash across matched receiver sides 0 and 1.
                        prop_hash = _sha256_label(f"{family}|{i}|{delay}|proposal")

                        for arm in ss.ARMS:
                            needs_donor = arm in ss.DONOR_ARMS
                            if not prefix_ok:
                                rows.append({
                                    "policy": policy,
                                    "family": family,
                                    "i": i,
                                    "delay": delay,
                                    "side": side,
                                    "arm": arm,
                                    "prefix": prefix,
                                    "donor_ok": True,
                                    "tail": [],
                                    "hashes": [],
                                    "r": None,
                                    "used": None,
                                    "h_side": None,
                                    "h_other": None,
                                    "h0": h0,
                                })
                                continue

                            if arm in ss.WITHIN_DONOR_ARMS:
                                hs, ho = w_side, w_other
                            elif arm in ss.CROSS_DONOR_ARMS:
                                hs, ho = c_side, c_other
                            else:
                                hs, ho = None, None

                            donor_ok = True
                            if needs_donor and donor_fail_first and i == 0 and delay == 2:
                                if (family == "memory" and arm in ss.CROSS_DONOR_ARMS) or (family == "old" and arm in ss.WITHIN_DONOR_ARMS):
                                    donor_ok = False
                                    hs, ho = None, None

                            if not donor_ok:
                                rows.append({
                                    "policy": policy,
                                    "family": family,
                                    "i": i,
                                    "delay": delay,
                                    "side": side,
                                    "arm": arm,
                                    "prefix": prefix,
                                    "donor_ok": False,
                                    "tail": [],
                                    "hashes": [],
                                    "r": r,
                                    "used": None,
                                    "h_side": None,
                                    "h_other": None,
                                    "h0": h0,
                                })
                                continue

                            used_arr = ss._compute_expected_used(
                                arm,
                                np.asarray(r, dtype=np.float32),
                                np.asarray(h0, dtype=np.float32),
                                None if hs is None else np.asarray(hs, dtype=np.float32),
                                None if ho is None else np.asarray(ho, dtype=np.float32),
                            )

                            if arm == "intact":
                                target = orig
                            elif arm == "zero":
                                target = flipped if zero_breaks else orig
                            elif arm == "within_plus":
                                target = flipped
                            elif arm == "within_minus":
                                target = orig
                            elif arm == "cross_plus":
                                target = flipped if mode == "semantic" else orig
                            elif arm == "cross_minus":
                                target = flipped if mode == "physical" else orig
                            else:  # reset
                                target = orig

                            rows.append({
                                "policy": policy,
                                "family": family,
                                "i": i,
                                "delay": delay,
                                "side": side,
                                "arm": arm,
                                "prefix": prefix,
                                "donor_ok": True,
                                "tail": mid + [ss.INSPECT_0 + target],
                                "hashes": mid_hashes + [prop_hash],
                                "r": r,
                                "used": used_arr.tolist(),
                                "h_side": hs,
                                "h_other": ho,
                                "h0": h0,
                            })
    return rows


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_semantic_side_pass(tmp_path: Path) -> None:
    path = _write_jsonl(tmp_path / "semantic.jsonl", _build_fixture_rows(mode="semantic"))
    res = ss.score(path, n=1, policies=("dev_policy",))
    assert res["gate"]["prerequisites_pass"] is True
    assert res["gate"]["semantic_pass"] is True
    assert res["gate"]["physical_pass"] is False
    assert res["gate"]["verdict"] == "semantic_side"
    assert res["row_count"] == 2 * 1 * 2 * 2 * 7
    # Ensure strictly JSON-safe output.
    json.dumps(res)


def test_physical_action_pass(tmp_path: Path) -> None:
    path = _write_jsonl(tmp_path / "physical.jsonl", _build_fixture_rows(mode="physical"))
    res = ss.score(path, n=1, policies=("dev_policy",))
    assert res["gate"]["prerequisites_pass"] is True
    assert res["gate"]["semantic_pass"] is False
    assert res["gate"]["physical_pass"] is True
    assert res["gate"]["verdict"] == "physical_action"


def test_unresolved_when_zero_control_fails(tmp_path: Path) -> None:
    path = _write_jsonl(
        tmp_path / "zero_fail.jsonl",
        _build_fixture_rows(mode="semantic", zero_breaks=True),
    )
    with pytest.raises(ValueError, match="Zero edit"):
        ss.score(path, n=1, policies=("dev_policy",))


def test_unresolved_when_no_transfer_margin(tmp_path: Path) -> None:
    path = _write_jsonl(tmp_path / "ambig.jsonl", _build_fixture_rows(mode="none"))
    res = ss.score(path, n=1, policies=("dev_policy",))
    assert res["gate"]["prerequisites_pass"] is True
    assert res["gate"]["semantic_pass"] is False
    assert res["gate"]["physical_pass"] is False
    assert res["gate"]["verdict"] == "unresolved"


def test_prefix_and_donor_failures_counted_without_dropping(tmp_path: Path) -> None:
    rows = _build_fixture_rows(mode="semantic", prefix_fail_first=True, donor_fail_first=True)
    path = _write_jsonl(tmp_path / "failures.jsonl", rows)
    res = ss.score(path, n=1, policies=("dev_policy",))
    old_d1_intact = res["cells"]["dev_policy|old|d1"]["arms"]["intact"]
    assert old_d1_intact["total"] == 2
    assert old_d1_intact["prefix_fail"] == 1
    assert old_d1_intact["orig_rate"] == 0.5

    mem_d2_cross = res["cells"]["dev_policy|memory|d2"]["arms"]["cross_plus"]
    assert mem_d2_cross["total"] == 2
    assert mem_d2_cross["donor_fail"] == 2
    assert mem_d2_cross["flip_rate"] == 0.0
    assert res["gate"]["verdict"] == "unresolved"


def test_tamper_wrong_edit_equation_rejected(tmp_path: Path) -> None:
    rows = _build_fixture_rows(mode="semantic")
    for r in rows:
        if r["arm"] == "within_plus":
            r["used"][0] += 0.5
            break
    path = _write_jsonl(tmp_path / "bad_eq.jsonl", rows)
    with pytest.raises(ValueError, match="edit equation"):
        ss.score(path, n=1, policies=("dev_policy",))


def test_tamper_missing_key_rejected(tmp_path: Path) -> None:
    rows = _build_fixture_rows(mode="semantic")[:-1]
    path = _write_jsonl(tmp_path / "missing.jsonl", rows)
    with pytest.raises(ValueError, match="Key coverage"):
        ss.score(path, n=1, policies=("dev_policy",))


def test_tamper_proposal_hash_mismatch_rejected(tmp_path: Path) -> None:
    rows = _build_fixture_rows(mode="semantic")
    for r in rows:
        if r["family"] == "old" and r["delay"] == 1 and r["side"] == 1 and r["arm"] == "intact":
            r["hashes"][-1] = _sha256_label("tampered_proposal")
            break
    path = _write_jsonl(tmp_path / "bad_hash.jsonl", rows)
    with pytest.raises(ValueError, match="Branch input hash mismatch"):
        ss.score(path, n=1, policies=("dev_policy",))


def test_tamper_common_prefix_mismatch_rejected(tmp_path: Path) -> None:
    rows = _build_fixture_rows(mode="semantic")
    for r in rows:
        if r["family"] == "old" and r["delay"] == 1 and r["side"] == 0 and r["arm"] == "reset":
            r["r"] = [r["r"][0] + 0.25] + r["r"][1:]
            r["used"] = r["h0"]
            break
    path = _write_jsonl(tmp_path / "bad_r.jsonl", rows)
    with pytest.raises(ValueError, match="r mismatch"):
        ss.score(path, n=1, policies=("dev_policy",))


def test_reject_mid_hash_and_consistently_swapped_donors(tmp_path):
    rows = _build_fixture_rows(mode="semantic")
    rows[0]["hashes"][0] = "f" * 64
    with pytest.raises(ValueError, match="post-preview"):
        ss.score(_write_jsonl(tmp_path / "mid", rows), n=1, policies=("dev_policy",))
    rows = _build_fixture_rows(mode="semantic")
    for row in rows:
        if row["family"] == "old" and row["side"] == 0 and row["arm"] in ss.WITHIN_DONOR_ARMS:
            row["h_side"], row["h_other"] = row["h_other"], row["h_side"]
            row["used"] = ss._compute_expected_used(
                row["arm"], *(np.asarray(row[k], np.float32) for k in ("r", "h0", "h_side", "h_other"))
            ).tolist()
    with pytest.raises(ValueError, match="Inconsistent donor"):
        ss.score(_write_jsonl(tmp_path / "swap", rows), n=1, policies=("dev_policy",))

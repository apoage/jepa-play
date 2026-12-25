"""Tests for J156 compact store (no .data required)."""
from __future__ import annotations

import copy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from experiments import compact_store as cs

_INVERSE_MAP = {0: 2, 2: 0, 1: 3, 3: 1}
_FORWARD_ACTIONS = [2, 3]


def _synthetic_state():
    raw_store = {
        (2, "france"): "Paris",
        (0, "paris"): "France",
        (2, "germany"): "Berlin",
        (0, "berlin"): "Germany",
    }
    tombstone_table = {
        (2, "france"): ("Paris", False),
        (0, "paris"): ("France", False),
        (2, "germany"): (None, True),
        (0, "berlin"): (None, True),
    }
    vetoed_dest_keys = frozenset({"berlin"})
    return raw_store, tombstone_table, vetoed_dest_keys


def test_build_and_validate_round_trip() -> None:
    raw, tt, veto = _synthetic_state()
    payload = cs.build_snapshot_payload(raw, tt, veto, _INVERSE_MAP, _FORWARD_ACTIONS)
    b1 = cs._serialize_snapshot(payload)
    b2 = cs._serialize_snapshot(payload)
    assert b1 == b2
    assert len(b1) <= cs.SNAPSHOT_MAX_BYTES

    raw2, tt2, veto2 = cs.validate_snapshot_payload(payload, _INVERSE_MAP, _FORWARD_ACTIONS)
    assert raw2 == raw
    assert tt2 == tt
    assert veto2 == veto


def test_rejects_wrong_schema_and_extra_keys() -> None:
    raw, tt, veto = _synthetic_state()
    payload = cs.build_snapshot_payload(raw, tt, veto, _INVERSE_MAP, _FORWARD_ACTIONS)

    bad_schema = copy.deepcopy(payload)
    bad_schema["schema"] = "wrong-v0"
    with pytest.raises(ValueError, match="Unsupported snapshot schema"):
        cs.validate_snapshot_payload(bad_schema, _INVERSE_MAP, _FORWARD_ACTIONS)

    extra = copy.deepcopy(payload)
    extra["vectors"] = [[0.1, 0.2]]
    with pytest.raises(ValueError, match="extra="):
        cs.validate_snapshot_payload(extra, _INVERSE_MAP, _FORWARD_ACTIONS)


def test_rejects_duplicate_and_non_normalized_keys() -> None:
    raw, tt, veto = _synthetic_state()
    payload = cs.build_snapshot_payload(raw, tt, veto, _INVERSE_MAP, _FORWARD_ACTIONS)

    dup = copy.deepcopy(payload)
    dup["entries"].append([2, "france", "Paris", False])
    with pytest.raises(ValueError, match="Duplicate normalized entry key"):
        cs.validate_snapshot_payload(dup, _INVERSE_MAP, _FORWARD_ACTIONS)

    non_norm = copy.deepcopy(payload)
    non_norm["entries"][0][1] = "France"
    with pytest.raises(ValueError, match="Non-normalized source key"):
        cs.validate_snapshot_payload(non_norm, _INVERSE_MAP, _FORWARD_ACTIONS)


def test_rejects_bad_types() -> None:
    raw, tt, veto = _synthetic_state()
    payload = cs.build_snapshot_payload(raw, tt, veto, _INVERSE_MAP, _FORWARD_ACTIONS)

    bool_action = copy.deepcopy(payload)
    bool_action["entries"][0][0] = True
    with pytest.raises(ValueError, match="Invalid action"):
        cs.validate_snapshot_payload(bool_action, _INVERSE_MAP, _FORWARD_ACTIONS)

    int_withheld = copy.deepcopy(payload)
    int_withheld["entries"][0][3] = 0
    with pytest.raises(ValueError, match="Invalid withheld flag"):
        cs.validate_snapshot_payload(int_withheld, _INVERSE_MAP, _FORWARD_ACTIONS)


def test_rejects_reciprocal_mismatch_and_missing_reciprocal() -> None:
    raw, tt, veto = _synthetic_state()
    payload = cs.build_snapshot_payload(raw, tt, veto, _INVERSE_MAP, _FORWARD_ACTIONS)

    missing_rev = copy.deepcopy(payload)
    missing_rev["entries"] = [e for e in missing_rev["entries"] if not (e[0] == 0 and e[1] == "paris")]
    with pytest.raises(ValueError, match="Missing reciprocal entry"):
        cs.validate_snapshot_payload(missing_rev, _INVERSE_MAP, _FORWARD_ACTIONS)

    bad_rev = copy.deepcopy(payload)
    for e in bad_rev["entries"]:
        if e[0] == 0 and e[1] == "paris":
            e[2] = "Germany"
    with pytest.raises(ValueError, match="Inconsistent reciprocal entry"):
        cs.validate_snapshot_payload(bad_rev, _INVERSE_MAP, _FORWARD_ACTIONS)


def test_rejects_unwithheld_vetoed_link() -> None:
    raw, tt, veto = _synthetic_state()
    payload = cs.build_snapshot_payload(raw, tt, veto, _INVERSE_MAP, _FORWARD_ACTIONS)

    unwithheld_fwd = copy.deepcopy(payload)
    for e in unwithheld_fwd["entries"]:
        if e[0] == 2 and e[1] == "germany":
            e[3] = False
    with pytest.raises(ValueError, match="Vetoed forward entry not withheld"):
        cs.validate_snapshot_payload(unwithheld_fwd, _INVERSE_MAP, _FORWARD_ACTIONS)

    unwithheld_rev = copy.deepcopy(payload)
    for e in unwithheld_rev["entries"]:
        if e[0] == 0 and e[1] == "berlin":
            e[3] = False
    with pytest.raises(ValueError, match="Vetoed reciprocal entry not withheld"):
        cs.validate_snapshot_payload(unwithheld_rev, _INVERSE_MAP, _FORWARD_ACTIONS)


def test_rejects_duplicate_and_non_normalized_veto_key() -> None:
    raw, tt, veto = _synthetic_state()
    payload = cs.build_snapshot_payload(raw, tt, veto, _INVERSE_MAP, _FORWARD_ACTIONS)

    dup_v = copy.deepcopy(payload)
    dup_v["vetoed_dest_keys"].append("berlin")
    with pytest.raises(ValueError, match="Duplicate veto key"):
        cs.validate_snapshot_payload(dup_v, _INVERSE_MAP, _FORWARD_ACTIONS)

    non_norm_v = copy.deepcopy(payload)
    non_norm_v["vetoed_dest_keys"] = ["Berlin"]
    with pytest.raises(ValueError, match="Non-normalized veto key"):
        cs.validate_snapshot_payload(non_norm_v, _INVERSE_MAP, _FORWARD_ACTIONS)


def test_cli_query_uses_isolated_loader_and_no_reply() -> None:
    fake_bundle = {
        "ctx": {"missing_code": np.zeros(8, dtype=np.float32)},
        "presence_keys": frozenset(),
        "vetoed_dest_keys": frozenset(),
    }
    with (
        patch("experiments.compact_store.load_isolated_bundle", return_value=(object(), fake_bundle)) as mock_load,
        patch("experiments.compact_store.lrg.run_live_role_guarded_demo", return_value={"answer": "Afghan"}) as mock_run,
    ):
        rc = cs.main(["query", "Kabul", "Albanian", "--data-root", "iso", "--snapshot", "snap.json", "--plain"])

    assert rc == 0
    mock_load.assert_called_once_with(Path("iso"), Path("snap.json"))
    assert mock_run.call_args.kwargs["plain"] is True
    assert mock_run.call_args.kwargs["input_fn"]("anything") == ""


def test_rejects_asymmetric_nonvetoed_pair():
    payload = cs.build_snapshot_payload(*_synthetic_state(), _INVERSE_MAP, _FORWARD_ACTIONS)
    next(e for e in payload["entries"] if e[1] == "paris")[3] = True
    with pytest.raises(ValueError, match="Asymmetric"):
        cs.validate_snapshot_payload(payload, _INVERSE_MAP, _FORWARD_ACTIONS)


def test_saved_replay():
    import json

    result = json.loads(cs.DEFAULT_JSON_OUT.read_text())
    reference = json.loads(cs.DEFAULT_J148_PATH.read_text())["records"]["j146_j143_clean"]
    rows = result["isolated_records"]
    assert rows == reference and not result["sparse_full_overrides"]
    assert len(set(r["qid"] for r in rows)) == len(rows) == 330
    assert sum(r["out"] == "correct" for r in rows) == 130
    assert sum(r["out"] == "abstain" for r in rows) == 200
    assert all(r["wf"] == 0 and r["txt"] and r["tk"] == [[0, i] for i in range(len(r["txt"]))] for r in rows)
    meta = result["snapshot_meta"]
    assert meta["bytes"] <= 16384 and meta["sha256"] == meta["sha256_build2"]
    assert meta["n_keys"] == result["structural_parity"]["n_keys"] == 166
    assert all(result["structural_parity"].values())
    assert result["summaries"]["full"] == result["summaries"]["isolated"]
    assert result["all_pass"] and all(result["gates"].values())


def test_isolated_read_check_detects_extra_input(tmp_path):
    snapshot = tmp_path / "snapshot.json"
    navigator = tmp_path / "j91/navigator.npz"
    navigator.parent.mkdir()
    extra = tmp_path / "checked-evidence.json"
    for file in (snapshot, navigator, extra):
        file.touch()

    def load(root, path):
        path.read_bytes()
        (root / "j91/navigator.npz").read_bytes()
        return None, {}

    with patch.object(cs, "load_isolated_bundle", load):
        assert cs._isolated_replay(tmp_path, snapshot, [], {})[2]
        with patch.object(cs, "_run_requests", side_effect=lambda *args: extra.read_bytes()):
            assert not cs._isolated_replay(tmp_path, snapshot, [], {})[2]

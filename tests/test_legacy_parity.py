"""Unit tests for experiments.legacy_parity (mock traces, no scored data)."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import legacy_parity
from jepa_play.expression import tile_digest


def _make_record(query_id: int, *, policy: str = "p0", text_s: float = 0.01, drain_s: float = 0.02,
                 blocked_replay: bool = False, action: int = 5) -> dict:
    pixels = np.full((16, 16, 3), query_id % 256, dtype=np.uint8)
    rgb_hex = pixels.tobytes().hex()
    digest = tile_digest(pixels)
    return {
        "query_id": query_id,
        "policy": policy,
        "family": "fam_a",
        "key": f"k{query_id}",
        "actions": [action],
        "blocked_replay": blocked_replay,
        "text_s": text_s,
        "drain_s": drain_s,
        "segments": [
            {
                "query_id": query_id,
                "segment_index": 0,
                "action": action,
                "text": "ABSTAIN",
                "is_terminal": True,
                "outcome_name": "OK",
                "rgb_hex": rgb_hex,
                "digest": digest,
            }
        ],
    }


def _write_jsonl(path: Path, records: list[dict], *, gz: bool = False) -> Path:
    opener = gzip.open if gz else open
    with opener(path, "wt", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")
    return path


def _make_full_trace(count: int = 720, **kwargs) -> list[dict]:
    return [_make_record(i, blocked_replay=(i == 0), **kwargs) for i in range(count)]


def test_compare_plain_and_gz_ignores_timings(tmp_path: Path):
    old_records = _make_full_trace(text_s=0.01, drain_s=0.02)
    new_records = _make_full_trace(text_s=0.99, drain_s=1.23)

    old_path = _write_jsonl(tmp_path / "old.jsonl", old_records)
    new_path = _write_jsonl(tmp_path / "new.jsonl.gz", new_records, gz=True)

    result = legacy_parity.compare(old_path, new_path)
    assert result == {"episodes": 720, "segments": 720}
    json.dumps(result)


def test_compare_rejects_wrong_count(tmp_path: Path):
    old_path = _write_jsonl(tmp_path / "old.jsonl", _make_full_trace(719))
    new_path = _write_jsonl(tmp_path / "new.jsonl", _make_full_trace(720))

    with pytest.raises(ValueError, match="719"):
        legacy_parity.compare(old_path, new_path)


def test_compare_rejects_out_of_order_query_id(tmp_path: Path):
    old_records = _make_full_trace()
    new_records = _make_full_trace()
    new_records[1], new_records[2] = new_records[2], new_records[1]

    old_path = _write_jsonl(tmp_path / "old.jsonl", old_records)
    new_path = _write_jsonl(tmp_path / "new.jsonl", new_records)

    with pytest.raises(ValueError, match="query_id"):
        legacy_parity.compare(old_path, new_path)


def test_compare_rejects_missing_field(tmp_path: Path):
    old_records = _make_full_trace()
    new_records = _make_full_trace()
    del new_records[0]["family"]

    old_path = _write_jsonl(tmp_path / "old.jsonl", old_records)
    new_path = _write_jsonl(tmp_path / "new.jsonl", new_records)

    with pytest.raises(ValueError, match="missing required field"):
        legacy_parity.compare(old_path, new_path)


def test_compare_rejects_action_and_blocked_replay_mismatch(tmp_path: Path):
    old_records = _make_full_trace()
    bad_action = _make_full_trace()
    bad_action[0]["actions"] = [6]
    bad_action[0]["segments"][0]["action"] = 6

    with pytest.raises(ValueError, match="actions mismatch"):
        legacy_parity.compare(
            _write_jsonl(tmp_path / "old1.jsonl", old_records),
            _write_jsonl(tmp_path / "new1.jsonl", bad_action),
        )

    bad_blocked = _make_full_trace()
    bad_blocked[0]["blocked_replay"] = False
    with pytest.raises(ValueError, match="blocked_replay mismatch"):
        legacy_parity.compare(
            _write_jsonl(tmp_path / "old2.jsonl", old_records),
            _write_jsonl(tmp_path / "new2.jsonl", bad_blocked),
        )


def test_compare_rejects_invalid_digest(tmp_path: Path):
    old_records = _make_full_trace()
    new_records = _make_full_trace()
    old_records[3]["segments"][0]["digest"] = "0" * 16
    new_records[3]["segments"][0]["digest"] = "0" * 16

    old_path = _write_jsonl(tmp_path / "old.jsonl", old_records)
    new_path = _write_jsonl(tmp_path / "new.jsonl", new_records)

    with pytest.raises(ValueError, match="invalid RGB tile digest"):
        legacy_parity.compare(old_path, new_path)


@pytest.mark.parametrize("field", ["text", "outcome_name"])
@pytest.mark.parametrize("bad", [None, " ", 1])
def test_identically_broken_segments_fail(tmp_path, field, bad):
    rows = _make_full_trace()
    segment = rows[0]["segments"][0]
    if bad is None:
        del segment[field]
    else:
        segment[field] = bad
    path = _write_jsonl(tmp_path / "both.jsonl", rows)
    with pytest.raises(ValueError, match=field):
        legacy_parity.compare(path, path)

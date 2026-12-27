"""Compare two J511 stream_replay JSONL traces for exact legacy parity.

Checks plain or gzip-compressed JSONL traces produced by
``experiments.stream_replay``. Requires exactly 720 ordered unique query IDs
``0..719`` with matching ``policy``, ``family``, ``key``, ``actions``,
``blocked_replay``, and ``segments`` (including valid RGB tile digests).
Timings (``text_s``, ``drain_s``) are ignored.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np

from jepa_play.expression import tile_digest

EXPECTED_EPISODES = 720
_TILE_BYTES = 16 * 16 * 3
_REQUIRED_RECORD_FIELDS = (
    "query_id",
    "policy",
    "family",
    "key",
    "actions",
    "segments",
    "blocked_replay",
)


def _open_jsonl(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def _load_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Trace file not found: {path}")
    records: list[dict[str, Any]] = []
    with _open_jsonl(path) as handle:
        for line_no, raw in enumerate(handle, start=1):
            stripped = raw.strip()
            if not stripped:
                raise ValueError(f"{path}:{line_no}: unexpected blank line")
            obj = json.loads(stripped)
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object")
            records.append(obj)
    return records


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_record_fields(record: dict[str, Any], label: str) -> None:
    for field in _REQUIRED_RECORD_FIELDS:
        if field not in record:
            raise ValueError(f"{label}: missing required field {field!r}")
    if not _is_int(record["query_id"]):
        raise ValueError(f"{label}: query_id must be an int")
    if not isinstance(record["blocked_replay"], bool):
        raise ValueError(f"{label}: blocked_replay must be a bool")
    actions = record["actions"]
    if not isinstance(actions, list) or not actions or not all(_is_int(a) for a in actions):
        raise ValueError(f"{label}: actions must be a non-empty list of ints")
    segments = record["segments"]
    if not isinstance(segments, list) or len(segments) != len(actions):
        raise ValueError(f"{label}: segments length must match non-empty actions")


def _validate_segment_digest(segment: dict[str, Any], query_id: int, pos: int, action: int, is_last: bool, label: str) -> None:
    for field in ("query_id", "segment_index", "action", "is_terminal", "rgb_hex", "digest"):
        if field not in segment:
            raise ValueError(f"{label}: missing segment field {field!r}")
    for field in ("text", "outcome_name"):
        value = segment.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{label}: missing or invalid {field}")
    if segment["query_id"] != query_id or segment["segment_index"] != pos or segment["action"] != action:
        raise ValueError(f"{label}: segment metadata mismatch")
    if segment["is_terminal"] is not is_last:
        raise ValueError(f"{label}: segment is_terminal mismatch")
    rgb_hex = segment["rgb_hex"]
    if not isinstance(rgb_hex, str):
        raise ValueError(f"{label}: rgb_hex must be a hex string")
    try:
        raw = bytes.fromhex(rgb_hex)
    except ValueError as exc:
        raise ValueError(f"{label}: invalid rgb_hex") from exc
    if len(raw) != _TILE_BYTES:
        raise ValueError(f"{label}: rgb_hex decoded to {len(raw)} bytes, expected {_TILE_BYTES}")
    pixels = np.frombuffer(raw, dtype=np.uint8).reshape(16, 16, 3)
    expected_digest = tile_digest(pixels)
    if segment["digest"] != expected_digest:
        raise ValueError(f"{label}: invalid RGB tile digest")


def compare(old_path: str | Path, new_path: str | Path) -> dict[str, int]:
    """Compare two J511 ``stream_replay`` JSONL traces (plain or ``.gz``).

    Returns a JSON-safe dict ``{"episodes": 720, "segments": total_segments}``.
    Raises ``ValueError`` on missing fields, wrong count/order of query IDs,
    field mismatches, invalid RGB digests, or ``blocked_replay`` disagreement.
    """
    old_records = _load_records(Path(old_path))
    new_records = _load_records(Path(new_path))

    if len(old_records) != EXPECTED_EPISODES:
        raise ValueError(f"old trace has {len(old_records)} records, expected {EXPECTED_EPISODES}")
    if len(new_records) != EXPECTED_EPISODES:
        raise ValueError(f"new trace has {len(new_records)} records, expected {EXPECTED_EPISODES}")

    total_segments = 0
    for idx, (old_rec, new_rec) in enumerate(zip(old_records, new_records)):
        _validate_record_fields(old_rec, f"old[{idx}]")
        _validate_record_fields(new_rec, f"new[{idx}]")

        if old_rec["query_id"] != idx:
            raise ValueError(f"old[{idx}]: expected query_id {idx}, got {old_rec['query_id']}")
        if new_rec["query_id"] != idx:
            raise ValueError(f"new[{idx}]: expected query_id {idx}, got {new_rec['query_id']}")

        for field in ("policy", "family", "key", "actions", "blocked_replay"):
            if old_rec[field] != new_rec[field]:
                raise ValueError(f"query_id={idx}: {field} mismatch ({old_rec[field]!r} != {new_rec[field]!r})")

        actions = old_rec["actions"]
        old_segs = old_rec["segments"]
        new_segs = new_rec["segments"]
        for pos, (old_seg, new_seg) in enumerate(zip(old_segs, new_segs)):
            if not isinstance(old_seg, dict) or not isinstance(new_seg, dict):
                raise ValueError(f"query_id={idx} seg[{pos}]: segment must be a JSON object")
            if old_seg != new_seg:
                raise ValueError(f"query_id={idx} seg[{pos}]: segment mismatch")
            is_last = pos == len(actions) - 1
            _validate_segment_digest(old_seg, idx, pos, actions[pos], is_last, f"query_id={idx} seg[{pos}]")
        total_segments += len(actions)

    return {"episodes": EXPECTED_EPISODES, "segments": int(total_segments)}

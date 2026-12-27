"""DEV unit tests for experiments/stream_cases.py."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from experiments import memory_world, revisit_world, stream_cases


def _write_jsonl(path: Path, rows: List[Dict[str, Any]], *, gz: bool = False) -> None:
    text = "".join(json.dumps(r) + "\n" for r in rows)
    if gz:
        with gzip.open(path, "wt", encoding="utf-8") as fh:
            fh.write(text)
    else:
        path.write_text(text, encoding="utf-8")


def _build_mock_archives(
    root: Path,
    *,
    policies: tuple[str, ...] = ("rotated_2901",),
    n: int = 1,
    memory_seed: int = 1402,
    gz: bool = False,
) -> None:
    suffix = ".jsonl.gz" if gz else ".jsonl"
    connected_rows: List[Dict[str, Any]] = []
    offline_rows: List[Dict[str, Any]] = []
    memory_rows: List[Dict[str, Any]] = []

    for policy in policies:
        for d in (1, 2):
            for s in (0, 1):
                for mode in revisit_world.MODES:
                    connected_rows.append(
                        {
                            "policy": policy,
                            "variant": "feedback", "key": [0, d, s, mode],
                            "actions": [0, 1, 4],
                        }
                    )
        # Skip old revision row should be ignored in offline.jsonl.
        offline_rows.append(
            {
                "policy": policy,
                "source": "old",
                "key": [0, 1, 0, 0],
                "actions": [0, 4],
            }
        )
        for i in range(n):
            for d in (1, 2):
                for s in (0, 1):
                    offline_rows.append(
                        {
                            "policy": policy,
                            "source": "new_offline",
                            "key": [i, d, s, "branch_hit"],
                            "actions": [1, 2, 4],
                        }
                    )
        for d in (1, 2):
            for s in (0, 1):
                for mode in revisit_world.MODES:
                    if mode != "branch_hit":
                        offline_rows.append(
                            {
                                "policy": policy,
                                "source": "new_offline",
                                "key": [0, d, s, mode],
                                "actions": [2, 5],
                            }
                        )
        for d in (1, 2, 3):
            for order in (0, 1):
                for goal in (0, 1):
                    for mode in memory_world.MODES:
                        memory_rows.append(
                            {
                                "policy": policy,
                                "seed": memory_seed, "delay": d, "order": order,
                                "goal": goal, "mode": mode, "variant": "aligned",
                                "actions": [0, 6, 4],
                            }
                        )

    _write_jsonl(root / f"connected{suffix}", connected_rows, gz=gz)
    _write_jsonl(root / f"offline{suffix}", offline_rows, gz=gz)
    _write_jsonl(root / f"memory{suffix}", memory_rows, gz=gz)


def test_select_plain_and_gzip_match(tmp_path: Path) -> None:
    plain_dir = tmp_path / "plain"
    gz_dir = tmp_path / "gz"
    plain_dir.mkdir()
    gz_dir.mkdir()

    policies = ("rotated_2901", "rotated_2902")
    _build_mock_archives(plain_dir, policies=policies, n=1, memory_seed=1402, gz=False)
    _build_mock_archives(gz_dir, policies=policies, n=1, memory_seed=1402, gz=True)

    plain = stream_cases.select(
        plain_dir, policies=policies, seed=1402, n=1, memory_seed=1402
    )
    gz = stream_cases.select(
        gz_dir, policies=policies, seed=1402, n=1, memory_seed=1402
    )

    # For n=1: 16 connected + 16 offline + 84 memory = 116 per policy.
    assert len(plain) == 2 * 116
    assert len(gz) == len(plain)

    # Deterministic sort by (policy, family, key).
    sort_keys = [(p, f, k) for p, f, k, _, _ in plain]
    assert sort_keys == sorted(sort_keys)

    for (p1, f1, k1, _, a1), (p2, f2, k2, _, a2) in zip(plain, gz, strict=True):
        assert (p1, f1, k1, a1) == (p2, f2, k2, a2)

    # Offline worlds have memory=None.
    offline_items = [item for item in plain if item[1] == "offline"]
    assert len(offline_items) == 2 * 16
    assert all(item[3].memory is None for item in offline_items)


def test_select_rejects_duplicate_entry(tmp_path: Path) -> None:
    _build_mock_archives(tmp_path, n=1)
    conn_path = tmp_path / "connected.jsonl"
    dup = {
        "variant": "feedback",
        "policy": "rotated_2901",
        "key": [0, 1, 0, "branch_hit"],
        "actions": [0, 4],
    }
    with conn_path.open("at", encoding="utf-8") as fh:
        fh.write(json.dumps(dup) + "\n")

    with pytest.raises(ValueError, match="duplicate"):
        stream_cases.select(tmp_path, policies=("rotated_2901",), seed=1402, n=1, memory_seed=1402)


def test_select_rejects_missing_entry(tmp_path: Path) -> None:
    _build_mock_archives(tmp_path, n=1)
    mem_path = tmp_path / "memory.jsonl"
    lines = mem_path.read_text(encoding="utf-8").splitlines()
    mem_path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Missing memory entry"):
        stream_cases.select(tmp_path, policies=("rotated_2901",), seed=1402, n=1, memory_seed=1402)


def test_select_rejects_malformed_actions(tmp_path: Path) -> None:
    _build_mock_archives(tmp_path, n=1)
    off_path = tmp_path / "offline.jsonl"
    bad = {
        "policy": "rotated_2901",
        "source": "new_offline",
        "key": [0, 1, 0, "branch_hit"],
        "actions": [0, 99],
    }
    lines = [
        json.dumps(bad)
        if '"source": "new_offline"' in line and '[0, 1, 0, "branch_hit"]' in line
        else line
        for line in off_path.read_text(encoding="utf-8").splitlines()
    ]
    off_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="invalid action"):
        stream_cases.select(tmp_path, policies=("rotated_2901",), seed=1402, n=1, memory_seed=1402)


def test_select_rejects_mismatched_source(tmp_path: Path) -> None:
    _build_mock_archives(tmp_path, n=1)
    off_path = tmp_path / "offline.jsonl"
    lines = off_path.read_text(encoding="utf-8").splitlines()
    bad_line = json.dumps(
        {
            "policy": "rotated_2901",
            "source": "wrong_source",
            "key": [0, 1, 0, "branch_hit"],
            "actions": [0, 4],
        }
    )
    lines.append(bad_line)
    off_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="mismatched source"):
        stream_cases.select(tmp_path, policies=("rotated_2901",), seed=1402, n=1, memory_seed=1402)

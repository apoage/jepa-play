"""Unit and independent replay tests for J131 reason_stream (no .data required)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from experiments import reason_stream as r131
from experiments import veto_status as v130

ROOT = Path(__file__).resolve().parents[1]


def test_tombstone_table_single_read_and_no_rejected_value() -> None:
    raw = {
        (0, "a"): "b",
        (1, "b"): "a",
        (0, "c"): "SECRET_REJECTED",
        (1, "secret_rejected"): "c",
    }
    filtered = {
        (0, "a"): "b",
        (1, "b"): "a",
    }
    table, stats = r131.build_tombstone_table(raw, filtered)
    assert stats == {"accepted_entries": 2, "tombstone_entries": 2, "total_entries": 4}
    assert "SECRET_REJECTED" not in repr(table)

    lookup = r131.TombstoneLookup(table)
    assert lookup(0, "a") == "b"
    assert lookup.was_withheld(0, "a") is False
    assert lookup(0, "c") is None
    assert lookup.was_withheld(0, "c") is True
    assert lookup(1, "SECRET_REJECTED") is None
    assert lookup.was_withheld(1, "SECRET_REJECTED") is True
    assert lookup(0, "absent") is None
    assert lookup.was_withheld(0, "absent") is False
    assert lookup.spy_calls == 4


def test_unknown_goal_and_continuation_priority_with_withheld_bit() -> None:
    plans = {0: [(1, (1, 2), 0)]}
    lookup = r131.TombstoneLookup({(1, "src"): (None, True), (3, "mid"): (None, True)})

    # Unknown goal: 0 reads, unknown_goal reason.
    res = v130.diagnose_missing_evidence(
        source_name="src",
        answer=None,
        conflict_stage=None,
        inferred_goal=None,
        inferred_source=None,
        source_trace=[[1, "src", None, "miss", None, None]],
        followup_trace=[],
        base_plans_by_goal=plans,
        presence_fn=lookup.was_withheld,
    )
    assert res["reason"] == "unknown_goal"
    assert res["presence_calls"] == 0
    assert lookup.spy_calls == 0

    # Continuation priority: fetch (3, "mid") once, then diagnose using local bit map.
    assert lookup(3, "mid") is None
    res = v130.diagnose_missing_evidence(
        source_name="src",
        answer=None,
        conflict_stage=None,
        inferred_goal=0,
        inferred_source=1,
        source_trace=[[1, "src", None, "miss", None, None]],
        followup_trace=[[3, "mid", None, "miss", None, None]],
        base_plans_by_goal=plans,
        presence_fn=lookup.was_withheld,
    )
    assert res["reason"] == "evidence_withheld"
    assert res["presence_trace"] == [[3, "mid", True]]
    assert lookup.spy_calls == 1


def test_independent_json_replay_j131_vs_j130_j129() -> None:
    j131_path = ROOT / "notes/results/reason-stream.json"
    j130_path = ROOT / "notes/results/veto-status.json"
    j129_path = ROOT / "notes/results/role-only.json"

    raw = j131_path.read_text(encoding="utf-8")
    assert j131_path.stat().st_size <= r131.MAX_JSON_BYTES
    assert "/home/" not in raw
    assert "/run/media/" not in raw

    j131 = json.loads(raw)
    j130 = json.loads(j130_path.read_text(encoding="utf-8"))
    j129 = json.loads(j129_path.read_text(encoding="utf-8"))

    cols = j131["record_schema"]
    clean_rows = [dict(zip(cols, row, strict=True)) for row in j131["clean_cases"]]
    swap_rows = [dict(zip(cols, row, strict=True)) for row in j131["swap_cases"]]

    assert len(clean_rows) == 330
    assert len(swap_rows) == 190

    # Exact parity with J130 reasons & bit traces, J129 answered cases, and no extra reads.
    for row, r129, r130 in zip(j131["clean_cases"], j129["clean_role_only_cases"], j130["clean_cases"], strict=True):
        assert row[16] == r130[16]  # reason
        assert row[17] == r130[18]  # evidence_trace
        assert row[21] <= r129[14]  # spy_total_calls <= J129 total_calls
        if r129[2] is not None:
            assert row[:16] == r129[:16]
        else:
            assert row[4] == []  # no partial facts
            assert row[18] == 1  # single abstention segment
            assert row[9] is True  # visual_complete
            assert row[11] == j131["missing_tile_digest"]

    for row, r129, r130 in zip(j131["swap_cases"], j129["swap_role_only_cases"], j130["swap_cases"], strict=True):
        assert row[16] == r130[16] == "evidence_withheld"
        assert row[17] == r130[18]
        assert row[21] <= r129[14]
        assert row[4] == []
        assert row[18] == 1
        assert row[9] is True
        assert row[11] == j131["missing_tile_digest"]

    # Costs and gates match.
    pc = j131["metrics"]["physical_costs"]
    assert sum(r["spy_total_calls"] for r in clean_rows) == pc["clean_spy_total_calls"]
    assert sum(r["spy_total_calls"] for r in swap_rows) == pc["swap_spy_total_calls"]
    assert j131["metrics"]["clean_reasons"]["unknown_goal"] == 72
    assert j131["passed"] is True
    assert all(j131["gates"].values())

    for arm in ("clean", "swap"):
        for row, ref in zip(j131[arm + "_cases"], j129[arm + "_role_only_cases"], strict=True):
            assert row[:3] == ref[:3]
            assert row[19:22] == row[12:15] == ref[12:15]
            if row[2] is None:
                assert row[10] == r131.cr._digest_list([r131.ABSTENTION_TEXTS[row[16]]])
                assert row[11] == j131["missing_tile_digest"]


def test_partial_segments_and_latents_do_not_reach_consumers():
    partial = r131.expr.TextSegment(7, 0, "partial", 1, "source", "intermediate", False)
    buf = r131._BufferingStream()
    buf.submit(7, 0, np.ones(3))
    for reason in ("unknown_goal", "ordinary_missing", "evidence_withheld"):
        output = []
        tiles = r131._BufferingStream()
        r131.emit_decision(7, reason, [partial], buf, np.zeros(3), tiles, output.append)
        assert output == [r131.expr.TextSegment(
            7, 0, r131.ABSTENTION_TEXTS[reason], None, "", None, True)]
        assert len(tiles.items) == 1 and tiles.items[0][:2] == (7, 0)
        np.testing.assert_array_equal(tiles.items[0][2], np.zeros(3))


def test_diagnostic_reads_only_cached_bits():
    class Spy(dict):
        reads = 0

        def get(self, k, default=None):
            self.reads += 1
            return super().get(k, default)

    table = Spy({(1, "x"): (None, True)})
    lookup = r131.TombstoneLookup(table)
    assert lookup(1, "X") is None
    assert lookup.was_withheld(1, "X") and table.reads == 1

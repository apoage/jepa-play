"""Unit and independent replay tests for J130 veto_status (no .data required)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from experiments import role_only as r129
from experiments import veto_status as v130

ROOT = Path(__file__).resolve().parents[1]


def test_spy_presence_only_no_non_plan_and_no_checks_on_answer_or_unknown_goal() -> None:
    calls: list[tuple[int, str]] = []

    def spy(act: int, ent: str) -> bool:
        calls.append((int(act), str(ent)))
        return True

    plans = {0: [(1, (1, 2), 0)]}  # plan first action is 1

    # 1. Answered case: 0 presence calls.
    res = v130.diagnose_missing_evidence(
        source_name="src",
        answer="ans",
        conflict_stage=None,
        inferred_goal=0,
        inferred_source=1,
        source_trace=[[1, "src", None, "miss", None, None]],
        followup_trace=[[2, "mid", None, "miss", None, None]],
        base_plans_by_goal=plans,
        presence_fn=spy,
    )
    assert res["reason"] == "answered"
    assert res["presence_calls"] == 0
    assert calls == []

    # 2. Unknown goal: 0 presence calls.
    res = v130.diagnose_missing_evidence(
        source_name="src",
        answer=None,
        conflict_stage=None,
        inferred_goal=None,
        inferred_source=None,
        source_trace=[[1, "src", None, "miss", None, None]],
        followup_trace=[],
        base_plans_by_goal=plans,
        presence_fn=spy,
    )
    assert res["reason"] == "unknown_goal"
    assert res["presence_calls"] == 0
    assert calls == []

    # 3. Non-plan action miss is excluded when no usable source found.
    res = v130.diagnose_missing_evidence(
        source_name="src",
        answer=None,
        conflict_stage=None,
        inferred_goal=0,
        inferred_source=None,
        source_trace=[
            [9, "src", None, "miss", None, None],  # non-plan conflict probe
            [1, "other", None, "miss", None, None],  # wrong entity
            [1, "src", None, "miss", None, None],  # valid plan first miss at source
        ],
        followup_trace=[],
        base_plans_by_goal=plans,
        presence_fn=spy,
    )
    assert res["reason"] == "evidence_withheld"
    assert res["presence_calls"] == 1
    assert calls == [(1, "src")]
    assert res["presence_trace"] == [[1, "src", True]]


def test_spy_continuation_priority() -> None:
    calls: list[tuple[int, str]] = []

    def spy(act: int, ent: str) -> bool:
        calls.append((int(act), str(ent)))
        return False

    plans = {0: [(1, (1, 2), 0)]}
    res = v130.diagnose_missing_evidence(
        source_name="src",
        answer=None,
        conflict_stage=None,
        inferred_goal=0,
        inferred_source=1,  # usable source found -> continuation priority
        source_trace=[
            [1, "src", None, "miss", None, None],  # unrelated earlier miss
        ],
        followup_trace=[
            [2, "mid", "ok", "ok", "mid", None],  # hit, ignore
            [3, "mid", None, "miss", None, None],  # continuation miss
        ],
        base_plans_by_goal=plans,
        presence_fn=spy,
    )
    assert res["reason"] == "ordinary_missing"
    assert res["presence_calls"] == 1
    assert calls == [(3, "mid")]


def test_independent_json_replay_j130_vs_j129_j126() -> None:
    j130_path = ROOT / "notes/results/veto-status.json"
    j129_path = ROOT / "notes/results/role-only.json"
    j126_path = ROOT / "notes/results/answer-stream.json"

    raw = j130_path.read_text(encoding="utf-8")
    assert j130_path.stat().st_size <= v130.MAX_JSON_BYTES
    assert "/home/" not in raw
    assert "/run/media/" not in raw

    j130 = json.loads(raw)
    j129 = json.loads(j129_path.read_text(encoding="utf-8"))
    j126 = json.loads(j126_path.read_text(encoding="utf-8"))

    cols = j130["record_schema"]
    clean_rows = [dict(zip(cols, row, strict=True)) for row in j130["clean_cases"]]
    swap_rows = [dict(zip(cols, row, strict=True)) for row in j130["swap_cases"]]

    assert len(clean_rows) == 330
    assert len(swap_rows) == 190

    # Exact J129 parity on first 16 columns.
    for row, r129 in zip(j130["clean_cases"], j129["clean_role_only_cases"], strict=True):
        assert row[:16] == r129[:16]
    for row, r129 in zip(j130["swap_cases"], j129["swap_role_only_cases"], strict=True):
        assert row[:16] == r129[:16]

    # Presence traces, reasons, and max calls.
    assert all(r["reason"] == "evidence_withheld" for r in swap_rows)
    assert all(r["presence_calls"] == len(r["presence_trace"]) for r in clean_rows + swap_rows)
    assert max(r["presence_calls"] for r in clean_rows + swap_rows) <= 2
    assert sum(1 for r in clean_rows + swap_rows if r["answer"] is not None and r["presence_calls"] > 0) == 0

    # Physical costs match JSON metrics.
    pc = j130["metrics"]["physical_costs"]
    assert sum(r["total_calls"] for r in clean_rows) == pc["clean_non_diag_calls"]
    assert sum(r["presence_calls"] for r in clean_rows) == pc["clean_presence_calls"]
    assert sum(r["total_calls"] for r in swap_rows) == pc["swap_non_diag_calls"]
    assert sum(r["presence_calls"] for r in swap_rows) == pc["swap_presence_calls"]

    # Confusion vs J126.
    j126_cols = j126["clean_schema"]
    j126_by_req = {
        int(r["req_idx"]): r for r in (dict(zip(j126_cols, row, strict=True)) for row in j126["clean_cases"])
    }
    conf: dict[str, int] = {}
    for r in clean_rows:
        r126 = j126_by_req[int(r["req_idx"])]
        k = f"{'ans' if r126['answer'] is not None else 'noans'}_to_{r['reason']}"
        conf[k] = conf.get(k, 0) + 1
    assert conf == j130["metrics"]["vs_j126_confusion"]

    # Gates are honestly recorded (negative gate kept).
    assert j130["gates"]["exact_j129_parity"] is True
    assert j130["gates"]["all_190_swaps_withheld"] is True
    assert j130["gates"]["all_46_lost_clean_withheld"] is True
    assert j130["gates"]["zero_answered_flagged"] is True
    assert j130["gates"]["max_extra_presence_calls_le_2"] is True
    assert j130["gates"]["clean_unanswered_ordinary_ge_120"] is False
    assert j130["passed"] is False

    # J98 raw key support is invariant under the J127 reciprocal swaps.
    from jepa_play.navigator import key

    evidence = json.loads((j130_path.parent / "outer-agreement.json").read_text())
    a, b, c, d = evidence["scorer_only"]["trusted_perm"]
    inverse = {a: b, b: a, c: d, d: c}
    keys = set()
    for rec in evidence["records"]:
        act = rec["outer_veto_action"]
        if act is not None:
            x, y = map(key, rec["pair"])
            keys.update(((act, x), (inverse[act], y)))
    assert len(keys) == 166
    orders = json.loads((j130_path.parent / "spelling-order.json").read_text())["cases"]["clean_spelling_order"]
    for row in clean_rows + swap_rows:
        ref = orders[row["req_idx"]]
        assert row["qid"] == ref[0]
        trace = []
        if row["answer"] is not None:
            reason = "answered"
        elif row["inferred_goal"] is None:
            reason = "unknown_goal"
        else:
            if row["facts"]:
                (act, src, mid), = row["facts"]
                assert src == ref[13]
                (path,) = [p[1] for p in ref[18] if p[1][0] == act]
                candidates = [(path[1], key(mid))]
            else:
                candidates = [(p[1][0], key(ref[13])) for p in ref[18]]
            reason = "ordinary_missing"
            for probe in candidates:
                trace.append([*probe, probe in keys])
                if probe in keys:
                    reason = "evidence_withheld"
                    break
        assert (row["reason"], row["presence_trace"]) == (reason, trace)
    assert conf["noans_to_ordinary_missing"] == j130["metrics"]["orig_unanswered_ordinary"] < 120
    assert conf["ans_to_evidence_withheld"] == 46

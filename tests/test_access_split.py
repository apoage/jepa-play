"""Unit and saved-replay tests for J154 access_split (no .data required)."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from experiments import access_split as asp
from experiments import quarantine_impact as qi
from jepa_play import navigator as nav

REPO_ROOT = Path(__file__).resolve().parents[1]
_STEP_RE = re.compile(r"^step (\d+): op (\d+) on (.+) -> (.+)$")


def _load_fixtures() -> tuple[dict[str, Any], dict[str, Any], list[list[Any]], dict[str, Any]]:
    data = json.loads((REPO_ROOT / "notes" / "results" / "access-split.json").read_text(encoding="utf-8"))
    j153 = json.loads((REPO_ROOT / "notes" / "results" / "live-recovery.json").read_text(encoding="utf-8"))
    j107_raw = json.loads((REPO_ROOT / "notes" / "results" / "blind-goals.json").read_text(encoding="utf-8"))["cases"]["primary_clean"]
    j102 = json.loads((REPO_ROOT / "notes" / "results" / "coherent-store.json").read_text(encoding="utf-8"))
    return data, j153, j107_raw, j102


def _build_j102_edges(j102: dict[str, Any]) -> dict[tuple[int, str], str]:
    edges: dict[tuple[int, str], str] = {}
    for entry in j102["clean_links"]:
        act = int(entry["action"])
        sk = nav.key(entry["pair"][0])
        dk = nav.key(entry["pair"][1])
        edges[(act, sk)] = dk
    outer = json.loads((REPO_ROOT / "notes" / "results" / "outer-agreement.json").read_text(encoding="utf-8"))
    a, b, c, d = outer["scorer_only"]["trusted_perm"]
    inverse = {a: b, b: a, c: d, d: c}
    for (act, src), dst in list(edges.items()):
        edges[(inverse[act], dst)] = src
    assert len(edges) == 166
    return edges


def _check_ordered_visuals(rec: dict[str, Any]) -> bool:
    return bool(rec["txt"]) and rec["tk"] == [[0, i] for i in range(len(rec["txt"]))]


def _count_wrong_facts_j102(rec: dict[str, Any], j102_edges: dict[tuple[int, str], str]) -> int:
    wrong = 0
    steps = 0
    for line in rec["txt"]:
        m = _STEP_RE.match(line)
        if m is None:
            assert not line.startswith("step ")
            continue
        assert int(m.group(1)) == steps
        steps += 1
        op = int(m.group(2))
        src_k = nav.key(m.group(3))
        dst_k = nav.key(m.group(4))
        if j102_edges.get((op, src_k)) != dst_k:
            wrong += 1
    assert steps == rec["nf"]
    return wrong


def _expected_outcome(ans: str | None, gold: str) -> str:
    if ans is None:
        return "abstain"
    return "correct" if nav.key(ans) == nav.key(gold) else "wrong"


def test_classify_access_pattern_synthetic_interaction_control() -> None:
    def _rec(ans: str | None, rsn: str) -> dict[str, Any]:
        return {"ans": ans, "rsn": rsn, "txt": [rsn], "tk": [[0, 0]], "cb": 0}

    bb = _rec(None, "base_abstain")
    ii = _rec("target", "ok")
    # Single-channel facts only
    assert asp.classify_access_pattern(bb, ii, fi=ii, gi=bb) == "facts_only"
    # Single-channel goal only
    assert asp.classify_access_pattern(bb, ii, fi=bb, gi=ii) == "goal_only"
    # Both channels required (interaction: neither single channel reaches II)
    assert asp.classify_access_pattern(bb, ii, fi=bb, gi=bb) == "interaction"
    # Partial/nonmatching output (interaction)
    mid = _rec(None, "other_abstain")
    assert asp.classify_access_pattern(bb, ii, fi=mid, gi=bb) == "interaction"
    assert asp.classify_access_pattern(bb, ii, fi=ii, gi=mid) == "interaction"


def test_saved_replay_access_split() -> None:
    data, j153, j107_raw, j102 = _load_fixtures()
    assert data["config"]["j91_seeds"] == [23, 25, 31]
    assert data["config"]["shuffle_seed"] == 96
    assert data["config"]["hybrid_quarantine_rebuild"] is False
    assert data["config"]["cold_no_reply"] is True

    expected = asp.select_j153_changed_pairs(j153)
    assert len(expected) == 549
    expected_by_key = {(p["world"], p["req_idx"]): p for p in expected}

    j102_edges = _build_j102_edges(j102)
    pool = data["record_pool"]
    world_keys = data["world_keys"]
    pat_codes = data["pattern_codes"]
    assert pat_codes == ["facts_only", "goal_only", "interaction"]

    seen: set[tuple[str, int]] = set()
    pattern_counts: Counter[str] = Counter()
    touched_count = 0
    unrelated_count = 0
    touched_abstain_diff_clean = 0

    for row in data["pairs"]:
        w_idx, req_idx, qid, touched_int, bb_id, ii_id, fi_id, gi_id, pat_idx = row
        wstr = world_keys[w_idx]
        key = (wstr, req_idx)
        assert key not in seen
        seen.add(key)

        exp = expected_by_key[key]
        assert qid == exp["qid"]
        assert bool(touched_int) == exp["touched"]
        if exp["touched"]:
            touched_count += 1
        else:
            unrelated_count += 1

        bb = pool[bb_id]
        ii = pool[ii_id]
        fi = pool[fi_id]
        gi = pool[gi_id]

        # Exact compact row parity to J153.
        assert bb == exp["base_rec"]
        assert ii == exp["intv_rec"]

        # Verify every payload for outcomes, visuals, J102 steps, and membership checks.
        gold = j107_raw[qid][24]
        for rec in (bb, ii, fi, gi):
            assert rec["out"] == _expected_outcome(rec["ans"], gold)
            assert _check_ordered_visuals(rec) is bool(rec["vo"])
            assert bool(rec["vo"]) is True
            assert _count_wrong_facts_j102(rec, j102_edges) == int(rec["wf"])
            assert int(rec["wf"]) == 0
            assert rec["out"] != "wrong"
            assert int(rec["mc"]) == int(rec["rr"])

        pat = asp.classify_access_pattern(bb, ii, fi, gi)
        assert pat == pat_codes[pat_idx]
        pattern_counts[pat] += 1

        if (
            exp["touched"]
            and bb["out"] == "abstain"
            and ii["out"] == "abstain"
            and not qi.responses_equal(ii, exp["intv_clean"])
        ):
            touched_abstain_diff_clean += 1

    assert seen == set(expected_by_key.keys())
    assert len(seen) == 549
    assert touched_count == 45
    assert unrelated_count == 504
    assert dict(sorted(pattern_counts.items())) == data["summary"]["pattern_counts"]
    assert touched_abstain_diff_clean == len(data["touched_abstain_diff_clean"])
    assert data["parity"] == {"bb_mismatches": 0, "ii_mismatches": 0}
    assert data["gates"]["complete_distinct_549_incl_45_touched"] is True
    assert data["gates"]["exact_bb_ii_parity_to_j153"] is True
    assert data["gates"]["zero_wrong_answers_everywhere"] is True
    assert data["gates"]["zero_wrong_facts_everywhere"] is True
    assert data["gates"]["ordered_visual_coverage"] is True
    assert data["gates"]["one_membership_per_goal_read"] is True
    assert data["gates"]["pass"] == (pattern_counts.get("interaction", 0) == 0)

    # Size budget check.
    raw_bytes = (REPO_ROOT / "notes" / "results" / "access-split.json").read_bytes()
    assert len(raw_bytes) < asp.JSON_SIZE_LIMIT

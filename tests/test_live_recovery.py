"""Unit and saved-replay tests for J153 live_recovery (no .data required)."""
from __future__ import annotations

import copy
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from experiments import live_recovery as lr
from experiments import quarantine_impact as qi
from jepa_play import navigator as nav

REPO_ROOT = Path(__file__).resolve().parents[1]
_STEP_RE = re.compile(r"^step (\d+): op (\d+) on (.+) -> (.+)$")


def _load_fixtures() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], list[list[str]], list[list[Any]], dict[str, Any]]:
    data = json.loads((REPO_ROOT / "notes" / "results" / "live-recovery.json").read_text(encoding="utf-8"))
    j148 = json.loads((REPO_ROOT / "notes" / "results" / "fact-quarantine.json").read_text(encoding="utf-8"))
    j151 = json.loads((REPO_ROOT / "notes" / "results" / "pool-sweep.json").read_text(encoding="utf-8"))
    atlas = json.loads((REPO_ROOT / "notes" / "results" / "atlas-facts.json").read_text(encoding="utf-8"))
    j107_raw = json.loads((REPO_ROOT / "notes" / "results" / "blind-goals.json").read_text(encoding="utf-8"))["cases"]["primary_clean"]
    j102 = json.loads((REPO_ROOT / "notes" / "results" / "coherent-store.json").read_text(encoding="utf-8"))
    return data, j148, j151, atlas, j107_raw, j102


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


def replay_and_verify(
    data: dict[str, Any],
    j148: dict[str, Any],
    j151: dict[str, Any],
    atlas: list[list[str]],
    j107_raw: list[list[Any]],
    j102: dict[str, Any],
) -> dict[str, Any]:
    assert data["config"]["j91_seeds"] == [23, 25, 31]
    assert data["config"]["shuffle_seed"] == 96
    assert data["config"]["n_requests"] == 330
    assert data["config"]["n_worlds"] == 111
    assert data["config"]["n_evals_per_arm"] == 36630

    expected_worlds = lr.select_j151_unrelated_fwd_loss_worlds(j151)
    assert len(expected_worlds) == 111
    expected_wstrs = [f"{a}|{b}" for a, b in expected_worlds]
    assert sorted(data["worlds"].keys()) == expected_wstrs

    req_ids = data["request_ids"]
    assert len(req_ids) == 330 and len(set(req_ids)) == 330
    req_by_id = {qid: j107_raw[qid] for qid in req_ids}
    j102_edges = _build_j102_edges(j102)
    pool = data["record_pool"]

    # Clean arms must both equal J148.
    j148_clean = j148["records"]["j146_j143_clean"]
    base_clean = [pool[i] for i in data["base_clean_ids"]]
    intv_clean = [pool[i] for i in data["intv_clean_ids"]]
    assert base_clean == j148_clean
    assert intv_clean == j148_clean
    assert data["clean_parity"]["base"]["ok"] is True
    assert data["clean_parity"]["intv"]["ok"] is True

    for rec in base_clean:
        gold = req_by_id[rec["qid"]][24]
        assert rec["out"] == _expected_outcome(rec["ans"], gold)
        assert _check_ordered_visuals(rec) is bool(rec["vo"])
        assert _count_wrong_facts_j102(rec, j102_edges) == int(rec["wf"])
        assert int(rec["mc"]) == int(rec["rr"])

    def _new_bucket() -> dict[str, Any]:
        return {
            "total": 0,
            "base_correct": 0,
            "base_wrong": 0,
            "base_abstain": 0,
            "base_changed": 0,
            "base_wrong_facts": 0,
            "base_visuals_ok": True,
            "base_one_mc": True,
            "base_lost_1hop": 0,
            "base_lost_2hop": 0,
            "intv_correct": 0,
            "intv_wrong": 0,
            "intv_abstain": 0,
            "intv_changed": 0,
            "intv_wrong_facts": 0,
            "intv_visuals_ok": True,
            "intv_one_mc": True,
            "intv_lost_1hop": 0,
            "intv_lost_2hop": 0,
            "arm_diff": 0,
            "restored_1hop": 0,
            "restored_2hop": 0,
            "still_lost_1hop": 0,
            "still_lost_2hop": 0,
            "new_lost_1hop": 0,
            "new_lost_2hop": 0,
            "base_trans": Counter(),
            "intv_trans": Counter(),
            "paired_trans": Counter(),
        }

    agg_t = _new_bucket()
    agg_u = _new_bucket()

    for wstr, w in data["worlds"].items():
        a_key, b_key = wstr.split("|", 1)
        t_keys = qi.touched_entity_keys(atlas, a_key, b_key)
        expected_tm = "".join(
            "1" if qi.is_request_touched(req_by_id[qid][22], req_by_id[qid][23], t_keys) else "0"
            for qid in req_ids
        )
        assert w["tm"] == expected_tm

        bo_map: dict[int, dict[str, Any]] = {}
        last_i = -1
        for i, pid in w["bo"]:
            assert last_i < i < 330
            last_i = i
            rec = pool[pid]
            assert rec["qid"] == req_ids[i]
            assert rec != base_clean[i]
            bo_map[i] = rec

        io_map: dict[int, dict[str, Any]] = {}
        last_i = -1
        for i, pid in w["io"]:
            assert last_i < i < 330
            last_i = i
            rec = pool[pid]
            assert rec["qid"] == req_ids[i]
            assert rec != intv_clean[i]
            io_map[i] = rec

        for i in range(330):
            cc = base_clean[i]
            bc = bo_map.get(i, cc)
            ic = io_map.get(i, intv_clean[i])
            gold = req_by_id[cc["qid"]][24]
            for rec in (bc, ic):
                assert rec["exp"] == gold
                assert rec["out"] == _expected_outcome(rec["ans"], gold)
                assert _check_ordered_visuals(rec) is bool(rec["vo"])
                assert _count_wrong_facts_j102(rec, j102_edges) == int(rec["wf"])
                assert int(rec["mc"]) == int(rec["rr"])

            b = agg_t if expected_tm[i] == "1" else agg_u
            lr._add_paired(b, cc, bc, ic)

    for name, b in (("touched", agg_t), ("unrelated", agg_u)):
        fin = lr._finalize_paired(b)
        assert fin == data["aggregate"][name]

    expected_gates = {
        "complete_distinct_coverage": True,
        "both_clean_arms_equal_j148": True,
        "baseline_unrelated_correct_to_abstain_gt0": agg_u["base_trans"].get("correct->abstain", 0) >= 1,
        "j152_unrelated_matches_clean": agg_u["intv_changed"] == 0,
        "touched_unchanged_between_arms": agg_t["arm_diff"] == 0,
        "zero_wrong_answers_everywhere": (
            data["clean_summary"]["base"]["wrong"] == 0
            and data["clean_summary"]["intv"]["wrong"] == 0
            and agg_t["base_wrong"] == 0
            and agg_t["intv_wrong"] == 0
            and agg_u["base_wrong"] == 0
            and agg_u["intv_wrong"] == 0
        ),
        "zero_wrong_facts_everywhere": (
            data["clean_summary"]["base"]["wrong_facts"] == 0
            and data["clean_summary"]["intv"]["wrong_facts"] == 0
            and agg_t["base_wrong_facts"] == 0
            and agg_t["intv_wrong_facts"] == 0
            and agg_u["base_wrong_facts"] == 0
            and agg_u["intv_wrong_facts"] == 0
        ),
        "ordered_visual_coverage": (
            data["clean_summary"]["base"]["visuals_ok"]
            and data["clean_summary"]["intv"]["visuals_ok"]
            and agg_t["base_visuals_ok"]
            and agg_t["intv_visuals_ok"]
            and agg_u["base_visuals_ok"]
            and agg_u["intv_visuals_ok"]
        ),
        "one_membership_per_goal_read": (
            data["clean_summary"]["base"]["one_membership_per_read"]
            and data["clean_summary"]["intv"]["one_membership_per_read"]
            and agg_t["base_one_mc"]
            and agg_t["intv_one_mc"]
            and agg_u["base_one_mc"]
            and agg_u["intv_one_mc"]
        ),
    }
    expected_gates["pass"] = all(expected_gates.values())
    assert data["gates"] == expected_gates
    return expected_gates


def test_select_j151_unrelated_fwd_loss_worlds() -> None:
    fake_j151 = {
        "pool_a": ["da0", "da1"],
        "pool_b": ["db0"],
        "orig_fwd_links": ["0:h0->da0", "0:h1->da1", "1:h2->db0"],
        "clean": {"fwd_mask": "111"},
        "worlds": [
            {"a": 0, "b": 0, "f": "010"},  # only swapped hubs h0, h2 lost -> excluded
            {"a": 1, "b": 0, "f": "000"},  # unrelated hub h0 lost -> included
        ],
    }
    assert lr.select_j151_unrelated_fwd_loss_worlds(fake_j151) == [("da1", "db0")]


def test_saved_replay_coverage_partition_transitions_and_gates() -> None:
    path = REPO_ROOT / "notes" / "results" / "live-recovery.json"
    text = path.read_text(encoding="utf-8")
    assert len(text.encode("utf-8")) < lr.JSON_SIZE_LIMIT
    assert "/home/" not in text
    assert "/run/media/" not in text

    data, j148, j151, atlas, j107_raw, j102 = _load_fixtures()
    gates = replay_and_verify(data, j148, j151, atlas, j107_raw, j102)
    assert gates["j152_unrelated_matches_clean"] is True
    assert gates["touched_unchanged_between_arms"] is False
    assert gates["pass"] is False


def test_replay_detects_arm_diff_mutation() -> None:
    data, j148, j151, atlas, j107_raw, j102 = _load_fixtures()
    mut = copy.deepcopy(data)
    w = next(w for w in mut["worlds"].values() if w["io"])
    w["io"] = []
    with pytest.raises(AssertionError):
        replay_and_verify(mut, j148, j151, atlas, j107_raw, j102)

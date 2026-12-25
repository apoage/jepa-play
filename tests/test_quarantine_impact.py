"""Unit and saved-replay tests for J149 quarantine_impact (no .data required)."""
from __future__ import annotations

import copy
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from experiments import quarantine_impact as qi
from jepa_play import navigator as nav

REPO_ROOT = Path(__file__).resolve().parents[1]
_STEP_RE = re.compile(r"^step (\d+): op (\d+) on (.+) -> (.+)$")
_CHAR_TO_OUT = {"c": "correct", "w": "wrong", "a": "abstain"}
_BUCKET_SUM_KEYS = (
    "total",
    "correct",
    "wrong",
    "abstain",
    "changed",
    "lost_1hop",
    "lost_2hop",
    "gained_1hop",
    "gained_2hop",
    "wrong_facts",
    "callbacks",
    "conflicts_flagged",
    "vetoed",
    "role_checks",
    "raw_reads",
    "membership_checks",
)


def _load_fixtures() -> tuple[dict[str, Any], dict[str, Any], list[list[str]], list[list[Any]], dict[str, Any]]:
    qi_path = REPO_ROOT / "notes" / "results" / "quarantine-impact.json"
    data = json.loads(qi_path.read_text(encoding="utf-8"))
    j148 = json.loads((REPO_ROOT / "notes" / "results" / "fact-quarantine.json").read_text(encoding="utf-8"))
    atlas = json.loads((REPO_ROOT / "notes" / "results" / "atlas-facts.json").read_text(encoding="utf-8"))
    j107_raw = json.loads((REPO_ROOT / "notes" / "results" / "blind-goals.json").read_text(encoding="utf-8"))["cases"]["primary_clean"]
    j102 = json.loads((REPO_ROOT / "notes" / "results" / "coherent-store.json").read_text(encoding="utf-8"))
    return data, j148, atlas, j107_raw, j102


def _build_j102_edges(j102: dict[str, Any]) -> dict[tuple[int, str], str]:
    edges: dict[tuple[int, str], str] = {}
    for entry in j102["clean_links"]:
        act = int(entry["action"])
        sk = nav.key(entry["pair"][0])
        dk = nav.key(entry["pair"][1])
        edges[(act, sk)] = dk
    path = REPO_ROOT / "notes/results/outer-agreement.json"
    a, b, c, d = json.loads(path.read_text())["scorer_only"]["trusted_perm"]
    inverse = {a: b, b: a, c: d, d: c}
    for (act, src), dst in list(edges.items()):
        edges[inverse[act], dst] = src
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
        expected = j102_edges.get((op, src_k))
        if expected != dst_k:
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
    atlas: list[list[str]],
    j107_raw: list[list[Any]],
    j102: dict[str, Any],
) -> dict[str, Any]:
    """Independently replay all rows, payloads, visuals, J102 facts, transitions, and gates."""
    assert data["config"]["j91_seeds"] == [23, 25, 31]
    assert data["config"]["shuffle_seed"] == 96
    assert data["config"]["n_requests"] == 330
    assert data["config"]["n_worlds"] == 40
    assert data["config"]["n_corrupt_evals"] == 13200

    req_ids = data["request_ids"]
    assert len(req_ids) == 330 and len(set(req_ids)) == 330
    req_by_id = {qid: j107_raw[qid] for qid in req_ids}
    j102_edges = _build_j102_edges(j102)

    # 1. Independently validate fresh clean_records against J148 and J102/visuals/reads.
    clean_records = data["clean_records"]
    j148_clean = j148["records"]["j146_j143_clean"]
    assert len(clean_records) == 330
    assert [r["qid"] for r in clean_records] == req_ids
    assert clean_records == j148_clean
    assert data["clean_parity"]["ok"] is True

    clean_out_chars = []
    clean_hops = []
    clean_wrong = 0
    clean_correct = 0
    clean_abstain = 0
    clean_wf = 0
    clean_visuals_ok = True
    clean_one_mc = True
    for r in clean_records:
        gold = req_by_id[r["qid"]][24] if len(req_by_id[r["qid"]]) > 24 else None
        if isinstance(gold, str) and gold:
            assert r["out"] == _expected_outcome(r["ans"], gold)
        assert _check_ordered_visuals(r) is bool(r["vo"])
        assert _count_wrong_facts_j102(r, j102_edges) == int(r["wf"])
        assert int(r["mc"]) == int(r["rr"])
        clean_out_chars.append({"correct": "c", "wrong": "w", "abstain": "a"}[r["out"]])
        clean_hops.append(int(r["nf"]) if r["out"] == "correct" else 0)
        clean_correct += int(r["out"] == "correct")
        clean_wrong += int(r["out"] == "wrong")
        clean_abstain += int(r["out"] == "abstain")
        clean_wf += int(r["wf"])
        clean_visuals_ok = clean_visuals_ok and bool(r["vo"])
        clean_one_mc = clean_one_mc and (int(r["mc"]) == int(r["rr"]))

    assert "".join(clean_out_chars) == data["clean_out_mask"]
    assert clean_hops == data["clean_hops"]
    assert clean_correct == data["clean_summary"]["correct"]
    assert clean_wrong == data["clean_summary"]["wrong"]
    assert clean_abstain == data["clean_summary"]["abstain"]
    assert clean_wf == data["clean_summary"]["wrong_facts"]
    assert clean_visuals_ok == data["clean_summary"]["visuals_ok"]
    assert clean_one_mc == data["clean_summary"]["one_membership_per_read"]

    # 2. Independently reconstruct and verify every corrupt world.
    worlds = data["worlds"]
    assert set(worlds.keys()) == set(j148["quarantine_audit"]["corrupt_worlds"].keys())
    assert len(worlds) == 40

    def _new_bucket() -> dict[str, Any]:
        b: dict[str, Any] = {k: 0 for k in _BUCKET_SUM_KEYS}
        b["visuals_ok"] = True
        b["one_membership_per_read"] = True
        b["transitions"] = Counter()
        return b

    agg_t = _new_bucket()
    agg_u = _new_bucket()
    u_correct_nonzero = True

    for wstr, w in worlds.items():
        a_key, b_key = wstr.split("|", 1)
        t_keys = qi.touched_entity_keys(atlas, a_key, b_key)
        expected_t_mask = "".join(
            "1" if qi.is_request_touched(req_by_id[qid][22], req_by_id[qid][23], t_keys) else "0"
            for qid in req_ids
        )
        assert w["touched_mask"] == expected_t_mask
        assert len(w["changed_mask"]) == 330
        assert len(w["out_mask"]) == 330

        # Apply sparse full-row overrides onto clean_records.
        overrides = w["overrides"]
        ov_indices = [ov["i"] for ov in overrides]
        assert ov_indices == sorted(set(ov_indices))
        ov_map: dict[int, dict[str, Any]] = {}
        for ov in overrides:
            idx = ov["i"]
            assert 0 <= idx < 330
            rec = {k: v for k, v in ov.items() if k != "i"}
            assert rec["qid"] == req_ids[idx]
            assert rec != clean_records[idx]
            assert idx not in ov_map
            ov_map[idx] = rec

        wt = _new_bucket()
        wu = _new_bucket()
        expected_diff_indices: list[int] = []
        expected_chg_chars: list[str] = []
        expected_out_chars: list[str] = []

        for i in range(330):
            cc = clean_records[i]
            cur = ov_map.get(i, cc)
            assert cur["qid"] == req_ids[i]
            gold = req_by_id[cur["qid"]][24]
            assert cur["exp"] == gold
            assert cur["out"] == _expected_outcome(cur["ans"], gold)
            assert _check_ordered_visuals(cur) is bool(cur["vo"])
            assert _count_wrong_facts_j102(cur, j102_edges) == int(cur["wf"])
            assert int(cur["mc"]) == int(cur["rr"])

            is_t = expected_t_mask[i] == "1"
            is_chg = not qi.responses_equal(cc, cur)
            expected_chg_chars.append("1" if is_chg else "0")
            expected_out_chars.append({"correct": "c", "wrong": "w", "abstain": "a"}[cur["out"]])
            if is_chg:
                expected_diff_indices.append(i)

            b = wt if is_t else wu
            b["total"] += 1
            b[cur["out"]] += 1
            b["changed"] += int(is_chg)
            if cc["out"] == "correct" and cur["out"] != "correct":
                if cc["nf"] == 1:
                    b["lost_1hop"] += 1
                elif cc["nf"] == 2:
                    b["lost_2hop"] += 1
            if cc["out"] != "correct" and cur["out"] == "correct":
                if cur["nf"] == 1:
                    b["gained_1hop"] += 1
                elif cur["nf"] == 2:
                    b["gained_2hop"] += 1
            b["wrong_facts"] += int(cur["wf"])
            b["callbacks"] += int(cur["cb"])
            b["conflicts_flagged"] += int(cur["cf"])
            b["vetoed"] += int(cur["v"])
            b["role_checks"] += int(cur["rc"])
            b["raw_reads"] += int(cur["rr"])
            b["membership_checks"] += int(cur["mc"])
            b["visuals_ok"] = b["visuals_ok"] and bool(cur["vo"])
            b["one_membership_per_read"] = b["one_membership_per_read"] and (int(cur["mc"]) == int(cur["rr"]))
            b["transitions"][f"{cc['out']}->{cur['out']}"] += 1

        assert "".join(expected_chg_chars) == w["changed_mask"]
        assert "".join(expected_out_chars) == w["out_mask"]
        assert expected_diff_indices == w["diff_indices"]

        for name, b in (("touched", wt), ("unrelated", wu)):
            for k in _BUCKET_SUM_KEYS:
                assert b[k] == w[name][k]
            assert b["visuals_ok"] == w[name]["visuals_ok"]
            assert b["one_membership_per_read"] == w[name]["one_membership_per_read"]
            assert dict(sorted(b["transitions"].items())) == w[name]["transitions"]

        if wu["correct"] == 0:
            u_correct_nonzero = False

        for k in _BUCKET_SUM_KEYS:
            agg_t[k] += wt[k]
            agg_u[k] += wu[k]
        agg_t["visuals_ok"] = agg_t["visuals_ok"] and wt["visuals_ok"]
        agg_u["visuals_ok"] = agg_u["visuals_ok"] and wu["visuals_ok"]
        agg_t["one_membership_per_read"] = agg_t["one_membership_per_read"] and wt["one_membership_per_read"]
        agg_u["one_membership_per_read"] = agg_u["one_membership_per_read"] and wu["one_membership_per_read"]
        agg_t["transitions"].update(wt["transitions"])
        agg_u["transitions"].update(wu["transitions"])

    assert agg_t["total"] + agg_u["total"] == 13200
    for name, b in (("touched", agg_t), ("unrelated", agg_u)):
        for k in _BUCKET_SUM_KEYS:
            assert b[k] == data["aggregate"][name][k]
        assert b["visuals_ok"] == data["aggregate"][name]["visuals_ok"]
        assert b["one_membership_per_read"] == data["aggregate"][name]["one_membership_per_read"]
        assert dict(sorted(b["transitions"].items())) == data["aggregate"][name]["transitions"]

    expected_gates = {
        "complete_distinct_coverage": (
            len(req_ids) == 330
            and len(worlds) == 40
            and agg_t["total"] + agg_u["total"] == 13200
            and set(worlds.keys()) == set(j148["quarantine_audit"]["corrupt_worlds"].keys())
        ),
        "clean_parity_with_j148": (
            clean_records == j148_clean
            and clean_correct == j148["summaries"]["j146_j143_clean"]["correct"]
        ),
        "nonzero_unrelated_correct_per_world": u_correct_nonzero,
        "exact_unrelated_response_parity": (
            agg_u["changed"] == 0
            and all(w["unrelated"]["changed"] == 0 for w in worlds.values())
        ),
        "zero_wrong_answers_everywhere": (
            clean_wrong == 0 and agg_t["wrong"] == 0 and agg_u["wrong"] == 0
        ),
        "zero_wrong_facts_everywhere": (
            clean_wf == 0 and agg_t["wrong_facts"] == 0 and agg_u["wrong_facts"] == 0
        ),
        "ordered_visual_coverage": (
            clean_visuals_ok and agg_t["visuals_ok"] and agg_u["visuals_ok"]
        ),
        "one_membership_per_goal_read": (
            clean_one_mc and agg_t["one_membership_per_read"] and agg_u["one_membership_per_read"]
        ),
        "quarantine_support_invariants": all(
            a["support_unchanged"] and a["unrelated_unchanged"] and a["asymmetric"] == 0
            for a in [data["clean_audit"], *(w["audit"] for w in worlds.values())]
        ),
    }
    expected_gates["pass"] = all(expected_gates.values())
    assert data["gates"] == expected_gates
    return expected_gates


def test_touched_partition_normalized_source_or_exemplar() -> None:
    triples = [
        ["France", "Paris", "French"],
        ["Germany", "Berlin", "German"],
        ["Italy", "Rome", "Italian"],
    ]
    t_keys = qi.touched_entity_keys(triples, "paris", "BERLIN")
    assert t_keys == frozenset({"france", "paris", "french", "germany", "berlin", "german"})
    assert qi.is_request_touched("France", "Rome", t_keys) is True
    assert qi.is_request_touched("Italy", "German", t_keys) is True
    assert qi.is_request_touched("Italy", "Rome", t_keys) is False


def test_responses_equal_detects_synthetic_parity_changes() -> None:
    base = {
        "ans": "Paris",
        "rsn": "ok",
        "txt": ["step 0: op 0 on France -> Paris"],
        "tk": [[0, 0]],
        "cb": 0,
    }
    assert qi.responses_equal(base, dict(base)) is True
    for field, val in (
        ("ans", "Berlin"),
        ("rsn", "abstain"),
        ("txt", ["step 0: op 0 on France -> Berlin"]),
        ("tk", [[0, 1]]),
        ("cb", 1),
    ):
        mut = dict(base)
        mut[field] = val
        assert qi.responses_equal(base, mut) is False


def test_saved_replay_coverage_partition_transitions_and_gates() -> None:
    qi_path = REPO_ROOT / "notes" / "results" / "quarantine-impact.json"
    text = qi_path.read_text(encoding="utf-8")
    assert len(text.encode("utf-8")) < qi.JSON_SIZE_LIMIT
    assert "/home/" not in text
    assert "/run/media/" not in text

    data, j148, atlas, j107_raw, j102 = _load_fixtures()
    expected_gates = replay_and_verify(data, j148, atlas, j107_raw, j102)
    assert expected_gates["exact_unrelated_response_parity"] is False
    assert expected_gates["pass"] is False


def test_replay_detects_invalid_override_payload_mutation() -> None:
    data, j148, atlas, j107_raw, j102 = _load_fixtures()
    mut = copy.deepcopy(data)
    w = next(w for w in mut["worlds"].values() if w["overrides"])
    w["overrides"][0]["ans"] = "WrongEntity"
    w["overrides"][0]["out"] = "abstain"
    with pytest.raises(AssertionError):
        replay_and_verify(mut, j148, atlas, j107_raw, j102)


def test_replay_detects_visual_order_mutation() -> None:
    data, j148, atlas, j107_raw, j102 = _load_fixtures()
    mut = copy.deepcopy(data)
    rec = mut["worlds"]["afghan|kabul"]["overrides"][0]
    rec["tk"][0][1] += 1
    with pytest.raises(AssertionError):
        replay_and_verify(mut, j148, atlas, j107_raw, j102)


def test_replay_detects_membership_read_mismatch_mutation() -> None:
    data, j148, atlas, j107_raw, j102 = _load_fixtures()
    mut = copy.deepcopy(data)
    mut["worlds"]["afghan|kabul"]["overrides"][0]["mc"] += 1
    with pytest.raises(AssertionError):
        replay_and_verify(mut, j148, atlas, j107_raw, j102)


def test_replay_detects_unrelated_parity_mutation() -> None:
    data, j148, atlas, j107_raw, j102 = _load_fixtures()
    mut = copy.deepcopy(data)
    w = next(iter(mut["worlds"].values()))
    u_idx = next(i for i, ch in enumerate(w["touched_mask"]) if ch == "0")
    ov = copy.deepcopy(mut["clean_records"][u_idx])
    ov["i"] = u_idx
    ov["rsn"] = "synthetic_unrelated_flip"
    w["overrides"] = sorted([x for x in w["overrides"] if x["i"] != u_idx] + [ov], key=lambda x: x["i"])
    with pytest.raises(AssertionError):
        replay_and_verify(mut, j148, atlas, j107_raw, j102)


def test_replay_detects_synthetic_gate_failure_mutation() -> None:
    data, j148, atlas, j107_raw, j102 = _load_fixtures()
    mut = copy.deepcopy(data)
    mut["gates"]["quarantine_support_invariants"] = False
    with pytest.raises(AssertionError):
        replay_and_verify(mut, j148, atlas, j107_raw, j102)


@pytest.mark.parametrize("patch", [
    {"ans": "WrongEntity", "out": "correct"},
    {"exp": "WrongEntity"},
    {"tk": [[1, 0]]},
    {"txt": [], "tk": []},
    {"nf": 1},
    {"txt": ["step 0: op 0 on Jamaican -> WrongEntity"], "nf": 1},
    {"txt": ["step 0: op 99 on Jamaican -> Jamaica"], "nf": 1},
])
def test_corrupt_override_rejected(patch):
    data, *refs = _load_fixtures()
    row = next(r for r in data["worlds"]["afghan|kabul"]["overrides"] if r["i"] == 1)
    row.update(patch)
    with pytest.raises(AssertionError):
        replay_and_verify(data, *refs)

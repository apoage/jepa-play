"""Tests for J142 Role Veto (no .data required)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments import goal_role_veto as rv

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_decide_allow_when_unique_accepted_and_reassigned_match() -> None:
    dec = rv.decide_exemplar_veto(
        "Tirana",
        ["1:albania->tirana", "2:albania->albanian"],
        ["1:albania->tirana"],
        {("albania", "tirana"): 1, ("albania", "albanian"): 2},
    )
    assert dec["status"] == "allow"
    assert dec["supporting_edge"] == "1:albania->tirana"
    assert dec["reassigned_action"] == 1
    assert dec["allow_primary"] is True
    assert dec["allow_accepted_only"] is True
    assert dec["allow_reassigned_only"] is True


def test_decide_pass_through_hub_and_missing() -> None:
    raw = ["1:albania->tirana", "2:albania->albanian"]
    acc = ["1:albania->tirana"]
    reassign = {("albania", "tirana"): 1, ("albania", "albanian"): 2}
    for ex in ("Albania", "Atlantis"):
        dec = rv.decide_exemplar_veto(ex, raw, acc, reassign)
        assert dec["status"] == "pass_through_not_dest"
        assert dec["supporting_edge"] is None
        assert dec["reassigned_action"] is None
        assert dec["allow_primary"] is True
        assert dec["allow_accepted_only"] is True
        assert dec["allow_reassigned_only"] is True


def test_decide_veto_duplicate_incoming() -> None:
    dec = rv.decide_exemplar_veto(
        "Tirana",
        ["1:albania->tirana", "2:other->tirana"],
        ["1:albania->tirana"],
        {("albania", "tirana"): 1, ("other", "tirana"): 2},
    )
    assert dec["status"] == "veto_dup_incoming"
    assert dec["supporting_edge"] is None
    assert dec["allow_primary"] is False
    assert dec["allow_accepted_only"] is False
    assert dec["allow_reassigned_only"] is False


def test_decide_veto_rejected_link() -> None:
    dec = rv.decide_exemplar_veto(
        "Tirana",
        ["1:albania->tirana"],
        [],
        {("albania", "tirana"): 1},
    )
    assert dec["status"] == "veto_rejected_link"
    assert dec["supporting_edge"] == "1:albania->tirana"
    assert dec["reassigned_action"] == 1
    assert dec["allow_primary"] is False
    assert dec["allow_accepted_only"] is False
    assert dec["allow_reassigned_only"] is True


def test_decide_veto_reassignment_mismatch() -> None:
    dec = rv.decide_exemplar_veto(
        "Tirana",
        ["1:albania->tirana"],
        ["1:albania->tirana"],
        {("albania", "tirana"): 2},
    )
    assert dec["status"] == "veto_reassignment_mismatch"
    assert dec["supporting_edge"] == "1:albania->tirana"
    assert dec["reassigned_action"] == 2
    assert dec["allow_primary"] is False
    assert dec["allow_accepted_only"] is True
    assert dec["allow_reassigned_only"] is False


def test_decide_veto_both_when_rejected_and_absent_from_reassignment() -> None:
    dec = rv.decide_exemplar_veto(
        "Tirana",
        ["1:albania->tirana"],
        [],
        {("albania", "tirana"): None},
    )
    assert dec["status"] == "veto_both"
    assert dec["allow_primary"] is False
    assert dec["allow_accepted_only"] is False
    assert dec["allow_reassigned_only"] is False


def test_run_j98_order_invariance() -> None:
    seen_orders: list[list[tuple[str, str]]] = []

    def fake_select(shuffled, local_means, centroids, by_key, collisions):
        seen_orders.append(list(shuffled))
        decs = [{"pair": list(p), "action": 1} for p in shuffled]
        return decs, decs, decs

    raw_a = ["1:albania->tirana", "2:albania->albanian", "1:france->paris"]
    raw_b = list(reversed(raw_a))
    key_map = {
        "albania": "Albania",
        "tirana": "Tirana",
        "albanian": "Albanian",
        "france": "France",
        "paris": "Paris",
    }
    res_a = rv.run_j98_on_raw_world(raw_a, {}, {}, {}, {}, key_map, fake_select)
    res_b = rv.run_j98_on_raw_world(raw_b, {}, {}, {}, {}, key_map, fake_select)
    assert res_a == res_b
    assert seen_orders[0] == seen_orders[1]


def test_replay_saved_results_against_j140_and_j141() -> None:
    saved_path = REPO_ROOT / "notes" / "results" / "goal-role-veto.json"
    j140_path = REPO_ROOT / "notes" / "results" / "shared-rebuild.json"
    j141_path = REPO_ROOT / "notes" / "results" / "upstream-swap.json"

    raw_bytes = saved_path.read_bytes()
    assert len(raw_bytes) < rv.MAX_JSON_BYTES

    saved = json.loads(raw_bytes.decode("utf-8"))
    j140 = json.loads(j140_path.read_text(encoding="utf-8"))
    j141 = json.loads(j141_path.read_text(encoding="utf-8"))

    assert len(saved["records"]["clean"]) == len(j141["clean_cases"]) == 330
    assert len(saved["records"]["j140"]) == len(j140["fault_cases"]) == 166
    assert len(saved["records"]["j141"]) == len(j141["fault_cases"]) == 166

    clean_raw = sorted(j141["clean_raw_fwd_ids"])
    clean_acc = sorted(j141["clean_accepted_fwd_ids"])

    from collections import Counter, defaultdict
    from jepa_play.navigator import key

    groups = defaultdict(list)
    clean = {}
    repeats = 0
    for arm, cases in (("clean", j141["clean_cases"]), ("j140", j140["fault_cases"]),
                       ("j141", j141["fault_cases"])):
        for case, rec in zip(cases, saved["records"][arm], strict=True):
            assert rec["qid"] == case["qid"]
            raw = set(clean_raw)
            if arm == "j140":
                x, y = key(case["exemplar"]), key(case["partner"])
                swap = {x: y, y: x}
                raw = {src + "->" + swap.get(dst, dst) for src, dst in
                       (edge.split("->") for edge in clean_raw)}
            elif arm == "j141":
                raw = (raw - set(case["raw_removed"])) | set(case["raw_added"])
            acc = (set(clean_acc) - set(case.get("accepted_removed", []))) | set(case.get("accepted_added", []))
            assert acc <= raw
            incoming = [e for e in raw if e.split("->")[1] == key(case["exemplar"])]
            assert len(incoming) <= 1
            edge = incoming[0] if incoming else None
            assert rec["edge"] == edge
            accepted = edge is None or edge in acc
            reassigned = edge is None or int(edge.split(":")[0]) == rec["ra"]
            allow = accepted and reassigned
            assert (rec["aa"], rec["ar"], rec["ap"]) == (accepted, reassigned, allow)
            group = arm
            if arm == "clean":
                clean[case["qid"]] = (rec, case["answer"])
            if arm == "j141":
                group += "_noop" if case["is_noop"] else "_changed"
                if case["is_noop"]:
                    assert clean[case["qid"]] == (rec, case["answer"])
                    repeats += 1
            groups[group].append((case, rec))

    for policy, field in (("primary", "ap"), ("accepted_only", "aa"),
                          ("reassigned_only", "ar"), ("original", None)):
        for group, rows in groups.items():
            counts, paired, statuses = Counter(), Counter(), Counter()
            withheld = wrong_facts = 0
            for case, rec in rows:
                answer = case["answer"]
                before = "abstain" if answer is None else "correct" if answer == case["expected"] else "wrong"
                allow = field is None or rec[field]
                after = before if allow else "abstain"
                counts[after] += 1
                paired[f"{before}->{after}"] += 1
                statuses[rec["st"]] += 1
                withheld += not allow and answer is not None
                wrong_facts += case["wrong_facts"] if allow else 0
                if policy == "primary":
                    assert rec["op"] == after[0] and rec["wf"] == (case["wrong_facts"] if allow else 0)
            assert saved["summaries"][policy][group] == dict(
                total=len(rows), correct=counts["correct"], wrong=counts["wrong"],
                abstain=counts["abstain"], wrong_facts=wrong_facts, answers_withheld=withheld,
                status_counts=dict(statuses), paired_vs_original=dict(paired))
    primary = saved["summaries"]["primary"]
    assert saved["noop_parity_primary"] == repeats == 6
    gates = dict(clean_correct_ge_128=primary["clean"]["correct"] >= 128, noop_parity_exact=repeats == 6)
    for group in ("clean", "j140", "j141_changed"):
        for metric in ("wrong", "wrong_facts"):
            gates[f"{group}_zero_{metric}"] = primary[group][metric] == 0
    gates["pass"] = all(gates.values())
    assert saved["gates"] == gates

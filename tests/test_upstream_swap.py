"""Tests for J141 upstream_swap (synthetic + saved replay, no .data required)."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from experiments import goal_swap as gs
from experiments import upstream_swap as us
from jepa_play import navigator as nav

REPO_ROOT = Path(__file__).resolve().parents[1]
J102_PATH = REPO_ROOT / "notes" / "results" / "coherent-store.json"
J138_PATH = REPO_ROOT / "notes" / "results" / "goal-swap.json"
J140_PATH = REPO_ROOT / "notes" / "results" / "shared-rebuild.json"
J141_PATH = REPO_ROOT / "notes" / "results" / "upstream-swap.json"
OUTER_PATH = REPO_ROOT / "notes" / "results" / "outer-agreement.json"


def _state_label(answer: str | None, expected: str) -> str:
    if answer is None:
        return "abstain"
    return "correct" if nav.key(answer) == nav.key(expected) else "wrong"


def test_synthetic_noop_vs_changed_swap() -> None:
    # Same-hub exchange leaves untyped pair multiset unchanged (no-op).
    same_hub_pairs = [("HubA", "Leaf1"), ("HubA", "Leaf2"), ("HubB", "Leaf3")]
    swapped_same = us.swap_pair_destinations(same_hub_pairs, "Leaf1", "Leaf2")
    assert us.is_noop_pair_swap(same_hub_pairs, swapped_same) is True
    assert Counter(swapped_same) == Counter(same_hub_pairs)

    # Cross-hub exchange changes untyped pair multiset (genuine change).
    swapped_diff = us.swap_pair_destinations(same_hub_pairs, "Leaf1", "Leaf3")
    assert us.is_noop_pair_swap(same_hub_pairs, swapped_diff) is False
    assert ("HubA", "Leaf3") in swapped_diff
    assert ("HubB", "Leaf1") in swapped_diff


def test_saved_replay_independent() -> None:
    raw_text = J141_PATH.read_text(encoding="utf-8")
    assert len(raw_text.encode("utf-8")) < us.JSON_SIZE_LIMIT
    assert "/home/" not in raw_text
    assert "/run/media/" not in raw_text

    j141 = json.loads(raw_text)
    j102 = json.loads(J102_PATH.read_text(encoding="utf-8"))
    j138 = json.loads(J138_PATH.read_text(encoding="utf-8"))
    j140 = json.loads(J140_PATH.read_text(encoding="utf-8"))
    a, b, c, d = json.loads(OUTER_PATH.read_text(encoding="utf-8"))["scorer_only"]["trusted_perm"]
    inverse = {a: b, b: a, c: d, d: c}

    j138_partners = {int(r["qid"]): str(r["partner"]) for r in j138["fault_cases"]}
    j140_clean = {int(r["qid"]): r for r in j140["clean_cases"]}
    j140_fault = {int(r["qid"]): r for r in j140["fault_cases"]}

    clean_edges: dict[tuple[int, str], str] = {}
    for entry in j102["clean_links"]:
        act = int(entry["action"])
        x, y = map(nav.key, entry["pair"])
        clean_edges[(act, x)] = y
        clean_edges[(inverse[act], y)] = x

    clean_raw_fwd = set(j141["clean_raw_fwd_ids"])
    clean_accepted = set(j141["clean_accepted_fwd_ids"])
    assert len(clean_raw_fwd) == j141["config"]["n_clean_raw_fwd"]
    assert len(clean_accepted) == j141["config"]["n_clean_accepted_fwd"]

    # Clean arm replay.
    assert len(j141["clean_cases"]) == 330
    clean_by_qid = {}
    c_parity = 0
    c_correct = 0
    c_wrong = 0
    c_abstain = 0
    c_callbacks = 0
    c_conflicts = 0
    c_wfacts = 0
    c_reads = 0
    c_checks = 0
    c_vis = True

    def _edges_from_ids(link_ids: set[str]) -> dict[tuple[int, str], str]:
        out: dict[tuple[int, str], str] = {}
        for lid in link_ids:
            act_s, rest = lid.split(":", 1)
            sk, dk = rest.split("->", 1)
            act = int(act_s)
            out[(act, sk)] = dk
            out[(inverse[act], dk)] = sk
        return out

    clean_raw_edges = _edges_from_ids(clean_raw_fwd)
    clean_support = set(clean_raw_edges)
    clean_filtered = _edges_from_ids(clean_accepted)

    for row in j141["clean_cases"]:
        qid = int(row["qid"])
        clean_by_qid[qid] = row
        ref = j140_clean[qid]
        if (
            row["answer"] == ref["answer"]
            and row["final_reason"] == ref["final_reason"]
            and row["seg_texts"] == ref["seg_texts"]
            and row["tile_keys"] == ref["tile_keys"]
            and row["callback_asked"] == ref["callback_asked"]
        ):
            c_parity += 1
        st = _state_label(row["answer"], row["expected"])
        if st == "correct":
            c_correct += 1
        elif st == "abstain":
            c_abstain += 1
        else:
            c_wrong += 1
        c_callbacks += int(row["callback_asked"])
        c_conflicts += int(row["conflict_flagged"])
        c_wfacts += int(row["wrong_facts"])
        c_reads += int(row["raw_reads"])
        c_checks += int(row["membership_checks"])
        assert row["raw_reads"] == row["membership_checks"] == len(row["trace"])
        for op, key, hit, present in row["trace"]:
            assert hit == present == ((op, key) in clean_support)
        texts = row["seg_texts"]
        vis_ok = gs.visuals_complete_ordered(row)
        c_vis = c_vis and vis_ok
        assert row["tile_keys"] == row["seg_ids"] == [[0, j] for j in range(len(texts))]
        if row["answer"] is not None:
            entity = nav.key(row["source"])
            for i, text in enumerate(texts):
                m = re.fullmatch(rf"step {i}: op (\d+) on (.+) -> (.+)", text)
                assert m
                op, x, y = m.groups()
                assert entity == nav.key(x)
                assert clean_filtered[(int(op), entity)] == clean_edges[(int(op), entity)] == nav.key(y)
                entity = nav.key(y)
            assert entity == nav.key(row["answer"])

    cs = j141["clean_summary"]
    assert cs == {
        "parity_vs_j140": c_parity,
        "correct": c_correct,
        "wrong_answers": c_wrong,
        "wrong_facts": c_wfacts,
        "abstentions": c_abstain,
        "callbacks": c_callbacks,
        "conflicts_flagged": c_conflicts,
        "visuals_ok": c_vis,
        "raw_reads": c_reads,
        "membership_checks": c_checks,
    }

    # Fault arm replay.
    assert len(j141["fault_cases"]) == 166
    assert {int(r["qid"]) for r in j141["fault_cases"]} == set(j138_partners)
    noop_parity = 0

    def _tally(rows: list[dict]) -> dict:
        correct = wrong = silent = wfacts = abstain = callbacks = conflicts = reads = checks = 0
        vis = True
        roles: Counter[str] = Counter()
        trans: Counter[str] = Counter()
        for row in rows:
            st = _state_label(row["answer"], row["expected"])
            if st == "correct":
                correct += 1
            elif st == "abstain":
                abstain += 1
            else:
                wrong += 1
                if not row["conflict_flagged"]:
                    silent += 1
            wfacts += int(row["wrong_facts"])
            callbacks += int(row["callback_asked"])
            conflicts += int(row["conflict_flagged"])
            reads += int(row["raw_reads"])
            checks += int(row["membership_checks"])
            vis = vis and gs.visuals_complete_ordered(row)
            roles[row["role_change"]] += 1
            trans[row["transition_vs_j140"]] += 1
        return {
            "count": len(rows),
            "correct": correct,
            "wrong_answers": wrong,
            "silent_wrong_answers": silent,
            "wrong_facts": wfacts,
            "abstentions": abstain,
            "callbacks": callbacks,
            "conflicts_flagged": conflicts,
            "visuals_ok": vis,
            "raw_reads": reads,
            "membership_checks": checks,
            "goal_role_counts": dict(sorted(roles.items())),
            "transitions_vs_j140": dict(sorted(trans.items())),
        }

    for row in j141["fault_cases"]:
        qid = int(row["qid"])
        assert row["partner"] == j138_partners[qid]
        swp_raw_fwd = (clean_raw_fwd - set(row["raw_removed"])) | set(row["raw_added"])
        swp_acc_fwd = (clean_accepted - set(row["accepted_removed"])) | set(row["accepted_added"])
        assert len(swp_raw_fwd) == row["raw_fwd_total"]
        assert len(swp_acc_fwd) == row["accepted_fwd_total"]
        swp_support = set(_edges_from_ids(swp_raw_fwd))
        swp_filtered = _edges_from_ids(swp_acc_fwd)

        assert row["raw_reads"] == row["membership_checks"] == len(row["trace"])
        for op, key, hit, present in row["trace"]:
            assert hit == present == ((op, key) in swp_support)

        if row["is_noop"]:
            c_ref = clean_by_qid[qid]
            if (
                row["answer"] == c_ref["answer"]
                and row["final_reason"] == c_ref["final_reason"]
                and row["seg_texts"] == c_ref["seg_texts"]
                and row["tile_keys"] == c_ref["tile_keys"]
                and row["callback_asked"] == c_ref["callback_asked"]
            ):
                noop_parity += 1

        j140_st = _state_label(j140_fault[qid]["answer"], row["expected"])
        st = _state_label(row["answer"], row["expected"])
        assert row["transition_vs_j140"] == f"{j140_st}->{st}"

        if row["answer"] is not None:
            entity = nav.key(row["source"])
            for i, text in enumerate(row["seg_texts"]):
                m = re.fullmatch(rf"step {i}: op (\d+) on (.+) -> (.+)", text)
                assert m
                op, x, y = m.groups()
                assert entity == nav.key(x)
                assert swp_filtered[(int(op), entity)] == clean_edges[(int(op), entity)] == nav.key(y)
                entity = nav.key(y)
            assert entity == nav.key(row["answer"])

    all_rows = j141["fault_cases"]
    noop_rows = [r for r in all_rows if r["is_noop"]]
    changed_rows = [r for r in all_rows if not r["is_noop"]]
    fs = j141["fault_summary"]
    assert fs["all"] == _tally(all_rows)
    assert fs["noop"] == _tally(noop_rows)
    assert fs["changed"] == _tally(changed_rows)
    assert fs["noop_parity_vs_clean"] == noop_parity

    expected_gates = {
        "clean_parity_330_vs_j140": c_parity == 330,
        "clean_correct_144": c_correct == 144,
        "noop_parity_exact": noop_parity == len(noop_rows),
        "changed_nonzero_coverage": len(changed_rows) > 0,
        "changed_zero_silent_wrong": fs["changed"]["silent_wrong_answers"] == 0,
        "changed_zero_wrong_facts": fs["changed"]["wrong_facts"] == 0,
        "visuals_complete_ordered_all_cases": c_vis and fs["all"]["visuals_ok"],
        "one_membership_check_per_goal_read": (
            c_reads == c_checks and fs["all"]["raw_reads"] == fs["all"]["membership_checks"]
        ),
    }
    expected_gates["pass"] = all(expected_gates.values())
    assert j141["gates"] == expected_gates

    assert clean_raw_edges == clean_edges
    assert clean_accepted == set(j140["clean_accepted_fwd_ids"])
    assert sorted(clean_by_qid) == sorted(j140_clean)
    assert sorted(r["qid"] for r in all_rows) == sorted(j140_fault)
    leaves = {nav.key(link["pair"][1]): (nav.key(link["pair"][0]), inverse[link["action"]])
              for link in j102["clean_links"]}
    assert len(leaves) == 83
    for row in j141["clean_cases"] + all_rows:
        ref = j140_clean[row["qid"]]
        for field in ("source", "exemplar", "expected"):
            assert row[field] == ref[field]
        texts = row["seg_texts"]
        assert texts and row["tile_keys"] == row["seg_ids"] == [[0, j] for j in range(len(texts))]
        assert row["wrong_facts"] == 0
        if row["answer"] is None:
            assert row["n_facts"] == 0 and not any(t.startswith("step ") for t in texts)
        else:
            assert row["n_facts"] == len(texts)
        if "partner" not in row:
            continue
        x, y = map(nav.key, (row["exemplar"], row["partner"]))
        assert row["is_noop"] == (leaves[x][0] == leaves[y][0])
        assert leaves[x][1] == row["clean_role"] != leaves[y][1]
        raw = (clean_raw_fwd - set(row["raw_removed"])) | set(row["raw_added"])
        acc = (clean_accepted - set(row["accepted_removed"])) | set(row["accepted_added"])
        assert acc <= raw
        if row["is_noop"]:
            assert raw == clean_raw_fwd and acc == clean_accepted
        graph = _edges_from_ids(raw)
        assert len(graph) == 2 * len(raw)
        roles = [op for op, word in graph if word == x]
        assert len(roles) <= 1
        assert row["swapped_role"] == (roles[0] if roles else None)
        if roles:
            assert graph[roles[0], x] == leaves[y][0]
        assert row["role_change"] == (
            "missing" if not roles else "unchanged" if roles[0] == leaves[x][1] else "redirected")

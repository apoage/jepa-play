"""Unit and saved-replay tests for J147 source_redirect (no .data required)."""
from __future__ import annotations

import json
import re
from pathlib import Path

from experiments import source_redirect as sr
from jepa_play import navigator as nav

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_select_witness_lexicographic_and_constraints() -> None:
    """select_witness picks lexicographically first unaffected, allowed clean dest."""
    clean_edges_by_action = {
        1: [
            ("h_a", "a_dest"),   # affected hub -> excluded
            ("h_b", "b_dest"),   # affected hub -> excluded
            ("h_c", "c_dest"),   # corrupted edge -> excluded
            ("h_d", "d_dest"),   # disallowed in corrupt -> excluded
            ("h_f", "f_dest"),   # valid
            ("h_e", "e_dest"),   # valid and lexicographically before f_dest
        ],
    }
    corrupt_edges = {
        (1, "h_a"): "b_dest",
        (1, "h_b"): "a_dest",
        (1, "h_c"): "changed",
        (1, "h_d"): "d_dest",
        (1, "h_e"): "e_dest",
        (1, "h_f"): "f_dest",
    }
    clean_allowed = frozenset({"a_dest", "b_dest", "c_dest", "d_dest", "e_dest", "f_dest"})
    corrupt_allowed = frozenset({"a_dest", "b_dest", "c_dest", "e_dest", "f_dest"})

    chosen, eligible = sr.select_witness(
        action=1,
        affected_hubs={"h_a", "h_b"},
        clean_edges_by_action=clean_edges_by_action,
        corrupt_edges=corrupt_edges,
        clean_allowed=clean_allowed,
        corrupt_allowed=corrupt_allowed,
    )
    assert chosen == "e_dest"
    assert eligible == ["e_dest", "f_dest"]


def test_select_witness_none_when_no_valid_candidate() -> None:
    """Returns (None, []) when no candidate satisfies all constraints."""
    chosen, eligible = sr.select_witness(
        action=1,
        affected_hubs={"h_a"},
        clean_edges_by_action={1: [("h_a", "a_dest")]},
        corrupt_edges={(1, "h_a"): "a_dest"},
        clean_allowed=frozenset({"a_dest"}),
        corrupt_allowed=frozenset({"a_dest"}),
    )
    assert chosen is None
    assert eligible == []


def test_saved_replay_vs_j102_and_j144() -> None:
    """Independent replay verification of saved source-redirect.json."""
    sr_path = REPO_ROOT / "notes" / "results" / "source-redirect.json"
    text = sr_path.read_text(encoding="utf-8")
    assert len(text.encode("utf-8")) < sr.JSON_SIZE_LIMIT
    assert "/home/" not in text
    assert "/run/media/" not in text

    data = json.loads(text)
    j144 = json.loads((REPO_ROOT / "notes" / "results" / "role-sweep.json").read_text(encoding="utf-8"))
    j102 = json.loads((REPO_ROOT / "notes" / "results" / "coherent-store.json").read_text(encoding="utf-8"))
    oa = json.loads((REPO_ROOT / "notes" / "results" / "outer-agreement.json").read_text(encoding="utf-8"))

    # Exact J144 aa == 1 enumeration parity (both directions)
    expected_ids: list[str] = []
    expected_sh = 0
    expected_dh = 0
    for w in j144["worlds"]:
        for side in ("da", "db"):
            det = w[side]
            if int(det["aa"]) == 1:
                expected_ids.append(f"{w['a']}|{w['b']}|{side}|{det['dk']}")
                if int(w["sh"]) == 1:
                    expected_sh += 1
                else:
                    expected_dh += 1

    assert len(expected_ids) == 57
    assert [m["id"] for m in data["case_meta"]] == expected_ids
    assert data["config"]["n_target_cases"] == 57
    assert data["config"]["n_same_hub"] == expected_sh
    assert data["config"]["n_diff_hub"] == expected_dh

    # Build clean graph from J102 + outer-agreement inverse map
    a, b, c, d = oa["scorer_only"]["trusted_perm"]
    inv = {a: b, b: a, c: d, d: c}
    clean_edges: dict[tuple[int, str], str] = {}
    clean_by_action: dict[int, list[tuple[str, str]]] = {}
    dest_to_hub_act: dict[str, tuple[int, str]] = {}
    for link in j102["clean_links"]:
        act = int(link["action"])
        sk, dk = nav.key(link["pair"][0]), nav.key(link["pair"][1])
        clean_edges[(act, sk)] = dk
        clean_edges[(inv[act], dk)] = sk
        clean_by_action.setdefault(act, []).append((sk, dk))
        dest_to_hub_act[dk] = (act, sk)

    dest_keys = data["dest_keys"]
    assert len(dest_keys) == 83
    clean_mask = data["clean_allowed_mask"]
    assert len(clean_mask) == len(dest_keys)
    clean_allowed = frozenset(k for k, ch in zip(dest_keys, clean_mask, strict=True) if ch == "1")

    # Verify witness choice and masks for every case
    for m in data["case_meta"]:
        assert m["acc"] == 1
        assert m["w_ok"] == 1
        wkey = f"{m['a']}|{m['b']}"
        cmask = data["corrupt_allowed_masks"][wkey]
        assert len(cmask) == len(dest_keys)
        corrupt_allowed = frozenset(k for k, ch in zip(dest_keys, cmask, strict=True) if ch == "1")

        # Affected hubs are original hubs of a and b
        hub_a = dest_to_hub_act[m["a"]][1]
        hub_b = dest_to_hub_act[m["b"]][1]
        affected = {hub_a, hub_b}

        # Build corrupted forward edges by swapping a <-> b
        corrupt_edges: dict[tuple[int, str], str] = {}
        for act, pairs in clean_by_action.items():
            for sk, dk in pairs:
                if dk == m["a"]:
                    corrupt_edges[(act, sk)] = m["b"]
                elif dk == m["b"]:
                    corrupt_edges[(act, sk)] = m["a"]
                else:
                    corrupt_edges[(act, sk)] = dk

        eligible = sorted(dest for hub, dest in clean_by_action[m["act"]]
                          if hub not in affected and dest in clean_allowed and dest in corrupt_allowed
                          and corrupt_edges[m["act"], hub] == dest)
        assert eligible[0] == m["wit"]
        assert m["sh"] == (hub_a == hub_b)
        assert corrupt_edges[m["act"], m["hub"]] == m["tgt"]
        assert j144["fwd_ids"][m["ei"]] == f"{m['act']}:{m['hub']}->{m['tgt']}"
        assert len(eligible) == m["n_el"]
        assert m["wit"] in clean_allowed
        assert m["wit"] in corrupt_allowed
        assert clean_edges[(m["act"], m["hub"])] == m["exp"]

    # Verify live record counts, checks, visuals, and step scoring
    for arm in ("clean", "corrupt"):
        recs = data["records"][arm]
        s = data["summaries"][arm]["all"]
        assert len(recs) == 57
        assert sum(1 for r in recs if r["out"] == "correct") == s["correct"]
        assert sum(1 for r in recs if r["out"] == "wrong") == s["wrong"]
        assert sum(1 for r in recs if r["out"] == "abstain") == s["abstain"]
        assert sum(r["wf"] for r in recs) == s["wrong_facts"]
        assert sum(r["v"] for r in recs) == s["vetoed"]
        assert sum(r["rr"] for r in recs) == s["raw_reads"]
        assert sum(r["mc"] for r in recs) == s["membership_checks"]
        assert sum(r["rc"] for r in recs) == s["role_checks"]
        for r in recs:
            assert r["rc"] == 1
            assert r["mc"] == r["rr"]
            assert r["vo"] == 1
            assert len(r["txt"]) == len(r["tk"])
            assert r["tk"] == [[0, j] for j in range(len(r["txt"]))]
            if r["ans"] is not None:
                step_lines = [t for t in r["txt"] if t.startswith("step ")]
                assert len(step_lines) == r["nf"]
                for idx, line in enumerate(step_lines):
                    assert re.fullmatch(rf"step {idx}: op \d+ on .+ -> .+", line)

    assert data["gates"]["exact_57_paired_coverage"] is True
    assert data["gates"]["all_witnesses_found_and_unaffected"] is True
    assert data["gates"]["all_witnesses_permitted_both_arms"] is True
    assert data["gates"]["all_57_altered_edges_accepted"] is True
    assert data["gates"]["nonzero_correct_clean"] is True
    assert data["gates"]["zero_wrong_answers_both_arms"] is False
    assert data["gates"]["zero_wrong_facts_both_arms"] is False
    assert data["gates"]["complete_ordered_visuals"] is True
    assert data["gates"]["one_membership_per_goal_read"] is True
    assert data["gates"]["one_role_check_per_request"] is True
    assert data["gates"]["pass"] is False

    from collections import Counter
    meta = data["case_meta"]
    assert dest_keys == sorted(dest_to_hub_act)
    assert len(data["corrupt_allowed_masks"]) == data["config"]["n_unique_worlds"]
    assert data["touched_hub_breakdown"] == Counter(m["hub"] for m in meta)
    transitions = Counter()
    for m, clean, fault in zip(meta, data["records"]["clean"], data["records"]["corrupt"], strict=True):
        assert clean["id"] == fault["id"] == m["id"]
        assert m["exp"] != m["tgt"]
        for r in (clean, fault):
            assert (r["exp"], r["tgt"]) == (m["exp"], m["tgt"])
            assert r["txt"] and not r["cb"] and not r["v"]
            if r["ans"] is None:
                assert r["out"] == "abstain" and r["nf"] == r["wf"] == r["mt"] == 0
                assert not any(t.startswith("step ") for t in r["txt"])
                continue
            assert len(r["txt"]) == r["nf"] == 1
            step = re.fullmatch(r"step 0: op (\d+) on (.+) -> (.+)", r["txt"][0])
            assert step
            op, src, dst = step.groups()
            assert (int(op), nav.key(src)) == (m["act"], m["hub"])
            assert nav.key(dst) == nav.key(r["ans"])
            wrong = nav.key(dst) != clean_edges[int(op), nav.key(src)]
            assert r["wf"] == wrong and r["mt"] == (nav.key(dst) == m["tgt"])
            assert r["out"] == ("wrong" if wrong else "correct")
        transitions[f"{clean['out']}->{fault['out']}"] += 1
    assert transitions == data["transitions"]
    for arm, records in data["records"].items():
        for group, flag in (("same_hub", 1), ("diff_hub", 0), ("all", None)):
            rows = [r for m, r in zip(meta, records, strict=True) if flag is None or m["sh"] == flag]
            summary = data["summaries"][arm][group]
            assert summary["total"] == len(rows)
            for label in ("correct", "wrong", "abstain"):
                assert summary[label] == sum(r["out"] == label for r in rows)
            for name, field in (("wrong_matched_target", "mt"), ("wrong_facts", "wf"),
                                ("callbacks", "cb"), ("conflicts_flagged", "cf"), ("vetoed", "v"),
                                ("role_checks", "rc"), ("raw_reads", "rr"), ("membership_checks", "mc")):
                assert summary[name] == sum(r[field] for r in rows)
            assert summary["no_answer_rate"] == round(summary["abstain"] / len(rows), 6)

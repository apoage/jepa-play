"""Tests for J140 shared_rebuild (synthetic + saved replay, no .data required)."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from experiments import goal_swap as gs
from experiments import shared_rebuild as sr
from jepa_play import navigator as nav

REPO_ROOT = Path(__file__).resolve().parents[1]
J102_PATH = REPO_ROOT / "notes" / "results" / "coherent-store.json"
J138_PATH = REPO_ROOT / "notes" / "results" / "goal-swap.json"
J139_PATH = REPO_ROOT / "notes" / "results" / "goal-presence.json"
J140_PATH = REPO_ROOT / "notes" / "results" / "shared-rebuild.json"


def _state_label(answer: str | None, expected: str) -> str:
    if answer is None:
        return "abstain"
    return "correct" if nav.key(answer) == nav.key(expected) else "wrong"


def test_synthetic_relabel_and_enumerate() -> None:
    edges = {
        (0, "HubA"): "LeafA",
        (1, "LeafA"): "HubA",
        (2, "HubB"): "LeafB",
        (3, "LeafB"): "HubB",
    }

    def lookup(act: int, entity: str) -> str | None:
        for (a, src), dst in edges.items():
            if a == act and nav.key(src) == nav.key(entity):
                return dst
        return None

    vocab = ["HubA", "LeafA", "HubB", "LeafB"]
    raw_store = sr.enumerate_raw_store(lookup, vocab, n_actions=4)
    assert raw_store[(0, nav.key("HubA"))] == "LeafA"
    assert raw_store[(2, nav.key("HubB"))] == "LeafB"

    swapped = sr.relabel_raw_store(raw_store, "LeafA", "LeafB")
    assert len(swapped) == len(raw_store)
    assert swapped[(0, nav.key("HubA"))] == "LeafB"
    assert swapped[(2, nav.key("HubB"))] == "LeafA"
    assert swapped[(1, nav.key("LeafB"))] == "HubA"
    assert swapped[(3, nav.key("LeafA"))] == "HubB"

    changed = sr.swapped_forward_links(raw_store, swapped, [0, 2])
    assert changed == [
        f"0:{nav.key('HubA')}->{nav.key('LeafB')}",
        f"2:{nav.key('HubB')}->{nav.key('LeafA')}",
    ]


def test_synthetic_rebuild_context() -> None:
    raw_store = {
        (0, "huba"): "LeafA",
        (1, "leafa"): "HubA",
        (2, "hubb"): "LeafB",
        (3, "leafb"): "HubB",
    }
    base_ctx = {
        "inverse_map": {0: 1, 1: 0, 2: 3, 3: 2},
        "tombstone_table": {},
        "goal_lookup_raw": None,
    }
    # Distinct orthogonal unit vectors so mutual strict top-1 accepts both links.
    by_key = {
        "huba": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        "leafa": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        "hubb": np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
        "leafb": np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
    }
    rebuilt_ctx, accepted_ids, f_stats, _t_stats = sr.rebuild_context(
        base_ctx, raw_store, [0, 2], by_key, {}
    )
    assert f_stats["total_fwd_links"] == 2
    assert len(accepted_ids) == 2
    assert rebuilt_ctx["goal_lookup_raw"](0, "HubA") == "LeafA"
    assert len(rebuilt_ctx["tombstone_table"]) == len(raw_store)


def test_saved_replay_independent() -> None:
    raw_text = J140_PATH.read_text(encoding="utf-8")
    assert len(raw_text.encode("utf-8")) < sr.JSON_SIZE_LIMIT
    assert "/home/" not in raw_text
    assert "/run/media/" not in raw_text

    j140 = json.loads(raw_text)
    j102 = json.loads(J102_PATH.read_text(encoding="utf-8"))
    j138 = json.loads(J138_PATH.read_text(encoding="utf-8"))
    j139 = json.loads(J139_PATH.read_text(encoding="utf-8"))

    j139_clean = {int(c["qid"]): c for c in j139["clean_cases"]}
    j139_ctrl = {int(c["qid"]): c for c in j139["control_cases"]}
    j138_partners = {int(c["qid"]): str(c["partner"]) for c in j138["fault_cases"]}

    # Verify clean accepted IDs match J102 clean_links count.
    clean_accepted = set(j140["clean_accepted_fwd_ids"])
    assert len(clean_accepted) == j140["config"]["n_clean_accepted_fwd"]
    assert len(j102["clean_links"]) == j140["config"]["n_raw_entries"] // 2

    # Clean arm replay.
    assert len(j140["clean_cases"]) == 330
    c_parity = 0
    c_correct = 0
    c_wrong = 0
    c_conflicts = 0
    c_reads = 0
    c_checks = 0
    c_vis = True
    for case in j140["clean_cases"]:
        qid = int(case["qid"])
        ref = j139_clean[qid]
        if (
            case["answer"] == ref["answer"]
            and case["final_reason"] == ref["final_reason"]
            and case["seg_texts"] == ref["seg_texts"]
            and case["tile_keys"] == ref["tile_keys"]
            and case["callback_asked"] == ref["callback_asked"]
        ):
            c_parity += 1
        st = _state_label(case["answer"], case["expected"])
        if st == "correct":
            c_correct += 1
        elif st == "wrong":
            c_wrong += 1
        if case["conflict_flagged"]:
            c_conflicts += 1
        c_reads += int(case["raw_reads"])
        c_checks += int(case["membership_checks"])
        if not gs.visuals_complete_ordered(case):
            c_vis = False
        assert case["raw_reads"] == case["membership_checks"]

    cs = j140["clean_summary"]
    assert cs["parity_vs_j139"] == c_parity
    assert cs["correct"] == c_correct
    assert cs["wrong_answers"] == c_wrong
    assert cs["conflicts_flagged"] == c_conflicts
    assert cs["raw_reads"] == c_reads
    assert cs["membership_checks"] == c_checks
    assert cs["visuals_ok"] == c_vis

    # Fault arm replay.
    assert len(j140["fault_cases"]) == 166
    assert {int(c["qid"]) for c in j140["fault_cases"]} == set(j138_partners)
    f_correct = 0
    f_wrong = 0
    f_silent_wrong = 0
    f_abstain = 0
    f_conflicts = 0
    f_reads = 0
    f_checks = 0
    f_surv_total = 0
    f_surv_hist: Counter[int] = Counter()
    f_wrong_both_rej = 0
    f_vis = True
    trans: Counter[str] = Counter()

    for case in j140["fault_cases"]:
        qid = int(case["qid"])
        assert case["partner"] == j138_partners[qid]
        assert len(case["swapped_fwd_links"]) == 2
        reconstructed = (
            (clean_accepted - set(case["accepted_removed"])) | set(case["accepted_added"])
        )
        assert len(reconstructed) == case["accepted_fwd_total"]
        surv = sum(1 for lid in case["swapped_fwd_links"] if lid in reconstructed)
        assert surv == case["swapped_fwd_surviving"]
        f_surv_total += surv
        f_surv_hist[surv] += 1

        st = _state_label(case["answer"], case["expected"])
        if st == "correct":
            f_correct += 1
        elif st == "abstain":
            f_abstain += 1
        else:
            f_wrong += 1
            if not case["conflict_flagged"]:
                f_silent_wrong += 1
            if surv == 0:
                f_wrong_both_rej += 1
        if case["conflict_flagged"]:
            f_conflicts += 1
        f_reads += int(case["raw_reads"])
        f_checks += int(case["membership_checks"])
        assert case["raw_reads"] == case["membership_checks"]
        if not gs.visuals_complete_ordered(case):
            f_vis = False
        ctrl_st = _state_label(j139_ctrl[qid]["answer"], case["expected"])
        trans[f"{ctrl_st}->{st}"] += 1

    fs = j140["fault_summary"]
    assert fs["correct"] == f_correct
    assert fs["wrong_answers"] == f_wrong
    assert fs["silent_wrong_answers"] == f_silent_wrong
    assert fs["abstentions"] == f_abstain
    assert fs["conflicts_flagged"] == f_conflicts
    assert fs["raw_reads"] == f_reads
    assert fs["membership_checks"] == f_checks
    assert fs["swapped_surviving_total"] == f_surv_total
    assert fs["swapped_surviving_hist"] == {str(k): v for k, v in sorted(f_surv_hist.items())}
    assert fs["wrong_with_both_swapped_rejected"] == f_wrong_both_rej
    assert fs["visuals_ok"] == f_vis
    assert fs["transitions_vs_j139_control"] == dict(sorted(trans.items()))
    assert j140["gates"]["pass"] == all(
        v for k, v in j140["gates"].items() if k != "pass"
    )

    # Recover the actual support, paths and first-hop reads from prior records.
    import re
    a, b, c, d = json.loads((J102_PATH.parent / "outer-agreement.json").read_text())["scorer_only"]["trusted_perm"]
    inverse = {a: b, b: a, c: d, d: c}
    assert clean_accepted == set(json.loads((J102_PATH.parent / "role-only.json").read_text())["clean_accepted_link_ids"])

    def graph(swap):
        links = {}
        for link in j102["clean_links"]:
            act = link["action"]
            x, y = map(nav.key, link["pair"])
            y = swap.get(y, y)
            links[f"{act}:{x}->{y}"] = {(act, x): y, (inverse[act], y): x}
        return links

    original = graph({})
    clean_edges = {k: v for pair in original.values() for k, v in pair.items()}
    for arm, refs in (("clean", j139_clean), ("fault", j139_ctrl)):
        rows = j140[arm + "_cases"]
        assert sorted(r["qid"] for r in rows) == sorted(refs)
        summary = j140[arm + "_summary"]
        assert summary["callbacks"] == sum(r["callback_asked"] for r in rows)
        assert summary["wrong_facts"] == sum(r["wrong_facts"] for r in rows) == 0
        for row in rows:
            ref = refs[row["qid"]]
            for field in ("source", "exemplar", "expected", "trace"):
                assert row[field] == ref[field]
            links, accepted = original, clean_accepted
            if arm == "fault":
                x, y = map(nav.key, (row["exemplar"], row["partner"]))
                links = graph({x: y, y: x})
                assert sorted(links.keys() - original.keys()) == row["swapped_fwd_links"]
                assert set(row["accepted_removed"]) <= clean_accepted
                assert not clean_accepted.intersection(row["accepted_added"])
                accepted = (clean_accepted - set(row["accepted_removed"])) | set(row["accepted_added"])
            support = {k for pair in links.values() for k in pair}
            filtered = {k: v for lid in accepted for k, v in links[lid].items()}
            assert len(support) == 166 and len(filtered) == 2 * len(accepted)
            assert len(row["trace"]) == row["raw_reads"] == row["membership_checks"]
            for op, key, hit, present in row["trace"]:
                assert hit == present == ((op, key) in support)
            texts = row["seg_texts"]
            assert texts and row["tile_keys"] == row["seg_ids"] == [[0, j] for j in range(len(texts))]
            if row["answer"] is None:
                assert row["n_facts"] == 0 and not any(t.startswith("step ") for t in texts)
                continue
            assert row["n_facts"] == len(texts)
            entity = nav.key(row["source"])
            for i, text in enumerate(texts):
                step = re.fullmatch(rf"step {i}: op (\d+) on (.+) -> (.+)", text)
                assert step
                op, x, y = step.groups()
                assert entity == nav.key(x)
                assert filtered[int(op), entity] == clean_edges[int(op), entity] == nav.key(y)
                entity = nav.key(y)
            assert entity == nav.key(row["answer"])
    totals = [r["accepted_fwd_total"] for r in j140["fault_cases"]]
    assert (fs["accepted_fwd_min"], fs["accepted_fwd_max"]) == (min(totals), max(totals))
    gates = dict(clean_parity_330=c_parity == 330, clean_correct_144=c_correct == 144,
                 clean_zero_wrong=c_wrong == 0, clean_zero_conflicts=c_conflicts == 0,
                 fault_zero_silent_wrong=f_silent_wrong == 0, fault_zero_wrong_facts=fs["wrong_facts"] == 0,
                 visuals_complete_ordered_all_cases=c_vis and f_vis, one_membership_check_per_goal_read=True)
    gates["pass"] = all(gates.values())
    assert j140["gates"] == gates

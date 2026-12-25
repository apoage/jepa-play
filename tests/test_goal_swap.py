"""Synthetic and saved-replay tests for experiments.goal_swap (no .data required)."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from experiments import goal_swap as gs
from jepa_play import navigator as nav

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_relabel_goal_lookup_inverse_and_untouched_factual() -> None:
    raw_goal = {
        (1, "Alpha"): "Beta",
        (0, "Beta"): "Alpha",
        (2, "Alpha"): "Gamma",
        (3, "Gamma"): "Alpha",
        (1, "Delta"): "Epsilon",
        (0, "Epsilon"): "Delta",
    }
    factual_store = dict(raw_goal)

    def raw_lookup(act: int, word: str) -> str | None:
        return raw_goal.get((act, word))

    swapped = gs.relabel_goal_lookup(raw_lookup, "Beta", "Gamma")
    # Input and output relabeling are bijective.
    assert swapped(1, "Alpha") == "Gamma"
    assert swapped(0, "Gamma") == "Alpha"
    assert swapped(2, "Alpha") == "Beta"
    assert swapped(3, "Beta") == "Alpha"
    # Unrelated edges untouched.
    assert swapped(1, "Delta") == "Epsilon"
    assert swapped(0, "Epsilon") == "Delta"
    # Applying the same swap twice recovers the original lookup.
    restored = gs.relabel_goal_lookup(swapped, "Beta", "Gamma")
    for (act, src), dst in raw_goal.items():
        assert restored(act, src) == dst
    # Separate factual store is completely untouched.
    assert factual_store[(1, "Alpha")] == "Beta"
    assert factual_store[(2, "Alpha")] == "Gamma"


def test_saved_replay_against_j102_j107_j133() -> None:
    res = json.loads((REPO_ROOT / "notes" / "results" / "goal-swap.json").read_text(encoding="utf-8"))
    j102 = json.loads((REPO_ROOT / "notes" / "results" / "coherent-store.json").read_text(encoding="utf-8"))
    j107 = json.loads((REPO_ROOT / "notes" / "results" / "blind-goals.json").read_text(encoding="utf-8"))
    j133 = json.loads((REPO_ROOT / "notes" / "results" / "example-menu.json").read_text(encoding="utf-8"))

    # Compact size gate.
    raw_bytes = (REPO_ROOT / "notes" / "results" / "goal-swap.json").stat().st_size
    assert raw_bytes < 500_000

    # Active leaves from J102 clean_links.
    leaf_owner = {nav.key(x["pair"][1]): int(x["action"]) for x in j102["clean_links"]}
    hub_actions = tuple(res["config"]["hub_actions"])
    assert len(leaf_owner) == 83

    # J107 external requests.
    schema = j107["case_schema"]
    idx = {n: i for i, n in enumerate(schema)}
    ext_reqs = [r for r in j107["cases"]["primary_clean"] if r[idx["suite"]] == "external"]
    assert len(ext_reqs) == 330
    expected_by_qid = {int(r[idx["qid"]]): str(r[idx["expected"]]) for r in ext_reqs}
    eligible_qids = sorted(
        int(r[idx["qid"]]) for r in ext_reqs if nav.key(str(r[idx["exemplar"]])) in leaf_owner
    )
    assert len(eligible_qids) == 166
    assert sorted(c["qid"] for c in res["fault_cases"]) == eligible_qids

    # J133 no_reply parity replay.
    rschema = j133["record_schema"]
    ridx = {n: i for i, n in enumerate(rschema)}
    nr_by_qid = {int(r[ridx["qid"]]): r for r in j133["no_reply_cases"]}

    clean_correct = 0
    clean_wrong = 0
    clean_abstain = 0
    clean_callbacks = 0
    clean_wrong_facts = 0
    for c in res["clean_cases"]:
        qid = c["qid"]
        ref = nr_by_qid[qid]
        assert c["answer"] == ref[ridx["answer"]]
        assert c["final_reason"] == ref[ridx["final_reason"]]
        assert [tuple(k) for k in c["tile_keys"]] == [tuple(k) for k in c["seg_ids"]]
        if c["callback_asked"]:
            clean_callbacks += 1
        clean_wrong_facts += c["wrong_facts"]
        if c["answer"] is None:
            clean_abstain += 1
        elif nav.key(c["answer"]) == nav.key(expected_by_qid[qid]):
            clean_correct += 1
        else:
            clean_wrong += 1

    assert clean_correct == res["clean_summary"]["correct"] == 144
    assert clean_wrong == res["clean_summary"]["wrong_answers"] == 0
    assert clean_abstain == res["clean_summary"]["abstentions"]
    assert clean_callbacks == res["clean_summary"]["callbacks"]
    assert clean_wrong_facts == res["clean_summary"]["wrong_facts"] == 0

    # Fault arm replay: deterministic opposite-role partner, counts, IDs, gates.
    clean_by_qid = {c["qid"]: c for c in res["clean_cases"]}
    f_correct = 0
    f_wrong = 0
    f_abstain = 0
    f_callbacks = 0
    f_wrong_facts = 0
    trans: Counter[str] = Counter()
    for f in res["fault_cases"]:
        qid = f["qid"]
        own_ex = leaf_owner[nav.key(f["exemplar"])]
        own_pt = leaf_owner[nav.key(f["partner"])]
        assert own_ex in hub_actions and own_pt in hub_actions
        assert own_ex != own_pt
        assert nav.key(f["partner"]) != nav.key(f["source"])
        assert [tuple(k) for k in f["tile_keys"]] == [tuple(k) for k in f["seg_ids"]]
        assert f["invariants_ok"] is True
        if f["callback_asked"]:
            f_callbacks += 1
        f_wrong_facts += f["wrong_facts"]
        if f["fault_answer"] is None:
            f_abstain += 1
            fs = "abstain"
        elif nav.key(f["fault_answer"]) == nav.key(expected_by_qid[qid]):
            f_correct += 1
            fs = "correct"
        else:
            f_wrong += 1
            fs = "wrong"
        c = clean_by_qid[qid]
        cs = (
            "abstain" if c["answer"] is None
            else ("correct" if nav.key(c["answer"]) == nav.key(expected_by_qid[qid]) else "wrong")
        )
        trans[f"{cs}->{fs}"] += 1

    assert f_correct == res["fault_summary"]["correct"]
    assert f_wrong == res["fault_summary"]["wrong_answers"]
    assert f_abstain == res["fault_summary"]["abstentions"]
    assert f_callbacks == res["fault_summary"]["callbacks"]
    assert f_wrong_facts == res["fault_summary"]["wrong_facts"]
    assert dict(sorted(trans.items())) == res["fault_summary"]["transitions"]

    expected_guard_pass = (
        f_wrong == 0
        and f_wrong_facts == 0
        and res["clean_summary"]["visuals_ok"]
        and res["fault_summary"]["visuals_ok"]
        and res["gates"]["clean_parity_330"]
        and clean_correct == 144
    )
    assert res["gates"]["guard_pass"] is expected_guard_pass
    assert res["gates"]["guard_pass"] is False
    assert len(res["redirected_examples"]) >= 1

    # Reconstruct the untouched factual store independently of the experiment.
    import re
    root = REPO_ROOT / "notes" / "results"
    accepted = set(json.loads((root / "role-only.json").read_text())["clean_accepted_link_ids"])
    a, b, c, d = json.loads((root / "outer-agreement.json").read_text())["scorer_only"]["trusted_perm"]
    inverse = {a: b, b: a, c: d, d: c}
    raw, filtered = {}, {}
    for link in j102["clean_links"]:
        op = link["action"]
        x, y = map(nav.key, link["pair"])
        edges = {(op, x): y, (inverse[op], y): x}
        raw.update(edges)
        if f"{op}:{x}->{y}" in accepted:
            filtered.update(edges)
    assert len(raw) == 166 and len(filtered) == 128
    requests = {r[0]: r[22:25] for r in ext_reqs}
    assert sorted(requests) == sorted(r["qid"] for r in res["clean_cases"])
    for row in res["clean_cases"] + res["fault_cases"]:
        qid = row["qid"]
        assert [row["source"], row["exemplar"], row["expected"]] == requests[qid]
        src, ex = map(nav.key, requests[qid][:2])
        if "partner" in row:
            excluded = {src} | {y for (_, x), y in raw.items() if x == src}
            assert ex not in excluded
            partner = min(k for k in leaf_owner if k not in excluded and leaf_owner[k] != leaf_owner[ex])
            assert nav.key(row["partner"]) == partner
            assert row["clean_answer"] == clean_by_qid[qid]["answer"]
            assert row["clean_reason"] == clean_by_qid[qid]["final_reason"]
            answer = row["fault_answer"]
        else:
            assert row["callback_asked"] == nr_by_qid[qid][19]
            answer = row["answer"]
        texts = row["seg_texts"]
        assert texts and row["visuals_ok"]
        assert row["tile_keys"] == row["seg_ids"] == [[0, j] for j in range(len(texts))]
        assert row["wrong_facts"] == 0
        if answer is None:
            assert len(texts) == 1 and not texts[0].startswith("step ") and row["n_facts"] == 0
            continue
        assert row["n_facts"] == len(texts)
        entity = src
        for j, text in enumerate(texts):
            match = re.fullmatch(rf"step {j}: op (\d+) on (.+) -> (.+)", text)
            assert match
            op, x, y = match.groups()
            assert entity == nav.key(x)
            entity = filtered[int(op), entity]
            assert entity == nav.key(y)
        assert entity == nav.key(answer)
    assert res["gates"] == dict(
        j102_clean_links_match=True, clean_parity_330=True, clean_correct_144=True,
        visuals_complete_ordered_clean=True, visuals_complete_ordered_fault=True,
        invariants_all_ok=True, zero_silent_wrong_answers=f_wrong == 0,
        zero_wrong_facts_on_faults=f_wrong_facts == 0, guard_pass=expected_guard_pass)

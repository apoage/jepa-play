"""Unit and saved-replay tests for J148 fact_quarantine (no .data required)."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from experiments import fact_quarantine as fq
from jepa_play import navigator as nav

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_quarantine_reciprocal_and_unaffected_retention() -> None:
    """Both forward and reciprocal entries for vetoed dests become (None, True); others untouched."""
    inverse_map = {0: 1, 1: 0, 2: 3, 3: 2}
    raw_store = {
        (0, "hub_a"): "BadDest",
        (1, "baddest"): "Hub_A",
        (0, "hub_b"): "GoodDest",
        (1, "gooddest"): "Hub_B",
        (2, "hub_c"): "AlsoGood",
        (3, "alsogood"): "Hub_C",
    }
    table = {
        (0, "hub_a"): ("BadDest", False),
        (1, "baddest"): ("Hub_A", False),
        (0, "hub_b"): ("GoodDest", False),
        (1, "gooddest"): ("Hub_B", False),
        (2, "hub_c"): ("AlsoGood", False),
        (3, "alsogood"): ("Hub_C", False),
    }

    q_table, audit = fq.quarantine_tombstone_table(
        table, raw_store, forward_actions=[0, 2], inverse_map=inverse_map, vetoed_dest_keys=frozenset({"baddest"})
    )

    assert set(q_table.keys()) == set(table.keys())
    assert q_table[(0, "hub_a")] == (None, True)
    assert q_table[(1, "baddest")] == (None, True)
    assert q_table[(0, "hub_b")] == ("GoodDest", False)
    assert q_table[(1, "gooddest")] == ("Hub_B", False)
    assert q_table[(2, "hub_c")] == ("AlsoGood", False)
    assert q_table[(3, "alsogood")] == ("Hub_C", False)
    assert audit["n_keys"] == 6
    assert audit["n_vetoed_fwd_links"] == 1
    assert audit["new_quarantines"] == 2
    assert audit["already_withheld"] == 0
    assert audit["support_unchanged"] is True
    assert audit["unrelated_unchanged"] is True
    assert audit["asymmetric"] == 0


def test_quarantine_idempotence() -> None:
    """Applying quarantine_tombstone_table twice is idempotent."""
    inverse_map = {0: 1, 1: 0}
    raw_store = {(0, "h1"): "D1", (1, "d1"): "H1", (0, "h2"): "D2", (1, "d2"): "H2"}
    table = {
        (0, "h1"): ("D1", False),
        (1, "d1"): ("H1", False),
        (0, "h2"): ("D2", False),
        (1, "d2"): ("H2", False),
    }
    vetoed = frozenset({"d1"})

    q1, a1 = fq.quarantine_tombstone_table(table, raw_store, [0], inverse_map, vetoed)
    q2, a2 = fq.quarantine_tombstone_table(q1, raw_store, [0], inverse_map, vetoed)

    assert q2 == q1
    assert a1["new_quarantines"] == 2
    assert a2["new_quarantines"] == 0
    assert a2["already_withheld"] == 2
    assert a2["support_unchanged"] is True
    assert a2["unrelated_unchanged"] is True
    assert a2["asymmetric"] == 0


def test_saved_replay_vs_j102_j146_j147() -> None:
    """Independent replay verification of saved fact-quarantine.json."""
    fq_path = REPO_ROOT / "notes" / "results" / "fact-quarantine.json"
    text = fq_path.read_text(encoding="utf-8")
    assert len(text.encode("utf-8")) < fq.JSON_SIZE_LIMIT
    assert "/home/" not in text
    assert "/run/media/" not in text

    data = json.loads(text)
    j147 = json.loads((REPO_ROOT / "notes" / "results" / "source-redirect.json").read_text(encoding="utf-8"))
    j146 = json.loads((REPO_ROOT / "notes" / "results" / "union-hubs.json").read_text(encoding="utf-8"))

    assert data["config"]["j91_seeds"] == [23, 25, 31]
    assert data["config"]["shuffle_seed"] == 96
    assert data["config"]["n_j147_pairs"] == 57
    assert data["config"]["n_j146_j143_clean"] == 330
    assert data["config"]["n_unique_corrupt_worlds"] == 40

    # Per-world quarantine audit invariants
    cq = data["quarantine_audit"]["clean"]
    assert cq["support_unchanged"] is True
    assert cq["unrelated_unchanged"] is True
    assert cq["asymmetric"] == 0
    cworlds = data["quarantine_audit"]["corrupt_worlds"]
    assert len(cworlds) == 40
    for audit in cworlds.values():
        assert audit["support_unchanged"] is True
        assert audit["unrelated_unchanged"] is True
        assert audit["asymmetric"] == 0

    # Exact case metadata & both-direction withholding
    meta = data["case_meta"]
    assert len(meta) == 57
    assert [m["id"] for m in meta] == [m["id"] for m in j147["case_meta"]]
    assert all(m["acc"] == 1 and m["fw"] == 1 and m["rw"] == 1 for m in meta)

    # Exact clean parity vs J147 (57) and J146 j143_clean (330)
    for cur, ref in zip(data["records"]["j147_clean"], j147["records"]["clean"], strict=True):
        assert cur["id"] == ref["id"]
        assert (cur["ans"], cur["rsn"], cur["txt"], cur["tk"], cur["cb"]) == (
            ref["ans"], ref["rsn"], ref["txt"], ref["tk"], ref["cb"]
        )
    for cur, ref in zip(data["records"]["j146_j143_clean"], j146["records"]["j143_clean"], strict=True):
        assert cur["qid"] == ref["id"]
        assert (cur["ans"], cur["rsn"], cur["txt"], cur["tk"], cur["cb"]) == (
            ref["ans"], ref["rsn"], ref["txt"], ref["tk"], ref["cb"]
        )

    # Corrupt 57/57 abstain with zero facts and no goal vetoes
    for r in data["records"]["j147_corrupt"]:
        assert r["out"] == "abstain"
        assert r["ans"] is None
        assert r["nf"] == 0 and r["wf"] == 0
        assert r["v"] == 0
        assert r["vo"] == 1
        assert r["mc"] == r["rr"]
        assert r["tk"] == [[0, j] for j in range(len(r["txt"]))]

    # Clean arms: visuals, membership checks, zero wrong
    for arm in ("j147_clean", "j146_j143_clean"):
        s = data["summaries"][arm]
        assert s["wrong"] == 0
        assert s["wrong_facts"] == 0
        assert s["visuals_ok"] is True
        assert s["one_membership_per_read"] is True
        for r in data["records"][arm]:
            assert r["vo"] == 1
            assert r["mc"] == r["rr"]
            assert r["tk"] == [[0, j] for j in range(len(r["txt"]))]
            if r["ans"] is not None:
                step_lines = [t for t in r["txt"] if t.startswith("step ")]
                assert len(step_lines) == r["nf"]
                for idx, line in enumerate(step_lines):
                    assert re.fullmatch(rf"step {idx}: op \d+ on .+ -> .+", line)

    assert data["summaries"]["j147_clean"]["correct"] == 38
    assert data["summaries"]["j147_corrupt"]["abstain"] == 57
    assert data["summaries"]["j146_j143_clean"]["correct"] == 130

    # Transitions vs J147 corrupt
    trans = Counter()
    for ref_r, cur_r in zip(j147["records"]["corrupt"], data["records"]["j147_corrupt"], strict=True):
        trans[f"{ref_r['out']}->{cur_r['out']}"] += 1
    assert dict(sorted(trans.items())) == data["transitions_vs_j147_corrupt"]

    # All gates True
    for k, v in data["gates"].items():
        assert v is True, f"gate {k} is {v}"

    root = fq_path.parent
    a, b, c, d = json.loads((root / "outer-agreement.json").read_text())["scorer_only"]["trusted_perm"]
    inverse = {a: b, b: a, c: d, d: c}
    graph = {}
    for link in json.loads((root / "coherent-store.json").read_text())["clean_links"]:
        op = link["action"]
        x, y = map(nav.key, link["pair"])
        graph[op, x] = y
        graph[inverse[op], y] = x
    assert len(graph) == 166
    assert cworlds.keys() == j147["corrupt_allowed_masks"].keys()
    for world, audit in cworlds.items():
        mask = j147["corrupt_allowed_masks"][world]
        assert audit["n_vetoed_fwd_links"] == mask.count("0")
        assert audit["n_keys"] == len(graph)
        assert audit["n_target_entries"] == audit["already_withheld"] + audit["new_quarantines"] == 2 * mask.count("0")
    for m, old in zip(meta, j147["case_meta"], strict=True):
        assert all(m[k] == old[k] for k in old if k in m)
        veto = j147["corrupt_allowed_masks"][m["a"] + "|" + m["b"]]
        assert veto[j147["dest_keys"].index(m["tgt"])] == "0"
        assert veto[j147["dest_keys"].index(m["wit"])] == "1"
        assert graph[m["act"], m["hub"]] == m["exp"]
    requests = json.loads((root / "blind-goals.json").read_text())["cases"]["primary_clean"]
    for arm, rows in data["records"].items():
        summary = data["summaries"][arm]
        assert summary["total"] == len(rows)
        for metric, field in (("role_checks", "rc"), ("membership_checks", "mc"), ("raw_reads", "rr"),
                              ("wrong_facts", "wf"), ("callbacks", "cb"), ("conflicts_flagged", "cf"),
                              ("vetoed", "v")):
            assert summary[metric] == sum(r[field] for r in rows)
        for label in ("correct", "wrong", "abstain"):
            assert summary[label] == sum(r["out"] == label for r in rows)
        for i, r in enumerate(rows):
            if "qid" in r:
                src, _, expected = requests[r["qid"]][22:25]
            else:
                assert r["id"] == meta[i]["id"]
                src, expected = meta[i]["hub"], meta[i]["exp"]
            assert r["txt"] and r["rc"] == 1
            if r["ans"] is None:
                assert r["out"] == "abstain" and r["nf"] == 0
                assert not any(t.startswith("step ") for t in r["txt"])
                continue
            assert len(r["txt"]) == r["nf"]
            entity = nav.key(src)
            for j, text in enumerate(r["txt"]):
                match = re.fullmatch(rf"step {j}: op (\d+) on (.+) -> (.+)", text)
                assert match
                op, x, y = match.groups()
                assert entity == nav.key(x)
                entity = graph[int(op), entity]
                assert entity == nav.key(y)
            assert entity == nav.key(expected) == nav.key(r["ans"]) and r["out"] == "correct"


def test_reject_incomplete_reciprocal_support():
    import pytest
    raw = {(0, "hub"): "Leaf"}
    with pytest.raises(ValueError, match="reciprocal"):
        fq.quarantine_tombstone_table({(0, "hub"): ("Leaf", False)}, raw, [0], {0: 1}, {"leaf"})
    with pytest.raises(ValueError, match="keys"):
        fq.quarantine_tombstone_table({}, raw, [0], {0: 1}, {"leaf"})

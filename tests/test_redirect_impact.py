"""Tests for J145-redirect-impact (no .data required)."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import re
from experiments import redirect_impact as ri
from jepa_play import navigator as nav

REPO_ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = REPO_ROOT / "notes" / "results" / "redirect-impact.json"
J102_PATH = REPO_ROOT / "notes" / "results" / "coherent-store.json"
J144_PATH = REPO_ROOT / "notes" / "results" / "role-sweep.json"
ATLAS_PATH = REPO_ROOT / "notes" / "results" / "atlas-facts.json"


def test_synthetic_score_wrong_answer_true_steps() -> None:
    clean_edges = {
        (1, "afghanistan"): "kabul",
        (2, "afghanistan"): "afghan",
    }
    res_true_steps_wrong_ans = {
        "answer": "Kabul",
        "seg_texts": [
            "step 1: op 1 on Afghanistan -> Kabul",
            "answer: Kabul",
        ],
        "seg_ids": [[0, 0], [0, 1]],
        "tile_keys": [[0, 0], [0, 1]],
    }
    sc = ri.score_case(res_true_steps_wrong_ans, "Afghan", clean_edges)
    assert sc["outcome"] == "wrong"
    assert sc["wrong_facts"] == 0
    assert sc["n_facts"] == 1
    assert sc["wrong_answer_true_steps"] is True
    assert sc["visuals_ok"] is True

    res_wrong_fact = {
        "answer": "Kabul",
        "seg_texts": [
            "step 1: op 1 on Afghanistan -> Accara",
            "answer: Kabul",
        ],
        "seg_ids": [[0, 0], [0, 1]],
        "tile_keys": [[0, 0], [0, 1]],
    }
    sc_bad = ri.score_case(res_wrong_fact, "Afghan", clean_edges)
    assert sc_bad["outcome"] == "wrong"
    assert sc_bad["wrong_facts"] >= 1
    assert sc_bad["wrong_answer_true_steps"] is False


def test_saved_replay_against_j102_j144_atlas() -> None:
    assert JSON_PATH.exists(), f"Missing {JSON_PATH}"
    raw_bytes = JSON_PATH.read_bytes()
    assert len(raw_bytes) < ri.JSON_SIZE_LIMIT

    data = json.loads(raw_bytes.decode("utf-8"))
    j102 = json.loads(J102_PATH.read_text(encoding="utf-8"))
    j144 = json.loads(J144_PATH.read_text(encoding="utf-8"))
    atlas = json.loads(ATLAS_PATH.read_text(encoding="utf-8"))

    # No absolute paths in serialized payload.
    payload_text = raw_bytes.decode("utf-8")
    assert "/home/" not in payload_text
    assert "/run/media/" not in payload_text

    # Exact coverage & J144 target identities.
    expected_targets = [
        (nav.key(e["target"]), nav.key(e["partner"]))
        for e in j144["escaping_examples"]
    ]
    assert len(expected_targets) == 2
    assert len(atlas) == 55

    clean_recs = data["records"]["clean"]
    corrupt_recs = data["records"]["corrupt"]
    assert len(clean_recs) == 220
    assert len(corrupt_recs) == 220
    assert [r["id"] for r in clean_recs] == [r["id"] for r in corrupt_recs]

    # Build clean J102 directed edge map independently using configured hub/leaf inverses.
    ha = data["config"]["hub_actions"]
    li = data["config"]["leaf_inverses"]
    inv_map = {int(ha[0]): int(li[0]), int(ha[1]): int(li[1])}
    clean_edges: dict[tuple[int, str], str] = {}
    for entry in j102["clean_links"]:
        act = int(entry["action"])
        sk = nav.key(entry["pair"][0])
        dk = nav.key(entry["pair"][1])
        clean_edges[(act, sk)] = dk
        clean_edges[(inv_map[act], dk)] = sk

    # Re-score every record in both arms.
    for arm_name, recs in (("clean", clean_recs), ("corrupt", corrupt_recs)):
        outcome_counts: Counter[str] = Counter()
        wf_total = 0
        wts_total = 0
        rc_total = 0
        rr_total = 0
        mc_total = 0
        vetoed_total = 0
        cb_total = 0
        for r in recs:
            assert (r["t"], r["p"]) in expected_targets
            atlas_row = atlas[r["row"]]
            assert nav.key(r["exp"]) == nav.key(atlas_row[2])
            expected_src = atlas_row[0] if r["st"] == "country" else atlas_row[1]
            assert r["src"] == expected_src

            re_out = "abstain" if r["ans"] is None else "correct" if r["ans"] == r["exp"] else "wrong"
            assert re_out == r["out"]
            facts = []
            entity = nav.key(r["src"])
            assert r["txt"] and r["tk"] == [[0, j] for j in range(len(r["txt"]))]
            if r["ans"] is None:
                assert not any(t.startswith("step ") for t in r["txt"])
            else:
                for j, text in enumerate(r["txt"]):
                    match = re.fullmatch(rf"step {j}: op (\d+) on (.+) -> (.+)", text)
                    assert match
                    op, src, dst = match.groups()
                    assert entity == nav.key(src)
                    entity = nav.key(dst)
                    facts.append((int(op), nav.key(src), entity))
                assert entity == nav.key(r["ans"])
            re_wf = sum(clean_edges.get((op, src)) != dst for op, src, dst in facts)
            if re_wf:
                assert arm_name == "corrupt" and r["tch"]
                assert all(clean_edges[op, src] == r["p"] and dst == r["t"] for op, src, dst in facts)
            assert re_wf == r["wf"]
            assert len(facts) == r["nf"]
            re_wts = re_out == "wrong" and re_wf == 0
            assert int(re_wts) == r["wts"]
            assert len(r["txt"]) == len(r["tk"])
            assert r["rc"] == 1
            assert r["mc"] == r["rr"]

            outcome_counts[re_out] += 1
            wf_total += re_wf
            wts_total += int(re_wts)
            rc_total += r["rc"]
            rr_total += r["rr"]
            mc_total += r["mc"]
            vetoed_total += r["v"]
            cb_total += r["cb"]

        s = data["summaries"][arm_name]
        assert s["total"] == len(recs)
        assert s["correct"] == outcome_counts["correct"]
        assert s["wrong"] == outcome_counts["wrong"]
        assert s["abstain"] == outcome_counts["abstain"]
        assert s["wrong_facts"] == wf_total
        assert s["wrong_answer_true_steps"] == wts_total
        assert s["role_checks"] == rc_total
        assert s["raw_reads"] == rr_total
        assert s["membership_checks"] == mc_total
        assert s["vetoed"] == vetoed_total
        assert s["callbacks"] == cb_total

    # Recompute paired transitions.
    trans: Counter[str] = Counter()
    for c, x in zip(clean_recs, corrupt_recs):
        trans[f"{c['out']}->{x['out']}"] += 1
    assert dict(sorted(trans.items())) == data["paired_transitions"]

    grid = {(t, p, i, kind) for t, p in expected_targets for i in range(55)
            for kind in ("country", "capital")}
    hubs = {nav.key(e["pair"][1]): nav.key(e["pair"][0]) for e in j102["clean_links"]}
    assert [(e["target"], e["partner"]) for e in data["escape_checks"]] == expected_targets
    for arm, rows in data["records"].items():
        assert {(r["t"], r["p"], r["row"], r["st"]) for r in rows} == grid
        for r in rows:
            assert r["tch"] == (nav.key(atlas[r["row"]][0]) in {hubs[r["t"]], hubs[r["p"]]})
            assert not r["v"] and r["vo"]
        for group, field in (("by_target", "t"), ("by_source_type", "st"), ("by_touched", "tch")):
            for value in {r[field] for r in rows}:
                subset = [r for r in rows if r[field] == value]
                label = ("touched" if value else "other") if field == "tch" else value
                summary = data["breakdowns"][arm][group][label]
                assert summary["total"] == len(subset)
                for outcome in ("abstain", "wrong", "correct"):
                    assert summary[outcome] == sum(r["out"] == outcome for r in subset)
                for metric, col in (("wrong_facts", "wf"), ("wrong_answer_true_steps", "wts"),
                                    ("callbacks", "cb"), ("vetoed", "v"), ("raw_reads", "rr"),
                                    ("membership_checks", "mc"), ("role_checks", "rc")):
                    assert summary[metric] == sum(r[col] for r in subset)
    gates = dict(exact_paired_coverage=True, complete_ordered_visuals=True,
                 both_target_escapes_reproduced=all(e["passed_gate"] for e in data["escape_checks"]),
                 one_role_check_per_request=True, one_membership_check_per_read=True)
    for arm, summary in data["summaries"].items():
        gates["zero_wrong_answers_" + arm] = summary["wrong"] == 0
        gates["zero_wrong_facts_" + arm] = summary["wrong_facts"] == 0
    gates["pass"] = all(gates.values())
    assert data["gates"] == gates

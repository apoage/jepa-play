"""Tests for J144 Role Sweep (no .data required)."""
from __future__ import annotations

import json
from pathlib import Path

from experiments import goal_role_veto as rv
from experiments import role_sweep as rs
from jepa_play import navigator as nav

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_build_dest_pools_ordered_and_cartesian_coverage() -> None:
    raw_store = {
        (2, "hub1"): "Bravo",
        (1, "hub1"): "Delta",
        (1, "hub2"): "Alpha",
        (2, "hub2"): "Charlie",
        (9, "hub1"): "Ignored",
    }
    key_map = {
        "bravo": "Bravo",
        "delta": "Delta",
        "alpha": "Alpha",
        "charlie": "Charlie",
        "hub1": "Hub1",
        "hub2": "Hub2",
    }
    pool_a, pool_b = rs._build_dest_pools(raw_store, [2, 1], key_map)
    assert [e["action"] for e in pool_a] == [1, 1]
    assert [e["dest_key"] for e in pool_a] == ["alpha", "delta"]
    assert [e["action"] for e in pool_b] == [2, 2]
    assert [e["dest_key"] for e in pool_b] == ["bravo", "charlie"]

    pairs = [(a["dest_key"], b["dest_key"]) for a in pool_a for b in pool_b]
    assert len(pairs) == 4
    assert len(set(pairs)) == 4
    same_hub = sum(1 for a in pool_a for b in pool_b if a["hub_key"] == b["hub_key"])
    assert same_hub == 2


def test_replay_saved_role_sweep_against_j102_j138_j142_j143() -> None:
    saved_path = REPO_ROOT / "notes" / "results" / "role-sweep.json"
    j102_path = REPO_ROOT / "notes" / "results" / "coherent-store.json"
    j138_path = REPO_ROOT / "notes" / "results" / "goal-swap.json"
    j142_path = REPO_ROOT / "notes" / "results" / "goal-role-veto.json"
    j143_path = REPO_ROOT / "notes" / "results" / "live-role-guard.json"

    raw_bytes = saved_path.read_bytes()
    assert len(raw_bytes) < rs.JSON_SIZE_LIMIT

    saved = json.loads(raw_bytes.decode("utf-8"))
    j102 = json.loads(j102_path.read_text(encoding="utf-8"))
    j138 = json.loads(j138_path.read_text(encoding="utf-8"))
    j142 = json.loads(j142_path.read_text(encoding="utf-8"))
    j143 = json.loads(j143_path.read_text(encoding="utf-8"))

    # Reconstruct clean destination pools and hub ownership from J102 clean_links.
    fwd_a, fwd_b = sorted(saved["config"]["hub_actions"])
    j102_pool_a: list[str] = []
    j102_pool_b: list[str] = []
    clean_hub_by_dest: dict[str, str] = {}
    clean_act_by_dest: dict[str, int] = {}
    for entry in j102["clean_links"]:
        act = int(entry["action"])
        hk = nav.key(entry["pair"][0])
        dk = nav.key(entry["pair"][1])
        clean_hub_by_dest[dk] = hk
        clean_act_by_dest[dk] = act
        if act == fwd_a:
            j102_pool_a.append(dk)
        elif act == fwd_b:
            j102_pool_b.append(dk)
    j102_pool_a.sort()
    j102_pool_b.sort()

    assert saved["pool_a"] == j102_pool_a
    assert saved["pool_b"] == j102_pool_b
    assert len(j102_pool_a) + len(j102_pool_b) == 83

    # Verify exact Cartesian product coverage and uniqueness.
    expected_pairs = [(a, b) for a in j102_pool_a for b in j102_pool_b]
    worlds = saved["worlds"]
    assert len(worlds) == len(expected_pairs)
    fwd_ids = saved["fwd_ids"]

    j138_ordered = {
        (nav.key(str(c["exemplar"])), nav.key(str(c["partner"])))
        for c in j138["fault_cases"]
    }

    directed_counts = {
        k: {"total": 0, "p": 0, "a": 0, "r": 0, "o": 0}
        for k in ("all", "same_hub", "diff_hub", "j138_tested", "new_directed")
    }
    world_veto_map: dict[tuple[str, str], dict[str, bool]] = {}

    for w, (exp_a, exp_b) in zip(worlds, expected_pairs, strict=True):
        assert (w["a"], w["b"]) == (exp_a, exp_b)
        same_hub = clean_hub_by_dest[exp_a] == clean_hub_by_dest[exp_b]
        assert int(same_hub) == w["sh"]
        assert w["bc"] == 1

        for d, target, partner in (
            (w["da"], exp_a, exp_b),
            (w["db"], exp_b, exp_a),
        ):
            assert d["dk"] == target
            ei = d["ei"]
            assert ei >= 0
            edge_id = fwd_ids[ei]
            new_act, _new_hub, new_dest = rv.parse_fwd_id(edge_id)
            assert new_dest == target
            assert _new_hub == clean_hub_by_dest[partner]
            assert new_act == clean_act_by_dest[partner]
            assert new_act != clean_act_by_dest[target]

            # Accepted AND reassigned logic.
            expected_ar = int(d["ra"] is not None and int(d["ra"]) == new_act)
            assert d["ar"] == expected_ar
            assert d["ap"] == (d["aa"] and d["ar"])

            in_j138 = (target, partner) in j138_ordered
            slices = ["all", "same_hub" if same_hub else "diff_hub", "j138_tested" if in_j138 else "new_directed"]
            for sl in slices:
                c = directed_counts[sl]
                c["total"] += 1
                c["p"] += d["ap"]
                c["a"] += d["aa"]
                c["r"] += d["ar"]
                c["o"] += 1

        world_veto_map[(exp_a, exp_b)] = {
            exp_a: not bool(w["da"]["ap"]),
            exp_b: not bool(w["db"]["ap"]),
        }

    # Verify summary counts match replayed directed totals.
    for sl in ("all", "same_hub", "diff_hub", "j138_tested", "new_directed"):
        s = saved["summaries"][sl]
        c = directed_counts[sl]
        assert s["total"] == c["total"]
        assert s["primary"]["allowed"] == c["p"]
        assert s["primary"]["vetoed"] == c["total"] - c["p"]
        assert s["accepted_only"]["allowed"] == c["a"]
        assert s["reassigned_only"]["allowed"] == c["r"]
        assert s["original"]["allowed"] == c["o"]

    # Verify J143 veto parity on all 166 J140 requests.
    j143_j140_by_qid = {int(r["qid"]): bool(r["v"]) for r in j143["records"]["j140"]}
    for c in j138["fault_cases"]:
        qid = int(c["qid"])
        ex_k = nav.key(str(c["exemplar"]))
        pt_k = nav.key(str(c["partner"]))
        pk = (ex_k, pt_k) if (ex_k, pt_k) in world_veto_map else (pt_k, ex_k)
        assert pk in world_veto_map
        assert world_veto_map[pk][ex_k] == j143_j140_by_qid[qid]

    # Verify clean J142 parity recorded.
    assert saved["clean_checks"]["matches_j102"] is True
    assert saved["clean_checks"]["j142_dest_checked"] == 83
    assert saved["clean_checks"]["j142_dest_match"] == 83
    assert saved["clean_checks"]["j143_j140_veto_parity"] == 166
    assert len(j142["records"]["clean"]) == 330

    # Verify gate logic matches replayed outcomes (negative result preserved).
    g = saved["gates"]
    assert g["complete_product_coverage"] is True
    assert g["both_roles_changed_all_worlds"] is True
    assert g["clean_j102_parity_83"] is True
    assert g["clean_j142_parity_83"] is True
    assert g["j143_j140_veto_parity_166"] is True
    assert g["zero_redirected_allowed"] is (directed_counts["all"]["p"] == 0)
    assert g["pass"] is all(v for k, v in g.items() if k != "pass")
    assert len(saved["escaping_examples"]) == directed_counts["all"]["p"]

    masks = {}
    for rec in j142["records"]["clean"]:
        if rec["edge"]:
            dest = rec["edge"].split("->")[1]
            assert masks.setdefault(dest, rec["ap"]) == rec["ap"]
    assert masks.keys() == clean_hub_by_dest.keys()
    assert saved["clean_checks"]["vetoed_keys"] == sorted(k for k, v in masks.items() if not v)
    escapes = {(target, b if target == a else a) for (a, b), veto in world_veto_map.items()
               for target, blocked in veto.items() if not blocked}
    assert escapes == {(r["target"], r["partner"]) for r in saved["escaping_examples"]}
    for item in saved["escaping_examples"]:
        t, p = item["target"], item["partner"]
        assert item["in_j138"] == ((t, p) in j138_ordered)
        assert item["supporting_edge"] == f"{clean_act_by_dest[p]}:{clean_hub_by_dest[p]}->{t}"

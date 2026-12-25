"""Unit and saved-replay tests for J152 foreign_pools (no .data required)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments import foreign_pools as fp

REPO_ROOT = Path(__file__).resolve().parents[1]


def _unit(v: list[float]) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    return arr / np.linalg.norm(arr)


def test_find_foreign_excluded_dests_threshold_tie_and_missing() -> None:
    # Action 0 has lower mean (0.2), action 1 has higher mean (0.5).
    forward_actions = [0, 1]
    local_means = {0: 0.2, 1: 0.5}
    # Construct unit vectors so:
    # - "albanian" is strictly nearest to "albania" (LCP = 7/8 = 0.875 > 0.5)
    # - "abcd" is strictly nearest to "abce" (LCP = 3/4 = 0.75 > 0.5), placed under action 1 (higher mean -> keep)
    # - "xyzab" is strictly nearest to "xyzcd" (LCP = 3/5 = 0.6 > 0.5), but we'll make it tie with another source -> keep
    # - "ab" is strictly nearest to "ac" (LCP = 1/2 = 0.5 == high_mean -> NOT strictly greater -> keep)
    # - "miss" has no vector -> missing -> keep
    by_key = {
        "albania": _unit([1.0, 0.0, 0.0, 0.0]),
        "albanian": _unit([0.99, 0.1, 0.0, 0.0]),
        "abce": _unit([0.0, 1.0, 0.0, 0.0]),
        "abcd": _unit([0.1, 0.99, 0.0, 0.0]),
        "xyzcd": _unit([0.0, 0.0, 1.0, 0.0]),
        "xyzef": _unit([0.0, 0.0, 1.0, 0.0]),
        "xyzab": _unit([0.0, 0.0, 1.0, 0.0]),
        "ac": _unit([0.0, 0.0, 0.0, 1.0]),
        "ab": _unit([0.0, 0.0, 0.1, 0.99]),
        "other": _unit([0.5, 0.5, 0.5, 0.5]),
    }
    scratch_store = {
        (0, "other"): "albanian",  # nearest=albania != other, LCP=0.875 > 0.5, act=0 lower -> EXCLUDE
        (1, "other"): "abcd",      # act=1 higher mean -> KEEP
        (0, "other2"): "xyzab",    # tie between xyzcd and xyzef -> KEEP
        (0, "ac"): "ab",           # nearest=ac == src -> KEEP (even if moved, LCP=0.5 == 0.5 -> KEEP)
        (0, "other3"): "miss",     # missing -> KEEP
    }
    scratch_store.update({(1, hub): "unused" + hub for hub in ("xyzcd", "xyzef", "abce")})
    # Use a distinct source for the exact-threshold check so nearest != source.
    scratch_store[(0, "albania")] = "ab"
    by_key["other2"] = _unit([-1.0, 0.0, 0.0, 0.0])
    by_key["other3"] = _unit([0.0, -1.0, 0.0, 0.0])
    key_to_spelling = {k: k.title() for k in by_key}

    excluded, info = fp.find_foreign_excluded_dests(
        scratch_store, forward_actions, local_means, by_key, {}, key_to_spelling
    )
    assert excluded[0] == frozenset({"albanian"})
    assert excluded[1] == frozenset()
    assert info["n_excluded"] == 1
    for high, expected in [(0.874, {"albanian"}), (0.875, set()), (0.876, set())]:
        got, _ = fp.find_foreign_excluded_dests(scratch_store, forward_actions, {0: 0.2, 1: high}, by_key, {}, key_to_spelling)
        assert got[0] == expected
    for means, collisions in [({0: 0.2, 1: 0.2}, {}), (local_means, {"albanian": ["A", "B"]})]:
        got, _ = fp.find_foreign_excluded_dests(scratch_store, forward_actions, means, by_key, collisions, key_to_spelling)
        assert not any(got.values())
    assert info["lower_action"] == 0
    assert info["high_mean"] == 0.5


def test_precompute_coherence_retains_all_source_rows_for_reverse_ranking() -> None:
    inverse_map = {0: 1, 1: 0}
    by_key = {
        "h1": _unit([1.0, 0.0]),
        "h2": _unit([0.9, 0.4]),
        "d_keep": _unit([0.8, 0.6]),
        "d_foreign": _unit([1.0, 0.0]),
    }
    store = {
        (0, "h1"): "d_foreign",
        (0, "h2"): "d_keep",
        (1, "d_foreign"): "h1",
        (1, "d_keep"): "h2",
    }
    # Exclude d_foreign from action 0's competitor columns.
    # Both source rows h1 and h2 MUST still be preserved for reverse ranking of d_keep.
    coh = fp.precompute_action_coherence_excluding_dests(
        store, inverse_map, [0, 1], by_key, {}, {0: frozenset({"d_foreign"})}
    )
    act0 = coh["by_action"][0]
    assert act0["sources"] == ["h1", "h2"]
    assert act0["dests"] == ["d_keep"]
    # For d_keep, dot(h2, d_keep) > dot(h1, d_keep), so h2 is top1 reverse.
    assert act0["bwd_top1"] == [1]
    assert (0, "h2", "d_keep") in coh["mutual_eligible"]


def test_saved_replay_coverage_masks_gains_losses_and_gates() -> None:
    fp_path = REPO_ROOT / "notes" / "results" / "foreign-pools.json"
    j151_path = REPO_ROOT / "notes" / "results" / "pool-sweep.json"
    text = fp_path.read_text(encoding="utf-8")
    assert len(text.encode("utf-8")) < fp.JSON_SIZE_LIMIT
    assert "/home/" not in text
    assert "/run/media/" not in text

    data = json.loads(text)
    j151 = json.loads(j151_path.read_text(encoding="utf-8"))

    assert data["orig_fwd_links"] == j151["orig_fwd_links"]
    assert data["pool_a"] == j151["pool_a"]
    assert data["pool_b"] == j151["pool_b"]
    assert len(data["worlds"]) == 1716

    cf = data["clean"]["fwd_mask"]
    cr = data["clean"]["rev_mask"]
    cg = data["clean"]["goal_mask"]
    assert cf == j151["clean"]["fwd_mask"]
    assert cr == j151["clean"]["rev_mask"]
    assert cg == j151["clean"]["goal_mask"]

    link_hubs = []
    link_dests = []
    for eid in data["orig_fwd_links"]:
        _act, rest = eid.split(":", 1)
        hub_k, dest_k = rest.split("->", 1)
        link_hubs.append(hub_k)
        link_dests.append(dest_k)
    dest_to_hub = dict(zip(link_dests, link_hubs, strict=True))
    j151_map = {(w["a"], w["b"]): w for w in j151["worlds"]}

    alt_total = alt_f_wh = alt_r_wh = alt_g_veto = 0
    unrel_total = ufg = ufl = urg = url = ugg = ugl = 0
    total_ex = worlds_ex = 0
    vj_calc = {
        f"{k}_{m}": 0
        for k in ("fwd", "rev", "goal")
        for m in ("recovered", "new_loss", "new_gain", "gain_lost")
    }

    for w in data["worlds"]:
        da = data["pool_a"][w["a"]]
        db = data["pool_b"][w["b"]]
        prev = j151_map[(w["a"], w["b"])]
        total_ex += int(w["x"])
        if int(w["x"]) > 0:
            worlds_ex += 1

        swapped_dests = {da, db}
        swapped_hubs = {dest_to_hub[da], dest_to_hub[db]}
        fm, rm, gm = w["f"], w["r"], w["g"]
        assert len(fm) == len(rm) == len(gm) == 83

        for i in range(83):
            if link_dests[i] in swapped_dests:
                alt_total += 1
                alt_f_wh += fm[i] == "0"
                alt_r_wh += rm[i] == "0"
                alt_g_veto += gm[i] == "0"
            if link_hubs[i] not in swapped_hubs:
                unrel_total += 1
                for kind, cur_c, prev_c, cln_c in (
                    ("fwd", fm[i], prev["f"][i], cf[i]),
                    ("rev", rm[i], prev["r"][i], cr[i]),
                    ("goal", gm[i], prev["g"][i], cg[i]),
                ):
                    cv, pv, cl = cur_c == "1", prev_c == "1", cln_c == "1"
                    if cv != cl:
                        if kind == "fwd":
                            ufg += cv
                            ufl += not cv
                        elif kind == "rev":
                            urg += cv
                            url += not cv
                        else:
                            ugg += cv
                            ugl += not cv
                    if cv != pv:
                        if cl and not pv and cv:
                            vj_calc[f"{kind}_recovered"] += 1
                        elif cl and pv and not cv:
                            vj_calc[f"{kind}_new_loss"] += 1
                        elif not cl and not pv and cv:
                            vj_calc[f"{kind}_new_gain"] += 1
                        elif not cl and pv and not cv:
                            vj_calc[f"{kind}_gain_lost"] += 1

    assert data["exclusion_summary"]["total_world_exclusions"] == total_ex
    assert data["exclusion_summary"]["worlds_with_exclusions"] == worlds_ex
    assert data["vs_j151"] == vj_calc

    pa = data["partitions"]["all"]
    assert pa["n_altered_links"] == alt_total == 3432
    assert pa["n_unrelated_links"] == unrel_total == 135999
    assert pa["altered_fwd_withheld"] == alt_f_wh
    assert pa["altered_rev_withheld"] == alt_r_wh
    assert pa["altered_goal_vetoed"] == alt_g_veto
    assert pa["unrelated_fwd_gains"] == ufg
    assert pa["unrelated_fwd_losses"] == ufl
    assert pa["unrelated_rev_gains"] == urg
    assert pa["unrelated_rev_losses"] == url
    assert pa["unrelated_goal_gains"] == ugg
    assert pa["unrelated_goal_losses"] == ugl

    g = data["gates"]
    assert g["exact_clean_and_1716_coverage"] is True
    assert g["exact_clean_masks_equal_j151"] is True
    assert g["all_3432_altered_withheld_both_ways"] == (alt_f_wh == alt_r_wh == 3432)
    assert g["all_3432_altered_vetoed_as_goals"] == (alt_g_veto == 3432)
    assert g["exact_unrelated_factual_parity"] == (ufg == ufl == urg == url == 0)
    assert g["exact_unrelated_goal_parity"] == (ugg == ugl == 0)
    assert g["pass"] == all(v for k, v in g.items() if k != "pass")

    from collections import Counter
    from itertools import product

    j150 = json.loads((fp_path.parent / "role-pools.json").read_text())
    assert {(w["a"], w["b"]) for w in data["worlds"]} == set(product(range(44), range(39)))
    assert data["config"] == {**j151["config"], "local_means": data["config"]["local_means"]}
    assert data["exclusion_summary"]["clean_excluded"] == 0
    selected = set(j150["worlds"])
    assert len(selected) == 40
    counts = {name: Counter() for name in ("selected_40", "remaining_1676", "all")}
    for w in data["worlds"]:
        a, b = data["pool_a"][w["a"]], data["pool_b"][w["b"]]
        chosen = f"{a}|{b}" in selected
        assert w["s"] == int(chosen)
        affected = {dest_to_hub[a], dest_to_hub[b]}
        c = Counter(n_worlds=1, n_altered_links=2)
        for i, (hub, dest) in enumerate(zip(link_hubs, link_dests, strict=True)):
            c["n_unrelated_links"] += hub not in affected
            for field, role, mask in (("f", "fwd", cf), ("r", "rev", cr), ("g", "goal", cg)):
                bit = w[field][i]
                assert bit in "01"
                if dest in (a, b):
                    suffix = "vetoed" if role == "goal" else "withheld"
                    c[f"altered_{role}_{suffix}"] += bit == "0"
                if hub not in affected:
                    c[f"unrelated_{role}_gains"] += bit > mask[i]
                    c[f"unrelated_{role}_losses"] += bit < mask[i]
        counts["all"].update(c)
        counts["selected_40" if chosen else "remaining_1676"].update(c)
    for name, totals in counts.items():
        assert all(data["partitions"][name][k] == v for k, v in totals.items())
    validation = data["clean"]["validation"]
    assert g["no_asymmetric_or_invented_values"] == all(
        not block[k] for block in (validation, pa) for k in ("asymmetric", "invented")
    )
    assert g["support_unchanged_vs_raw"] == (validation["exact_keys"] and all(
        pa[k] for k in ("support_ok", "scratch_only_excluded_ok", "reassigned_withheld_ok")
    ))
    assert g["clean_64_of_83_matches_j150"] == (
        cf.count("1") == cr.count("1") == 64 == j150["clean_pool_audit"]["n_accepted_fwd"]
    )

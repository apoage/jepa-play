"""Unit and saved-replay tests for J151 pool_sweep (no .data required)."""
from __future__ import annotations

import json
from pathlib import Path

from experiments import pool_sweep as ps

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_validate_tombstone_table_rejects_asymmetric_and_invented() -> None:
    inverse_map = {0: 1, 1: 0}
    raw_store = {
        (0, "h1"): "D1",
        (1, "d1"): "H1",
        (0, "h2"): "D2",
        (1, "d2"): "H2",
    }

    # Valid reciprocal live + paired tombstone.
    valid = {
        (0, "h1"): ("D1", False),
        (1, "d1"): ("H1", False),
        (0, "h2"): (None, True),
        (1, "d2"): (None, True),
    }
    res_ok = ps.validate_tombstone_table(valid, raw_store, inverse_map)
    assert res_ok["ok"] is True
    assert res_ok["exact_keys"] is True
    assert res_ok["asymmetric"] == 0
    assert res_ok["invented"] == 0

    # Asymmetric tombstone (forward live, reverse tombstoned).
    asym = dict(valid)
    asym[(1, "d1")] = (None, True)
    res_asym = ps.validate_tombstone_table(asym, raw_store, inverse_map)
    assert res_asym["ok"] is False
    assert res_asym["asymmetric"] > 0

    # Invented served value (does not match raw_store).
    invented = dict(valid)
    invented[(0, "h1")] = ("D999", False)
    res_inv = ps.validate_tombstone_table(invented, raw_store, inverse_map)
    assert res_inv["ok"] is False
    assert res_inv["invented"] > 0

    # Invented extra key not in raw_store.
    extra = dict(valid)
    extra[(0, "h3")] = ("D3", False)
    res_extra = ps.validate_tombstone_table(extra, raw_store, inverse_map)
    assert res_extra["ok"] is False
    assert res_extra["exact_keys"] is False
    assert res_extra["invented"] > 0

    # Tombstone with non-None value.
    bad_tomb = dict(valid)
    bad_tomb[(0, "h2")] = ("D2", True)
    res_bad_tomb = ps.validate_tombstone_table(bad_tomb, raw_store, inverse_map)
    assert res_bad_tomb["ok"] is False
    assert res_bad_tomb["invented"] > 0


def test_saved_replay_cartesian_partition_and_gates() -> None:
    ps_path = REPO_ROOT / "notes" / "results" / "pool-sweep.json"
    text = ps_path.read_text(encoding="utf-8")
    assert len(text.encode("utf-8")) < ps.JSON_SIZE_LIMIT
    assert "/home/" not in text
    assert "/run/media/" not in text

    data = json.loads(text)
    j102 = json.loads((REPO_ROOT / "notes" / "results" / "coherent-store.json").read_text(encoding="utf-8"))
    j150 = json.loads((REPO_ROOT / "notes" / "results" / "role-pools.json").read_text(encoding="utf-8"))

    # Original forward links match J102 clean_links.
    j102_ids = sorted(
        f"{int(e['action'])}:{e['pair'][0].lower()}->{e['pair'][1].lower()}"
        for e in j102["clean_links"]
    )
    assert sorted(data["orig_fwd_links"]) == j102_ids
    assert len(data["orig_fwd_links"]) == 83

    # Build hub and dest lookup per original forward link.
    link_hubs = []
    link_dests = []
    for eid in data["orig_fwd_links"]:
        _act, rest = eid.split(":", 1)
        hub_k, dest_k = rest.split("->", 1)
        link_hubs.append(hub_k)
        link_dests.append(dest_k)

    pool_a = data["pool_a"]
    pool_b = data["pool_b"]
    assert len(pool_a) == 44 and len(pool_b) == 39
    assert len(data["worlds"]) == 44 * 39 == 1716

    # Map dest_key -> hub_key from orig_fwd_links.
    dest_to_hub = dict(zip(link_dests, link_hubs, strict=True))
    j150_selected = set(j150["worlds"].keys())

    clean_f = data["clean"]["fwd_mask"]
    clean_r = data["clean"]["rev_mask"]
    clean_g = data["clean"]["goal_mask"]
    assert clean_f.count("1") == data["clean"]["usable_fwd"] == 64
    assert clean_r.count("1") == data["clean"]["usable_rev"] == 64
    assert clean_g.count("1") == data["clean"]["usable_goal"]

    seen = set()
    sel_count = 0
    rem_count = 0
    alt_total = alt_f_wh = alt_r_wh = alt_g_veto = 0
    ufg = ufl = urg = url = ugg = ugl = 0

    for w in data["worlds"]:
        da = pool_a[w["a"]]
        db = pool_b[w["b"]]
        key = (w["a"], w["b"])
        assert key not in seen
        seen.add(key)

        wstr = f"{da}|{db}"
        in_sel = wstr in j150_selected
        assert bool(w["s"]) == in_sel
        if in_sel:
            sel_count += 1
        else:
            rem_count += 1

        f_mask, r_mask, g_mask = w["f"], w["r"], w["g"]
        assert len(f_mask) == len(r_mask) == len(g_mask) == 83

        swapped_dests = {da, db}
        swapped_hubs = {dest_to_hub[da], dest_to_hub[db]}
        for i in range(83):
            if link_dests[i] in swapped_dests:
                alt_total += 1
                alt_f_wh += f_mask[i] == "0"
                alt_r_wh += r_mask[i] == "0"
                alt_g_veto += g_mask[i] == "0"
            if link_hubs[i] not in swapped_hubs:
                if f_mask[i] != clean_f[i]:
                    if f_mask[i] == "1":
                        ufg += 1
                    else:
                        ufl += 1
                if r_mask[i] != clean_r[i]:
                    if r_mask[i] == "1":
                        urg += 1
                    else:
                        url += 1
                if g_mask[i] != clean_g[i]:
                    if g_mask[i] == "1":
                        ugg += 1
                    else:
                        ugl += 1

    assert sel_count == 40
    assert rem_count == 1676
    pa = data["partitions"]["all"]
    assert pa["n_worlds"] == 1716
    assert pa["n_altered_links"] == alt_total == 3432
    assert pa["altered_fwd_withheld"] == alt_f_wh
    assert pa["altered_rev_withheld"] == alt_r_wh
    assert pa["altered_goal_vetoed"] == alt_g_veto
    assert pa["unrelated_fwd_gains"] == ufg
    assert pa["unrelated_fwd_losses"] == ufl
    assert pa["unrelated_rev_gains"] == urg
    assert pa["unrelated_rev_losses"] == url
    assert pa["unrelated_goal_gains"] == ugg
    assert pa["unrelated_goal_losses"] == ugl

    # Gate checks match recomputed values.
    g = data["gates"]
    assert g["exact_clean_and_1716_coverage"] is True
    assert g["clean_64_of_83_matches_j150"] is True
    assert g["all_3432_altered_withheld_both_ways"] == (alt_f_wh == 3432 and alt_r_wh == 3432)
    assert g["all_3432_altered_vetoed_as_goals"] == (alt_g_veto == 3432)
    assert g["exact_unrelated_factual_parity"] == (ufg == ufl == urg == url == 0)
    assert g["exact_unrelated_goal_parity"] == (ugg == ugl == 0)
    assert g["pass"] == all(v for k, v in g.items() if k != "pass")

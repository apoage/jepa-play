"""J151-pool-sweep: Exhaustive compiled evidence audit after role pooling.

Rebuilds clean and every 44x39 cross-action destination swap from J144 using
current raw data with unchanged J150 scratch intersection, J146 combined veto,
and J148 reciprocal quarantine.

No live queries, no training, CPU only, deterministic.

Usage:
  JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.pool_sweep \
    --data-root .data
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from experiments import fact_quarantine as fq
from experiments import lexical_alignment as l95
from experiments import menu_demo as md
from experiments import outer_agreement as o98
from experiments import role_pools as rp
from experiments import role_sweep as rs
from experiments import shared_rebuild as sr
from experiments import static_agreement as s97
from experiments import triangle_check as tc
from experiments import union_hubs as uh
from experiments import upstream_swap as us
from jepa_play import navigator as nav

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "J151-pool-sweep"
DEFAULT_J102_PATH = rp.DEFAULT_J102_PATH
DEFAULT_J107_PATH = rp.DEFAULT_J107_PATH
DEFAULT_J150_PATH = rp.DEFAULT_JSON_OUT
DEFAULT_JSON_OUT = REPO_ROOT / "notes" / "results" / "pool-sweep.json"
DEFAULT_MD_OUT = REPO_ROOT / "notes" / "results" / "pool-sweep.md"
JSON_SIZE_LIMIT = 900_000


def validate_tombstone_table(
    tombstone_table: dict[tuple[int, str], tuple[str | None, bool]],
    raw_store: dict[tuple[int, str], str],
    inverse_map: dict[int, int],
) -> dict[str, Any]:
    """Validate exact keys, reciprocal symmetry, and no invented served values."""
    exact_keys = set(tombstone_table.keys()) == set(raw_store.keys())
    asymmetric = 0
    invented = 0

    for (act, src_k), (val, is_tomb) in tombstone_table.items():
        if (act, src_k) not in raw_store:
            invented += 1
            continue
        raw_dst = raw_store[(act, src_k)]
        raw_dst_k = nav.key(raw_dst)
        inv_act = int(inverse_map[int(act)])
        rev_key = (inv_act, raw_dst_k)

        if is_tomb:
            if val is not None:
                invented += 1
            rev_entry = tombstone_table.get(rev_key)
            if rev_entry != (None, True):
                asymmetric += 1
        else:
            if val is None or val != raw_dst:
                invented += 1
            rev_entry = tombstone_table.get(rev_key)
            if rev_entry is None or rev_entry[1] is not False:
                asymmetric += 1
            else:
                rev_val = rev_entry[0]
                if rev_val is None or nav.key(rev_val) != src_k:
                    asymmetric += 1
                if rev_key not in raw_store or rev_val != raw_store[rev_key]:
                    invented += 1

    return {
        "exact_keys": exact_keys,
        "asymmetric": asymmetric,
        "invented": invented,
        "ok": exact_keys and asymmetric == 0 and invented == 0,
    }


def _empty_partition() -> dict[str, Any]:
    return {
        "n_worlds": 0,
        "n_altered_links": 0,
        "altered_fwd_withheld": 0,
        "altered_rev_withheld": 0,
        "altered_goal_vetoed": 0,
        "n_unrelated_links": 0,
        "unrelated_fwd_gains": 0,
        "unrelated_fwd_losses": 0,
        "unrelated_rev_gains": 0,
        "unrelated_rev_losses": 0,
        "unrelated_goal_gains": 0,
        "unrelated_goal_losses": 0,
        "support_ok": True,
        "asymmetric": 0,
        "invented": 0,
        "scratch_only_excluded_ok": True,
        "reassigned_withheld_ok": True,
    }


def _merge_partition(dst: dict[str, Any], src: dict[str, Any]) -> None:
    dst["n_worlds"] += 1
    for k in (
        "n_altered_links",
        "altered_fwd_withheld",
        "altered_rev_withheld",
        "altered_goal_vetoed",
        "n_unrelated_links",
        "unrelated_fwd_gains",
        "unrelated_fwd_losses",
        "unrelated_rev_gains",
        "unrelated_rev_losses",
        "unrelated_goal_gains",
        "unrelated_goal_losses",
        "asymmetric",
        "invented",
    ):
        dst[k] += src[k]
    dst["support_ok"] = dst["support_ok"] and src["support_ok"]
    dst["scratch_only_excluded_ok"] = (
        dst["scratch_only_excluded_ok"] and src["scratch_only_excluded_ok"]
    )
    dst["reassigned_withheld_ok"] = (
        dst["reassigned_withheld_ok"] and src["reassigned_withheld_ok"]
    )


def run_experiment(
    data_root: Path,
    *,
    j102_path: Path = DEFAULT_J102_PATH,
    j107_path: Path = DEFAULT_J107_PATH,
    j150_path: Path = DEFAULT_J150_PATH,
) -> dict[str, Any]:
    root = data_root.resolve()
    system, ctx = md.load_connected_context(root)
    inverse_map = ctx["inverse_map"]
    n_actions = int(ctx["n_actions"])
    h2l_a, h2l_b, _l2h_a, _l2h_b = tc.identify_hub_and_leaf_actions(
        ctx["action_candidates"], inverse_map
    )
    forward_actions = sorted((int(h2l_a), int(h2l_b)))
    fwd_set = set(forward_actions)

    local_bags, _startup = l95.probe_local_hub_bags(system.local_familiar, h2l_a, h2l_b)
    local_bags_by_action = {int(h2l_a): local_bags[0], int(h2l_b): local_bags[1]}
    local_means = {
        int(h2l_a): l95.normalized_lcp_score(local_bags[0]),
        int(h2l_b): l95.normalized_lcp_score(local_bags[1]),
    }
    by_key, collisions = s97.load_static_name_vectors(root)
    centroids_static, _ = s97.build_local_centroids(local_bags_by_action, by_key, collisions)

    full_evidence = json.loads((root / "checked-evidence.json").read_text(encoding="utf-8"))
    key_to_spelling = rp.rv.build_key_to_spelling(full_evidence)
    untyped_pairs: list[tuple[str, str]] = [
        (str(a), str(b)) for a, b in full_evidence["accepted_cap_pairs"]
    ] + [
        (str(a), str(b)) for a, b in full_evidence["accepted_adj_pairs"]
    ]

    j107_requests = us._load_external_requests(j107_path)
    vocab_set: set[str] = set()
    for a, b in untyped_pairs:
        vocab_set.add(a)
        vocab_set.add(b)
    for r in j107_requests:
        vocab_set.add(r["source"])
        vocab_set.add(r["exemplar"])
    vocab_words = sorted(vocab_set, key=lambda w: nav.key(w))
    clean_enumerated_store = sr.enumerate_raw_store(ctx["goal_lookup_raw"], vocab_words, n_actions)

    # Canonical original forward links (83).
    orig_fwd_links: list[tuple[int, str, str]] = sorted(
        (int(act), str(src_k), nav.key(dst_sp))
        for (act, src_k), dst_sp in clean_enumerated_store.items()
        if int(act) in fwd_set
    )

    # Verify clean links vs J102.
    j102_ref = json.loads(j102_path.read_text(encoding="utf-8"))
    j102_links = {
        (int(entry["action"]), nav.key(entry["pair"][0]), nav.key(entry["pair"][1]))
        for entry in j102_ref["clean_links"]
    }
    clean_matches_j102 = set(orig_fwd_links) == j102_links and len(orig_fwd_links) == 83

    j150_ref = json.loads(j150_path.read_text(encoding="utf-8"))
    j150_selected_keys = set(j150_ref["worlds"].keys())
    j150_clean_live_fwd = (
        int(j150_ref["clean_audit"]["n_keys"]) // 2
        - int(j150_ref["clean_audit"]["n_vetoed_fwd_links"])
    )

    nearest_cache: dict[tuple[frozenset[str], frozenset[str]], dict[str, dict[str, Any]]] = {}

    # --- 1. Clean world ---
    clean_ctx_raw, clean_accepted_ids, clean_pool_audit, _cts = rp.rebuild_context_with_role_pools(
        ctx,
        clean_enumerated_store,
        forward_actions,
        local_means,
        centroids_static,
        by_key,
        collisions,
        key_to_spelling,
        o98.select_with_outer_rule,
    )
    _cj143, _cunion, clean_comb_v, _cud, _cbstats = uh.build_combined_vetoed_dest_keys(
        clean_enumerated_store,
        clean_accepted_ids,
        forward_actions,
        local_means,
        centroids_static,
        by_key,
        collisions,
        key_to_spelling,
        o98.select_with_outer_rule,
        nearest_cache=nearest_cache,
    )
    clean_q_table, clean_q_audit = fq.quarantine_tombstone_table(
        clean_ctx_raw["tombstone_table"],
        clean_enumerated_store,
        forward_actions,
        inverse_map,
        clean_comb_v,
    )
    clean_val = validate_tombstone_table(clean_q_table, clean_enumerated_store, inverse_map)

    clean_fwd_bits: list[str] = []
    clean_rev_bits: list[str] = []
    clean_goal_bits: list[str] = []
    for act, src_k, orig_dk in orig_fwd_links:
        inv_a = int(inverse_map[act])
        fwd_ok = clean_q_table.get((act, src_k)) == (clean_enumerated_store[(act, src_k)], False)
        rev_ok = clean_q_table.get((inv_a, orig_dk)) == (
            clean_enumerated_store[(inv_a, orig_dk)],
            False,
        )
        goal_ok = orig_dk not in clean_comb_v
        clean_fwd_bits.append("1" if fwd_ok else "0")
        clean_rev_bits.append("1" if rev_ok else "0")
        clean_goal_bits.append("1" if goal_ok else "0")

    clean_fwd_mask = "".join(clean_fwd_bits)
    clean_rev_mask = "".join(clean_rev_bits)
    clean_goal_mask = "".join(clean_goal_bits)
    clean_usable_fwd = clean_fwd_mask.count("1")
    clean_usable_rev = clean_rev_mask.count("1")

    # --- 2. Exhaustive 44x39 cross-action destination swaps ---
    pool_a, pool_b = rs._build_dest_pools(clean_enumerated_store, forward_actions, key_to_spelling)
    expected_n_worlds = len(pool_a) * len(pool_b)

    part_all = _empty_partition()
    part_sel = _empty_partition()
    part_rem = _empty_partition()
    world_records: list[dict[str, Any]] = []
    unrelated_change_examples: list[dict[str, Any]] = []
    altered_leak_examples: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()

    for ai, ea in enumerate(pool_a):
        for bi, eb in enumerate(pool_b):
            pair_key = (ea["dest_key"], eb["dest_key"])
            assert pair_key not in seen_pairs
            seen_pairs.add(pair_key)
            wstr = f"{ea['dest_key']}|{eb['dest_key']}"
            in_j150 = wstr in j150_selected_keys

            swapped_store = sr.relabel_raw_store(
                clean_enumerated_store, ea["spelling"], eb["spelling"]
            )
            rebuilt_ctx_raw, accepted_ids, pool_audit, _ts = rp.rebuild_context_with_role_pools(
                ctx,
                swapped_store,
                forward_actions,
                local_means,
                centroids_static,
                by_key,
                collisions,
                key_to_spelling,
                o98.select_with_outer_rule,
            )
            _j143_v, _union_v, comb_v, _u_det, _b_st = uh.build_combined_vetoed_dest_keys(
                swapped_store,
                accepted_ids,
                forward_actions,
                local_means,
                centroids_static,
                by_key,
                collisions,
                key_to_spelling,
                o98.select_with_outer_rule,
                nearest_cache=nearest_cache,
            )
            q_table, _q_audit = fq.quarantine_tombstone_table(
                rebuilt_ctx_raw["tombstone_table"],
                swapped_store,
                forward_actions,
                inverse_map,
                comb_v,
            )
            val = validate_tombstone_table(q_table, swapped_store, inverse_map)

            swapped_dests = {ea["dest_key"], eb["dest_key"]}
            swapped_hubs = {ea["hub_key"], eb["hub_key"]}

            w_stats = _empty_partition()
            w_stats["support_ok"] = val["exact_keys"]
            w_stats["asymmetric"] = val["asymmetric"]
            w_stats["invented"] = val["invented"]
            w_stats["scratch_only_excluded_ok"] = pool_audit["scratch_only_excluded_ok"]
            w_stats["reassigned_withheld_ok"] = pool_audit["reassigned_withheld_ok"]

            fwd_bits: list[str] = []
            rev_bits: list[str] = []
            goal_bits: list[str] = []

            for idx, (act, src_k, orig_dk) in enumerate(orig_fwd_links):
                inv_a = int(inverse_map[act])
                cur_dst = swapped_store[(act, src_k)]
                cur_dk = nav.key(cur_dst)
                fwd_ok = q_table.get((act, src_k)) == (cur_dst, False)
                rev_ok = q_table.get((inv_a, cur_dk)) == (swapped_store[(inv_a, cur_dk)], False)
                goal_ok = cur_dk not in comb_v

                fwd_bits.append("1" if fwd_ok else "0")
                rev_bits.append("1" if rev_ok else "0")
                goal_bits.append("1" if goal_ok else "0")

                if orig_dk in swapped_dests:
                    w_stats["n_altered_links"] += 1
                    if not fwd_ok:
                        w_stats["altered_fwd_withheld"] += 1
                    if not rev_ok:
                        w_stats["altered_rev_withheld"] += 1
                    if not goal_ok:
                        w_stats["altered_goal_vetoed"] += 1
                    if (fwd_ok or rev_ok or goal_ok) and len(altered_leak_examples) < 20:
                        altered_leak_examples.append({
                            "w": wstr,
                            "link": idx,
                            "fwd_ok": fwd_ok,
                            "rev_ok": rev_ok,
                            "goal_ok": goal_ok,
                        })

                if src_k not in swapped_hubs:
                    w_stats["n_unrelated_links"] += 1
                    cf = clean_fwd_mask[idx] == "1"
                    cr = clean_rev_mask[idx] == "1"
                    cg = clean_goal_mask[idx] == "1"
                    if fwd_ok != cf:
                        if fwd_ok:
                            w_stats["unrelated_fwd_gains"] += 1
                        else:
                            w_stats["unrelated_fwd_losses"] += 1
                        if len(unrelated_change_examples) < 20:
                            unrelated_change_examples.append({
                                "w": wstr,
                                "link": idx,
                                "kind": "fwd",
                                "clean": int(cf),
                                "cur": int(fwd_ok),
                            })
                    if rev_ok != cr:
                        if rev_ok:
                            w_stats["unrelated_rev_gains"] += 1
                        else:
                            w_stats["unrelated_rev_losses"] += 1
                        if len(unrelated_change_examples) < 20:
                            unrelated_change_examples.append({
                                "w": wstr,
                                "link": idx,
                                "kind": "rev",
                                "clean": int(cr),
                                "cur": int(rev_ok),
                            })
                    if goal_ok != cg:
                        if goal_ok:
                            w_stats["unrelated_goal_gains"] += 1
                        else:
                            w_stats["unrelated_goal_losses"] += 1
                        if len(unrelated_change_examples) < 20:
                            unrelated_change_examples.append({
                                "w": wstr,
                                "link": idx,
                                "kind": "goal",
                                "clean": int(cg),
                                "cur": int(goal_ok),
                            })

            _merge_partition(part_all, w_stats)
            _merge_partition(part_sel if in_j150 else part_rem, w_stats)

            world_records.append({
                "a": ai,
                "b": bi,
                "s": int(in_j150),
                "f": "".join(fwd_bits),
                "r": "".join(rev_bits),
                "g": "".join(goal_bits),
            })

    gates = {
        "exact_clean_and_1716_coverage": (
            clean_matches_j102
            and len(world_records) == expected_n_worlds == 1716
            and len(seen_pairs) == 1716
            and part_sel["n_worlds"] == 40
            and part_rem["n_worlds"] == 1676
        ),
        "clean_64_of_83_matches_j150": (
            clean_usable_fwd == 64
            and clean_usable_rev == 64
            and clean_usable_fwd == j150_clean_live_fwd
        ),
        "all_3432_altered_withheld_both_ways": (
            part_all["n_altered_links"] == 3432
            and part_all["altered_fwd_withheld"] == 3432
            and part_all["altered_rev_withheld"] == 3432
        ),
        "all_3432_altered_vetoed_as_goals": (
            part_all["n_altered_links"] == 3432
            and part_all["altered_goal_vetoed"] == 3432
        ),
        "exact_unrelated_factual_parity": (
            part_all["unrelated_fwd_gains"] == 0
            and part_all["unrelated_fwd_losses"] == 0
            and part_all["unrelated_rev_gains"] == 0
            and part_all["unrelated_rev_losses"] == 0
        ),
        "exact_unrelated_goal_parity": (
            part_all["unrelated_goal_gains"] == 0
            and part_all["unrelated_goal_losses"] == 0
        ),
        "no_asymmetric_or_invented_values": (
            clean_val["asymmetric"] == 0
            and clean_val["invented"] == 0
            and part_all["asymmetric"] == 0
            and part_all["invented"] == 0
        ),
        "support_unchanged_vs_raw": (
            clean_val["exact_keys"]
            and part_all["support_ok"]
            and part_all["scratch_only_excluded_ok"]
            and part_all["reassigned_withheld_ok"]
        ),
    }
    gates["pass"] = all(gates.values())

    return {
        "experiment": EXPERIMENT,
        "config": {
            "j91_seeds": [23, 25, 31],
            "shuffle_seed": rp.rv.SHUFFLE_SEED,
            "forward_actions": forward_actions,
            "pool_a_size": len(pool_a),
            "pool_b_size": len(pool_b),
            "n_worlds": len(world_records),
            "n_selected_j150": part_sel["n_worlds"],
            "n_remaining": part_rem["n_worlds"],
            "n_orig_links": len(orig_fwd_links),
        },
        "pool_a": [e["dest_key"] for e in pool_a],
        "pool_b": [e["dest_key"] for e in pool_b],
        "orig_fwd_links": [f"{a}:{h}->{d}" for a, h, d in orig_fwd_links],
        "clean": {
            "fwd_mask": clean_fwd_mask,
            "rev_mask": clean_rev_mask,
            "goal_mask": clean_goal_mask,
            "usable_fwd": clean_usable_fwd,
            "usable_rev": clean_usable_rev,
            "usable_goal": clean_goal_mask.count("1"),
            "validation": clean_val,
            "pool_audit": {
                "n_reassigned_hubs": clean_pool_audit["n_reassigned_hubs"],
                "n_accepted_fwd": clean_pool_audit["n_accepted_fwd"],
                "n_scratch_only": clean_pool_audit["n_scratch_only"],
                "reassigned_withheld_ok": clean_pool_audit["reassigned_withheld_ok"],
                "scratch_only_excluded_ok": clean_pool_audit["scratch_only_excluded_ok"],
            },
            "quarantine_support_unchanged": clean_q_audit["support_unchanged"],
        },
        "partitions": {
            "all": part_all,
            "selected_40": part_sel,
            "remaining_1676": part_rem,
        },
        "unrelated_change_examples": unrelated_change_examples,
        "altered_leak_examples": altered_leak_examples,
        "gates": gates,
        "worlds": world_records,
        "disclosures": [
            "Fixed pool and J91 seeds [23, 25, 31], shuffle seed 96.",
            "Post-compilation relabeling and build-time role-pool scratch + quarantine audit only.",
            "No live query execution, no live response or generalization claims.",
        ],
    }


def _render_md(data: dict[str, Any]) -> str:
    g = data["gates"]
    cfg = data["config"]
    c = data["clean"]
    lines = [
        f"# {data['experiment']}",
        "",
        f"PASS: **{g['pass']}**",
        "",
        "## Config",
        f"- J91 seeds: `{cfg['j91_seeds']}`, shuffle seed: `{cfg['shuffle_seed']}`",
        f"- Pools: `{cfg['pool_a_size']} x {cfg['pool_b_size']}` = `{cfg['n_worlds']}` distinct worlds",
        f"- Partition: selected J150=`{cfg['n_selected_j150']}`, remaining=`{cfg['n_remaining']}`",
        f"- Clean usable links: fwd=`{c['usable_fwd']}/{cfg['n_orig_links']}`, rev=`{c['usable_rev']}/{cfg['n_orig_links']}`, goal_allowed=`{c['usable_goal']}/{cfg['n_orig_links']}`",
        "",
        "## Partition Summary",
        "| Partition | Worlds | Altered | Alt Fwd WH | Alt Rev WH | Alt Goal Veto | Unrel Links | Unrel Fwd +/− | Unrel Rev +/− | Unrel Goal +/− | Asym | Inv |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | ---: | ---: |",
    ]
    for name in ("all", "selected_40", "remaining_1676"):
        p = data["partitions"][name]
        lines.append(
            f"| `{name}` | {p['n_worlds']} | {p['n_altered_links']} | "
            f"{p['altered_fwd_withheld']} | {p['altered_rev_withheld']} | {p['altered_goal_vetoed']} | "
            f"{p['n_unrelated_links']} | {p['unrelated_fwd_gains']}/{p['unrelated_fwd_losses']} | "
            f"{p['unrelated_rev_gains']}/{p['unrelated_rev_losses']} | "
            f"{p['unrelated_goal_gains']}/{p['unrelated_goal_losses']} | "
            f"{p['asymmetric']} | {p['invented']} |"
        )

    lines.extend(["", "## Gates"])
    for k, v in g.items():
        lines.append(f"- `{k}`: {v}")

    lines.extend(["", f"## Unrelated Change Examples ({len(data['unrelated_change_examples'])})"])
    if not data["unrelated_change_examples"]:
        lines.append("- None.")
    else:
        for ex in data["unrelated_change_examples"]:
            lines.append(f"- `{ex['w']}` link={ex['link']} kind={ex['kind']} {ex['clean']}->{ex['cur']}")

    lines.extend(["", f"## Altered Leak Examples ({len(data['altered_leak_examples'])})"])
    if not data["altered_leak_examples"]:
        lines.append("- None.")
    else:
        for ex in data["altered_leak_examples"]:
            lines.append(
                f"- `{ex['w']}` link={ex['link']} fwd={ex['fwd_ok']} rev={ex['rev_ok']} goal={ex['goal_ok']}"
            )

    lines.extend(["", "## Disclosures"])
    for d in data["disclosures"]:
        lines.append(f"- {d}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=EXPERIMENT)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--json-out", type=Path, default=DEFAULT_JSON_OUT)
    parser.add_argument("--md-out", type=Path, default=DEFAULT_MD_OUT)
    args = parser.parse_args()

    result = run_experiment(args.data_root)
    payload = json.dumps(result, separators=(",", ":"))
    size = len(payload.encode("utf-8"))
    if size >= JSON_SIZE_LIMIT:
        raise ValueError(f"JSON size {size} exceeds limit {JSON_SIZE_LIMIT}")

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(payload, encoding="utf-8")
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.write_text(_render_md(result), encoding="utf-8")

    pa = result["partitions"]["all"]
    print(
        f"{EXPERIMENT}: pass={result['gates']['pass']} "
        f"worlds={result['config']['n_worlds']} "
        f"clean={result['clean']['usable_fwd']}/{result['config']['n_orig_links']} "
        f"altered={pa['altered_fwd_withheld']}/{pa['altered_rev_withheld']}/{pa['altered_goal_vetoed']}/{pa['n_altered_links']} "
        f"unrel_chg={pa['unrelated_fwd_gains']+pa['unrelated_fwd_losses']+pa['unrelated_rev_gains']+pa['unrelated_rev_losses']+pa['unrelated_goal_gains']+pa['unrelated_goal_losses']} "
        f"bytes={size}"
    )


if __name__ == "__main__":
    main()

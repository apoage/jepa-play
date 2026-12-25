"""J144-role-sweep: Exhaustive cross-role substitution sweep of J143 build-time gate.

Replaces J138's first eligible partner with ALL unordered opposite-role destination
pairs (Cartesian product of the two destination pools ordered by action then nav.key,
including same-hub substitutions) in the compiled store.

Tests the J143 build-time gate (`build_vetoed_dest_keys`) itself after J140
reciprocal relabeling and actual J102 filter + J131 tombstone compilation.
Passing a redirected exemplar is a failure even if execution would abstain.

No user request execution, no training, CPU only, deterministic.

Usage:
  JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.role_sweep \
    --data-root .data
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from experiments import goal_role_veto as rv
from experiments import live_role_guard as lrg
from experiments import menu_demo as md
from experiments import outer_agreement as o98
from experiments import shared_rebuild as sr
from experiments import static_agreement as s97
from experiments import triangle_check as tc
from experiments import upstream_swap as us
from jepa_play import navigator as nav

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "J144-role-sweep"
DEFAULT_J102_PATH = REPO_ROOT / "notes" / "results" / "coherent-store.json"
DEFAULT_J107_PATH = REPO_ROOT / "notes" / "results" / "blind-goals.json"
DEFAULT_J138_PATH = REPO_ROOT / "notes" / "results" / "goal-swap.json"
DEFAULT_J140_PATH = REPO_ROOT / "notes" / "results" / "shared-rebuild.json"
DEFAULT_J142_PATH = REPO_ROOT / "notes" / "results" / "goal-role-veto.json"
DEFAULT_J143_PATH = REPO_ROOT / "notes" / "results" / "live-role-guard.json"
DEFAULT_JSON_OUT = REPO_ROOT / "notes" / "results" / "role-sweep.json"
DEFAULT_MD_OUT = REPO_ROOT / "notes" / "results" / "role-sweep.md"
JSON_SIZE_LIMIT = 800_000


def _build_dest_pools(
    raw_store: dict[tuple[int, str], str],
    forward_actions: list[int],
    key_to_spelling: dict[str, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return the two destination pools ordered by forward action then nav.key."""
    act_a, act_b = sorted(int(a) for a in forward_actions)
    pools: dict[int, list[dict[str, Any]]] = {act_a: [], act_b: []}
    for (act, src_k), dst_sp in raw_store.items():
        if int(act) in pools:
            dk = nav.key(dst_sp)
            pools[int(act)].append({
                "action": int(act),
                "hub_key": str(src_k),
                "dest_key": dk,
                "spelling": key_to_spelling.get(dk, str(dst_sp)),
                "edge_id": f"{int(act)}:{src_k}->{dk}",
            })
    for act in (act_a, act_b):
        pools[act].sort(key=lambda d: (d["action"], d["dest_key"]))
    return pools[act_a], pools[act_b]


def _summarize_directed(
    directed_items: list[dict[str, Any]],
) -> dict[str, Any]:
    """Summarize primary and control allow/veto counts over directed opportunities."""
    total = len(directed_items)
    out: dict[str, Any] = {"total": total}
    for ctrl, field in (
        ("primary", "allow_primary"),
        ("accepted_only", "allow_accepted_only"),
        ("reassigned_only", "allow_reassigned_only"),
        ("original", "allow_original"),
    ):
        allowed = sum(1 for item in directed_items if item[field])
        vetoed = total - allowed
        out[ctrl] = {"allowed": allowed, "vetoed": vetoed}
    return out


def _compact_dest_dec(
    dest_key: str,
    dec: dict[str, Any],
    edge_index: dict[str, int],
) -> dict[str, Any]:
    edge_id = dec["supporting_edge"]
    if edge_id is not None and edge_id not in edge_index:
        edge_index[edge_id] = len(edge_index)
    return {
        "dk": dest_key,
        "st": dec["status"],
        "ei": edge_index[edge_id] if edge_id is not None else -1,
        "ra": dec["reassigned_action"],
        "ap": int(dec["allow_primary"]),
        "aa": int(dec["allow_accepted_only"]),
        "ar": int(dec["allow_reassigned_only"]),
    }


def run_experiment(
    data_root: Path,
    *,
    j102_path: Path = DEFAULT_J102_PATH,
    j107_path: Path = DEFAULT_J107_PATH,
    j138_path: Path = DEFAULT_J138_PATH,
    j140_path: Path = DEFAULT_J140_PATH,
    j142_path: Path = DEFAULT_J142_PATH,
    j143_path: Path = DEFAULT_J143_PATH,
) -> dict[str, Any]:
    root = data_root.resolve()
    system, ctx = md.load_connected_context(root)
    inverse_map = ctx["inverse_map"]
    n_actions = int(ctx["n_actions"])
    h2l_a, h2l_b, l2h_a, l2h_b = tc.identify_hub_and_leaf_actions(
        ctx["action_candidates"], inverse_map
    )
    hub_actions = (int(h2l_a), int(h2l_b))
    forward_actions = sorted(hub_actions)
    leaf_inverses = (int(l2h_a), int(l2h_b))

    local_bags, _startup = l95_probe(system, h2l_a, h2l_b)
    local_bags_by_action = {int(h2l_a): local_bags[0], int(h2l_b): local_bags[1]}
    local_means = {
        int(h2l_a): _lcp_mean(local_bags[0]),
        int(h2l_b): _lcp_mean(local_bags[1]),
    }
    by_key, collisions = s97.load_static_name_vectors(root)
    centroids_static, _ = s97.build_local_centroids(local_bags_by_action, by_key, collisions)

    full_evidence = json.loads((root / "checked-evidence.json").read_text(encoding="utf-8"))
    key_to_spelling = rv.build_key_to_spelling(full_evidence)
    untyped_pairs: list[tuple[str, str]] = [
        (str(a), str(b)) for a, b in full_evidence["accepted_cap_pairs"]
    ] + [
        (str(a), str(b)) for a, b in full_evidence["accepted_adj_pairs"]
    ]

    requests = us._load_external_requests(j107_path)
    vocab_set: set[str] = set()
    for a, b in untyped_pairs:
        vocab_set.add(a)
        vocab_set.add(b)
    for r in requests:
        vocab_set.add(r["source"])
        vocab_set.add(r["exemplar"])
    vocab_words = sorted(vocab_set, key=lambda w: nav.key(w))
    clean_enumerated_store = sr.enumerate_raw_store(ctx["goal_lookup_raw"], vocab_words, n_actions)

    # Verify clean forward links match J102 clean_links (83 forward links).
    j102 = json.loads(j102_path.read_text(encoding="utf-8"))
    enumerated_fwd = {
        (int(act), src_k, nav.key(dst))
        for (act, src_k), dst in clean_enumerated_store.items()
        if int(act) in forward_actions
    }
    j102_links = {
        (int(entry["action"]), nav.key(entry["pair"][0]), nav.key(entry["pair"][1]))
        for entry in j102["clean_links"]
    }
    clean_matches_j102 = enumerated_fwd == j102_links and len(enumerated_fwd) == 83

    # Build clean context and J143 clean veto set.
    clean_ctx, clean_accepted_ids, _cfs, _cts = sr.rebuild_context(
        ctx, clean_enumerated_store, forward_actions, by_key, collisions
    )
    clean_vetoed_keys, clean_build_stats = lrg.build_vetoed_dest_keys(
        clean_enumerated_store,
        clean_accepted_ids,
        forward_actions,
        local_means,
        centroids_static,
        by_key,
        collisions,
        key_to_spelling,
        o98.select_with_outer_rule,
    )
    clean_raw_fwd_ids = sorted(us._forward_link_ids(clean_enumerated_store, forward_actions))
    # Verify clean J142 parity on all 83 active destinations.
    j142 = json.loads(j142_path.read_text(encoding="utf-8"))
    j142_clean_mask_by_dest: dict[str, int] = {}
    for rec in j142["records"]["clean"]:
        if rec["edge"] is not None:
            _a, _h, dk = rv.parse_fwd_id(rec["edge"])
            j142_clean_mask_by_dest[dk] = int(rec["ap"])

    clean_j142_dest_checked = 0
    clean_j142_dest_match = 0
    for dk in sorted({rv.parse_fwd_id(eid)[2] for eid in clean_raw_fwd_ids}):
        allow_clean = dk not in clean_vetoed_keys
        clean_j142_dest_checked += 1
        if dk in j142_clean_mask_by_dest:
            if int(allow_clean) == j142_clean_mask_by_dest[dk]:
                clean_j142_dest_match += 1
    clean_j142_parity_83 = clean_j142_dest_checked == 83 and clean_j142_dest_match == 83

    # Scorer-only J138 tested ordered target-partner pairs and J143 veto parity on 166 J140 requests.
    j138 = json.loads(j138_path.read_text(encoding="utf-8"))
    j138_partner_by_qid = {int(c["qid"]): str(c["partner"]) for c in j138["fault_cases"]}
    req_by_qid = {int(r["qid"]): r for r in requests}
    j138_ordered_pairs: set[tuple[str, str]] = set()
    for c in j138["fault_cases"]:
        j138_ordered_pairs.add((nav.key(str(c["exemplar"])), nav.key(str(c["partner"]))))

    j143 = json.loads(j143_path.read_text(encoding="utf-8"))
    j143_j140_veto_by_qid = {int(r["qid"]): bool(r["v"]) for r in j143["records"]["j140"]}

    # Build the two destination pools and Cartesian product (each unordered pair once).
    pool_a, pool_b = _build_dest_pools(clean_enumerated_store, forward_actions, key_to_spelling)
    expected_n_worlds = len(pool_a) * len(pool_b)

    edge_index: dict[str, int] = {}
    worlds: list[dict[str, Any]] = []
    directed_items: list[dict[str, Any]] = []
    escaping_examples: list[dict[str, Any]] = []
    world_veto_by_pair: dict[tuple[str, str], dict[str, bool]] = {}

    both_roles_changed_count = 0
    seen_pairs: set[tuple[str, str]] = set()
    status_counts: Counter[str] = Counter()

    for ea in pool_a:
        for eb in pool_b:
            pair_key = (ea["dest_key"], eb["dest_key"])
            assert pair_key not in seen_pairs
            seen_pairs.add(pair_key)

            same_hub = ea["hub_key"] == eb["hub_key"]
            swapped_store = sr.relabel_raw_store(
                clean_enumerated_store, ea["spelling"], eb["spelling"]
            )
            rebuilt_ctx, accepted_ids, _fs, _ts = sr.rebuild_context(
                ctx, swapped_store, forward_actions, by_key, collisions
            )
            # Actual J143 build-time gate call (no scorer, mask, label, gold, or swap metadata).
            vetoed_keys, _b_stats = lrg.build_vetoed_dest_keys(
                swapped_store,
                accepted_ids,
                forward_actions,
                local_means,
                centroids_static,
                by_key,
                collisions,
                key_to_spelling,
                o98.select_with_outer_rule,
            )

            # Scorer / diagnostics: reconstruct both destination decisions for controls & replay.
            swapped_raw_fwd_ids = sorted(us._forward_link_ids(swapped_store, forward_actions))
            swapped_accepted_set = set(accepted_ids)
            reassigned = rv.run_j98_on_raw_world(
                swapped_raw_fwd_ids,
                local_means,
                centroids_static,
                by_key,
                collisions,
                key_to_spelling,
                o98.select_with_outer_rule,
                shuffle_seed=rv.SHUFFLE_SEED,
            )
            dec_a = rv.decide_exemplar_veto(
                ea["spelling"], swapped_raw_fwd_ids, swapped_accepted_set, reassigned
            )
            dec_b = rv.decide_exemplar_veto(
                eb["spelling"], swapped_raw_fwd_ids, swapped_accepted_set, reassigned
            )

            # Verify live guard veto set matches decide_exemplar_veto primary decision.
            assert (ea["dest_key"] not in vetoed_keys) == bool(dec_a["allow_primary"])
            assert (eb["dest_key"] not in vetoed_keys) == bool(dec_b["allow_primary"])

            # Verify both swapped roles actually changed.
            role_a_changed = (
                dec_a["supporting_edge"] is not None
                and rv.parse_fwd_id(dec_a["supporting_edge"])[0] != ea["action"]
            )
            role_b_changed = (
                dec_b["supporting_edge"] is not None
                and rv.parse_fwd_id(dec_b["supporting_edge"])[0] != eb["action"]
            )
            both_changed = bool(role_a_changed and role_b_changed)
            if both_changed:
                both_roles_changed_count += 1

            status_counts[dec_a["status"]] += 1
            status_counts[dec_b["status"]] += 1

            world_veto_by_pair[pair_key] = {
                ea["dest_key"]: ea["dest_key"] in vetoed_keys,
                eb["dest_key"]: eb["dest_key"] in vetoed_keys,
            }

            d_a = _compact_dest_dec(ea["dest_key"], dec_a, edge_index)
            d_b = _compact_dest_dec(eb["dest_key"], dec_b, edge_index)

            worlds.append({
                "a": ea["dest_key"],
                "b": eb["dest_key"],
                "sh": int(same_hub),
                "bc": int(both_changed),
                "da": d_a,
                "db": d_b,
            })

            for target, partner, dec in (
                (ea["dest_key"], eb["dest_key"], dec_a),
                (eb["dest_key"], ea["dest_key"], dec_b),
            ):
                in_j138 = (target, partner) in j138_ordered_pairs
                item = {
                    "target": target,
                    "partner": partner,
                    "same_hub": same_hub,
                    "in_j138": in_j138,
                    "allow_primary": bool(dec["allow_primary"]),
                    "allow_accepted_only": bool(dec["allow_accepted_only"]),
                    "allow_reassigned_only": bool(dec["allow_reassigned_only"]),
                    "allow_original": True,
                }
                directed_items.append(item)
                if dec["allow_primary"]:
                    escaping_examples.append({
                        "target": target,
                        "partner": partner,
                        "same_hub": same_hub,
                        "in_j138": in_j138,
                        "supporting_edge": dec["supporting_edge"],
                        "reassigned_action": dec["reassigned_action"],
                        "status": dec["status"],
                    })

    # Verify J143 veto parity on all 166 J140 requests.
    j140_parity_ok = 0
    for qid in sorted(j138_partner_by_qid):
        r = req_by_qid[qid]
        ex_k = nav.key(r["exemplar"])
        pt_k = nav.key(j138_partner_by_qid[qid])
        pair_k = (ex_k, pt_k) if (ex_k, pt_k) in world_veto_by_pair else (pt_k, ex_k)
        if pair_k in world_veto_by_pair and ex_k in world_veto_by_pair[pair_k]:
            vetoed = world_veto_by_pair[pair_k][ex_k]
            if vetoed == j143_j140_veto_by_qid[qid]:
                j140_parity_ok += 1

    # Grouped summaries over directed opportunities.
    same_hub_items = [x for x in directed_items if x["same_hub"]]
    diff_hub_items = [x for x in directed_items if not x["same_hub"]]
    j138_items = [x for x in directed_items if x["in_j138"]]
    new_items = [x for x in directed_items if not x["in_j138"]]

    summaries = {
        "all": _summarize_directed(directed_items),
        "same_hub": _summarize_directed(same_hub_items),
        "diff_hub": _summarize_directed(diff_hub_items),
        "j138_tested": _summarize_directed(j138_items),
        "new_directed": _summarize_directed(new_items),
    }

    unique_same_hub = sum(1 for w in worlds if w["sh"])
    unique_diff_hub = len(worlds) - unique_same_hub

    gates = {
        "complete_product_coverage": len(worlds) == expected_n_worlds and len(directed_items) == 2 * expected_n_worlds,
        "both_roles_changed_all_worlds": both_roles_changed_count == len(worlds),
        "zero_redirected_allowed": summaries["all"]["primary"]["allowed"] == 0,
        "clean_j102_parity_83": clean_matches_j102,
        "clean_j142_parity_83": clean_j142_parity_83,
        "j143_j140_veto_parity_166": j140_parity_ok == 166,
    }
    gates["pass"] = all(gates.values())

    fwd_ids = [None] * len(edge_index)
    for eid, idx in edge_index.items():
        fwd_ids[idx] = eid

    return {
        "experiment": EXPERIMENT,
        "config": {
            "j91_seeds": [23, 25, 31],
            "shuffle_seed": rv.SHUFFLE_SEED,
            "hub_actions": list(hub_actions),
            "leaf_inverses": list(leaf_inverses),
            "pool_a_action": forward_actions[0],
            "pool_b_action": forward_actions[1],
            "pool_a_size": len(pool_a),
            "pool_b_size": len(pool_b),
            "n_unique_worlds": len(worlds),
            "n_unique_same_hub": unique_same_hub,
            "n_unique_diff_hub": unique_diff_hub,
            "n_directed_opportunities": len(directed_items),
            "n_j138_tested_directed": len(j138_items),
            "n_new_directed": len(new_items),
        },
        "clean_checks": {
            "n_fwd_links": len(enumerated_fwd),
            "matches_j102": clean_matches_j102,
            "vetoed_keys": sorted(clean_vetoed_keys),
            "n_vetoed_dest_keys": clean_build_stats["n_vetoed_dest_keys"],
            "n_dest_keys": clean_build_stats["n_dest_keys"],
            "j142_dest_checked": clean_j142_dest_checked,
            "j142_dest_match": clean_j142_dest_match,
            "j143_j140_veto_parity": j140_parity_ok,
        },
        "pool_a": [e["dest_key"] for e in pool_a],
        "pool_b": [e["dest_key"] for e in pool_b],
        "summaries": summaries,
        "status_counts": dict(sorted(status_counts.items())),
        "escaping_examples": escaping_examples,
        "gates": gates,
        "fwd_ids": fwd_ids,
        "worlds": worlds,
        "limitations": [
            "Fixed destination pool from J91 frozen seeds 23/25/31, shuffle 96.",
            "Post-anonymous-compilation relabeling only (no upstream re-induction).",
            "No user request execution or claims of actual wrong answers.",
            "No generalization claims beyond this compiled store.",
        ],
    }


def l95_probe(system: Any, h2l_a: int, h2l_b: int) -> tuple[Any, Any]:
    from experiments import lexical_alignment as l95
    return l95.probe_local_hub_bags(system.local_familiar, h2l_a, h2l_b)


def _lcp_mean(bag: Any) -> float:
    from experiments import lexical_alignment as l95
    return l95.normalized_lcp_score(bag)


def render_markdown(report: dict[str, Any]) -> str:
    cfg = report["config"]
    cc = report["clean_checks"]
    g = report["gates"]
    lines = [
        "# J144 Role Sweep",
        "",
        f"PASS: **{g['pass']}**",
        "",
        "## Config",
        f"- J91 frozen seeds: `{cfg['j91_seeds']}`, shuffle seed: `{cfg['shuffle_seed']}`",
        f"- Pools: action {cfg['pool_a_action']} ({cfg['pool_a_size']}) x action {cfg['pool_b_action']} ({cfg['pool_b_size']})",
        f"- Unique worlds: `{cfg['n_unique_worlds']}` (same hub: `{cfg['n_unique_same_hub']}`, different hub: `{cfg['n_unique_diff_hub']}`)",
        f"- Directed opportunities: `{cfg['n_directed_opportunities']}` (J138 tested: `{cfg['n_j138_tested_directed']}`, new: `{cfg['n_new_directed']}`)",
        "",
        "## Clean & Parity Checks",
        f"- Clean forward links: `{cc['n_fwd_links']}`, matches J102: `{cc['matches_j102']}`",
        f"- Clean J143 vetoed dest keys: `{cc['n_vetoed_dest_keys']}/{cc['n_dest_keys']}`",
        f"- Clean J142 parity: `{cc['j142_dest_match']}/{cc['j142_dest_checked']}`",
        f"- J143 veto parity on J140 requests: `{cc['j143_j140_veto_parity']}/166`",
        "",
        "## Summary (Directed Opportunities: Allowed / Vetoed)",
        "",
        "| Slice | Total | Primary | Accepted-Only | Reassigned-Only | Original |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for sl in ("all", "same_hub", "diff_hub", "j138_tested", "new_directed"):
        s = report["summaries"][sl]
        lines.append(
            f"| `{sl}` | {s['total']} | "
            f"{s['primary']['allowed']}/{s['primary']['vetoed']} | "
            f"{s['accepted_only']['allowed']}/{s['accepted_only']['vetoed']} | "
            f"{s['reassigned_only']['allowed']}/{s['reassigned_only']['vetoed']} | "
            f"{s['original']['allowed']}/{s['original']['vetoed']} |"
        )

    lines.extend([
        "",
        f"## Escaping Examples ({len(report['escaping_examples'])})",
    ])
    if not report["escaping_examples"]:
        lines.append("- None.")
    else:
        for ex in report["escaping_examples"][:20]:
            lines.append(f"- `{ex['target']}` <-> `{ex['partner']}` (same_hub={ex['same_hub']}, in_j138={ex['in_j138']}, edge=`{ex['supporting_edge']}`, ra={ex['reassigned_action']})")

    lines.extend(["", "## Gates"])
    for k, v in g.items():
        lines.append(f"- `{k}`: {v}")
    lines.extend(["", "## Limitations"])
    for lim in report["limitations"]:
        lines.append(f"- {lim}")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_JSON_OUT)
    parser.add_argument("--out-md", type=Path, default=DEFAULT_MD_OUT)
    args = parser.parse_args(argv)

    report = run_experiment(args.data_root)
    json_text = json.dumps(report, separators=(",", ":"), sort_keys=False)
    size_bytes = len(json_text.encode("utf-8"))
    if size_bytes >= JSON_SIZE_LIMIT:
        raise ValueError(f"role-sweep.json exceeds {JSON_SIZE_LIMIT} bytes: {size_bytes}")

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json_text + "\n", encoding="utf-8")
    args.out_md.write_text(render_markdown(report), encoding="utf-8")

    s = report["summaries"]["all"]
    print(
        f"J144 PASS={report['gates']['pass']} "
        f"worlds={report['config']['n_unique_worlds']} "
        f"directed={s['total']} "
        f"primary_allowed={s['primary']['allowed']} "
        f"bytes={size_bytes}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

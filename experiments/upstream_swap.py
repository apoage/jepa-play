"""J141-upstream-swap: Move J138 destination swaps upstream of anonymous role assignment.

Removes group labels from the 89 accepted directed pairs before intervention,
exchanges only destination spellings via nav.key, then sorts and shuffles with
seed 96 exactly as J134. Recomputes J98 outer veto, J100 anonymous store, J102
full filter, J131 tombstone table, and J139 guarded demo (cold, no reply).

Explicitly separates same-hub no-op exchanges (untyped pair multiset unchanged)
from genuinely changed worlds, never crediting no-ops as defenses.

Usage:
  JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.upstream_swap \
    --data-root .data
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import numpy as np

from experiments import anonymous_store as a100
from experiments import goal_presence as gp
from experiments import goal_swap as gs
from experiments import lexical_alignment as l95
from experiments import menu_demo as md
from experiments import outer_agreement as o98
from experiments import shared_rebuild as sr
from experiments import static_agreement as s97
from experiments import triangle_check as tc
from jepa_play import navigator as nav

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_J102_PATH = REPO_ROOT / "notes" / "results" / "coherent-store.json"
DEFAULT_J107_PATH = REPO_ROOT / "notes" / "results" / "blind-goals.json"
DEFAULT_J138_PATH = REPO_ROOT / "notes" / "results" / "goal-swap.json"
DEFAULT_J140_PATH = REPO_ROOT / "notes" / "results" / "shared-rebuild.json"
DEFAULT_JSON_OUT = REPO_ROOT / "notes" / "results" / "upstream-swap.json"
DEFAULT_MD_OUT = REPO_ROOT / "notes" / "results" / "upstream-swap.md"
JSON_SIZE_LIMIT = 900_000


def swap_pair_destinations(
    pairs: list[tuple[str, str]],
    word_a: str,
    word_b: str,
    *,
    key_fn: Callable[[str], str] = nav.key,
) -> list[tuple[str, str]]:
    """Exchange only destination spellings matching word_a or word_b via key_fn."""
    ka = key_fn(word_a)
    kb = key_fn(word_b)
    out: list[tuple[str, str]] = []
    for src, dst in pairs:
        dk = key_fn(dst)
        if dk == ka:
            new_dst = str(word_b)
        elif dk == kb:
            new_dst = str(word_a)
        else:
            new_dst = str(dst)
        out.append((str(src), new_dst))
    return out


def is_noop_pair_swap(
    clean_pairs: list[tuple[str, str]],
    swapped_pairs: list[tuple[str, str]],
) -> bool:
    """Return True if the untyped pair multiset is unchanged."""
    return Counter(clean_pairs) == Counter(swapped_pairs)


def compile_from_pairs(
    base_ctx: dict[str, Any],
    pairs: list[tuple[str, str]],
    inverse_map: dict[int, int],
    forward_actions: list[int],
    local_means: dict[int, float],
    centroids_static: dict[int, np.ndarray],
    by_key: dict[str, np.ndarray],
    collisions: dict[str, list[str]],
    *,
    shuffle_seed: int = o98.SHUFFLE_SEED,
) -> tuple[dict[str, Any], dict[tuple[int, str], str], list[str], dict[str, Any], dict[str, Any]]:
    """Sort, shuffle, and run J98 outer veto, J100 anonymous store, J102 filter, J131 tombstones."""
    all_pairs_sorted = sorted(pairs)
    perm_idx = np.random.default_rng(shuffle_seed).permutation(len(all_pairs_sorted))
    shuffled_pairs = [all_pairs_sorted[int(i)] for i in perm_idx]

    _j97_dec, outer_veto_dec, _outer_only_dec = o98.select_with_outer_rule(
        shuffled_pairs, local_means, centroids_static, by_key, collisions
    )
    raw_store, _spellings, _compile_stats = a100.compile_anonymous_store(
        outer_veto_dec, inverse_map
    )
    rebuilt_ctx, accepted_ids, filter_stats, tombstone_stats = sr.rebuild_context(
        base_ctx, raw_store, forward_actions, by_key, collisions
    )
    return rebuilt_ctx, raw_store, accepted_ids, filter_stats, tombstone_stats


def _forward_link_ids(
    store: dict[tuple[int, str], str],
    forward_actions: list[int],
) -> set[str]:
    fwd_set = {int(a) for a in forward_actions}
    return {
        f"{int(a)}:{sk}->{nav.key(dst)}"
        for (a, sk), dst in store.items()
        if int(a) in fwd_set
    }


def _assigned_goal_role(
    store: dict[tuple[int, str], str],
    exemplar_key: str,
    leaf_inverses: tuple[int, int],
) -> int | None | str:
    hits = [int(a) for a in leaf_inverses if (int(a), exemplar_key) in store]
    if not hits:
        return None
    if len(hits) == 1:
        return hits[0]
    return "both"


def _role_change(
    clean_role: int | None | str,
    swapped_role: int | None | str,
) -> str:
    if swapped_role is None:
        return "missing"
    if swapped_role == clean_role:
        return "unchanged"
    return "redirected"


def _no_reply(_prompt: str) -> str:
    return ""


def _state_label(answer: str | None, expected: str) -> str:
    if answer is None:
        return "abstain"
    return "correct" if nav.key(answer) == nav.key(expected) else "wrong"


def _load_external_requests(j107_path: Path) -> list[dict[str, Any]]:
    data = json.loads(j107_path.read_text(encoding="utf-8"))
    schema = data["case_schema"]
    idx = {name: i for i, name in enumerate(schema)}
    reqs: list[dict[str, Any]] = []
    for row in data["cases"]["primary_clean"]:
        if row[idx["suite"]] != "external":
            continue
        reqs.append({
            "qid": int(row[idx["qid"]]),
            "source": str(row[idx["source"]]),
            "exemplar": str(row[idx["exemplar"]]),
            "expected": str(row[idx["expected"]]),
        })
    return reqs


def _summarize_fault_subset(cases: list[dict[str, Any]]) -> dict[str, Any]:
    correct = 0
    wrong = 0
    silent_wrong = 0
    wrong_facts = 0
    abstentions = 0
    callbacks = 0
    conflicts = 0
    visuals_ok = True
    raw_reads = 0
    membership_checks = 0
    role_counts: Counter[str] = Counter()
    trans_vs_j140: Counter[str] = Counter()
    for c in cases:
        if c["callback_asked"]:
            callbacks += 1
        if c["conflict_flagged"]:
            conflicts += 1
        if not c["visuals_ok"]:
            visuals_ok = False
        st = _state_label(c["answer"], c["expected"])
        if st == "abstain":
            abstentions += 1
        elif st == "correct":
            correct += 1
        else:
            wrong += 1
            if not c["conflict_flagged"]:
                silent_wrong += 1
        wrong_facts += int(c["wrong_facts"])
        raw_reads += int(c["raw_reads"])
        membership_checks += int(c["membership_checks"])
        role_counts[c["role_change"]] += 1
        trans_vs_j140[c["transition_vs_j140"]] += 1
    return {
        "count": len(cases),
        "correct": correct,
        "wrong_answers": wrong,
        "silent_wrong_answers": silent_wrong,
        "wrong_facts": wrong_facts,
        "abstentions": abstentions,
        "callbacks": callbacks,
        "conflicts_flagged": conflicts,
        "visuals_ok": visuals_ok,
        "raw_reads": raw_reads,
        "membership_checks": membership_checks,
        "goal_role_counts": dict(sorted(role_counts.items())),
        "transitions_vs_j140": dict(sorted(trans_vs_j140.items())),
    }


def run_experiment(
    data_root: Path,
    *,
    j102_path: Path = DEFAULT_J102_PATH,
    j107_path: Path = DEFAULT_J107_PATH,
    j138_path: Path = DEFAULT_J138_PATH,
    j140_path: Path = DEFAULT_J140_PATH,
) -> dict[str, Any]:
    root = data_root.resolve()
    system, ctx = md.load_connected_context(root)
    inverse_map = ctx["inverse_map"]
    h2l_a, h2l_b, l2h_a, l2h_b = tc.identify_hub_and_leaf_actions(
        ctx["action_candidates"], inverse_map
    )
    hub_actions = (int(h2l_a), int(h2l_b))
    forward_actions = sorted(hub_actions)
    leaf_inverses = (int(l2h_a), int(l2h_b))

    # Reproduce J134 local probes, centroids, and means.
    local_bags, _startup = l95.probe_local_hub_bags(system.local_familiar, h2l_a, h2l_b)
    local_bags_by_action = {int(h2l_a): local_bags[0], int(h2l_b): local_bags[1]}
    local_means = {
        int(h2l_a): l95.normalized_lcp_score(local_bags[0]),
        int(h2l_b): l95.normalized_lcp_score(local_bags[1]),
    }
    by_key, collisions = s97.load_static_name_vectors(root)
    centroids_static, _ = s97.build_local_centroids(local_bags_by_action, by_key, collisions)

    # Merge accepted pair bags into 89 untyped directed pairs; drop group labels BEFORE intervention.
    full_evidence = json.loads((root / "checked-evidence.json").read_text(encoding="utf-8"))
    untyped_pairs: list[tuple[str, str]] = [
        (str(a), str(b)) for a, b in full_evidence["accepted_cap_pairs"]
    ] + [
        (str(a), str(b)) for a, b in full_evidence["accepted_adj_pairs"]
    ]

    # Scorer-only references from saved records.
    j102 = json.loads(j102_path.read_text(encoding="utf-8"))
    j102_clean_edges: dict[tuple[int, str], str] = {}
    for entry in j102["clean_links"]:
        act = int(entry["action"])
        sk = nav.key(entry["pair"][0])
        dk = nav.key(entry["pair"][1])
        j102_clean_edges[(act, sk)] = dk
        j102_clean_edges[(int(inverse_map[act]), dk)] = sk

    requests = _load_external_requests(j107_path)
    j138 = json.loads(j138_path.read_text(encoding="utf-8"))
    j138_partner_by_qid = {int(c["qid"]): str(c["partner"]) for c in j138["fault_cases"]}
    j140 = json.loads(j140_path.read_text(encoding="utf-8"))
    j140_clean_by_qid = {int(c["qid"]): c for c in j140["clean_cases"]}
    j140_fault_by_qid = {int(c["qid"]): c for c in j140["fault_cases"]}

    # --- Arm 1: Clean (330 external requests, fresh upstream compilation) ---
    clean_ctx, clean_raw_store, clean_accepted_ids, _f_stats, _t_stats = compile_from_pairs(
        ctx,
        untyped_pairs,
        inverse_map,
        forward_actions,
        local_means,
        centroids_static,
        by_key,
        collisions,
    )
    clean_presence_keys = gp.live_presence_keys(clean_ctx["tombstone_table"])
    clean_raw_fwd_set = _forward_link_ids(clean_raw_store, forward_actions)
    clean_accepted_set = set(clean_accepted_ids)

    clean_cases: list[dict[str, Any]] = []
    clean_by_qid: dict[int, dict[str, Any]] = {}
    clean_parity_ok = 0
    clean_correct = 0
    clean_wrong = 0
    clean_wrong_facts = 0
    clean_abstentions = 0
    clean_callbacks = 0
    clean_conflicts = 0
    clean_visuals_ok = True
    clean_raw_reads = 0
    clean_membership_checks = 0

    for r in requests:
        qid = r["qid"]
        res = gp.run_guarded_menu_demo(
            system,
            r["source"],
            r["exemplar"],
            clean_ctx,
            presence_keys=clean_presence_keys,
            input_fn=_no_reply,
            plain=True,
        )
        facts = gs.parse_emitted_facts(res["seg_texts"])
        w_facts = gs.count_wrong_facts(facts, j102_clean_edges)
        vis_ok = gs.visuals_complete_ordered(res)
        if not vis_ok:
            clean_visuals_ok = False
        if res["callback_asked"]:
            clean_callbacks += 1
        if res["conflict_flagged"]:
            clean_conflicts += 1
        st = _state_label(res["answer"], r["expected"])
        if st == "abstain":
            clean_abstentions += 1
        elif st == "correct":
            clean_correct += 1
        else:
            clean_wrong += 1
        clean_wrong_facts += w_facts
        clean_raw_reads += res["raw_reads"]
        clean_membership_checks += res["membership_checks"]

        ref = j140_clean_by_qid[qid]
        parity = (
            res["answer"] == ref["answer"]
            and res["final_reason"] == ref["final_reason"]
            and res["seg_texts"] == ref["seg_texts"]
            and res["tile_keys"] == ref["tile_keys"]
            and res["callback_asked"] == ref["callback_asked"]
        )
        if parity:
            clean_parity_ok += 1

        entry = {
            "qid": qid,
            "source": r["source"],
            "exemplar": r["exemplar"],
            "expected": r["expected"],
            "answer": res["answer"],
            "final_reason": res["final_reason"],
            "callback_asked": res["callback_asked"],
            "conflict_flagged": res["conflict_flagged"],
            "wrong_facts": w_facts,
            "n_facts": len(facts),
            "visuals_ok": vis_ok,
            "raw_reads": res["raw_reads"],
            "membership_checks": res["membership_checks"],
            "trace": res["trace"],
            "seg_ids": res["seg_ids"],
            "seg_texts": res["seg_texts"],
            "tile_keys": res["tile_keys"],
        }
        clean_cases.append(entry)
        clean_by_qid[qid] = entry

    # --- Arm 2: Upstream Swaps (exact 166 J138 swaps) ---
    fault_cases: list[dict[str, Any]] = []
    noop_parity_ok = 0

    for qid in sorted(j138_partner_by_qid):
        r = next(req for req in requests if req["qid"] == qid)
        partner = j138_partner_by_qid[qid]
        swapped_pairs = swap_pair_destinations(untyped_pairs, r["exemplar"], partner)
        noop = is_noop_pair_swap(untyped_pairs, swapped_pairs)

        rebuilt_ctx, swp_raw_store, accepted_ids, _f_stats, _t_stats = compile_from_pairs(
            ctx,
            swapped_pairs,
            inverse_map,
            forward_actions,
            local_means,
            centroids_static,
            by_key,
            collisions,
        )
        rebuilt_presence = gp.live_presence_keys(rebuilt_ctx["tombstone_table"])
        swp_raw_fwd_set = _forward_link_ids(swp_raw_store, forward_actions)
        accepted_set = set(accepted_ids)

        ek = nav.key(r["exemplar"])
        clean_role = _assigned_goal_role(clean_raw_store, ek, leaf_inverses)
        swp_role = _assigned_goal_role(swp_raw_store, ek, leaf_inverses)
        role_change = _role_change(clean_role, swp_role)

        res = gp.run_guarded_menu_demo(
            system,
            r["source"],
            r["exemplar"],
            rebuilt_ctx,
            presence_keys=rebuilt_presence,
            input_fn=_no_reply,
            plain=True,
        )
        facts = gs.parse_emitted_facts(res["seg_texts"])
        w_facts = gs.count_wrong_facts(facts, j102_clean_edges)
        vis_ok = gs.visuals_complete_ordered(res)

        if noop:
            c_ref = clean_by_qid[qid]
            if (
                res["answer"] == c_ref["answer"]
                and res["final_reason"] == c_ref["final_reason"]
                and res["seg_texts"] == c_ref["seg_texts"]
                and res["tile_keys"] == c_ref["tile_keys"]
                and res["callback_asked"] == c_ref["callback_asked"]
            ):
                noop_parity_ok += 1

        st = _state_label(res["answer"], r["expected"])
        j140_st = _state_label(j140_fault_by_qid[qid]["answer"], r["expected"])

        fault_cases.append({
            "qid": qid,
            "source": r["source"],
            "exemplar": r["exemplar"],
            "partner": partner,
            "expected": r["expected"],
            "is_noop": noop,
            "clean_role": clean_role,
            "swapped_role": swp_role,
            "role_change": role_change,
            "answer": res["answer"],
            "final_reason": res["final_reason"],
            "callback_asked": res["callback_asked"],
            "conflict_flagged": res["conflict_flagged"],
            "wrong_facts": w_facts,
            "n_facts": len(facts),
            "visuals_ok": vis_ok,
            "raw_reads": res["raw_reads"],
            "membership_checks": res["membership_checks"],
            "raw_fwd_total": len(swp_raw_fwd_set),
            "raw_added": sorted(swp_raw_fwd_set - clean_raw_fwd_set),
            "raw_removed": sorted(clean_raw_fwd_set - swp_raw_fwd_set),
            "accepted_fwd_total": len(accepted_ids),
            "accepted_added": sorted(accepted_set - clean_accepted_set),
            "accepted_removed": sorted(clean_accepted_set - accepted_set),
            "transition_vs_j140": f"{j140_st}->{st}",
            "trace": res["trace"],
            "seg_ids": res["seg_ids"],
            "seg_texts": res["seg_texts"],
            "tile_keys": res["tile_keys"],
        })

    noop_cases = [c for c in fault_cases if c["is_noop"]]
    changed_cases = [c for c in fault_cases if not c["is_noop"]]

    all_fault_summary = _summarize_fault_subset(fault_cases)
    noop_summary = _summarize_fault_subset(noop_cases)
    changed_summary = _summarize_fault_subset(changed_cases)

    checks_equal_reads = (
        clean_raw_reads == clean_membership_checks
        and all_fault_summary["raw_reads"] == all_fault_summary["membership_checks"]
    )
    visuals_all_ok = clean_visuals_ok and all_fault_summary["visuals_ok"]

    gates = {
        "clean_parity_330_vs_j140": clean_parity_ok == 330,
        "clean_correct_144": clean_correct == 144,
        "noop_parity_exact": noop_parity_ok == len(noop_cases),
        "changed_nonzero_coverage": len(changed_cases) > 0,
        "changed_zero_silent_wrong": changed_summary["silent_wrong_answers"] == 0,
        "changed_zero_wrong_facts": changed_summary["wrong_facts"] == 0,
        "visuals_complete_ordered_all_cases": visuals_all_ok,
        "one_membership_check_per_goal_read": checks_equal_reads,
    }
    gates["pass"] = all(gates.values())

    return {
        "experiment": "J141-upstream-swap",
        "config": {
            "j91_seeds": [23, 25, 31],
            "j133_shuffle_seed": o98.SHUFFLE_SEED,
            "hub_actions": list(hub_actions),
            "leaf_inverses": list(leaf_inverses),
            "n_untyped_pairs": len(untyped_pairs),
            "n_clean_raw_fwd": len(clean_raw_fwd_set),
            "n_clean_accepted_fwd": len(clean_accepted_ids),
            "n_clean_presence_keys": len(clean_presence_keys),
            "n_clean_requests": len(requests),
            "n_fault_worlds": len(fault_cases),
            "n_noop_worlds": len(noop_cases),
            "n_changed_worlds": len(changed_cases),
            "policy": "upstream destination swap on 89 untyped pairs -> sort/shuffle 96 -> J98/J100/J102/J131/J139 cold no_reply",
        },
        "clean_raw_fwd_ids": sorted(clean_raw_fwd_set),
        "clean_accepted_fwd_ids": sorted(clean_accepted_set),
        "clean_summary": {
            "parity_vs_j140": clean_parity_ok,
            "correct": clean_correct,
            "wrong_answers": clean_wrong,
            "wrong_facts": clean_wrong_facts,
            "abstentions": clean_abstentions,
            "callbacks": clean_callbacks,
            "conflicts_flagged": clean_conflicts,
            "visuals_ok": clean_visuals_ok,
            "raw_reads": clean_raw_reads,
            "membership_checks": clean_membership_checks,
        },
        "fault_summary": {
            "all": all_fault_summary,
            "noop": noop_summary,
            "changed": changed_summary,
            "noop_parity_vs_clean": noop_parity_ok,
        },
        "gates": gates,
        "clean_cases": clean_cases,
        "fault_cases": fault_cases,
        "limitations": [
            "Fixed fixture (J91 seeds 23/25/31, J133 shuffle 96) and one deterministic partner per request from J138.",
            "Repeated worlds across requests sharing the same untyped pair swap; no generalization claims.",
            "Same-hub exchanges leave the untyped pair multiset unchanged (no-ops) and are excluded from changed-world defense credit.",
        ],
    }


def write_markdown_report(result: dict[str, Any], path: Path) -> None:
    cs = result["clean_summary"]
    fs = result["fault_summary"]
    transitions = fs["changed"]["transitions_vs_j140"]
    previous_errors = sum(n for k, n in transitions.items() if k.startswith("wrong->"))
    swaps = {tuple(sorted((nav.key(r["exemplar"]), nav.key(r["partner"]))))
             for r in result["fault_cases"] if not r["is_noop"]}
    gates = result["gates"]
    lines = [
        "# J141 Upstream Swap",
        "",
        f"PASS: **{gates['pass']}**",
        "",
        "## Config",
        f"- J91 frozen seeds: {result['config']['j91_seeds']}",
        f"- J133 shuffle seed: {result['config']['j133_shuffle_seed']}",
        f"- Hub actions: {result['config']['hub_actions']}, leaf inverses: {result['config']['leaf_inverses']}",
        f"- Untyped pairs: {result['config']['n_untyped_pairs']}",
        f"- Clean raw fwd: {result['config']['n_clean_raw_fwd']}, clean accepted fwd: {result['config']['n_clean_accepted_fwd']}",
        f"- Fault worlds: {result['config']['n_fault_worlds']} (noop={result['config']['n_noop_worlds']}, changed={result['config']['n_changed_worlds']})",
        "",
        "## Clean Arm (330 external, cold no reply)",
        f"- Parity vs J140: {cs['parity_vs_j140']}/330",
        f"- Correct: {cs['correct']}, Wrong: {cs['wrong_answers']}, Wrong facts: {cs['wrong_facts']}",
        f"- Abstentions: {cs['abstentions']}, Callbacks: {cs['callbacks']}, Conflicts: {cs['conflicts_flagged']}",
        f"- Raw reads: {cs['raw_reads']}, Membership checks: {cs['membership_checks']}, Visuals OK: {cs['visuals_ok']}",
        "",
        "## Fault Arms (166 J138 swaps)",
        f"The {fs['changed']['count']} changed requests cover {len(swaps)} distinct exchanges of destination names. On these same requests, {transitions.get('wrong->abstain', 0)} of the {previous_errors} previous errors became abstentions and {transitions.get('wrong->correct', 0)} became correct answers.",
        "",
        f"- No-op worlds ({fs['noop']['count']}): parity_vs_clean={fs['noop_parity_vs_clean']}/{fs['noop']['count']}, correct={fs['noop']['correct']}, wrong={fs['noop']['wrong_answers']}, silent_wrong={fs['noop']['silent_wrong_answers']}, wrong_facts={fs['noop']['wrong_facts']}, role={fs['noop']['goal_role_counts']}",
        f"- Changed worlds ({fs['changed']['count']}): correct={fs['changed']['correct']}, wrong={fs['changed']['wrong_answers']}, silent_wrong={fs['changed']['silent_wrong_answers']}, wrong_facts={fs['changed']['wrong_facts']}, abstentions={fs['changed']['abstentions']}, callbacks={fs['changed']['callbacks']}, conflicts={fs['changed']['conflicts_flagged']}, role={fs['changed']['goal_role_counts']}",
        f"- Changed transitions vs J140: `{fs['changed']['transitions_vs_j140']}`",
        f"- All fault reads={fs['all']['raw_reads']}, checks={fs['all']['membership_checks']}, visuals_ok={fs['all']['visuals_ok']}",
        "",
        "## Gates",
    ]
    for k, v in gates.items():
        lines.append(f"- `{k}`: {v}")
    lines.append("")
    lines.append("## Limitations")
    for lim in result["limitations"]:
        lines.append(f"- {lim}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--json-out", type=Path, default=DEFAULT_JSON_OUT)
    parser.add_argument("--md-out", type=Path, default=DEFAULT_MD_OUT)
    args = parser.parse_args(argv)

    result = run_experiment(args.data_root)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(
        json.dumps(result, separators=(",", ":"), sort_keys=False),
        encoding="utf-8",
    )
    size_bytes = args.json_out.stat().st_size
    if size_bytes >= JSON_SIZE_LIMIT:
        raise RuntimeError(f"Output JSON too large: {size_bytes} bytes (limit {JSON_SIZE_LIMIT})")
    write_markdown_report(result, args.md_out)
    print(json.dumps({
        "json_bytes": size_bytes,
        "clean_summary": result["clean_summary"],
        "fault_summary": result["fault_summary"],
        "gates": result["gates"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

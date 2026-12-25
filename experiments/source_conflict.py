"""Isolate competing source roles after a clean verified goal (J121).

Given a clean supported goal identified live via J119 ``owner_stop`` and frozen
per request, compares:
  1. ``first_plan`` baseline (J120): checks only adaptive plan-first actions
     through J111 inverse verification and stops at the first verified hit.
  2. ``source_owner_stop`` guarded (J119 applied to source): orders adaptive
     plan-first actions followed by untried actions in ascending action ID,
     checks through J111, skips untried actions owned by the sole already-
     verified owner, and stops immediately on a second distinct verified owner
     (explicit conflict, no inferred source). After checking, projects a sole
     verified owner to a usable source state only if there was a verified hit
     on a plan-first action for that owner.

Loads J91 once (seeds 23/25/31, shuffle 96), runs 240 local probes, recomputes
J100's 83 clean anonymous bidirectional links (166 directed keys) as an opaque
callable lookup, and evaluates all J107 external requests with a clean supported
goal (258). For every supported source (at least one clean verified owner, even
if no reachable plan) and EACH differently owned action, injects one fresh
J118-style reciprocal addition into a separate world using the
lexicographically first active eligible spelling (``nav.key``), excluding both
source and exemplar, with a free inverse slot and no overwrites.

CLI:
  OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- \\
    .venv/bin/python -m experiments.source_conflict \\
    --data-root .data
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from experiments import anonymous_store as a100
from experiments import blind_goals as bg
from experiments import blind_reads as br
from experiments import bundle_modes as bm
from experiments import checked_reads as cr
from experiments import compact_evidence as ce
from experiments import conflict_stream as c120
from experiments import goal_conflict as gc
from experiments import goal_order as go
from experiments import latent_inverse as li
from experiments import lexical_alignment as l95
from experiments import offline_bundle as ob
from experiments import outer_agreement as o98
from experiments import owner_stop as o119
from experiments import spelling_order as so
from experiments import state_probes as sp
from experiments import static_agreement as s97
from experiments import triangle_check as tc
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON_PATH = ROOT / "notes/results/source-conflict.json"
OUT_MD_PATH = ROOT / "notes/results/source-conflict.md"
J120_JSON_PATH = c120.OUT_JSON_PATH
DEPTH = bm.DEPTH
MAX_JSON_BYTES = o98.MAX_JSON_BYTES
SHUFFLE_SEED = o98.SHUFFLE_SEED
REQUIRED_MAX_CALLS_PER_CASE = 8


def build_source_action_order(
    source_name: str,
    inferred_goal: int,
    base_plans_by_goal: dict[int, list[tuple[int, tuple[int, ...], int]]],
    suffix_index: dict[int, dict[str, Any]],
    n_actions: int,
) -> tuple[list[int], list[int]]:
    """Return ``(plan_first_actions, full_order)`` for the source stage.

    ``plan_first_actions`` matches J120 adaptive plan-first deduplicated
    ordering. ``full_order`` appends untried action IDs in ascending order.
    """
    plan_first_actions: list[int] = []
    seen: set[int] = set()
    if inferred_goal in base_plans_by_goal:
        ordered_plans, _scores = so.order_plans_by_spelling(
            source_name,
            {inferred_goal: base_plans_by_goal[inferred_goal]},
            suffix_index,
        )
        for _length, act_tup, _state_id in ordered_plans[inferred_goal]:
            first_act = int(act_tup[0])
            if first_act not in seen:
                seen.add(first_act)
                plan_first_actions.append(first_act)

    full_order = list(plan_first_actions)
    for act in range(int(n_actions)):
        if act not in seen:
            full_order.append(act)
    return plan_first_actions, full_order


def probe_first_plan(
    source_name: str,
    plan_first_actions: list[int] | tuple[int, ...],
    base_lookup: Callable[[int, str], str | None],
    inverse_map: dict[int, int],
    action_candidates: dict[int, frozenset[int]],
) -> dict[str, Any]:
    """J120 baseline: probe only ``plan_first_actions`` and stop at first verified hit."""
    checker = cr.InverseCheckedLookup(base_lookup, inverse_map)
    for act in plan_first_actions:
        a = int(act)
        res = checker(a, source_name)
        if res is not None:
            owner = gc._unique_owner(a, action_candidates)
            return {
                "status": "ok",
                "owner": owner,
                "usable_source": owner,
                "owners": [owner],
                "hit_count": 1,
                "hit_action": a,
                "calls": checker.total_calls,
                "base_calls": checker.base_calls,
                "verify_calls": checker.verify_calls,
                "trace": checker.trace,
            }
    return {
        "status": "missing",
        "owner": None,
        "usable_source": None,
        "owners": [],
        "hit_count": 0,
        "hit_action": None,
        "calls": checker.total_calls,
        "base_calls": checker.base_calls,
        "verify_calls": checker.verify_calls,
        "trace": checker.trace,
    }


def probe_source_owner_stop(
    source_name: str,
    plan_first_actions: list[int] | tuple[int, ...],
    full_order: list[int] | tuple[int, ...],
    base_lookup: Callable[[int, str], str | None],
    inverse_map: dict[int, int],
    action_candidates: dict[int, frozenset[int]],
) -> dict[str, Any]:
    """J119 all-role stopping applied to source, with plan-hit projection rule.

    Always checks competitors even outside ``plan_first_actions``.
    No skipping on misses or inverse failures.
    After checking, projects a sole verified owner to ``usable_source`` only if
    there was a verified hit on a plan-first action for that owner.
    """
    plan_set = {int(a) for a in plan_first_actions}
    checker = cr.InverseCheckedLookup(base_lookup, inverse_map)
    owners_seen: list[int] = []
    owners_set: set[int] = set()
    plan_hit_owners: set[int] = set()
    skipped_actions: list[int] = []
    hit_count = 0

    for act in full_order:
        a = int(act)
        owner = gc._unique_owner(a, action_candidates)
        if len(owners_set) == 1 and owner in owners_set:
            skipped_actions.append(a)
            continue

        res = checker(a, source_name)
        if res is None:
            continue

        hit_count += 1
        if a in plan_set:
            plan_hit_owners.add(owner)
        if owner not in owners_set:
            owners_set.add(owner)
            owners_seen.append(owner)
            if len(owners_set) >= 2:
                return {
                    "status": "conflict",
                    "owner": None,
                    "usable_source": None,
                    "owners": sorted(owners_seen),
                    "plan_hit_owners": sorted(plan_hit_owners),
                    "hit_count": hit_count,
                    "calls": checker.total_calls,
                    "base_calls": checker.base_calls,
                    "verify_calls": checker.verify_calls,
                    "skipped_actions": skipped_actions,
                    "trace": checker.trace,
                }

    owners = sorted(owners_seen)
    if len(owners) == 0:
        return {
            "status": "missing",
            "owner": None,
            "usable_source": None,
            "owners": [],
            "plan_hit_owners": [],
            "hit_count": hit_count,
            "calls": checker.total_calls,
            "base_calls": checker.base_calls,
            "verify_calls": checker.verify_calls,
            "skipped_actions": skipped_actions,
            "trace": checker.trace,
        }

    sole_owner = owners[0]
    usable_source = sole_owner if sole_owner in plan_hit_owners else None
    return {
        "status": "ok",
        "owner": sole_owner,
        "usable_source": usable_source,
        "owners": owners,
        "plan_hit_owners": sorted(plan_hit_owners),
        "hit_count": hit_count,
        "calls": checker.total_calls,
        "base_calls": checker.base_calls,
        "verify_calls": checker.verify_calls,
        "skipped_actions": skipped_actions,
        "trace": checker.trace,
    }


def choose_source_fault_partner(
    source_name: str,
    exemplar_name: str,
    inv_action: int,
    clean_store: dict[tuple[int, str], str],
    active_spellings_sorted: list[str],
) -> str:
    """Return lexicographically first active spelling (by nav.key) excluding source & exemplar."""
    src_k = nav.key(source_name)
    ex_k = nav.key(exemplar_name)
    for cand in active_spellings_sorted:
        ck = nav.key(cand)
        if ck == src_k or ck == ex_k:
            continue
        if (int(inv_action), ck) not in clean_store:
            return cand
    raise RuntimeError(
        f"No feasible fault partner for source={source_name!r}, "
        f"exemplar={exemplar_name!r}, inv={inv_action}"
    )


def run_benchmark(
    data_root: Path,
    facts_path: Path = ce.DEFAULT_FACTS,
    j120_path: Path = J120_JSON_PATH,
) -> dict[str, Any]:
    data_root = data_root.resolve()
    bundle_path = data_root / "j91" / "navigator.npz"
    evidence_path = data_root / "checked-evidence.json"

    bundle = ob.load_bundle(bundle_path)
    system = bundle.system
    full_evidence = json.loads(evidence_path.read_text(encoding="utf-8"))

    codes = system.navigator.codes
    maps = system.navigator.maps
    missing_state = system.missing_state
    n_states = int(codes.shape[0])
    n_actions = int(maps.shape[0])

    action_candidates, _cand_rec = sp.derive_action_source_candidates(
        codes, maps, missing_state, tol=bm.TRANSITION_TOL
    )
    inverse_map, _inv_rec = li.select_latent_inverses(
        codes, maps, missing_state, tol=bm.TRANSITION_TOL
    )
    h2l_a, h2l_b, _l2h_a, _l2h_b = tc.identify_hub_and_leaf_actions(action_candidates, inverse_map)
    local_bags, startup_lookups = l95.probe_local_hub_bags(system.local_familiar, h2l_a, h2l_b)

    local_bags_by_action = {int(h2l_a): local_bags[0], int(h2l_b): local_bags[1]}
    local_means = {
        int(h2l_a): l95.normalized_lcp_score(local_bags[0]),
        int(h2l_b): l95.normalized_lcp_score(local_bags[1]),
    }

    by_key, collisions = s97.load_static_name_vectors(data_root)
    centroids_static, _local_cov = s97.build_local_centroids(
        local_bags_by_action, by_key, collisions
    )

    cap_pairs = [(str(a), str(b)) for a, b in full_evidence["accepted_cap_pairs"]]
    adj_pairs = [(str(a), str(b)) for a, b in full_evidence["accepted_adj_pairs"]]
    all_pairs_sorted = sorted(cap_pairs + adj_pairs)
    perm_idx = np.random.default_rng(SHUFFLE_SEED).permutation(len(all_pairs_sorted))
    shuffled_pairs = [all_pairs_sorted[int(i)] for i in perm_idx]

    _j97_dec, outer_veto_dec, _outer_only_dec = o98.select_with_outer_rule(
        shuffled_pairs, local_means, centroids_static, by_key, collisions
    )
    clean_store, active_spellings, compile_stats = a100.compile_anonymous_store(
        outer_veto_dec, inverse_map
    )
    active_spellings_sorted = sorted(active_spellings, key=lambda s: (nav.key(s), s))

    suffix_index, local_estimate_calls = so.build_local_suffix_index(system, missing_state)
    base_plans_by_goal = br.precompute_goal_plans(
        system.navigator, missing_state, n_states, depth=DEPTH
    )
    clean_lookup = a100.make_dict_lookup(clean_store)

    atlas_facts = json.loads(facts_path.read_text(encoding="utf-8"))
    _all_queries, ext_queries, _training = bg.build_unfamiliar_goal_queries(atlas_facts)

    owner_of = {a: gc._unique_owner(a, action_candidates) for a in range(n_actions)}

    # --- Clean evaluation: J119 live goal identification, freeze inferred goal ---
    clean_rows: list[dict[str, Any]] = []
    for req_idx, q in enumerate(ext_queries):
        src = str(q["source"])
        ex = str(q["exemplar"])
        g_order, _g_scores = go.order_goal_actions(
            ex, action_candidates, suffix_index, n_actions=n_actions, use_scores=True
        )
        g_res = o119.probe_owner_stop(ex, g_order, clean_lookup, inverse_map, action_candidates)
        if g_res["status"] != "ok" or g_res["owner"] is None:
            continue

        inferred_goal = int(g_res["owner"])
        plan_first, full_order = build_source_action_order(
            src, inferred_goal, base_plans_by_goal, suffix_index, n_actions
        )
        fp = probe_first_plan(src, plan_first, clean_lookup, inverse_map, action_candidates)
        gs = probe_source_owner_stop(
            src, plan_first, full_order, clean_lookup, inverse_map, action_candidates
        )
        clean_rows.append({
            "req_idx": int(q.get("query_id", req_idx)),
            "source": src,
            "exemplar": ex,
            "inferred_goal": inferred_goal,
            "goal_order": g_order,
            "plan_first": plan_first,
            "full_order": full_order,
            "first_plan": fp,
            "guarded": gs,
        })

    # --- Fault evaluation: every supported source and EACH differently owned action ---
    fault_rows: list[dict[str, Any]] = []
    for row in clean_rows:
        clean_owner = row["guarded"]["owner"]
        if clean_owner is None:
            continue
        src = row["source"]
        ex = row["exemplar"]
        inferred_goal = row["inferred_goal"]
        plan_first = row["plan_first"]
        full_order = row["full_order"]
        g_order = row["goal_order"]
        plan_set = set(plan_first)

        for act in range(n_actions):
            f_owner = owner_of[act]
            if f_owner == clean_owner:
                continue
            inv_act = int(inverse_map[act])
            partner = choose_source_fault_partner(
                src, ex, inv_act, clean_store, active_spellings_sorted
            )
            fault_store = gc.inject_reciprocal_fault(clean_store, act, inv_act, src, partner)
            fault_lookup = a100.make_dict_lookup(fault_store)

            # Verify unchanged goal on the fault world.
            g_check = o119.probe_owner_stop(ex, g_order, fault_lookup, inverse_map, action_candidates)
            goal_unchanged = (g_check["status"] == "ok" and g_check["owner"] == inferred_goal)

            fp = probe_first_plan(src, plan_first, fault_lookup, inverse_map, action_candidates)
            gs = probe_source_owner_stop(
                src, plan_first, full_order, fault_lookup, inverse_map, action_candidates
            )
            fault_rows.append({
                "req_idx": row["req_idx"],
                "source": src,
                "exemplar": ex,
                "inferred_goal": inferred_goal,
                "clean_owner": clean_owner,
                "fault_action": act,
                "fault_inv": inv_act,
                "fault_owner": f_owner,
                "partner": partner,
                "fault_is_plan_action": act in plan_set,
                "goal_unchanged": goal_unchanged,
                "plan_first": plan_first,
                "full_order": full_order,
                "first_plan": fp,
                "guarded": gs,
            })

    # --- Compare J120 clean after scoring ---
    j120_cmp: dict[str, Any] = {"compared": False, "reason": "j120_json_missing"}
    if j120_path.exists():
        j120 = json.loads(j120_path.read_text(encoding="utf-8"))
        schema = j120.get("clean_schema", [])
        idx_goal = schema.index("inferred_goal")
        idx_src = schema.index("inferred_source")
        j120_clean = j120["clean_cases"]
        mismatches = 0
        for row in clean_rows:
            pos = int(row["req_idx"])
            ref = j120_clean[pos] if 0 <= pos < len(j120_clean) else None
            if (
                ref is None
                or ref[idx_goal] != row["inferred_goal"]
                or ref[idx_src] != row["guarded"]["usable_source"]
            ):
                mismatches += 1
        j120_cmp = {
            "compared": True,
            "checked": len(clean_rows),
            "exact_parity": mismatches == 0,
            "mismatches": mismatches,
        }

    # --- Summaries & Gates ---
    clean_fp_calls = sum(r["first_plan"]["calls"] for r in clean_rows)
    clean_gs_calls = sum(r["guarded"]["calls"] for r in clean_rows)
    clean_gs_max_calls = max((r["guarded"]["calls"] for r in clean_rows), default=0)
    clean_false_conflicts = sum(1 for r in clean_rows if r["guarded"]["status"] == "conflict")
    clean_supported_sources = sum(1 for r in clean_rows if r["guarded"]["owner"] is not None)
    clean_usable_sources = sum(1 for r in clean_rows if r["guarded"]["usable_source"] is not None)
    clean_unplanned_sources = sum(
        1 for r in clean_rows
        if r["guarded"]["owner"] is not None and r["guarded"]["usable_source"] is None
    )

    fault_total = len(fault_rows)
    fault_goals_unchanged = sum(1 for r in fault_rows if r["goal_unchanged"])
    fault_fp_calls = sum(r["first_plan"]["calls"] for r in fault_rows)
    fault_gs_calls = sum(r["guarded"]["calls"] for r in fault_rows)
    fault_gs_max_calls = max((r["guarded"]["calls"] for r in fault_rows), default=0)
    fault_gs_flagged = sum(
        1 for r in fault_rows
        if r["guarded"]["status"] == "conflict" and r["guarded"]["usable_source"] is None
    )
    fault_fp_wrong_owner = sum(
        1 for r in fault_rows
        if r["first_plan"]["owner"] is not None and r["first_plan"]["owner"] != r["clean_owner"]
    )
    fault_fp_missed_conflicts = sum(
        1 for r in fault_rows if r["first_plan"]["status"] != "conflict"
    )
    fault_non_plan_only = sum(
        1 for r in fault_rows if not r["fault_is_plan_action"]
    )
    fault_non_plan_gs_flagged = sum(
        1 for r in fault_rows
        if not r["fault_is_plan_action"]
        and r["guarded"]["status"] == "conflict"
        and r["guarded"]["usable_source"] is None
    )

    gates = {
        "clean_count_258": len(clean_rows) == 258,
        "j120_clean_usable_source_parity": bool(j120_cmp.get("exact_parity", False)),
        "zero_clean_false_conflicts": clean_false_conflicts == 0,
        "all_fault_goals_unchanged": fault_goals_unchanged == fault_total and fault_total > 0,
        "all_faults_flagged_and_abstained": fault_gs_flagged == fault_total and fault_total > 0,
        "baseline_silently_wrong_owner_at_least_once": fault_fp_wrong_owner >= 1,
        "guarded_max_calls_le_8": (
            clean_gs_max_calls <= REQUIRED_MAX_CALLS_PER_CASE
            and fault_gs_max_calls <= REQUIRED_MAX_CALLS_PER_CASE
        ),
    }
    gates["passed"] = all(gates.values())

    # Compact encodings:
    # clean_cases: [req_idx, src, ex, inferred_goal, plan_first,
    #               fp_status, fp_owner, fp_calls, fp_trace,
    #               gs_status, gs_owner, gs_usable, gs_calls, gs_skipped, gs_trace]
    clean_compact = [
        [
            r["req_idx"],
            r["source"],
            r["exemplar"],
            r["inferred_goal"],
            r["plan_first"],
            r["first_plan"]["status"],
            r["first_plan"]["owner"],
            r["first_plan"]["calls"],
            r["first_plan"]["trace"],
            r["guarded"]["status"],
            r["guarded"]["owner"],
            r["guarded"]["usable_source"],
            r["guarded"]["calls"],
            r["guarded"]["skipped_actions"],
            r["guarded"]["trace"],
        ]
        for r in clean_rows
    ]
    # fault_cases: [req_idx, src, ex, inferred_goal, clean_owner,
    #               fault_action, fault_inv, fault_owner, partner,
    #               is_plan_act, goal_unchanged, plan_first,
    #               fp_status, fp_owner, fp_calls, fp_trace,
    #               gs_status, gs_owner, gs_usable, gs_calls, gs_skipped, gs_trace]
    fault_compact = [
        [
            r["req_idx"],
            r["source"],
            r["exemplar"],
            r["inferred_goal"],
            r["clean_owner"],
            r["fault_action"],
            r["fault_inv"],
            r["fault_owner"],
            r["partner"],
            r["fault_is_plan_action"],
            r["goal_unchanged"],
            r["plan_first"],
            r["first_plan"]["status"],
            r["first_plan"]["owner"],
            r["first_plan"]["calls"],
            r["first_plan"]["trace"],
            r["guarded"]["status"],
            r["guarded"]["owner"],
            r["guarded"]["usable_source"],
            r["guarded"]["calls"],
            r["guarded"]["skipped_actions"],
            r["guarded"]["trace"],
        ]
        for r in fault_rows
    ]

    result: dict[str, Any] = {
        "experiment": "J121-source-conflict",
        "config": {
            "seeds": [23, 25, 31],
            "shuffle_seed": SHUFFLE_SEED,
            "local_probes": startup_lookups,
            "local_estimate_calls": local_estimate_calls,
            "depth": DEPTH,
            "n_actions": n_actions,
            "max_calls_per_case": REQUIRED_MAX_CALLS_PER_CASE,
        },
        "store_stats": compile_stats,
        "owner_of": {str(k): int(v) for k, v in sorted(owner_of.items())},
        "j120_comparison": j120_cmp,
        "summary": {
            "clean": {
                "total": len(clean_rows),
                "supported_sources": clean_supported_sources,
                "usable_sources": clean_usable_sources,
                "unplanned_sources": clean_unplanned_sources,
                "false_conflicts": clean_false_conflicts,
                "first_plan_calls": clean_fp_calls,
                "guarded_calls": clean_gs_calls,
                "guarded_max_calls": clean_gs_max_calls,
            },
            "fault": {
                "total": fault_total,
                "goals_unchanged": fault_goals_unchanged,
                "non_plan_only": fault_non_plan_only,
                "non_plan_guarded_flagged": fault_non_plan_gs_flagged,
                "first_plan_calls": fault_fp_calls,
                "guarded_calls": fault_gs_calls,
                "guarded_max_calls": fault_gs_max_calls,
                "guarded_flagged": fault_gs_flagged,
                "first_plan_wrong_owner": fault_fp_wrong_owner,
                "first_plan_missed_conflicts": fault_fp_missed_conflicts,
            },
        },
        "gates": gates,
        "clean_cases": clean_compact,
        "fault_cases": fault_compact,
    }
    return result


def render_markdown(res: dict[str, Any]) -> str:
    sc = res["summary"]["clean"]
    sf = res["summary"]["fault"]
    j120 = res["j120_comparison"]
    gates = res["gates"]
    lines = [
        "# J121 Source Conflict",
        "",
        "Isolates the source stage after a clean verified goal (identified live via J119 `owner_stop` and frozen per request).",
        "Compares J120 `first_plan` probing vs J119 `source_owner_stop` across all 258 clean supported-goal requests and fresh J118-style reciprocal source fault worlds.",
        "",
        "## Config",
        "",
        f"- Seeds: {res['config']['seeds']}, shuffle seed: {res['config']['shuffle_seed']}, depth: {res['config']['depth']}",
        f"- Local probes: {res['config']['local_probes']}, local estimate calls: {res['config']['local_estimate_calls']}",
        f"- Store stats: {res['store_stats']}",
        "",
        "## Results",
        "",
        "| Metric | Clean | Fault |",
        "| --- | ---: | ---: |",
        f"| Cases | {sc['total']} | {sf['total']} |",
        f"| Supported sources (clean) | {sc['supported_sources']} | — |",
        f"| Usable sources (clean) | {sc['usable_sources']} | — |",
        f"| Unplanned supported sources (clean) | {sc['unplanned_sources']} | — |",
        f"| Clean false conflicts | {sc['false_conflicts']} | — |",
        f"| Fault goals unchanged | — | {sf['goals_unchanged']} / {sf['total']} |",
        f"| Faults flagged & abstained (guarded) | — | {sf['guarded_flagged']} / {sf['total']} |",
        f"| Non-plan-only faults | — | {sf['non_plan_only']} (flagged: {sf['non_plan_guarded_flagged']}) |",
        f"| First-plan missed conflicts | — | {sf['first_plan_missed_conflicts']} |",
        f"| First-plan silently wrong owner | — | {sf['first_plan_wrong_owner']} |",
        f"| Source calls: `first_plan` | {sc['first_plan_calls']} | {sf['first_plan_calls']} |",
        f"| Source calls: `source_owner_stop` | {sc['guarded_calls']} | {sf['guarded_calls']} |",
        f"| Max calls/case: `source_owner_stop` | {sc['guarded_max_calls']} | {sf['guarded_max_calls']} |",
        "",
        f"## J120 Comparison",
        "",
        f"- Compared: `{j120.get('compared')}`, checked: `{j120.get('checked')}`, exact parity: `{j120.get('exact_parity')}`, mismatches: `{j120.get('mismatches')}`",
        "",
        "## Gates",
        "",
    ]
    for k, v in gates.items():
        lines.append(f"- `{k}`: `{v}`")
    lines.extend([
        "",
        "## Limitations",
        "",
        "- **Fixed topology**: single 4-action hub-and-leaf latent graph from J91.",
        "- **Prefiltered evidence**: anonymous store compiled from J98 `checked-evidence.json`.",
        "- **Single partner per fault action**: only the lexicographically first active eligible spelling (excluding source and exemplar) is used per `(request, fault_action)`.",
        "- **Replacement & unsupported sources**: does not test overwriting clean slots or adding links to unsupported sources.",
        "- **Source stage only**: no execution, answer, or visual stream claim.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run J121 source-conflict benchmark.")
    parser.add_argument("--data-root", type=Path, required=True, help="Path to .data directory.")
    parser.add_argument("--facts", type=Path, default=ce.DEFAULT_FACTS)
    parser.add_argument("--j120-json", type=Path, default=J120_JSON_PATH)
    parser.add_argument("--out-json", type=Path, default=OUT_JSON_PATH)
    parser.add_argument("--out-md", type=Path, default=OUT_MD_PATH)
    args = parser.parse_args()

    res = run_benchmark(args.data_root, facts_path=args.facts, j120_path=args.j120_json)
    payload = json.dumps(res, separators=(",", ":"), sort_keys=False)
    raw = payload.encode("utf-8")
    if len(raw) > MAX_JSON_BYTES:
        raise RuntimeError(f"Output JSON exceeds {MAX_JSON_BYTES} bytes: {len(raw)}")
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_bytes(raw)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(render_markdown(res), encoding="utf-8")

    sc = res["summary"]["clean"]
    sf = res["summary"]["fault"]
    print(
        f"J121 clean={sc['total']} supported={sc['supported_sources']} usable={sc['usable_sources']} "
        f"false_conflicts={sc['false_conflicts']} calls(fp={sc['first_plan_calls']}, gs={sc['guarded_calls']}, max={sc['guarded_max_calls']}) | "
        f"fault={sf['total']} non_plan={sf['non_plan_only']} flagged={sf['guarded_flagged']} "
        f"fp_wrong={sf['first_plan_wrong_owner']} fp_missed={sf['first_plan_missed_conflicts']} "
        f"calls(fp={sf['first_plan_calls']}, gs={sf['guarded_calls']}, max={sf['guarded_max_calls']}) | "
        f"json_bytes={len(raw)} passed={res['gates']['passed']}"
    )


if __name__ == "__main__":
    main()

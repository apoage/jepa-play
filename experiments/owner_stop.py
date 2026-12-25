"""Skip redundant same-owner probes and stop on decisive conflict (J119).

J118 checks all four J116 ordered actions through J111 inverse checks.
This experiment tests whether skipping untried actions that belong to the
sole already-verified learned owner, and stopping immediately on a second
distinct verified owner, preserves exact clean parity and 100% conflict
detection while lowering physical lookup calls.

Loads J91 once (seeds 23/25/31, shuffle 96), runs 240 local probes, recomputes
J100's 83 clean anonymous bidirectional links (166 directed keys) as an opaque
callable lookup, and evaluates the exact J118 165 distinct clean cases and all
341 separate reciprocal addition fault worlds, rebuilt live and cold per case.

CLI:
  OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- \\
    .venv/bin/python -m experiments.owner_stop \\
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
from experiments import bundle_modes as bm
from experiments import checked_reads as cr
from experiments import compact_evidence as ce
from experiments import goal_conflict as gc
from experiments import goal_order as go
from experiments import latent_inverse as li
from experiments import lexical_alignment as l95
from experiments import offline_bundle as ob
from experiments import outer_agreement as o98
from experiments import spelling_order as so
from experiments import state_probes as sp
from experiments import static_agreement as s97
from experiments import triangle_check as tc
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON_PATH = ROOT / "notes/results/owner-stop.json"
OUT_MD_PATH = ROOT / "notes/results/owner-stop.md"
J118_JSON_PATH = gc.OUT_JSON_PATH
MAX_JSON_BYTES = o98.MAX_JSON_BYTES
SHUFFLE_SEED = o98.SHUFFLE_SEED

CLEAN_CALL_BUDGET = 770
FAULT_CALL_BUDGET = 1850


def probe_owner_stop(
    exemplar: str,
    action_order: list[int] | tuple[int, ...],
    base_lookup: Callable[[int, str], str | None],
    inverse_map: dict[int, int],
    action_candidates: dict[int, frozenset[int]],
) -> dict[str, Any]:
    """Check actions in ``action_order`` through J111 with owner-skip and early stop.

    Policy:
      - Opaque lookup only; uses only unique learned action owners.
      - No skipping on misses or inverse-check failures.
      - After one verified owner ``o`` is found, skip untried actions whose
        unique learned owner equals ``o``.
      - Continue checking actions belonging to other owners until a second
        distinct verified owner is found (immediately return ``conflict`` with
        abstention) or the order is exhausted.
      - Return ``missing`` if no verified owner is found.
    """
    checker = cr.InverseCheckedLookup(base_lookup, inverse_map)
    owners_seen: list[int] = []
    owners_set: set[int] = set()
    skipped_actions: list[int] = []
    hit_count = 0

    for act in action_order:
        a = int(act)
        owner = gc._unique_owner(a, action_candidates)
        if len(owners_set) == 1 and owner in owners_set:
            skipped_actions.append(a)
            continue

        res = checker(a, exemplar)
        if res is None:
            continue

        hit_count += 1
        if owner not in owners_set:
            owners_set.add(owner)
            owners_seen.append(owner)
            if len(owners_set) >= 2:
                return {
                    "status": "conflict",
                    "owner": None,
                    "owners": sorted(owners_seen),
                    "hit_count": hit_count,
                    "calls": checker.total_calls,
                    "base_calls": checker.base_calls,
                    "verify_calls": checker.verify_calls,
                    "skipped_actions": skipped_actions,
                    "trace": checker.trace,
                }

    owners = sorted(owners_seen)
    if len(owners) == 0:
        status = "missing"
        owner_out: int | None = None
    else:
        status = "ok"
        owner_out = owners[0]

    return {
        "status": status,
        "owner": owner_out,
        "owners": owners,
        "hit_count": hit_count,
        "calls": checker.total_calls,
        "base_calls": checker.base_calls,
        "verify_calls": checker.verify_calls,
        "skipped_actions": skipped_actions,
        "trace": checker.trace,
    }


def clean_case_lower_bound(
    ao_status: str,
    ao_owner: int | None,
    ao_trace: list[list[Any]],
    owner_of: dict[int, int],
) -> int:
    """Per-case clean physical-call lower bound (no side info, verified support).

    Assuming unrelated unqueried actions can independently hide a competing
    verified role:
      - If ``missing``, every action must be queried to rule it out.
      - If ``ok`` with sole owner ``o``, every action with owner ``!= o`` must
        be queried to rule out a competing role, and at least one verified hit
        for owner ``o`` must be performed (minimum 2 physical calls: forward +
        inverse check).
    """
    action_cost = {
        int(entry[0]): (1 if entry[3] == "miss" else 2)
        for entry in ao_trace
    }
    if ao_status == "missing" or ao_owner is None:
        return sum(action_cost.values())
    other_cost = sum(
        cost for act, cost in action_cost.items() if owner_of[act] != ao_owner
    )
    return other_cost + 2


def run_benchmark(
    data_root: Path,
    facts_path: Path = ce.DEFAULT_FACTS,
    j118_path: Path = J118_JSON_PATH,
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
    clean_lookup = a100.make_dict_lookup(clean_store)

    atlas_facts = json.loads(facts_path.read_text(encoding="utf-8"))
    _all_queries, ext_queries, _training = bg.build_unfamiliar_goal_queries(atlas_facts)
    seen_keys: dict[str, str] = {}
    for q in ext_queries:
        ex = str(q["exemplar"])
        k = nav.key(ex)
        if k not in seen_keys:
            seen_keys[k] = ex
    distinct_exemplars = [seen_keys[k] for k in sorted(seen_keys)]

    owner_of = {a: gc._unique_owner(a, action_candidates) for a in range(n_actions)}

    # --- Clean evaluation ---
    clean_rows: list[dict[str, Any]] = []
    for ex in distinct_exemplars:
        order, _scores = go.order_goal_actions(
            ex, action_candidates, suffix_index, n_actions=n_actions, use_scores=True
        )
        fh = gc.probe_first_hit(ex, order, clean_lookup, inverse_map, action_candidates)
        ao = gc.probe_all_owners(ex, order, clean_lookup, inverse_map, action_candidates)
        os_res = probe_owner_stop(ex, order, clean_lookup, inverse_map, action_candidates)
        lb = clean_case_lower_bound(ao["status"], ao["owner"], ao["trace"], owner_of)
        clean_rows.append({
            "exemplar": ex,
            "order": order,
            "first_hit": fh,
            "all_owners": ao,
            "owner_stop": os_res,
            "lower_bound": lb,
        })

    # --- Fault evaluation ---
    fault_rows: list[dict[str, Any]] = []
    for row in clean_rows:
        ex = row["exemplar"]
        clean_owner = row["all_owners"]["owner"]
        if clean_owner is None:
            continue
        order = row["order"]
        for act in range(n_actions):
            f_owner = owner_of[act]
            if f_owner == clean_owner:
                continue
            inv_act = int(inverse_map[act])
            partner = gc.choose_fault_partner(ex, inv_act, clean_store, active_spellings_sorted)
            fault_store = gc.inject_reciprocal_fault(clean_store, act, inv_act, ex, partner)
            fault_lookup = a100.make_dict_lookup(fault_store)

            fh = gc.probe_first_hit(ex, order, fault_lookup, inverse_map, action_candidates)
            ao = gc.probe_all_owners(ex, order, fault_lookup, inverse_map, action_candidates)
            os_res = probe_owner_stop(ex, order, fault_lookup, inverse_map, action_candidates)
            fault_rows.append({
                "exemplar": ex,
                "fault_action": act,
                "fault_inv": inv_act,
                "fault_owner": f_owner,
                "clean_owner": clean_owner,
                "partner": partner,
                "order": order,
                "first_hit": fh,
                "all_owners": ao,
                "owner_stop": os_res,
            })

    # --- Compare to J118 after scoring ---
    j118_cmp: dict[str, Any] = {"compared": False, "reason": "j118_json_missing"}
    if j118_path.exists():
        j118 = json.loads(j118_path.read_text(encoding="utf-8"))
        j118_clean_by_key = {nav.key(r[0]): r for r in j118["clean_cases"]}
        j118_fault_by_key = {
            (nav.key(r[0]), int(r[1])): r for r in j118["fault_cases"]
        }
        clean_mm = sum(
            1
            for r in clean_rows
            if nav.key(r["exemplar"]) not in j118_clean_by_key
            or r["all_owners"]["status"] != j118_clean_by_key[nav.key(r["exemplar"])][6]
            or r["all_owners"]["owner"] != j118_clean_by_key[nav.key(r["exemplar"])][7]
            or r["all_owners"]["calls"] != j118_clean_by_key[nav.key(r["exemplar"])][10]
        )
        fault_mm = sum(
            1
            for r in fault_rows
            if (nav.key(r["exemplar"]), r["fault_action"]) not in j118_fault_by_key
            or r["all_owners"]["status"] != j118_fault_by_key[(nav.key(r["exemplar"]), r["fault_action"])][11]
            or r["all_owners"]["owner"] != j118_fault_by_key[(nav.key(r["exemplar"]), r["fault_action"])][12]
            or r["all_owners"]["calls"] != j118_fault_by_key[(nav.key(r["exemplar"]), r["fault_action"])][15]
        )
        j118_cmp = {
            "compared": True,
            "clean_checked": len(clean_rows),
            "fault_checked": len(fault_rows),
            "clean_mismatches": clean_mm,
            "fault_mismatches": fault_mm,
            "exact_parity": clean_mm == 0 and fault_mm == 0,
        }

    # --- Summaries & Gates ---
    clean_total = len(clean_rows)
    clean_supported = sum(1 for r in clean_rows if r["owner_stop"]["owner"] is not None)
    clean_missing = sum(1 for r in clean_rows if r["owner_stop"]["status"] == "missing")
    clean_false_conflicts = sum(1 for r in clean_rows if r["owner_stop"]["status"] == "conflict")
    clean_parity_vs_ao = sum(
        1
        for r in clean_rows
        if r["owner_stop"]["status"] == r["all_owners"]["status"]
        and r["owner_stop"]["owner"] == r["all_owners"]["owner"]
    )
    clean_parity_vs_fh = sum(
        1
        for r in clean_rows
        if r["owner_stop"]["status"] == r["first_hit"]["status"]
        and r["owner_stop"]["owner"] == r["first_hit"]["owner"]
    )
    clean_skipped_actions = sum(len(r["owner_stop"]["skipped_actions"]) for r in clean_rows)
    clean_skipped_cases = sum(1 for r in clean_rows if r["owner_stop"]["skipped_actions"])
    clean_fh_calls = sum(r["first_hit"]["calls"] for r in clean_rows)
    clean_ao_calls = sum(r["all_owners"]["calls"] for r in clean_rows)
    clean_os_calls = sum(r["owner_stop"]["calls"] for r in clean_rows)
    clean_lb_calls = sum(r["lower_bound"] for r in clean_rows)
    clean_lb_excess = clean_os_calls - clean_lb_calls
    clean_lb_excess_cases = sum(
        1 for r in clean_rows if r["owner_stop"]["calls"] > r["lower_bound"]
    )
    clean_fh_max = max((r["first_hit"]["calls"] for r in clean_rows), default=0)
    clean_ao_max = max((r["all_owners"]["calls"] for r in clean_rows), default=0)
    clean_os_max = max((r["owner_stop"]["calls"] for r in clean_rows), default=0)
    clean_no_regression = all(
        r["owner_stop"]["calls"] <= r["all_owners"]["calls"] for r in clean_rows
    )

    fault_total = len(fault_rows)
    fault_os_flagged = sum(1 for r in fault_rows if r["owner_stop"]["status"] == "conflict")
    fault_os_abstained = sum(
        1
        for r in fault_rows
        if r["owner_stop"]["status"] == "conflict" and r["owner_stop"]["owner"] is None
    )
    fault_os_missed = fault_total - fault_os_flagged
    fault_os_wrong = sum(1 for r in fault_rows if r["owner_stop"]["owner"] is not None)
    fault_ao_flagged = sum(1 for r in fault_rows if r["all_owners"]["status"] == "conflict")
    fault_fh_wrong = sum(
        1 for r in fault_rows if r["first_hit"]["owner"] == r["fault_owner"]
    )
    fault_skipped_actions = sum(len(r["owner_stop"]["skipped_actions"]) for r in fault_rows)
    fault_skipped_cases = sum(1 for r in fault_rows if r["owner_stop"]["skipped_actions"])
    fault_fh_calls = sum(r["first_hit"]["calls"] for r in fault_rows)
    fault_ao_calls = sum(r["all_owners"]["calls"] for r in fault_rows)
    fault_os_calls = sum(r["owner_stop"]["calls"] for r in fault_rows)
    fault_fh_max = max((r["first_hit"]["calls"] for r in fault_rows), default=0)
    fault_ao_max = max((r["all_owners"]["calls"] for r in fault_rows), default=0)
    fault_os_max = max((r["owner_stop"]["calls"] for r in fault_rows), default=0)
    fault_no_regression = all(
        r["owner_stop"]["calls"] <= r["all_owners"]["calls"] for r in fault_rows
    )

    gates = {
        "clean_exact_parity_all_165": (
            clean_total == 165
            and clean_parity_vs_ao == 165
            and clean_parity_vs_fh == 165
            and clean_false_conflicts == 0
        ),
        "all_faults_flagged_and_abstained": (
            fault_total == 341
            and fault_os_flagged == 341
            and fault_os_abstained == 341
            and fault_os_missed == 0
            and fault_os_wrong == 0
        ),
        "no_case_more_calls_than_exhaustive": clean_no_regression and fault_no_regression,
        "clean_calls_le_770": clean_os_calls <= CLEAN_CALL_BUDGET,
        "fault_calls_le_1850": fault_os_calls <= FAULT_CALL_BUDGET,
    }
    gates["passed"] = all(gates.values())

    compact_clean = [
        [
            r["exemplar"],
            r["order"],
            r["owner_stop"]["status"],
            r["owner_stop"]["owner"],
            r["owner_stop"]["owners"],
            r["owner_stop"]["hit_count"],
            r["owner_stop"]["calls"],
            r["owner_stop"]["skipped_actions"],
            r["owner_stop"]["trace"],
            r["lower_bound"],
            r["all_owners"]["calls"],
            r["first_hit"]["calls"],
        ]
        for r in clean_rows
    ]
    compact_fault = [
        [
            r["exemplar"],
            r["fault_action"],
            r["fault_inv"],
            r["fault_owner"],
            r["clean_owner"],
            r["partner"],
            r["order"],
            r["owner_stop"]["status"],
            r["owner_stop"]["owner"],
            r["owner_stop"]["owners"],
            r["owner_stop"]["hit_count"],
            r["owner_stop"]["calls"],
            r["owner_stop"]["skipped_actions"],
            r["owner_stop"]["trace"],
            r["all_owners"]["calls"],
            r["first_hit"]["calls"],
            r["first_hit"]["owner"],
        ]
        for r in fault_rows
    ]

    return {
        "config": {
            "nav_seed": ob.SEED,
            "visual_seed": ob.VISUAL_SEED,
            "evidence_seed": ce.SEED,
            "shuffle_seed": SHUFFLE_SEED,
            "startup_lookups": startup_lookups,
            "startup_local_estimate_calls": local_estimate_calls,
            "suffix_lengths": list(so.SUFFIX_LENGTHS),
            "transition_tol": bm.TRANSITION_TOL,
            "n_actions": n_actions,
            "n_distinct_exemplars": clean_total,
            "n_fault_cases": fault_total,
            "clean_call_budget": CLEAN_CALL_BUDGET,
            "fault_call_budget": FAULT_CALL_BUDGET,
        },
        "compilation": {
            "compiled_forward_links": compile_stats["compiled_forward_links"],
            "compiled_inverse_links": compile_stats["compiled_inverse_links"],
            "compiled_entries": compile_stats["compiled_entries"],
            "active_spellings": compile_stats["active_spellings"],
        },
        "j118_comparison": j118_cmp,
        "summary": {
            "clean": {
                "total": clean_total,
                "supported": clean_supported,
                "missing": clean_missing,
                "false_conflicts": clean_false_conflicts,
                "parity_vs_all_owners": clean_parity_vs_ao,
                "parity_vs_first_hit": clean_parity_vs_fh,
                "skipped_cases": clean_skipped_cases,
                "skipped_actions": clean_skipped_actions,
                "first_hit_calls": clean_fh_calls,
                "all_owners_calls": clean_ao_calls,
                "owner_stop_calls": clean_os_calls,
                "lower_bound_calls": clean_lb_calls,
                "lower_bound_excess": clean_lb_excess,
                "lower_bound_excess_cases": clean_lb_excess_cases,
                "first_hit_max_calls": clean_fh_max,
                "all_owners_max_calls": clean_ao_max,
                "owner_stop_max_calls": clean_os_max,
                "saved_vs_all_owners": clean_ao_calls - clean_os_calls,
            },
            "fault": {
                "total": fault_total,
                "owner_stop_flagged": fault_os_flagged,
                "owner_stop_abstained": fault_os_abstained,
                "owner_stop_missed": fault_os_missed,
                "owner_stop_wrong": fault_os_wrong,
                "all_owners_flagged": fault_ao_flagged,
                "first_hit_wrong": fault_fh_wrong,
                "skipped_cases": fault_skipped_cases,
                "skipped_actions": fault_skipped_actions,
                "first_hit_calls": fault_fh_calls,
                "all_owners_calls": fault_ao_calls,
                "owner_stop_calls": fault_os_calls,
                "first_hit_max_calls": fault_fh_max,
                "all_owners_max_calls": fault_ao_max,
                "owner_stop_max_calls": fault_os_max,
                "saved_vs_all_owners": fault_ao_calls - fault_os_calls,
            },
        },
        "gates": gates,
        "disclosure": (
            "Fixed 4-action hub-and-leaf topology with closed prefiltered J100 "
            "anonymous evidence (83 bidirectional links / 166 directed keys). "
            "Single partner per fault action. Goal-stage only (no source, answer, "
            "or visual claims). Skipping same-owner actions and stopping on a "
            "second verified owner catches conflicting reciprocal additions that "
            "leave clean links intact, but cannot catch replacements that leave "
            "only one owner or guarantee correctness on unsupported goals."
        ),
        "clean_schema": [
            "exemplar", "order",
            "os_status", "os_owner", "os_owners", "os_hit_count", "os_calls",
            "os_skipped", "os_trace",
            "lower_bound", "ao_calls", "fh_calls",
        ],
        "fault_schema": [
            "exemplar", "fault_action", "fault_inv", "fault_owner", "clean_owner", "partner", "order",
            "os_status", "os_owner", "os_owners", "os_hit_count", "os_calls",
            "os_skipped", "os_trace",
            "ao_calls", "fh_calls", "fh_owner",
        ],
        "clean_cases": compact_clean,
        "fault_cases": compact_fault,
    }


def write_outputs(report: dict[str, Any]) -> None:
    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(report, separators=(",", ":"), ensure_ascii=False) + "\n"
    size = len(raw.encode("utf-8"))
    if size > MAX_JSON_BYTES:
        raise ValueError(f"JSON report exceeds {MAX_JSON_BYTES} bytes: {size}")
    OUT_JSON_PATH.write_text(raw, encoding="utf-8")

    sc = report["summary"]["clean"]
    sf = report["summary"]["fault"]
    g = report["gates"]
    lines = [
        "# J119 Owner Stop (Same-Owner Skip + Early Conflict Termination)",
        "",
        "Goal-stage only test on the exact J118 165 distinct clean cases and 341 separate reciprocal addition worlds. After one verified owner is found, untried actions belonging to that same learned owner are skipped; probing continues on other owners until a second distinct verified owner is found (immediate conflict + abstention) or the order is exhausted. No skipping on misses or inverse failures.",
        "",
        "## Clean Summary (165 Distinct Exemplars)",
        "| Arm / Metric | Calls (Max) | Notes |",
        "|---|---:|---|",
        f"| `first_hit` | {sc['first_hit_calls']} ({sc['first_hit_max_calls']}) | Parity: {sc['parity_vs_first_hit']}/165 |",
        f"| `all_owners` | {sc['all_owners_calls']} ({sc['all_owners_max_calls']}) | Exhaustive baseline |",
        f"| `owner_stop` | {sc['owner_stop_calls']} ({sc['owner_stop_max_calls']}) | Saved {sc['saved_vs_all_owners']} vs exhaustive; skipped {sc['skipped_actions']} actions in {sc['skipped_cases']} cases |",
        f"| Lower bound (no side info, verified support) | {sc['lower_bound_calls']} | Excess: {sc['lower_bound_excess']} calls across {sc['lower_bound_excess_cases']} cases |",
        f"| Supported / Missing / False conflicts | {sc['supported']} / {sc['missing']} / {sc['false_conflicts']} | Parity vs `all_owners`: {sc['parity_vs_all_owners']}/165 |",
        "",
        "## Fault Summary (341 Reciprocal Addition Worlds)",
        "| Arm / Metric | Calls (Max) | Notes |",
        "|---|---:|---|",
        f"| `first_hit` | {sf['first_hit_calls']} ({sf['first_hit_max_calls']}) | Silently wrong: {sf['first_hit_wrong']}/{sf['total']} |",
        f"| `all_owners` | {sf['all_owners_calls']} ({sf['all_owners_max_calls']}) | Flagged: {sf['all_owners_flagged']}/{sf['total']} |",
        f"| `owner_stop` | {sf['owner_stop_calls']} ({sf['owner_stop_max_calls']}) | Flagged & abstained: {sf['owner_stop_flagged']}/{sf['owner_stop_abstained']}; missed/wrong: {sf['owner_stop_missed']}/{sf['owner_stop_wrong']}; saved {sf['saved_vs_all_owners']} vs exhaustive |",
        "",
        "## Lower-Bound Excess Explanation",
        f"Clean `owner_stop` exceeds the oracle lower bound by **{sc['lower_bound_excess']} calls** across **{sc['lower_bound_excess_cases']} cases**. Each unsupported case requires four probes. Each supported case requires a forward and reverse read plus one probe per action of every other role, since any unchecked alternative could hide a conflict. In both excess cases the chosen order tried a missing action before a successful action of the same role. A different order could change that cost.",
        "",
        "## Gates",
        *[f"- `{k}`: `{v}`" for k, v in g.items()],
        "",
        "## J118 Parity",
        f"`{report['j118_comparison']}`",
        "",
        "## Disclosure",
        report["disclosure"],
        "",
    ]
    OUT_MD_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="J119 owner-stop benchmark.")
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    report = run_benchmark(args.data_root)
    write_outputs(report)
    print(json.dumps({
        "passed": report["gates"]["passed"],
        "gates": report["gates"],
        "clean": report["summary"]["clean"],
        "fault": report["summary"]["fault"],
        "j118_comparison": report["j118_comparison"],
        "json_bytes": OUT_JSON_PATH.stat().st_size,
    }, indent=2))
    return 0 if report["gates"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Detect conflicting reciprocal goal additions (J118).

J117 stops at the first verified goal hit. This benchmark tests whether
checking all four J116 ordered actions through J111 inverse checks catches
every conflicting reciprocal addition that leaves all clean links intact.

Loads J91 once (seeds 23/25/31, shuffle 96), runs 240 local probes, recomputes
J100's 83 clean anonymous bidirectional links (166 directed keys) as an opaque
callable lookup, and builds the J115 local suffix index. Evaluates one case per
distinct J107 external exemplar (deduplicated by ``nav.key``) on the goal stage
only (no source, answer, or visual claims).

For every clean-supported exemplar and EACH action with a different learned
owner from its clean state, injects into a separate fresh world one false
reciprocal pair:
  ``(action, nav.key(exemplar)) -> partner``
  ``(inverse_action, nav.key(partner)) -> exemplar``
where ``partner`` is the lexicographically first active spelling (sorted by
``nav.key``) other than ``exemplar`` whose inverse slot is free, with no
overwrites.

CLI:
  OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- \\
    .venv/bin/python -m experiments.goal_conflict \\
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
OUT_JSON_PATH = ROOT / "notes/results/goal-conflict.json"
OUT_MD_PATH = ROOT / "notes/results/goal-conflict.md"
J116_JSON_PATH = go.OUT_JSON_PATH
MAX_JSON_BYTES = o98.MAX_JSON_BYTES
SHUFFLE_SEED = o98.SHUFFLE_SEED
REQUIRED_MAX_CALLS_PER_CASE = 8


def _unique_owner(action: int, action_candidates: dict[int, frozenset[int]]) -> int:
    cands = action_candidates.get(int(action), frozenset())
    if len(cands) != 1:
        raise ValueError(f"Action {action} must have unique owner, got {sorted(cands)}")
    return int(next(iter(cands)))


def probe_first_hit(
    exemplar: str,
    action_order: list[int] | tuple[int, ...],
    base_lookup: Callable[[int, str], str | None],
    inverse_map: dict[int, int],
    action_candidates: dict[int, frozenset[int]],
) -> dict[str, Any]:
    """J117-style adaptive first verified hit using J111 InverseCheckedLookup."""
    checker = cr.InverseCheckedLookup(base_lookup, inverse_map)
    for act in action_order:
        a = int(act)
        res = checker(a, exemplar)
        if res is not None:
            owner = _unique_owner(a, action_candidates)
            return {
                "status": "ok",
                "owner": owner,
                "owners": [owner],
                "hit_count": 1,
                "calls": checker.total_calls,
                "base_calls": checker.base_calls,
                "verify_calls": checker.verify_calls,
                "trace": checker.trace,
            }
    return {
        "status": "missing",
        "owner": None,
        "owners": [],
        "hit_count": 0,
        "calls": checker.total_calls,
        "base_calls": checker.base_calls,
        "verify_calls": checker.verify_calls,
        "trace": checker.trace,
    }


def probe_all_owners(
    exemplar: str,
    action_order: list[int] | tuple[int, ...],
    base_lookup: Callable[[int, str], str | None],
    inverse_map: dict[int, int],
    action_candidates: dict[int, frozenset[int]],
) -> dict[str, Any]:
    """Check all actions in ``action_order`` through J111, collecting distinct owners."""
    checker = cr.InverseCheckedLookup(base_lookup, inverse_map)
    owners_seen: set[int] = set()
    hit_count = 0
    for act in action_order:
        a = int(act)
        res = checker(a, exemplar)
        if res is not None:
            hit_count += 1
            owners_seen.add(_unique_owner(a, action_candidates))

    owners = sorted(owners_seen)
    if len(owners) == 0:
        status = "missing"
        owner = None
    elif len(owners) == 1:
        status = "ok"
        owner = owners[0]
    else:
        status = "conflict"
        owner = None

    return {
        "status": status,
        "owner": owner,
        "owners": owners,
        "hit_count": hit_count,
        "calls": checker.total_calls,
        "base_calls": checker.base_calls,
        "verify_calls": checker.verify_calls,
        "trace": checker.trace,
    }


def choose_fault_partner(
    exemplar: str,
    inv_action: int,
    clean_store: dict[tuple[int, str], str],
    active_spellings_sorted: list[str],
) -> str:
    """Return lexicographically first active spelling (by nav.key) with free inverse slot."""
    ex_k = nav.key(exemplar)
    for cand in active_spellings_sorted:
        ck = nav.key(cand)
        if ck == ex_k:
            continue
        if (int(inv_action), ck) not in clean_store:
            return cand
    raise RuntimeError(f"No feasible fault partner for exemplar={exemplar!r}, inv={inv_action}")


def inject_reciprocal_fault(
    clean_store: dict[tuple[int, str], str],
    action: int,
    inv_action: int,
    exemplar: str,
    partner: str,
) -> dict[tuple[int, str], str]:
    """Return a fresh copy of ``clean_store`` with one false reciprocal pair added."""
    ex_k = nav.key(exemplar)
    pk = nav.key(partner)
    assert (int(action), ex_k) not in clean_store, "Would overwrite forward clean slot"
    assert (int(inv_action), pk) not in clean_store, "Would overwrite inverse clean slot"
    fault_store = dict(clean_store)
    fault_store[(int(action), ex_k)] = partner
    fault_store[(int(inv_action), pk)] = exemplar
    return fault_store


def compare_to_j116(
    clean_rows: list[dict[str, Any]],
    j116_path: Path = J116_JSON_PATH,
) -> dict[str, Any]:
    """Compare clean inferred goal states / missing against saved J116 requests."""
    if not j116_path.exists():
        return {"compared": False, "reason": "j116_json_missing"}
    j116 = json.loads(j116_path.read_text(encoding="utf-8"))
    ref_by_key: dict[str, int | None] = {}
    for req in j116["requests"]:
        k = nav.key(req["exemplar"])
        if k in ref_by_key:
            assert ref_by_key[k] == req["inferred_goal"]
        else:
            ref_by_key[k] = req["inferred_goal"]

    mismatches = 0
    for row in clean_rows:
        k = nav.key(row["exemplar"])
        if k not in ref_by_key or row["all_owners"]["owner"] != ref_by_key[k]:
            mismatches += 1
    return {
        "compared": True,
        "checked": len(clean_rows),
        "exact_parity": mismatches == 0,
        "mismatches": mismatches,
    }


def run_benchmark(
    data_root: Path,
    facts_path: Path = ce.DEFAULT_FACTS,
    j116_path: Path = J116_JSON_PATH,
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

    # Deduplicate J107 external exemplars by nav.key.
    atlas_facts = json.loads(facts_path.read_text(encoding="utf-8"))
    _all_queries, ext_queries, _training = bg.build_unfamiliar_goal_queries(atlas_facts)
    seen_keys: dict[str, str] = {}
    for q in ext_queries:
        ex = str(q["exemplar"])
        k = nav.key(ex)
        if k not in seen_keys:
            seen_keys[k] = ex
    distinct_exemplars = [seen_keys[k] for k in sorted(seen_keys)]

    owner_of = {a: _unique_owner(a, action_candidates) for a in range(n_actions)}

    # --- Clean evaluation ---
    clean_rows: list[dict[str, Any]] = []
    for ex in distinct_exemplars:
        order, _scores = go.order_goal_actions(
            ex, action_candidates, suffix_index, n_actions=n_actions, use_scores=True
        )
        fh = probe_first_hit(ex, order, clean_lookup, inverse_map, action_candidates)
        ao = probe_all_owners(ex, order, clean_lookup, inverse_map, action_candidates)
        clean_rows.append({
            "exemplar": ex,
            "order": order,
            "first_hit": fh,
            "all_owners": ao,
        })

    # --- Fault evaluation (scorer/builder only inspects clean_store) ---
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
            partner = choose_fault_partner(ex, inv_act, clean_store, active_spellings_sorted)
            fault_store = inject_reciprocal_fault(clean_store, act, inv_act, ex, partner)
            fault_lookup = a100.make_dict_lookup(fault_store)

            fh = probe_first_hit(ex, order, fault_lookup, inverse_map, action_candidates)
            ao = probe_all_owners(ex, order, fault_lookup, inverse_map, action_candidates)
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
            })

    # --- Compare to J116 after scoring ---
    j116_cmp = compare_to_j116(clean_rows, j116_path=j116_path)

    # --- Summaries & Gates ---
    clean_supported = sum(1 for r in clean_rows if r["all_owners"]["owner"] is not None)
    clean_missing = sum(1 for r in clean_rows if r["all_owners"]["status"] == "missing")
    clean_false_conflicts = sum(1 for r in clean_rows if r["all_owners"]["status"] == "conflict")
    clean_parity_vs_fh = sum(
        1 for r in clean_rows if r["all_owners"]["owner"] == r["first_hit"]["owner"]
    )
    clean_multi_hit_same_owner = sum(
        1
        for r in clean_rows
        if r["all_owners"]["status"] == "ok" and r["all_owners"]["hit_count"] > 1
    )
    clean_fh_calls = sum(r["first_hit"]["calls"] for r in clean_rows)
    clean_ao_calls = sum(r["all_owners"]["calls"] for r in clean_rows)
    clean_fh_max = max((r["first_hit"]["calls"] for r in clean_rows), default=0)
    clean_ao_max = max((r["all_owners"]["calls"] for r in clean_rows), default=0)

    fault_total = len(fault_rows)
    fault_ao_flagged = sum(1 for r in fault_rows if r["all_owners"]["status"] == "conflict")
    fault_ao_abstained = sum(
        1
        for r in fault_rows
        if r["all_owners"]["status"] == "conflict" and r["all_owners"]["owner"] is None
    )
    fault_ao_missed = fault_total - fault_ao_flagged
    fault_ao_wrong = sum(1 for r in fault_rows if r["all_owners"]["owner"] is not None)
    fault_fh_wrong = sum(
        1 for r in fault_rows if r["first_hit"]["owner"] == r["fault_owner"]
    )
    fault_fh_calls = sum(r["first_hit"]["calls"] for r in fault_rows)
    fault_ao_calls = sum(r["all_owners"]["calls"] for r in fault_rows)
    fault_fh_max = max((r["first_hit"]["calls"] for r in fault_rows), default=0)
    fault_ao_max = max((r["all_owners"]["calls"] for r in fault_rows), default=0)

    max_calls_any = max(clean_fh_max, clean_ao_max, fault_fh_max, fault_ao_max)

    gates = {
        "clean_exact_parity_all_165": (
            len(clean_rows) == 165
            and clean_parity_vs_fh == 165
            and clean_false_conflicts == 0
            and bool(j116_cmp.get("exact_parity"))
        ),
        "all_faults_flagged_and_abstained": (
            fault_total > 0
            and fault_ao_flagged == fault_total
            and fault_ao_abstained == fault_total
            and fault_ao_missed == 0
            and fault_ao_wrong == 0
        ),
        "first_hit_accepts_wrong_owner_ge_1": fault_fh_wrong >= 1,
        "max_calls_le_8": max_calls_any <= REQUIRED_MAX_CALLS_PER_CASE,
    }
    gates["passed"] = all(gates.values())

    compact_clean = [
        [
            r["exemplar"],
            r["order"],
            r["first_hit"]["status"],
            r["first_hit"]["owner"],
            r["first_hit"]["calls"],
            r["first_hit"]["trace"],
            r["all_owners"]["status"],
            r["all_owners"]["owner"],
            r["all_owners"]["owners"],
            r["all_owners"]["hit_count"],
            r["all_owners"]["calls"],
            r["all_owners"]["trace"],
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
            r["first_hit"]["status"],
            r["first_hit"]["owner"],
            r["first_hit"]["calls"],
            r["first_hit"]["trace"],
            r["all_owners"]["status"],
            r["all_owners"]["owner"],
            r["all_owners"]["owners"],
            r["all_owners"]["hit_count"],
            r["all_owners"]["calls"],
            r["all_owners"]["trace"],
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
            "n_distinct_exemplars": len(clean_rows),
            "n_fault_cases": fault_total,
        },
        "compilation": {
            "compiled_forward_links": compile_stats["compiled_forward_links"],
            "compiled_inverse_links": compile_stats["compiled_inverse_links"],
            "compiled_entries": compile_stats["compiled_entries"],
            "active_spellings": compile_stats["active_spellings"],
        },
        "j116_comparison": j116_cmp,
        "summary": {
            "clean": {
                "total": len(clean_rows),
                "supported": clean_supported,
                "missing": clean_missing,
                "false_conflicts": clean_false_conflicts,
                "multi_hit_same_owner": clean_multi_hit_same_owner,
                "parity_vs_first_hit": clean_parity_vs_fh,
                "first_hit_calls": clean_fh_calls,
                "all_owners_calls": clean_ao_calls,
                "first_hit_max_calls": clean_fh_max,
                "all_owners_max_calls": clean_ao_max,
            },
            "fault": {
                "total": fault_total,
                "all_owners_flagged": fault_ao_flagged,
                "all_owners_abstained": fault_ao_abstained,
                "all_owners_missed": fault_ao_missed,
                "all_owners_wrong": fault_ao_wrong,
                "first_hit_wrong": fault_fh_wrong,
                "first_hit_calls": fault_fh_calls,
                "all_owners_calls": fault_ao_calls,
                "first_hit_max_calls": fault_fh_max,
                "all_owners_max_calls": fault_ao_max,
            },
            "max_calls_any_case": max_calls_any,
        },
        "gates": gates,
        "disclosure": (
            "Fixed 4-action hub-and-leaf topology with closed prefiltered J100 "
            "anonymous evidence (83 bidirectional links / 166 directed keys). "
            "Goal-stage only (no source, answer, or visual claims). Checking all "
            "owners catches conflicting reciprocal additions that leave clean "
            "links intact, but cannot catch replacements that leave only one "
            "owner or guarantee correctness on unsupported goals."
        ),
        "clean_schema": [
            "exemplar", "order",
            "fh_status", "fh_owner", "fh_calls", "fh_trace",
            "ao_status", "ao_owner", "ao_owners", "ao_hit_count", "ao_calls", "ao_trace",
        ],
        "fault_schema": [
            "exemplar", "fault_action", "fault_inv", "fault_owner", "clean_owner", "partner", "order",
            "fh_status", "fh_owner", "fh_calls", "fh_trace",
            "ao_status", "ao_owner", "ao_owners", "ao_hit_count", "ao_calls", "ao_trace",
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
        "# J118 Goal Conflict (Checking All Owners vs First Verified Hit)",
        "",
        "Goal-stage only test on all 165 distinct J107 external exemplars (deduplicated by `nav.key`) and one reciprocal addition per supported exemplar and conflicting action. Each addition uses the first eligible active partner in normalized spelling order and preserves all clean links.",
        "",
        "## Clean Summary (165 Distinct Exemplars)",
        "| Metric | Value |",
        "|---|---:|",
        f"| Supported | {sc['supported']} |",
        f"| Missing | {sc['missing']} |",
        f"| False conflicts | {sc['false_conflicts']} |",
        f"| Same-owner multi-hits (`all_owners`) | {sc['multi_hit_same_owner']} |",
        f"| `first_hit` calls (max) | {sc['first_hit_calls']} ({sc['first_hit_max_calls']}) |",
        f"| `all_owners` calls (max) | {sc['all_owners_calls']} ({sc['all_owners_max_calls']}) |",
        f"| J116 parity | `{report['j116_comparison']}` |",
        "",
        "## Fault Summary (Conflicting Reciprocal Additions)",
        "| Metric | Value |",
        "|---|---:|",
        f"| Total fault worlds | {sf['total']} |",
        f"| `all_owners` flagged & abstained | {sf['all_owners_flagged']} / {sf['all_owners_abstained']} |",
        f"| `all_owners` missed / wrong | {sf['all_owners_missed']} / {sf['all_owners_wrong']} |",
        f"| `first_hit` silently wrong | {sf['first_hit_wrong']} |",
        f"| `first_hit` calls (max) | {sf['first_hit_calls']} ({sf['first_hit_max_calls']}) |",
        f"| `all_owners` calls (max) | {sf['all_owners_calls']} ({sf['all_owners_max_calls']}) |",
        "",
        "## Gates",
        *[f"- `{k}`: `{v}`" for k, v in g.items()],
        "",
        "## Disclosure",
        report["disclosure"],
        "",
    ]
    OUT_MD_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="J118 goal-conflict benchmark.")
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    report = run_benchmark(args.data_root)
    write_outputs(report)
    print(json.dumps({
        "passed": report["gates"]["passed"],
        "gates": report["gates"],
        "clean": report["summary"]["clean"],
        "fault": report["summary"]["fault"],
        "json_bytes": OUT_JSON_PATH.stat().st_size,
    }, indent=2))
    return 0 if report["gates"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

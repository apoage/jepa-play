"""Isolate the unfamiliar-goal probing stage with local suffix scoring (J116).

Loads J91 once (seeds 23/25/31), runs 240 probes over 120 local words, and
recomputes J100's 83 clean anonymous bidirectional links (166 directed keys)
unchanged as an opaque callable lookup only. Builds the J115 local suffix index
from the 120 familiar local vocabulary words via ``system.estimate_local``.

Evaluates ALL 330 J107 external goal requests (+1 cyclic atlas, same repeated
names, cold per request) on the goal-probing stage only (no answer execution,
no visual claims):
- Require a unique inferred owner per action from J85 ``action_candidates``.
- Group actions by owner, sort each group by opaque action ID.
- Order actions by ``(within_group_idx, -score(owner, exemplar), action_id)``.
- Probe in that order, stop on first hit and infer owner; all misses abstain.

Controls:
- All 24 fixed action orders (best selected only after scoring: optimistic
  oracle).
- Ascending J107 order ``(0, 1, 2, 3)`` (must reproduce 876 calls).
- Diversity-only (same grouping rule with all scores set to zero).

CLI:
  OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- \\
    .venv/bin/python -m experiments.goal_order \\
    --data-root .data
"""
from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import numpy as np

from experiments import anonymous_store as a100
from experiments import blind_goals as bg
from experiments import bundle_modes as bm
from experiments import compact_evidence as ce
from experiments import latent_inverse as li
from experiments import lexical_alignment as l95
from experiments import offline_bundle as ob
from experiments import outer_agreement as o98
from experiments import spelling_order as so
from experiments import state_probes as sp
from experiments import static_agreement as s97
from experiments import triangle_check as tc

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON_PATH = ROOT / "notes/results/goal-order.json"
OUT_MD_PATH = ROOT / "notes/results/goal-order.md"
J107_JSON_PATH = bg.OUT_JSON_PATH
MAX_JSON_BYTES = o98.MAX_JSON_BYTES
SHUFFLE_SEED = o98.SHUFFLE_SEED

REQUIRED_MIN_SAVINGS_VS_BEST_FIXED = 30
REQUIRED_MAX_CALLS_PER_REQUEST = 4
REQUIRED_ASCENDING_CALLS = 876


def _action_owner(action: int, action_candidates: dict[int, frozenset[int]]) -> int:
    """Return the unique inferred owner state ID for ``action`` or raise."""
    cands = action_candidates.get(int(action), frozenset())
    if len(cands) != 1:
        raise ValueError(f"Action {action} must have a unique inferred owner, got {sorted(cands)}")
    return int(next(iter(cands)))


def order_goal_actions(
    exemplar: str,
    action_candidates: dict[int, frozenset[int]],
    suffix_index: dict[int, dict[str, Any]],
    *,
    n_actions: int,
    use_scores: bool = True,
    lengths: tuple[int, ...] = so.SUFFIX_LENGTHS,
) -> tuple[list[int], dict[int, float]]:
    """Order actions by ``(within_group_idx, -score(owner, exemplar), action_id)``.

    Groups actions by unique inferred owner, sorts each group by opaque action
    ID to assign zero-based within-group index, then sorts globally so one
    action per state is probed first.
    """
    by_owner: dict[int, list[int]] = {}
    for act in range(n_actions):
        owner = _action_owner(act, action_candidates)
        by_owner.setdefault(owner, []).append(int(act))

    owner_scores: dict[int, float] = {}
    for owner in sorted(by_owner):
        if use_scores:
            owner_scores[owner] = so.score_state_by_suffix(
                exemplar, owner, suffix_index, lengths
            )
        else:
            owner_scores[owner] = 0.0

    keyed: list[tuple[int, float, int]] = []
    for owner, acts in by_owner.items():
        for idx, act in enumerate(sorted(acts)):
            keyed.append((idx, -owner_scores[owner], act))

    keyed.sort()
    return [act for _idx, _neg_sc, act in keyed], owner_scores


def probe_goal_order(
    exemplar: str,
    action_order: list[int] | tuple[int, ...],
    lookup: Callable[[int, str], str | None],
    action_candidates: dict[int, frozenset[int]],
) -> tuple[int | None, list[list[Any]]]:
    """Probe ``exemplar`` along ``action_order``, stop on first hit, infer owner."""
    trace: list[list[Any]] = []
    for act in action_order:
        a = int(act)
        res = lookup(a, exemplar)
        trace.append([a, res])
        if res is not None:
            return _action_owner(a, action_candidates), trace
    return None, trace


def _summarize_requests(
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    total = len(records)
    calls = sum(len(r["trace"]) for r in records)
    max_calls = max((len(r["trace"]) for r in records), default=0)
    hits = sum(1 for r in records if r["inferred_goal"] is not None)
    misses = total - hits
    miss_misclassified = sum(
        1 for r in records
        if all(t[1] is None for t in r["trace"]) and r["inferred_goal"] is not None
    )
    return {
        "total": total,
        "supported": hits,
        "abstain": misses,
        "total_calls": calls,
        "max_calls_per_request": max_calls,
        "miss_misclassified": miss_misclassified,
    }


def _by_state_summary(
    records: list[dict[str, Any]],
    key_name: str,
) -> dict[str, dict[str, int]]:
    stats: dict[int | None, dict[str, int]] = {}
    for r in records:
        st = r["inferred_goal"]
        entry = stats.setdefault(st, {"count": 0, "calls": 0})
        entry["count"] += 1
        entry["calls"] += len(r[key_name])
    return {
        ("unknown" if k is None else str(k)): v
        for k, v in sorted(stats.items(), key=lambda kv: (-1 if kv[0] is None else kv[0]))
    }


def compare_to_j107(
    records: list[dict[str, Any]],
    j107_path: Path = J107_JSON_PATH,
) -> dict[str, Any]:
    """Compare inferred goal state / unknown parity vs saved J107 primary_clean external."""
    if not j107_path.exists():
        return {"compared": False, "reason": "j107_json_missing"}
    j107 = json.loads(j107_path.read_text(encoding="utf-8"))
    j107_ext = [row for row in j107["cases"]["primary_clean"] if row[1] == "external"]
    if len(records) != len(j107_ext):
        return {
            "compared": False,
            "reason": "row_count_mismatch",
            "records": len(records),
            "j107_ext": len(j107_ext),
        }
    mismatches = 0
    for rec, ref in zip(records, j107_ext, strict=True):
        # J107 schema: qid(0), suite(1), pair(2), ..., source(22), exemplar(23), expected(24), answer(25), inferred_source(26), inferred_goal(27)
        ident = (rec["qid"], rec["pair"], rec["exemplar"])
        if ident != (ref[0], ref[2], ref[23]):
            raise ValueError(f"Identity mismatch vs J107 at qid={rec['qid']}")
        if rec["inferred_goal"] != ref[27]:
            mismatches += 1
    return {
        "compared": True,
        "checked": len(records),
        "exact_parity": mismatches == 0,
        "mismatches": mismatches,
    }


def run_benchmark(
    data_root: Path,
    facts_path: Path = ce.DEFAULT_FACTS,
    j107_path: Path = J107_JSON_PATH,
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
    primary_store, _primary_spellings, primary_compile_stats = a100.compile_anonymous_store(
        outer_veto_dec, inverse_map
    )

    suffix_index, local_estimate_calls = so.build_local_suffix_index(system, missing_state)
    clean_lookup = a100.make_dict_lookup(primary_store)

    # --- Freeze complete. Atlas used for benchmark query construction only. ---
    atlas_facts = json.loads(facts_path.read_text(encoding="utf-8"))
    _all_queries, ext_queries, _training = bg.build_unfamiliar_goal_queries(atlas_facts)

    # Primary (spelling-ordered) and diversity-only (scores zero)
    primary_records: list[dict[str, Any]] = []
    diversity_calls = 0
    diversity_max = 0
    diversity_mismatches = 0
    exemplar_counts: Counter[str] = Counter()

    for q in ext_queries:
        ex = q["exemplar"]
        exemplar_counts[ex] += 1

        order, owner_scores = order_goal_actions(
            ex, action_candidates, suffix_index, n_actions=n_actions, use_scores=True
        )
        inferred, trace = probe_goal_order(ex, order, clean_lookup, action_candidates)

        div_order, _div_scores = order_goal_actions(
            ex, action_candidates, suffix_index, n_actions=n_actions, use_scores=False
        )
        div_inferred, div_trace = probe_goal_order(ex, div_order, clean_lookup, action_candidates)
        diversity_calls += len(div_trace)
        diversity_max = max(diversity_max, len(div_trace))
        if div_inferred != inferred:
            diversity_mismatches += 1

        primary_records.append({
            "qid": int(q["qid"]),
            "pair": list(q["pair"]),
            "exemplar": ex,
            "order": order,
            "owner_scores": {str(k): round(v, 6) for k, v in sorted(owner_scores.items())},
            "inferred_goal": inferred,
            "calls": len(trace),
            "trace": trace,
        })

    # All 24 fixed action orders (optimistic oracle picks best after scoring)
    all_fixed_orders: list[dict[str, Any]] = []
    ascending_calls: int | None = None
    ascending_parity = True
    for perm in itertools.permutations(range(n_actions)):
        perm_list = list(perm)
        calls = 0
        max_c = 0
        mismatches = 0
        miss_mis = 0
        for rec in primary_records:
            inf, tr = probe_goal_order(rec["exemplar"], perm_list, clean_lookup, action_candidates)
            calls += len(tr)
            max_c = max(max_c, len(tr))
            if inf != rec["inferred_goal"]:
                mismatches += 1
            if all(t[1] is None for t in tr) and inf is not None:
                miss_mis += 1
        entry = {
            "order": perm_list,
            "total_calls": calls,
            "max_calls_per_request": max_c,
            "parity_mismatches": mismatches,
            "miss_misclassified": miss_mis,
        }
        all_fixed_orders.append(entry)
        if perm_list == list(range(n_actions)):
            ascending_calls = calls
            ascending_parity = mismatches == 0

    best_fixed = min(all_fixed_orders, key=lambda e: (e["total_calls"], e["order"]))
    primary_sum = _summarize_requests(primary_records)
    j107_cmp = compare_to_j107(primary_records, j107_path=j107_path)

    unique_exemplars = len(exemplar_counts)
    repeated_exemplar_requests = sum(c for c in exemplar_counts.values() if c > 1)
    unique_exemplar_requests = sum(c for c in exemplar_counts.values() if c == 1)

    savings_vs_best_fixed = best_fixed["total_calls"] - primary_sum["total_calls"]
    gates = {
        "exact_parity_vs_j107_all_330": (
            len(primary_records) == 330 and bool(j107_cmp.get("exact_parity"))
        ),
        "zero_miss_misclassified": primary_sum["miss_misclassified"] == 0,
        "primary_ge_30_fewer_than_best_fixed": (
            savings_vs_best_fixed >= REQUIRED_MIN_SAVINGS_VS_BEST_FIXED
        ),
        "primary_max_calls_le_4": (
            primary_sum["max_calls_per_request"] <= REQUIRED_MAX_CALLS_PER_REQUEST
        ),
        "ascending_reproduces_876": (
            ascending_calls == REQUIRED_ASCENDING_CALLS and ascending_parity
        ),
    }
    gates["passed"] = all(gates.values())

    compact_requests = [
        {
            "qid": r["qid"],
            "pair": r["pair"],
            "exemplar": r["exemplar"],
            "order": r["order"],
            "owner_scores": r["owner_scores"],
            "inferred_goal": r["inferred_goal"],
            "calls": r["calls"],
            "trace": r["trace"],
        }
        for r in primary_records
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
            "n_external": len(ext_queries),
            "selection_rule": "(within_group_idx, -score(owner, exemplar), action_id)",
        },
        "startup_suffix_counts": {
            str(sid): entry["n_words"] for sid, entry in sorted(suffix_index.items())
        },
        "compilation": {
            "compiled_forward_links": primary_compile_stats["compiled_forward_links"],
            "compiled_inverse_links": primary_compile_stats["compiled_inverse_links"],
            "compiled_entries": primary_compile_stats["compiled_entries"],
            "active_spellings": primary_compile_stats["active_spellings"],
        },
        "exemplar_stats": {
            "total_requests": len(primary_records),
            "unique_exemplars": unique_exemplars,
            "repeated_exemplar_requests": repeated_exemplar_requests,
            "unique_exemplar_requests": unique_exemplar_requests,
        },
        "j107_comparison": j107_cmp,
        "summary": {
            "primary": primary_sum,
            "diversity_only": {
                "total_calls": diversity_calls,
                "max_calls_per_request": diversity_max,
                "parity_mismatches": diversity_mismatches,
            },
            "ascending": {
                "order": list(range(n_actions)),
                "total_calls": ascending_calls,
                "exact_parity": ascending_parity,
            },
            "best_fixed": best_fixed,
            "savings_vs_best_fixed": savings_vs_best_fixed,
            "by_state": _by_state_summary(primary_records, "trace"),
        },
        "all_fixed_orders": all_fixed_orders,
        "gates": gates,
        "disclosure": (
            "Fixed 4-action hub-and-leaf topology with prefiltered known J100 "
            "anonymous evidence (83 bidirectional links / 166 directed keys) and "
            "a local suffix spelling prior (lengths 1, 2, 3) fitted only on the "
            "120 familiar local vocabulary words. Isolates the goal-probing "
            "stage on 330 J107 external exemplar requests (no answer execution, "
            "no visual claims, no unseen performance or corruption claim)."
        ),
        "requests": compact_requests,
    }


def write_outputs(report: dict[str, Any]) -> None:
    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(report, separators=(",", ":"), ensure_ascii=False) + "\n"
    size = len(raw.encode("utf-8"))
    if size > MAX_JSON_BYTES:
        raise ValueError(f"JSON report exceeds {MAX_JSON_BYTES} bytes: {size}")
    OUT_JSON_PATH.write_text(raw, encoding="utf-8")

    cfg = report["config"]
    s = report["summary"]
    p = s["primary"]
    d = s["diversity_only"]
    a = s["ascending"]
    bf = s["best_fixed"]
    ex = report["exemplar_stats"]
    g = report["gates"]

    lines = [
        "# J116 Goal Order (Isolating Suffix-Scored Unfamiliar-Goal Probing)",
        "",
        "Loads J91 once (seeds 23/25/31), runs 240 probes over 120 local words, recomputes J100's 83 clean anonymous bidirectional links as an opaque lookup only, and builds the J115 local suffix index from the 120 familiar words. Evaluates the goal-probing stage on all 330 J107 external requests (+1 cyclic atlas, cold per request).",
        "",
        "## Startup (Separate from Query Calls)",
        f"- `startup_lookups` (local hub bags): `{cfg['startup_lookups']}`",
        f"- `startup_local_estimate_calls` (local vocab suffix index): `{cfg['startup_local_estimate_calls']}`",
        f"- Familiar words per inferred state: `{report['startup_suffix_counts']}`",
        "",
        "## Summary",
        "| Arm | Calls | Max/req | Supported | Abstain | Miss misclass |",
        "|---|---:|---:|---:|---:|---:|",
        f"| primary (suffix-ordered) | {p['total_calls']} | {p['max_calls_per_request']} | {p['supported']} | {p['abstain']} | {p['miss_misclassified']} |",
        f"| diversity_only (scores=0) | {d['total_calls']} | {d['max_calls_per_request']} | - | - | - |",
        f"| ascending J107 {a['order']} | {a['total_calls']} | - | - | - | - |",
        f"| best_fixed (oracle) {bf['order']} | {bf['total_calls']} | {bf['max_calls_per_request']} | - | - | {bf['miss_misclassified']} |",
        "",
        f"- Savings vs best fixed order: `{s['savings_vs_best_fixed']}` calls",
        f"- J107 parity: `{report['j107_comparison']}`",
        f"- Exemplars: `{ex['unique_exemplars']}` unique, `{ex['repeated_exemplar_requests']}` repeated-exemplar requests, `{ex['unique_exemplar_requests']}` unique-exemplar requests",
        "",
        "## By Inferred State (Primary)",
        "| State | Requests | Calls |",
        "|---|---:|---:|",
        *[f"| {k} | {v['count']} | {v['calls']} |" for k, v in s["by_state"].items()],
        "",
        "## All 24 Fixed Action Orders",
        "| Order | Calls | Max/req | Parity mismatches | Miss misclass |",
        "|---|---:|---:|---:|---:|",
        *[
            f"| {e['order']} | {e['total_calls']} | {e['max_calls_per_request']} | {e['parity_mismatches']} | {e['miss_misclassified']} |"
            for e in sorted(report["all_fixed_orders"], key=lambda x: (x["total_calls"], x["order"]))
        ],
        "",
        "## Gates",
        *[f"- `{k}`: `{v}`" for k, v in g.items()],
        "",
        "## Disclosure",
        report["disclosure"],
        "",
    ]
    OUT_MD_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="J116 goal-order benchmark.")
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    report = run_benchmark(args.data_root)
    write_outputs(report)
    print(json.dumps({
        "passed": report["gates"]["passed"],
        "gates": report["gates"],
        "primary_calls": report["summary"]["primary"]["total_calls"],
        "diversity_calls": report["summary"]["diversity_only"]["total_calls"],
        "ascending_calls": report["summary"]["ascending"]["total_calls"],
        "best_fixed": report["summary"]["best_fixed"],
        "savings_vs_best_fixed": report["summary"]["savings_vs_best_fixed"],
        "json_bytes": OUT_JSON_PATH.stat().st_size,
    }, indent=2))


if __name__ == "__main__":
    main()

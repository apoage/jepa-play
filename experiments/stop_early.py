"""Adaptive stop-early retrieval: how many lookup calls can we skip? (J35)

Rung 5 variable placement round 2. J34's 4 middle-only queries missed endpoint
maps. Here we interleave placement queries per local pair:
  for (a, b) in ((0,0), (0,1), (1,0), (1,1)):
      try middle, then first, then last.

Arms on identical shuffled queries (448 per seed, fresh seeds 41, 42, 43):
  - primary (adaptive stop-early): sequential unmodified ActionStore.lookup
    calls in interleaved order. After each newly retrieved distinct ID, rerank
    all placements of all distinct IDs returned so far for THIS query only, and
    stop immediately at the first unique acceptable plan. Duplicates/misses
    consume one call without triggering a rerank. Never infers absence from
    store size.
  - control (full_12): separate actual 12 calls per unresolved goal in the
    same order, reranking once at the end.
  - prefix_4 (diagnostic, derived from control trace): fixed prefix of the
    first 4 interleaved calls from the control trace (no new physical calls)
    with full reranking of that prefix.

This measures physical store lookup calls only, not wall-clock time.

Limitations (disclosed): tiny fixed length-3 grammar, 8-entry linear-scan
store with opaque IDs, known k=2 local clusters, orthogonality prior (W.T
inverse), mixture dependence (stopping savings depend on the mix of
resolvable vs absent/unresolved queries), and risk of early false accept if
a wrong plan passes the cutoff before the true map is retrieved.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from experiments.action_position import (
    ABS_PER_POSITION,
    EXT_PER_POSITION,
    LOCAL_L3_COUNT,
    POSITIONS,
    align_position_pick,
    check_no_alternatives_all_positions,
    dedup_retrieved,
    generate_position_queries,
    placement_lookup_key,
    rerank_all_placements,
    run_local_stages,
)
from experiments.hidden_maps import (
    best_label_permutation,
    fit_ridge_maps,
    generate_dataset,
    spectral_partition,
)
from experiments.horizon import (
    ABSTAIN,
    MAX_LENGTH,
    NOISE_STD,
    RIDGE,
    SIGMA,
    TIE,
    TIE_ATOL,
    compute_cutoffs,
    compute_loo_residuals,
)
from experiments.missing_action import (
    LOCAL_PAIRS,
    N_EXT_INDEXED,
    N_EXT_PER_MAP,
    ActionStore,
    build_external_system,
    check_disjointness,
)

SEEDS = (41, 42, 43)
INTERLEAVED_POSITIONS: tuple[str, ...] = ("middle", "first", "last")
INTERLEAVED_SCHEDULE: tuple[tuple[tuple[int, int], str], ...] = tuple(
    (pair, pos) for pair in LOCAL_PAIRS for pos in INTERLEAVED_POSITIONS
)
SETS_ORDER: tuple[str, ...] = (
    "ext_first",
    "ext_middle",
    "ext_last",
    "abs_first",
    "abs_middle",
    "abs_last",
    "local_l3",
)
PREFIX_LEN = 4
MAX_CALLS = len(INTERLEAVED_SCHEDULE)  # 12
COMPARISONS_PER_CALL = N_EXT_INDEXED  # 8
PLANS_PER_MAP = len(POSITIONS) * len(LOCAL_PAIRS)  # 12


def run_stop_early_arms(
    starts: np.ndarray,
    goals: np.ndarray,
    local_maps: jnp.ndarray,
    cutoffs: dict[int, float],
    store: ActionStore,
    tie_atol: float = TIE_ATOL,
) -> dict[str, Any]:
    """Run primary (stop-early), control (full 12), and derived prefix_4."""
    n = starts.shape[0]
    local = jnp.asarray(local_maps, dtype=jnp.float64)
    local_np = np.asarray(local_maps, dtype=np.float64)
    cutoff_l3 = float(cutoffs[3])

    base_picks, base_routes, base_res, unresolved = run_local_stages(
        starts, goals, local, cutoffs, tie_atol=tie_atol
    )

    # --- Primary: adaptive stop-early ---
    p_picks = list(base_picks)
    p_routes = list(base_routes)
    p_res = list(base_res)
    p_calls = [0] * n
    p_per_call_ids: list[list[str | None]] = [[] for _ in range(n)]
    p_rerank_calls = [0] * n
    p_cand_evals = [0] * n

    before_p = store.lookup_calls if unresolved else 0
    for i in unresolved:
        s = starts[i]
        g = goals[i]
        seen: set[str] = set()
        unique_ids: list[str] = []
        unique_maps: list[np.ndarray] = []
        call_ids: list[str | None] = []
        reranks = 0
        cand_evals = 0
        accepted = False
        last_pick = ABSTAIN
        last_route = "EXT_MISS"
        last_res = 0.0

        for (a, b), pos in INTERLEAVED_SCHEDULE:
            desired_in, desired_out = placement_lookup_key(s, g, local_np[a], local_np[b], pos)
            res = store.lookup(desired_in, desired_out)
            if res is None:
                call_ids.append(None)
                continue
            oid, w_r = res
            call_ids.append(oid)
            if oid in seen:
                continue
            seen.add(oid)
            unique_ids.append(oid)
            unique_maps.append(w_r)
            reranks += 1
            cand_evals += PLANS_PER_MAP * len(unique_ids)
            last_pick, last_route, last_res = rerank_all_placements(
                s, g, local, unique_ids, unique_maps, cutoff_l3, tie_atol=tie_atol
            )
            if last_pick not in (ABSTAIN, TIE):
                accepted = True
                break

        p_calls[i] = len(call_ids)
        p_per_call_ids[i] = call_ids
        p_rerank_calls[i] = reranks
        p_cand_evals[i] = cand_evals
        if accepted:
            p_picks[i] = last_pick
            p_routes[i] = last_route
            p_res[i] = last_res
        elif not unique_ids:
            p_picks[i] = ABSTAIN
            p_routes[i] = "EXT_MISS"
            p_res[i] = 0.0
        else:
            p_picks[i] = last_pick
            p_routes[i] = last_route
            p_res[i] = last_res

    phys_p = (store.lookup_calls - before_p) if unresolved else 0

    # --- Control: separate actual 12 calls in same interleaved order ---
    c_picks = list(base_picks)
    c_routes = list(base_routes)
    c_res = list(base_res)
    c_calls = [0] * n
    c_per_call_ids: list[list[str | None]] = [[] for _ in range(n)]
    c_rerank_calls = [0] * n
    c_cand_evals = [0] * n

    # --- Diagnostic: fixed prefix of first 4 calls from control trace ---
    d_picks = list(base_picks)
    d_routes = list(base_routes)
    d_res = list(base_res)
    d_calls = [0] * n
    d_rerank_calls = [0] * n
    d_cand_evals = [0] * n

    before_c = store.lookup_calls if unresolved else 0
    for i in unresolved:
        s = starts[i]
        g = goals[i]
        raw_returns: list[tuple[str, np.ndarray]] = []
        prefix_returns: list[tuple[str, np.ndarray]] = []
        call_ids: list[str | None] = []

        for step_idx, ((a, b), pos) in enumerate(INTERLEAVED_SCHEDULE):
            desired_in, desired_out = placement_lookup_key(s, g, local_np[a], local_np[b], pos)
            res = store.lookup(desired_in, desired_out)
            if res is None:
                call_ids.append(None)
            else:
                call_ids.append(res[0])
                raw_returns.append(res)
                if step_idx < PREFIX_LEN:
                    prefix_returns.append(res)

        c_calls[i] = len(call_ids)
        c_per_call_ids[i] = call_ids
        unique_ids, unique_maps = dedup_retrieved(raw_returns)
        if unique_ids:
            c_rerank_calls[i] = 1
            c_cand_evals[i] = PLANS_PER_MAP * len(unique_ids)
            c_picks[i], c_routes[i], c_res[i] = rerank_all_placements(
                s, g, local, unique_ids, unique_maps, cutoff_l3, tie_atol=tie_atol
            )
        else:
            c_picks[i], c_routes[i], c_res[i] = ABSTAIN, "EXT_MISS", 0.0

        d_calls[i] = PREFIX_LEN
        pre_ids, pre_maps = dedup_retrieved(prefix_returns)
        if pre_ids:
            d_rerank_calls[i] = 1
            d_cand_evals[i] = PLANS_PER_MAP * len(pre_ids)
            d_picks[i], d_routes[i], d_res[i] = rerank_all_placements(
                s, g, local, pre_ids, pre_maps, cutoff_l3, tie_atol=tie_atol
            )
        else:
            d_picks[i], d_routes[i], d_res[i] = ABSTAIN, "EXT_MISS", 0.0

    phys_c = (store.lookup_calls - before_c) if unresolved else 0

    return {
        "primary": {
            "picks": p_picks,
            "routes": p_routes,
            "residuals": p_res,
            "calls": p_calls,
            "per_call_ids": p_per_call_ids,
            "rerank_calls": p_rerank_calls,
            "cand_evals": p_cand_evals,
            "physical_calls": phys_p,
        },
        "control": {
            "picks": c_picks,
            "routes": c_routes,
            "residuals": c_res,
            "calls": c_calls,
            "per_call_ids": c_per_call_ids,
            "rerank_calls": c_rerank_calls,
            "cand_evals": c_cand_evals,
            "physical_calls": phys_c,
        },
        "prefix_4": {
            "picks": d_picks,
            "routes": d_routes,
            "residuals": d_res,
            "calls": d_calls,
            "rerank_calls": d_rerank_calls,
            "cand_evals": d_cand_evals,
            "physical_calls": 0,  # derived from control trace
        },
    }


def _align_call_ids(
    call_ids: list[str | None],
    opaque_to_true: dict[str, int],
) -> list[str | None]:
    return [f"e{opaque_to_true[oid]}" if oid is not None else None for oid in call_ids]


def score_and_gate_stop_early(
    rows: list[dict[str, Any]],
    phys_calls: dict[str, int],
    data_checks_pass: bool = True,
) -> dict[str, Any]:
    """Compute metrics and gates for primary, control, and derived prefix_4."""

    def _summarize_arm(prefix: str) -> dict[str, Any]:
        by_set: dict[str, dict[str, Any]] = {}
        for sname in SETS_ORDER:
            sub = [r for r in rows if r["set"] == sname]
            calls_arr = np.asarray([r[f"{prefix}_calls"] for r in sub], dtype=np.float64)
            by_set[sname] = {
                "total": len(sub),
                "exact": sum(1 for r in sub if r[f"{prefix}_pick"] == r["truth"]),
                "abstain": sum(1 for r in sub if r[f"{prefix}_pick"] in (ABSTAIN, TIE)),
                "wrong": sum(
                    1 for r in sub if r[f"{prefix}_pick"] not in (ABSTAIN, TIE, r["truth"])
                ),
                "queried": sum(1 for r in sub if r[f"{prefix}_calls"] > 0),
                "calls": int(np.sum(calls_arr)),
                "map_comparisons": int(np.sum(calls_arr)) * COMPARISONS_PER_CALL,
                "median_calls": float(np.median(calls_arr)) if len(sub) else 0.0,
                "worst_calls": int(np.max(calls_arr)) if len(sub) else 0,
                "rerank_calls": sum(r[f"{prefix}_rerank_calls"] for r in sub),
                "cand_evals": sum(r[f"{prefix}_cand_evals"] for r in sub),
            }
        abs_abstain = sum(by_set[f"abs_{p}"]["abstain"] for p in POSITIONS)
        total_wrong = sum(by_set[k]["wrong"] for k in SETS_ORDER)
        max_calls = max(r[f"{prefix}_calls"] for r in rows)
        local_stage_calls = sum(
            r[f"{prefix}_calls"] for r in rows if r[f"{prefix}_route"] in ("H2", "H5")
        )
        total_calls = sum(r[f"{prefix}_calls"] for r in rows)
        total_rerank_calls = sum(r[f"{prefix}_rerank_calls"] for r in rows)
        total_cand_evals = sum(r[f"{prefix}_cand_evals"] for r in rows)
        return {
            "by_set": by_set,
            "absent_abstain": abs_abstain,
            "total_wrong": total_wrong,
            "max_calls": max_calls,
            "local_stage_calls": local_stage_calls,
            "total_calls": total_calls,
            "total_map_comparisons": total_calls * COMPARISONS_PER_CALL,
            "total_rerank_calls": total_rerank_calls,
            "total_cand_evals": total_cand_evals,
        }

    p_sum = _summarize_arm("primary")
    c_sum = _summarize_arm("control")
    d_sum = _summarize_arm("prefix4")

    picks_match = all(r["primary_pick"] == r["control_pick"] for r in rows)
    histories_are_prefixes = all(
        r["primary_call_ids"] == r["control_call_ids"][: len(r["primary_call_ids"])]
        and len(r["primary_call_ids"]) == r["primary_calls"]
        and len(r["control_call_ids"]) == r["control_calls"]
        for r in rows
    )
    ratio = (
        float(p_sum["total_calls"]) / float(c_sum["total_calls"])
        if c_sum["total_calls"] > 0
        else 1.0
    )

    gates = {
        "primary_matches_control_all": picks_match,
        "primary_histories_are_prefixes": histories_are_prefixes,
        "primary_ext_first_ge_58": p_sum["by_set"]["ext_first"]["exact"] >= 58,
        "primary_ext_middle_ge_58": p_sum["by_set"]["ext_middle"]["exact"] >= 58,
        "primary_ext_last_ge_58": p_sum["by_set"]["ext_last"]["exact"] >= 58,
        "primary_local_l3_ge_60": p_sum["by_set"]["local_l3"]["exact"] >= 60,
        "control_ext_first_ge_58": c_sum["by_set"]["ext_first"]["exact"] >= 58,
        "control_ext_middle_ge_58": c_sum["by_set"]["ext_middle"]["exact"] >= 58,
        "control_ext_last_ge_58": c_sum["by_set"]["ext_last"]["exact"] >= 58,
        "control_local_l3_ge_60": c_sum["by_set"]["local_l3"]["exact"] >= 60,
        "primary_absent_abstain_192": p_sum["absent_abstain"] == 192,
        "control_absent_abstain_192": c_sum["absent_abstain"] == 192,
        "primary_wrong_eq_0": p_sum["total_wrong"] == 0,
        "control_wrong_eq_0": c_sum["total_wrong"] == 0,
        "primary_local_calls_eq_0": p_sum["local_stage_calls"] == 0,
        "control_local_calls_eq_0": c_sum["local_stage_calls"] == 0,
        "data_checks_pass": data_checks_pass,
        "primary_calls_le_75pct_control": p_sum["total_calls"] * 4 <= c_sum["total_calls"] * 3,
        "primary_max_calls_le_12": p_sum["max_calls"] <= MAX_CALLS,
        "control_max_calls_le_12": c_sum["max_calls"] <= MAX_CALLS,
        "primary_physical_calls_match": phys_calls["primary"] == p_sum["total_calls"],
        "control_physical_calls_match": phys_calls["control"] == c_sum["total_calls"],
    }
    return {
        "primary": p_sum,
        "control": c_sum,
        "prefix_4": d_sum,
        "primary_vs_control_call_ratio": ratio,
        "gates": gates,
        "all_gates_pass": all(gates.values()),
    }


def run_seed(seed: int) -> dict[str, Any]:
    data = generate_dataset(seed=seed)
    x_demo = data["x_demo"]
    y_demo = data["y_demo"]
    demo_labels = data["demo_labels"]
    true_local_maps = data["maps"]

    cluster_ids = spectral_partition(x_demo, y_demo, sigma=SIGMA)
    local_maps = fit_ridge_maps(x_demo, y_demo, cluster_ids, ridge=RIDGE)
    loo_residuals = compute_loo_residuals(x_demo, y_demo, cluster_ids, ridge=RIDGE)
    base_q95, cutoffs = compute_cutoffs(loo_residuals, max_horizon=MAX_LENGTH)

    true_ext_maps, true_absent_map, store, opaque_to_true, ext_x, ext_y = build_external_system(
        seed=seed, dim=x_demo.shape[1]
    )
    queries = generate_position_queries(
        seed=seed,
        true_local_maps=true_local_maps,
        true_ext_maps=true_ext_maps,
        true_absent_map=true_absent_map,
        dim=x_demo.shape[1],
        noise_std=NOISE_STD,
    )

    disjoint = check_disjointness(
        np.vstack((x_demo, ext_x)),
        np.vstack((y_demo, ext_y)),
        queries["starts"],
        queries["goals"],
        queries["intermediates"],
    )
    alt_check = check_no_alternatives_all_positions(
        queries["starts"],
        queries["noiseless_goals"],
        queries["sets"],
        true_local_maps,
        true_ext_maps,
    )
    data_checks_pass = (not any(disjoint.values())) and (not any(alt_check.values()))

    arms = run_stop_early_arms(
        queries["starts"], queries["goals"], local_maps, cutoffs, store=store
    )

    swap, cluster_correct = best_label_permutation(cluster_ids, demo_labels)
    rows: list[dict[str, Any]] = []
    for i in range(len(queries["truths"])):
        ext_idx = queries["true_ext_idx"][i]
        rows.append(
            {
                "set": queries["sets"][i],
                "truth": queries["truths"][i],
                "true_ext": f"e{ext_idx}" if ext_idx is not None else None,
                "primary_pick": align_position_pick(arms["primary"]["picks"][i], swap, opaque_to_true),
                "primary_route": arms["primary"]["routes"][i],
                "primary_res": round(float(arms["primary"]["residuals"][i]), 8),
                "primary_calls": arms["primary"]["calls"][i],
                "primary_call_ids": _align_call_ids(arms["primary"]["per_call_ids"][i], opaque_to_true),
                "primary_rerank_calls": arms["primary"]["rerank_calls"][i],
                "primary_cand_evals": arms["primary"]["cand_evals"][i],
                "control_pick": align_position_pick(arms["control"]["picks"][i], swap, opaque_to_true),
                "control_route": arms["control"]["routes"][i],
                "control_res": round(float(arms["control"]["residuals"][i]), 8),
                "control_calls": arms["control"]["calls"][i],
                "control_call_ids": _align_call_ids(arms["control"]["per_call_ids"][i], opaque_to_true),
                "control_rerank_calls": arms["control"]["rerank_calls"][i],
                "control_cand_evals": arms["control"]["cand_evals"][i],
                "prefix4_pick": align_position_pick(arms["prefix_4"]["picks"][i], swap, opaque_to_true),
                "prefix4_route": arms["prefix_4"]["routes"][i],
                "prefix4_res": round(float(arms["prefix_4"]["residuals"][i]), 8),
                "prefix4_calls": arms["prefix_4"]["calls"][i],
                "prefix4_rerank_calls": arms["prefix_4"]["rerank_calls"][i],
                "prefix4_cand_evals": arms["prefix_4"]["cand_evals"][i],
            }
        )

    phys_calls = {
        "primary": arms["primary"]["physical_calls"],
        "control": arms["control"]["physical_calls"],
        "prefix_4": 0,
    }
    scored = score_and_gate_stop_early(rows, phys_calls, data_checks_pass=data_checks_pass)

    return {
        "seed": seed,
        "swap": swap,
        "cluster_correct": cluster_correct,
        "cluster_total": int(demo_labels.shape[0]),
        "base_q95_rad": base_q95,
        "cutoffs_rad": {str(k): v for k, v in cutoffs.items()},
        "disjoint_check": disjoint,
        "alternative_check": alt_check,
        "data_checks_pass": data_checks_pass,
        "physical_lookup_calls": phys_calls,
        "physical_map_comparisons": {
            "primary": phys_calls["primary"] * COMPARISONS_PER_CALL,
            "control": phys_calls["control"] * COMPARISONS_PER_CALL,
            "prefix_4": 0,
        },
        "primary": scored["primary"],
        "control": scored["control"],
        "prefix_4": scored["prefix_4"],
        "primary_vs_control_call_ratio": scored["primary_vs_control_call_ratio"],
        "gates": scored["gates"],
        "all_gates_pass": scored["all_gates_pass"],
        "rows": rows,
    }


def write_markdown_report(summary: dict[str, Any], out_path: Path) -> None:
    lines = [
        "# J35 Stop-Early Retrieval: How Many Lookup Calls Can We Skip?",
        "",
        "Interleaved placement schedule over local pairs `(0,0), (0,1), (1,0), (1,1)`, "
        "trying `middle`, then `first`, then `last` for each pair. Only queries unresolved "
        "after local H=2 and H=5 access the store. This measures physical store calls only, "
        "not wall-clock speedup.",
        "",
        f"- **Backend:** `{summary['backend']}`",
        f"- **Seeds:** `{summary['seeds']}`",
        f"- **All seeds pass:** `{summary['all_seeds_pass']}`",
        f"- **Config:** `dim=12`, `n_local_per_map=96`, `n_ext_indexed={N_EXT_INDEXED}`, "
        f"`n_ext_per_map={N_EXT_PER_MAP}`, `queries=448` (64 ext + 64 abs per position, 64 local L=3), "
        f"`sigma={SIGMA}`, `ridge={RIDGE}`, `noise_std={NOISE_STD}`, `tie_atol={TIE_ATOL}`",
        "",
    ]
    for r in summary["results"]:
        ratio_pct = 100.0 * r["primary_vs_control_call_ratio"]
        lines.extend(
            [
                f"## Seed {r['seed']} (pass=`{r['all_gates_pass']}`, data=`{r['data_checks_pass']}`)",
                "",
                f"- Cluster recovery: `{r['cluster_correct']}/{r['cluster_total']}` (swap=`{r['swap']}`)",
                f"- Base LOO q95: `{r['base_q95_rad']:.6f}` rad; L3 cutoff: `{r['cutoffs_rad']['3']:.6f}` rad",
                f"- Physical lookup calls: primary=`{r['physical_lookup_calls']['primary']}` "
                f"({ratio_pct:.1f}% of control), control=`{r['physical_lookup_calls']['control']}`",
                f"- 8-entry map comparisons: primary=`{r['physical_map_comparisons']['primary']}`, "
                f"control=`{r['physical_map_comparisons']['control']}`",
                f"- Rerank work (separate from query budget): primary=`{r['primary']['total_rerank_calls']}` "
                f"reranks / `{r['primary']['total_cand_evals']}` candidate plans; "
                f"control=`{r['control']['total_rerank_calls']}` reranks / "
                f"`{r['control']['total_cand_evals']}` candidate plans; "
                f"prefix_4 (derived, 0 new physical calls)=`{r['prefix_4']['total_rerank_calls']}` reranks / "
                f"`{r['prefix_4']['total_cand_evals']}` candidate plans",
                f"- Disjoint check: `{r['disjoint_check']}`",
                f"- Alternative-plan check: `{r['alternative_check']}`",
                "",
                "| Arm | Set | Total | Exact | Abstain/Tie | Wrong | Calls | Map Cmp | Med | Worst | Reranks | Cand Evals |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for arm_name in ("primary", "control", "prefix_4"):
            for sname in SETS_ORDER:
                p = r[arm_name]["by_set"][sname]
                lines.append(
                    f"| {arm_name} | {sname} | {p['total']} | {p['exact']} | {p['abstain']} | "
                    f"{p['wrong']} | {p['calls']} | {p['map_comparisons']} | "
                    f"{p['median_calls']:.1f} | {p['worst_calls']} | "
                    f"{p['rerank_calls']} | {p['cand_evals']} |"
                )
        lines.append("")
    lines.extend(
        [
            "## Reproduction",
            "",
            "```bash",
            "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.stop_early",
            "OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_stop_early.py",
            "```",
            "",
            "## Limitations and Risks",
            "",
            "- **Orthogonality prior:** lookup keys use `W.T` as inverse for local actions.",
            "- **Tiny search space:** fixed length-3 grammar (`{r-a-b, a-r-b, a-b-r}` and local `H<=5`) "
            "with an 8-entry linear-scan store and opaque IDs.",
            "- **Mixture dependence:** overall call ratio depends on the fraction of resolvable "
            "queries (which can stop early) vs absent queries (which must exhaust all 12 calls).",
            "- **Risk of early false accept:** stopping at the first unique acceptable plan could "
            "accept a spurious match before a better true map is retrieved if the cutoff is too loose "
            "or maps collide. No such false accepts occurred on seeds 41-43.",
            "- **Lookup counts are not wall time:** rerank work is reported separately from query budget.",
            "",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    jax.config.update("jax_enable_x64", True)
    results = [run_seed(s) for s in SEEDS]
    summary = {
        "experiment": "J35-stop-early",
        "backend": jax.default_backend(),
        "seeds": list(SEEDS),
        "config": {
            "dim": 12,
            "n_local_per_map": 96,
            "n_ext_indexed": N_EXT_INDEXED,
            "n_ext_per_map": N_EXT_PER_MAP,
            "ext_per_position": EXT_PER_POSITION,
            "abs_per_position": ABS_PER_POSITION,
            "local_l3_count": LOCAL_L3_COUNT,
            "sigma": SIGMA,
            "ridge": RIDGE,
            "noise_std": NOISE_STD,
            "tie_atol": TIE_ATOL,
            "prefix_len": PREFIX_LEN,
            "max_calls": MAX_CALLS,
            "comparisons_per_call": COMPARISONS_PER_CALL,
            "schedule": [[list(pair), pos] for pair, pos in INTERLEAVED_SCHEDULE],
        },
        "all_seeds_pass": all(r["all_gates_pass"] for r in results),
        "results": results,
    }
    out_dir = Path("notes/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "stop-early.json"
    md_path = out_dir / "stop-early.md"
    # Drop redundant per-row prefix4 fields after scoring to keep JSON <800KB.
    for r in results:
        for row in r["rows"]:
            for k in ("prefix4_route", "prefix4_res", "prefix4_calls", "prefix4_rerank_calls", "prefix4_cand_evals"):
                row.pop(k, None)
    json_path.write_text(json.dumps(summary, separators=(",", ":")), encoding="utf-8")
    write_markdown_report(summary, md_path)
    print(f"Wrote {json_path} ({json_path.stat().st_size} bytes) and {md_path}")
    for r in results:
        print(
            f"seed={r['seed']} pass={r['all_gates_pass']} "
            f"primary_calls={r['physical_lookup_calls']['primary']} "
            f"control_calls={r['physical_lookup_calls']['control']} "
            f"ratio={r['primary_vs_control_call_ratio']:.3f}"
        )


if __name__ == "__main__":
    main()

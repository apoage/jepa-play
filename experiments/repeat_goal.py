"""Repeated-observation endpoint calibration for near-miss absent actions (J37).

R4/R5 near-absent round 2. J36 had 135 shared false accepts when testing a
never-indexed near variant M0 @ R (angle=0.06 rad) with a single noisy goal
observation and length-scaled L3 cutoff. Here we test whether 4 independent
noisy endpoint observations plus an endpoint-only post-filter veto at the
training-only base_q95 threshold can separate near-absent actions from
positives without tuning or extra retrieval.

Reuses J36 `experiments/near_miss.py` and J35 `run_stop_early_arms` unchanged
on 48 matched triplets (144 shuffled queries) per fresh seed (47, 48, 49).

Limitations (disclosed): requires 4x independent endpoint observations (cost
of extra independent evidence); endpoint-only base_q95 veto is a heuristic
that ignores accumulated fit error; synthetic strict action-identity check
(not general safe planning); single angle/map (0.06 rad); tiny fixed length-3
grammar; orthogonality prior (W.T inverse); 8-entry linear-scan store.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from experiments.action_position import align_position_pick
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
    N_EXT_INDEXED,
    N_EXT_PER_MAP,
    build_external_system,
)
from experiments.near_miss import (
    NEAR_ANGLE_RAD,
    QUERY_CLASSES,
    REPETITIONS,
    build_near_variant,
    check_disjointness,
    check_no_alternatives_all_positions,
    generate_near_miss_queries,
)
from experiments.stop_early import (
    COMPARISONS_PER_CALL,
    INTERLEAVED_SCHEDULE,
    MAX_CALLS,
    run_stop_early_arms,
)

SEEDS = (47, 48, 49)
N_EXTRA_OBS = 3
N_TOTAL_OBS = 1 + N_EXTRA_OBS
ARM_NAMES: tuple[str, ...] = ("obs4_veto", "obs4_raw", "obs1_veto", "obs1_raw")


def unit_normalize_jax(x: np.ndarray | jnp.ndarray, axis: int = -1) -> jnp.ndarray:
    """Normalize vector(s) to unit norm in JAX (x64 when enabled)."""
    arr = jnp.asarray(x)
    return arr / jnp.linalg.norm(arr, axis=axis, keepdims=True)


def generate_repeated_observations(
    seed: int,
    queries: dict[str, Any],
    n_extra: int = N_EXTRA_OBS,
    noise_std: float = NOISE_STD,
) -> dict[str, Any]:
    """Draw 3 further independent Gaussian noise vectors per triplet and normalize.

    Noise shape is (48, 3, 12) from default_rng(seed + 6000), indexed by
    triplet_id so all three classes in a triplet share matched noise.
    Observation 1 is the exact J36 noisy goal.
    """
    triplet_ids = np.asarray(queries["triplet_ids"], dtype=np.int64)
    n_triplets = int(np.max(triplet_ids)) + 1
    noiseless = jnp.asarray(queries["noiseless_goals"])
    obs1 = jnp.asarray(queries["goals"])
    dim = int(noiseless.shape[1])

    rng = np.random.default_rng(seed + 6000)
    extra_noise = noise_std * rng.standard_normal((n_triplets, n_extra, dim))
    extra_noise_by_q = jnp.asarray(extra_noise[triplet_ids])  # (N, 3, dim)

    extra_obs = unit_normalize_jax(noiseless[:, None, :] + extra_noise_by_q, axis=-1)
    all_obs = jnp.concatenate([obs1[:, None, :], extra_obs], axis=1)  # (N, 4, dim)
    obs4_mean = unit_normalize_jax(jnp.mean(all_obs, axis=1), axis=-1)

    return {
        "obs1": np.asarray(obs1, dtype=np.float64),
        "extra_obs": np.asarray(extra_obs, dtype=np.float64),
        "obs4_mean": np.asarray(obs4_mean, dtype=np.float64),
    }


def apply_endpoint_veto(
    pick: str,
    residual: float,
    threshold: float,
) -> str:
    """Veto any accepted plan whose unrounded final angular residual exceeds threshold.

    Never revives refusals (ABSTAIN or TIE).
    """
    if pick in (ABSTAIN, TIE):
        return pick
    if float(residual) > float(threshold):
        return ABSTAIN
    return pick


def paired_counts(rows, arm):
    """Compare exact positives and correct refusals with the single-view veto."""
    counts = {c: dict(gains=0, losses=0, both_good=0, both_bad=0) for c in QUERY_CLASSES}
    for row in rows:
        kind = row["class"]
        good = (row["truth"],) if kind == "positive" else (ABSTAIN, TIE)
        before = row["obs1_veto_pick"] in good
        after = row[arm + "_pick"] in good
        key = (("both_bad", "gains"), ("losses", "both_good"))[before][after]
        counts[kind][key] += 1
    return counts


def score_and_gate_repeat_goal(
    rows: list[dict[str, Any]],
    phys_calls: dict[str, int],
    data_checks_pass: bool = True,
) -> dict[str, Any]:
    """Independently compute counts, paired diffs vs obs1_veto, and pass gates."""

    def _summarize_arm(arm: str, call_key: str) -> dict[str, Any]:
        by_class: dict[str, dict[str, Any]] = {}
        for cname in QUERY_CLASSES:
            sub = [r for r in rows if r["class"] == cname]
            calls_arr = np.asarray([r[call_key] for r in sub], dtype=np.float64)
            exact = sum(1 for r in sub if r[f"{arm}_pick"] == r["truth"])
            refused = sum(1 for r in sub if r[f"{arm}_pick"] in (ABSTAIN, TIE))
            wrong = sum(
                1 for r in sub if r[f"{arm}_pick"] not in (ABSTAIN, TIE, r["truth"])
            )
            mistaken_for_pos = (
                sum(1 for r in sub if r[f"{arm}_pick"] == r["pos_truth"])
                if cname != "positive"
                else 0
            )
            by_class[cname] = {
                "total": len(sub),
                "exact": exact,
                "refused": refused,
                "wrong": wrong,
                "mistaken_for_positive": mistaken_for_pos,
                "calls": int(np.sum(calls_arr)),
                "median_calls": float(np.median(calls_arr)) if len(sub) else 0.0,
                "max_calls": int(np.max(calls_arr)) if len(sub) else 0,
            }
        total_wrong = sum(by_class[c]["wrong"] for c in QUERY_CLASSES)
        total_calls = sum(by_class[c]["calls"] for c in QUERY_CLASSES)
        phys_key = "obs4" if arm.startswith("obs4") else "obs1"
        gates = {
            "positive_exact_ge_44": by_class["positive"]["exact"] >= 44,
            "far_absent_refused_48": by_class["far_absent"]["refused"] == 48,
            "near_absent_refused_48": by_class["near_absent"]["refused"] == 48,
            "zero_accepted_wrong": total_wrong == 0,
            "data_checks_pass": data_checks_pass,
            "physical_calls_match": phys_calls[phys_key] == total_calls,
        }
        return {
            "by_class": by_class,
            "total_wrong": total_wrong,
            "total_calls": total_calls,
            "gates": gates,
            "pass": all(gates.values()),
        }

    arm_summaries = {
        "obs4_veto": _summarize_arm("obs4_veto", "obs4_calls"),
        "obs4_raw": _summarize_arm("obs4_raw", "obs4_calls"),
        "obs1_veto": _summarize_arm("obs1_veto", "obs1_calls"),
        "obs1_raw": _summarize_arm("obs1_raw", "obs1_calls"),
    }

    paired_vs_obs1_veto = paired_counts(rows, "obs4_veto")
    return {
        "arms": arm_summaries,
        "paired_obs4_veto_vs_obs1_veto": paired_vs_obs1_veto,
        "primary_pass": arm_summaries["obs4_veto"]["pass"],
        "all_arms_pass": all(arm_summaries[a]["pass"] for a in ARM_NAMES),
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
    near_map = build_near_variant(true_ext_maps[0], angle_rad=NEAR_ANGLE_RAD)

    queries = generate_near_miss_queries(
        seed=seed,
        true_local_maps=true_local_maps,
        true_ext_maps=true_ext_maps,
        true_absent_map=true_absent_map,
        near_map=near_map,
        dim=x_demo.shape[1],
        repetitions=REPETITIONS,
        noise_std=NOISE_STD,
    )
    rep = generate_repeated_observations(
        seed=seed,
        queries=queries,
        n_extra=N_EXTRA_OBS,
        noise_std=NOISE_STD,
    )

    demo_x = np.vstack((x_demo, ext_x))
    demo_y = np.vstack((y_demo, ext_y))
    disjoint = check_disjointness(
        demo_x,
        demo_y,
        queries["starts"],
        queries["goals"],
        queries["intermediates"],
    )
    extra_flat = rep["extra_obs"].reshape(-1, rep["extra_obs"].shape[-1])
    extra_disjoint = check_disjointness(
        demo_x,
        demo_y,
        queries["starts"],
        extra_flat,
        queries["intermediates"],
    )
    mean_disjoint = check_disjointness(
        demo_x,
        demo_y,
        queries["starts"],
        rep["obs4_mean"],
        queries["intermediates"],
    )
    disjoint_all = {
        "start_hits": disjoint["start_hits"],
        "obs1_goal_hits": disjoint["goal_hits"],
        "extra_obs_goal_hits": extra_disjoint["goal_hits"],
        "obs4_mean_goal_hits": mean_disjoint["goal_hits"],
        "intermediate_hits": disjoint["intermediate_hits"],
    }
    alt_check = check_no_alternatives_all_positions(
        queries["starts"],
        queries["noiseless_goals"],
        queries["alt_sets"],
        true_local_maps,
        true_ext_maps,
    )
    data_checks_pass = (not any(disjoint_all.values())) and (not any(alt_check.values()))

    # Run unchanged J35 stop-early arm twice (observation 1 vs 4-obs mean)
    obs1_arms = run_stop_early_arms(
        queries["starts"], rep["obs1"], local_maps, cutoffs, store=store
    )
    obs4_arms = run_stop_early_arms(
        queries["starts"], rep["obs4_mean"], local_maps, cutoffs, store=store
    )
    obs1_early = obs1_arms["primary"]
    obs4_early = obs4_arms["primary"]

    swap, cluster_correct = best_label_permutation(cluster_ids, demo_labels)
    rows: list[dict[str, Any]] = []
    for i in range(len(queries["truths"])):
        r1_raw = float(obs1_early["residuals"][i])
        p1_raw_opaque = obs1_early["picks"][i]
        p1_veto_opaque = apply_endpoint_veto(p1_raw_opaque, r1_raw, base_q95)

        r4_raw = float(obs4_early["residuals"][i])
        p4_raw_opaque = obs4_early["picks"][i]
        p4_veto_opaque = apply_endpoint_veto(p4_raw_opaque, r4_raw, base_q95)

        rows.append(
            {
                "triplet_id": int(queries["triplet_ids"][i]),
                "class": queries["classes"][i],
                "position": queries["positions"][i],
                "truth": queries["truths"][i],
                "pos_truth": queries["pos_truths"][i],
                "obs1_res": r1_raw,
                "obs1_calls": int(obs1_early["calls"][i]),
                "obs1_raw_pick": align_position_pick(p1_raw_opaque, swap, opaque_to_true),
                "obs1_veto_pick": align_position_pick(p1_veto_opaque, swap, opaque_to_true),
                "obs4_res": r4_raw,
                "obs4_calls": int(obs4_early["calls"][i]),
                "obs4_raw_pick": align_position_pick(p4_raw_opaque, swap, opaque_to_true),
                "obs4_veto_pick": align_position_pick(p4_veto_opaque, swap, opaque_to_true),
            }
        )

    phys_calls = {
        "obs1": int(obs1_early["physical_calls"]),
        "obs4": int(obs4_early["physical_calls"]),
    }
    scored = score_and_gate_repeat_goal(rows, phys_calls, data_checks_pass=data_checks_pass)

    return {
        "seed": seed,
        "swap": swap,
        "cluster_correct": cluster_correct,
        "cluster_total": int(demo_labels.shape[0]),
        "base_q95_rad": float(base_q95),
        "cutoffs_rad": {str(k): float(v) for k, v in cutoffs.items()},
        "disjoint_check": disjoint_all,
        "alternative_check": alt_check,
        "data_checks_pass": data_checks_pass,
        "physical_lookup_calls": phys_calls,
        "arms": scored["arms"],
        "paired_obs4_veto_vs_obs1_veto": scored["paired_obs4_veto_vs_obs1_veto"],
        "primary_pass": scored["primary_pass"],
        "all_arms_pass": scored["all_arms_pass"],
        "rows": rows,
    }


def write_markdown_report(summary: dict[str, Any], out_path: Path) -> None:
    lines = [
        "# J37 Repeat-Goal Endpoint Calibration",
        "",
        "R4/R5 near-absent round 2. Tests whether 4 independent noisy endpoint "
        "observations plus an endpoint-only post-filter veto at the training-only "
        "`base_q95` threshold can refuse a `0.06` rad near-absent action (`M0 @ R`) "
        "while preserving positives.",
        "",
        f"- **Backend:** `{summary['backend']}`",
        f"- **Seeds:** `{summary['seeds']}`",
        f"- **Primary arm (`obs4_veto`) all seeds pass:** `{summary['primary_all_seeds_pass']}`",
        f"- **All arms all seeds pass:** `{summary['all_seeds_pass']}`",
        f"- **Goal rule:** exact action identity across length-3 grammar (`first/middle/last` x 4 local pairs). "
        "Each arm passes independently per seed iff `positive >= 44/48`, `far_absent refused == 48/48`, "
        "`near_absent refused == 48/48`, zero accepted wrong, and all data checks pass.",
        f"- **Config:** `dim=12`, `n_local_per_map=96`, `n_ext_indexed={N_EXT_INDEXED}`, "
        f"`n_ext_per_map={N_EXT_PER_MAP}`, `triplets=48` (`144` queries), `near_angle_rad={NEAR_ANGLE_RAD}`, "
        f"`n_total_obs={N_TOTAL_OBS}` (`1` + `{N_EXTRA_OBS}` extra from `seed+6000`), "
        f"`sigma={SIGMA}`, `ridge={RIDGE}`, `noise_std={NOISE_STD}`, `tie_atol={TIE_ATOL}`, "
        f"`max_calls={MAX_CALLS}`, `comparisons_per_call={COMPARISONS_PER_CALL}`",
        "",
    ]
    for r in summary["results"]:
        verdicts = ", ".join(f"{a}=`{r['arms'][a]['pass']}`" for a in ARM_NAMES)
        lines.extend(
            [
                f"## Seed {r['seed']} ({verdicts}, data=`{r['data_checks_pass']}`)",
                "",
                f"- Cluster recovery: `{r['cluster_correct']}/{r['cluster_total']}` (swap=`{r['swap']}`)",
                f"- Base LOO q95 (veto cutoff): `{r['base_q95_rad']:.6f}` rad; L3 cutoff: `{r['cutoffs_rad']['3']:.6f}` rad",
                f"- Early-arm physical calls (shared with veto): obs1=`{r['physical_lookup_calls']['obs1']}`, obs4=`{r['physical_lookup_calls']['obs4']}`",
                f"- Disjoint check: `{r['disjoint_check']}`",
                f"- Alternative-plan check: `{r['alternative_check']}`",
                "- The J35 helper also executes unused full-search controls. Additional calls "
                + ", ".join(f"{obs}={12 * sum(row[obs + '_calls'] > 0 for row in r['rows'])}"
                            for obs in ("obs1", "obs4")),
                "- Paired gains/losses versus obs1_veto by class",
                *(f"  - {arm} " + ", ".join(
                    f"{kind} {v['gains']}/{v['losses']}"
                    for kind, v in paired_counts(r["rows"], arm).items())
                  for arm in ARM_NAMES if arm != "obs1_veto"),
                "",
                "| Arm | Pass | Class | Total | Exact | Refused | Wrong | False Accept (Pos) | Calls | Med | Max |",
                "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for arm_name in ARM_NAMES:
            arm_res = r["arms"][arm_name]
            for cname in QUERY_CLASSES:
                c = arm_res["by_class"][cname]
                lines.append(
                    f"| {arm_name} | `{arm_res['pass']}` | {cname} | {c['total']} | {c['exact']} | "
                    f"{c['refused']} | {c['wrong']} | {c['mistaken_for_positive']} | "
                    f"{c['calls']} | {c['median_calls']:.1f} | {c['max_calls']} |"
                )
        lines.append("")
    lines.extend(
        [
            "## Reproduction",
            "",
            "```bash",
            "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.repeat_goal",
            "OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_repeat_goal.py",
            "```",
            "",
            "## Scope and Limitations",
            "",
            "- **Cost of extra independent evidence:** the primary arm requires 4 independent noisy "
            "endpoint observations per query (4x measurement cost).",
            "- **Endpoint-only heuristic:** vetoing at `base_q95` (no `sqrt(length)` scaling) assumes "
            "only one noisy endpoint and ignores accumulated fit error across the length-3 rollout.",
            "- **Synthetic strict identity:** refusing a `0.06` rad near variant is a strict "
            "action-identity criterion, not a general safe-planning benchmark.",
            "- **Single angle/map:** tested only at `0.06` rad on indexed map `0`.",
            "- **Fixed grammar, orthogonality prior, linear scan:** length-3 grammar (`first/middle/last`), "
            "`W.T` inverse prior, and 8-entry linear-scan store with opaque IDs.",
            "",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    jax.config.update("jax_enable_x64", True)
    results = [run_seed(s) for s in SEEDS]
    summary = {
        "experiment": "J37-repeat-goal",
        "backend": jax.default_backend(),
        "seeds": list(SEEDS),
        "config": {
            "dim": 12,
            "n_local_per_map": 96,
            "n_ext_indexed": N_EXT_INDEXED,
            "n_ext_per_map": N_EXT_PER_MAP,
            "repetitions": REPETITIONS,
            "near_angle_rad": NEAR_ANGLE_RAD,
            "n_extra_obs": N_EXTRA_OBS,
            "n_total_obs": N_TOTAL_OBS,
            "sigma": SIGMA,
            "ridge": RIDGE,
            "noise_std": NOISE_STD,
            "tie_atol": TIE_ATOL,
            "max_calls": MAX_CALLS,
            "comparisons_per_call": COMPARISONS_PER_CALL,
            "schedule": [[list(pair), pos] for pair, pos in INTERLEAVED_SCHEDULE],
        },
        "primary_all_seeds_pass": all(r["primary_pass"] for r in results),
        "all_seeds_pass": all(r["all_arms_pass"] for r in results),
        "results": results,
    }
    out_dir = Path("notes/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "repeat-goal.json"
    md_path = out_dir / "repeat-goal.md"
    json_path.write_text(json.dumps(summary, separators=(",", ":")), encoding="utf-8")
    write_markdown_report(summary, md_path)
    print(f"Wrote {json_path} ({json_path.stat().st_size} bytes) and {md_path}")
    for r in results:
        parts = [f"seed={r['seed']}"]
        for arm_name in ARM_NAMES:
            a = r["arms"][arm_name]
            bc = a["by_class"]
            parts.append(
                f"{arm_name}:pass={a['pass']}(pos={bc['positive']['exact']}/48,"
                f"far_ref={bc['far_absent']['refused']}/48,"
                f"near_ref={bc['near_absent']['refused']}/48)"
            )
        print(" ".join(parts))


if __name__ == "__main__":
    main()

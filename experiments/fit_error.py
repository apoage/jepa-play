"""Fit-error-aware endpoint calibration for near-miss absent actions (J38).

R4/R5 near-absent round 3/3. Reuses J37 `experiments.repeat_goal.run_seed(seed)`
unchanged exactly once per fresh seed (50, 51, 52) for all data generation,
fitting, checks, and searches. Compares three identity-blind post-filters of the
identical `obs4_raw` early proposal:
  - `leverage_veto` (primary): q * sqrt((1/4 + 3*h) / (1 + h)), h = d / (n - d - 1)
  - `base_q95_veto` (control): unchanged J37 q
  - `half_q95_veto` (control): measurement-only q / 2

Approximate Gaussian random-design regression leverage heuristic: one
observation plus one fit in the LOO reference vs. quarter observation variance
plus three fits in the proposed length-3 rollout. Heuristic only (normalized
vectors, repeated actions, correlations, ridge penalty, and ignored partition
error).

Limitations (disclosed): requires 4x independent endpoint observations (cost
of extra independent evidence); leverage cutoff is an approximation rather than
an exact bound; synthetic strict action-identity check (not general safe
planning); single angle/map (0.06 rad); tiny fixed length-3 grammar;
orthogonality prior (W.T inverse); 8-entry linear-scan store.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from experiments.horizon import (
    ABSTAIN,
    NOISE_STD,
    RIDGE,
    SIGMA,
    TIE,
    TIE_ATOL,
)
from experiments.missing_action import N_EXT_INDEXED, N_EXT_PER_MAP
from experiments.near_miss import NEAR_ANGLE_RAD, QUERY_CLASSES, REPETITIONS
from experiments.repeat_goal import (
    N_EXTRA_OBS,
    N_TOTAL_OBS,
    apply_endpoint_veto,
    run_seed,
)
from experiments.stop_early import (
    COMPARISONS_PER_CALL,
    INTERLEAVED_SCHEDULE,
    MAX_CALLS,
)

SEEDS = (50, 51, 52)
DIM = 12
N_LOCAL_PER_MAP = 96
ARM_NAMES: tuple[str, ...] = ("leverage_veto", "base_q95_veto", "half_q95_veto")


def compute_leverage_thresholds(
    base_q95_rad: float,
    dim: int = DIM,
    n_local: int = N_LOCAL_PER_MAP,
) -> dict[str, float]:
    """Compute leverage, unchanged q, and measurement-only q/2 thresholds in JAX x64."""
    q = jnp.asarray(base_q95_rad, dtype=jnp.float64)
    d = jnp.asarray(dim, dtype=jnp.float64)
    n = jnp.asarray(n_local, dtype=jnp.float64)
    h = d / (n - d - 1.0)
    scale = jnp.sqrt((0.25 + 3.0 * h) / (1.0 + h))
    return {
        "h": float(h),
        "scale": float(scale),
        "leverage_veto": float(q * scale),
        "base_q95_veto": float(q),
        "half_q95_veto": float(q * 0.5),
    }


def paired_counts_vs_base(rows: list[dict[str, Any]], arm: str) -> dict[str, dict[str, int]]:
    """Compare exact positives and correct refusals against base_q95_veto."""
    counts = {c: dict(gains=0, losses=0, both_good=0, both_bad=0) for c in QUERY_CLASSES}
    for row in rows:
        kind = row["class"]
        good = (row["truth"],) if kind == "positive" else (ABSTAIN, TIE)
        before = row["base_q95_veto_pick"] in good
        after = row[f"{arm}_pick"] in good
        key = (("both_bad", "gains"), ("losses", "both_good"))[before][after]
        counts[kind][key] += 1
    return counts


def score_and_gate_fit_error(
    rows: list[dict[str, Any]],
    phys_calls_obs4: int,
    data_checks_pass: bool,
) -> dict[str, Any]:
    """Independently compute counts, paired diffs vs base_q95_veto, and pass gates."""
    arm_summaries: dict[str, Any] = {}
    for arm in ARM_NAMES:
        by_class: dict[str, dict[str, Any]] = {}
        for cname in QUERY_CLASSES:
            sub = [r for r in rows if r["class"] == cname]
            calls_arr = np.asarray([r["obs4_calls"] for r in sub], dtype=np.float64)
            exact = sum(1 for r in sub if r[f"{arm}_pick"] == r["truth"])
            refused = sum(1 for r in sub if r[f"{arm}_pick"] in (ABSTAIN, TIE))
            wrong = sum(1 for r in sub if r[f"{arm}_pick"] not in (ABSTAIN, TIE, r["truth"]))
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
        gates = {
            "positive_exact_ge_44": by_class["positive"]["exact"] >= 44,
            "far_absent_refused_48": by_class["far_absent"]["refused"] == 48,
            "near_absent_refused_48": by_class["near_absent"]["refused"] == 48,
            "zero_accepted_wrong": total_wrong == 0,
            "data_checks_pass": data_checks_pass,
            "physical_calls_match": phys_calls_obs4 == total_calls,
        }
        arm_summaries[arm] = {
            "by_class": by_class,
            "total_wrong": total_wrong,
            "total_calls": total_calls,
            "gates": gates,
            "pass": all(gates.values()),
        }

    paired = {
        arm: paired_counts_vs_base(rows, arm)
        for arm in ARM_NAMES
        if arm != "base_q95_veto"
    }
    return {
        "arms": arm_summaries,
        "paired_vs_base_q95_veto": paired,
        "primary_pass": arm_summaries["leverage_veto"]["pass"],
        "all_arms_pass": all(arm_summaries[a]["pass"] for a in ARM_NAMES),
    }


def evaluate_seed(seed: int) -> dict[str, Any]:
    """Run unchanged J37 run_seed once and apply the three post-filters."""
    j37 = run_seed(seed)
    base_q95 = float(j37["base_q95_rad"])
    thresholds = compute_leverage_thresholds(base_q95, dim=DIM, n_local=N_LOCAL_PER_MAP)

    rows: list[dict[str, Any]] = []
    for r in j37["rows"]:
        pick_pre = r["obs4_raw_pick"]
        res = float(r["obs4_res"])
        rows.append(
            {
                "triplet_id": int(r["triplet_id"]),
                "class": r["class"],
                "position": r["position"],
                "truth": r["truth"],
                "pos_truth": r["pos_truth"],
                "obs1_calls": int(r["obs1_calls"]),
                "obs4_calls": int(r["obs4_calls"]),
                "obs4_res": res,
                "obs4_raw_pick": pick_pre,
                "leverage_veto_pick": apply_endpoint_veto(
                    pick_pre, res, thresholds["leverage_veto"]
                ),
                "base_q95_veto_pick": apply_endpoint_veto(
                    pick_pre, res, thresholds["base_q95_veto"]
                ),
                "half_q95_veto_pick": apply_endpoint_veto(
                    pick_pre, res, thresholds["half_q95_veto"]
                ),
            }
        )

    obs4_early_calls = int(j37["physical_lookup_calls"]["obs4"])
    obs1_early_calls = int(j37["physical_lookup_calls"]["obs1"])
    obs1_helper_full_search_calls = 12 * sum(r["obs1_calls"] > 0 for r in j37["rows"])
    obs4_helper_full_search_calls = 12 * sum(r["obs4_calls"] > 0 for r in j37["rows"])

    scored = score_and_gate_fit_error(
        rows,
        phys_calls_obs4=obs4_early_calls,
        data_checks_pass=bool(j37["data_checks_pass"]),
    )

    return {
        "seed": seed,
        "swap": j37["swap"],
        "cluster_correct": int(j37["cluster_correct"]),
        "cluster_total": int(j37["cluster_total"]),
        "base_q95_rad": base_q95,
        "cutoffs_rad": j37["cutoffs_rad"],
        "thresholds": thresholds,
        "disjoint_check": j37["disjoint_check"],
        "alternative_check": j37["alternative_check"],
        "data_checks_pass": bool(j37["data_checks_pass"]),
        "calls": {
            "obs4_early_calls": obs4_early_calls,
            "obs1_helper_early_calls": obs1_early_calls,
            "obs1_helper_full_search_calls": obs1_helper_full_search_calls,
            "obs4_helper_full_search_calls": obs4_helper_full_search_calls,
        },
        "arms": scored["arms"],
        "paired_vs_base_q95_veto": scored["paired_vs_base_q95_veto"],
        "primary_pass": scored["primary_pass"],
        "all_arms_pass": scored["all_arms_pass"],
        "rows": rows,
    }


def write_markdown_report(summary: dict[str, Any], out_path: Path) -> None:
    lines = [
        "# J38 Fit-Error-Aware Endpoint Calibration",
        "",
        "R4/R5 near-absent round 3/3. Reuses unchanged J37 `experiments.repeat_goal.run_seed(seed)` "
        "once per fresh seed (`50, 51, 52`) and compares three identity-blind post-filters of the "
        "identical `obs4_raw` early proposal: primary leverage heuristic "
        "`q * sqrt((1/4 + 3*h)/(1 + h))` with `h = d/(n - d - 1)`, `d=12`, `n=96`, "
        "unchanged J37 `q` (`base_q95_veto`), and measurement-only `q/2` (`half_q95_veto`).",
        "",
        f"- **Backend:** `{summary['backend']}`",
        f"- **Seeds:** `{summary['seeds']}`",
        f"- **Primary arm (`leverage_veto`) all seeds pass:** `{summary['primary_all_seeds_pass']}`",
        f"- **All arms all seeds pass:** `{summary['all_seeds_pass']}`",
        f"- **Goal rule:** exact action identity across length-3 grammar (`first/middle/last` x 4 local pairs). "
        "Each arm passes independently per seed iff `positive >= 44/48`, `far_absent refused == 48/48`, "
        "`near_absent refused == 48/48`, zero accepted wrong, and all inherited data checks pass.",
        f"- **Config:** `dim={DIM}`, `n_local_per_map={N_LOCAL_PER_MAP}`, `n_ext_indexed={N_EXT_INDEXED}`, "
        f"`n_ext_per_map={N_EXT_PER_MAP}`, `triplets=48` (`144` queries), `near_angle_rad={NEAR_ANGLE_RAD}`, "
        f"`n_total_obs={N_TOTAL_OBS}` (`1` + `{N_EXTRA_OBS}` extra from `seed+6000`), "
        f"`sigma={SIGMA}`, `ridge={RIDGE}`, `noise_std={NOISE_STD}`, `tie_atol={TIE_ATOL}`, "
        f"`max_calls={MAX_CALLS}`, `comparisons_per_call={COMPARISONS_PER_CALL}`",
        "",
    ]
    for r in summary["results"]:
        t = r["thresholds"]
        verdicts = ", ".join(f"{a}=`{r['arms'][a]['pass']}`" for a in ARM_NAMES)
        lines.extend(
            [
                f"## Seed {r['seed']} ({verdicts}, data=`{r['data_checks_pass']}`)",
                "",
                f"- Cluster recovery: `{r['cluster_correct']}/{r['cluster_total']}` (swap=`{r['swap']}`)",
                f"- Leverage parameter: `h={t['h']:.6f}`, `scale={t['scale']:.6f}`",
                f"- Thresholds (rad): `leverage_veto={t['leverage_veto']:.6f}`, "
                f"`base_q95_veto={t['base_q95_veto']:.6f}`, `half_q95_veto={t['half_q95_veto']:.6f}` "
                f"(L3 cutoff=`{r['cutoffs_rad']['3']:.6f}`)",
                f"- Early-arm physical calls (`obs4`, shared by all three post-filters): `{r['calls']['obs4_early_calls']}`",
                f"- J37 helper work (not used by J38 post-filters): "
                f"`obs1_early={r['calls']['obs1_helper_early_calls']}`, "
                f"`obs1_full_search={r['calls']['obs1_helper_full_search_calls']}`, "
                f"`obs4_full_search={r['calls']['obs4_helper_full_search_calls']}`",
                f"- Disjoint check: `{r['disjoint_check']}`",
                f"- Alternative-plan check: `{r['alternative_check']}`",
                "- Paired gains/losses versus `base_q95_veto` by class:",
                *(
                    f"  - `{arm}`: "
                    + ", ".join(
                        f"{kind} {v['gains']}/{v['losses']}"
                        for kind, v in r["paired_vs_base_q95_veto"][arm].items()
                    )
                    for arm in ARM_NAMES
                    if arm != "base_q95_veto"
                ),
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
            "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.fit_error",
            "OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_fit_error.py",
            "```",
            "",
            "## Scope and Limitations",
            "",
            "- **Synthetic scope & strict identity:** refusing a `0.06` rad near variant is a strict "
            "action-identity criterion, not a general safe-planning benchmark.",
            "- **Approximate Gaussian leverage heuristic:** assumes one observation plus one fit in "
            "the reference vs. quarter observation variance plus three fits in the proposed length-3 "
            "rollout. It ignores vector normalization, repeated actions, correlations, ridge shrinkage, "
            "and partition error.",
            "- **Measurement cost:** requires 4 independent noisy endpoint observations per query "
            "(4x measurement cost).",
            "- **Single angle/map:** tested only at `0.06` rad on indexed map `0`.",
            "- **Fixed grammar, orthogonality prior, linear scan:** length-3 grammar (`first/middle/last`), "
            "`W.T` inverse prior, and 8-entry linear-scan store with opaque IDs.",
            "",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    jax.config.update("jax_enable_x64", True)
    results = [evaluate_seed(s) for s in SEEDS]
    summary = {
        "experiment": "J38-fit-error",
        "backend": jax.default_backend(),
        "seeds": list(SEEDS),
        "config": {
            "dim": DIM,
            "n_local_per_map": N_LOCAL_PER_MAP,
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
    json_path = out_dir / "fit-error.json"
    md_path = out_dir / "fit-error.md"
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

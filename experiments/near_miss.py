"""Near-miss absent action: does an unavailable action look too much like a stored one? (J36)

R4/R5 standalone gap robustness diagnostic. J35's absent action was an
independent Haar-orthogonal map. Here we test the frozen J35 acceptance
decision on a missing operation close to indexed map 0 (M0 @ R, where R is
block-diagonal with six identical 2x2 rotations of 0.06 radians, fixed in
advance).

Reuses J35 `run_stop_early_arms` unchanged on 48 matched triplets (144 shuffled
queries) per fresh seed (44, 45, 46):
  3 placements x 4 local ordered pairs x 4 repetitions.
Each triplet shares a fresh unit Gaussian start and identical iid 0.01
Gaussian final noise (default_rng(seed + 5000)).

Notice: close goals may be reasonable approximate plans in practice. This task
is a synthetic action-identity check, not a general safe-planning benchmark.

Limitations (disclosed): tiny fixed length-3 grammar, 8-entry linear-scan
store with opaque IDs, known k=2 local clusters, and orthogonality prior
(W.T inverse).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from experiments.action_position import (
    POSITIONS,
    align_position_pick,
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
    DISJOINT_ATOL,
    enumerate_plans,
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
    build_external_system,
    ALTERNATIVE_ATOL,
)
from experiments.stop_early import (
    COMPARISONS_PER_CALL,
    INTERLEAVED_SCHEDULE,
    MAX_CALLS,
    run_stop_early_arms,
)

SEEDS = (44, 45, 46)
NEAR_ANGLE_RAD = 0.06
REPETITIONS = 4
QUERY_CLASSES: tuple[str, ...] = ("positive", "far_absent", "near_absent")


def check_disjointness(x_demo, y_demo, starts, goals, intermediates):
    nodes = jnp.concatenate([x_demo, y_demo])

    def hits(points):
        distances = jnp.max(jnp.abs(jnp.asarray(points)[:, None] - nodes), axis=-1)
        return int(jnp.sum(jnp.min(distances, axis=1) <= DISJOINT_ATOL))

    return dict(start_hits=hits(starts), goal_hits=hits(goals),
                intermediate_hits=hits(intermediates))


def check_no_alternatives_all_positions(starts, targets, sets, local, external):
    """J34 grammar, with batched JAX comparisons against noiseless targets."""
    local, external = jnp.asarray(local), jnp.asarray(external)
    plans = []
    for plan in enumerate_plans(MAX_LENGTH):
        matrix = jnp.eye(local.shape[-1])
        for action in plan:
            matrix = matrix @ local[action]
        plans.append(matrix)
    indexed = []
    for a, b in LOCAL_PAIRS:
        indexed.extend([external @ local[a] @ local[b], local[a] @ external @ local[b],
                        local[a] @ local[b] @ external])

    def matches(matrices):
        pred = jnp.einsum("nd,kde->nke", starts, matrices)
        error = jnp.linalg.norm(pred - jnp.asarray(targets)[:, None], axis=-1)
        return jnp.any(error <= ALTERNATIVE_ATOL, axis=1)

    absent = jnp.array([name.startswith("abs_") for name in sets])
    loc = matches(jnp.stack(plans))
    ext = matches(jnp.concatenate(indexed))
    return dict(absent_local_alt_hits=int(jnp.sum(absent & loc)),
                absent_ext_alt_hits=int(jnp.sum(absent & ext)),
                external_local_alt_hits=int(jnp.sum(~absent & loc)))


def joint_outcomes(rows, arm):
    groups = {}
    for row in rows:
        pick = row[arm + "_pick"]
        outcome = "refused" if pick == ABSTAIN else "exact" if pick == row["truth"] else "wrong"
        groups.setdefault(row["triplet_id"], {})[row["class"]] = outcome
    counts = {}
    for group in groups.values():
        key = "/".join(group[c] for c in QUERY_CLASSES)
        counts[key] = counts.get(key, 0) + 1
    return counts


def build_near_rotation(dim: int = 12, angle_rad: float = NEAR_ANGLE_RAD) -> np.ndarray:
    """Block-diagonal orthogonal matrix with dim//2 identical 2x2 rotations."""
    if dim % 2 != 0:
        raise ValueError("dim must be even for 2x2 rotation blocks")
    c, s = jnp.cos(angle_rad), jnp.sin(angle_rad)
    return np.asarray(jnp.kron(jnp.eye(dim // 2), jnp.array([[c, -s], [s, c]])))


def build_near_variant(m0: np.ndarray, angle_rad: float = NEAR_ANGLE_RAD) -> np.ndarray:
    """Construct never-indexed near variant M0 @ R."""
    m0_arr = np.asarray(m0, dtype=np.float64)
    rot = build_near_rotation(dim=m0_arr.shape[0], angle_rad=angle_rad)
    return np.asarray(jnp.asarray(m0_arr) @ rot)


def _truth_str(token: str, a: int, b: int, pos: str) -> str:
    if pos == "first":
        return f"{token}:{a}:{b}"
    if pos == "middle":
        return f"{a}:{token}:{b}"
    return f"{a}:{b}:{token}"


def generate_near_miss_queries(
    seed: int,
    true_local_maps: np.ndarray,
    true_ext_maps: np.ndarray,
    true_absent_map: np.ndarray,
    near_map: np.ndarray,
    dim: int = 12,
    repetitions: int = REPETITIONS,
    noise_std: float = NOISE_STD,
) -> dict[str, Any]:
    """Generate 48 matched triplets (144 queries), shuffled together."""
    rng = np.random.default_rng(seed + 5000)
    loc = np.asarray(true_local_maps, dtype=np.float64)
    m0 = np.asarray(true_ext_maps[0], dtype=np.float64)
    far = np.asarray(true_absent_map, dtype=np.float64)
    near = np.asarray(near_map, dtype=np.float64)

    all_starts: list[np.ndarray] = []
    all_goals: list[np.ndarray] = []
    all_noiseless: list[np.ndarray] = []
    all_intermediates: list[np.ndarray] = []
    all_classes: list[str] = []
    all_positions: list[str] = []
    all_triplet_ids: list[int] = []
    all_truths: list[str] = []
    all_pos_truths: list[str] = []
    all_alt_sets: list[str] = []

    triplet_id = 0
    for pos in POSITIONS:
        for a, b in LOCAL_PAIRS:
            for _ in range(repetitions):
                raw = jnp.asarray(rng.standard_normal(dim))
                start = raw / jnp.linalg.norm(raw)
                noise = noise_std * rng.standard_normal(dim)
                pos_truth = _truth_str("e0", a, b, pos)

                variants = (
                    ("positive", m0, pos_truth, f"ext_{pos}"),
                    ("far_absent", far, _truth_str("x", a, b, pos), f"abs_{pos}"),
                    ("near_absent", near, _truth_str("n0", a, b, pos), f"abs_{pos}"),
                )
                for qclass, ext_mat, truth_str, alt_set in variants:
                    if pos == "first":
                        mats = [ext_mat, loc[a], loc[b]]
                    elif pos == "middle":
                        mats = [loc[a], ext_mat, loc[b]]
                    else:
                        mats = [loc[a], loc[b], ext_mat]

                    cur = start.copy()
                    for step_idx, mat in enumerate(mats):
                        cur = cur @ mat
                        if step_idx < 2:
                            all_intermediates.append(cur.copy())
                    noiseless = cur.copy()
                    noisy = (noiseless + noise) / jnp.linalg.norm(noiseless + noise)

                    all_starts.append(start)
                    all_noiseless.append(noiseless)
                    all_goals.append(noisy)
                    all_classes.append(qclass)
                    all_positions.append(pos)
                    all_triplet_ids.append(triplet_id)
                    all_truths.append(truth_str)
                    all_pos_truths.append(pos_truth)
                    all_alt_sets.append(alt_set)
                triplet_id += 1

    perm = rng.permutation(len(all_truths))
    return {
        "starts": np.asarray(all_starts, dtype=np.float64)[perm],
        "goals": np.asarray(all_goals, dtype=np.float64)[perm],
        "noiseless_goals": np.asarray(all_noiseless, dtype=np.float64)[perm],
        "intermediates": np.asarray(all_intermediates, dtype=np.float64),
        "classes": [all_classes[i] for i in perm],
        "positions": [all_positions[i] for i in perm],
        "triplet_ids": [all_triplet_ids[i] for i in perm],
        "truths": [all_truths[i] for i in perm],
        "pos_truths": [all_pos_truths[i] for i in perm],
        "alt_sets": [all_alt_sets[i] for i in perm],
    }


def _align_call_ids(
    call_ids: list[str | None],
    opaque_to_true: dict[str, int],
) -> list[str | None]:
    return [f"e{opaque_to_true[oid]}" if oid is not None else None for oid in call_ids]


def score_and_gate_near_miss(
    rows: list[dict[str, Any]],
    phys_calls: dict[str, int],
    data_checks_pass: bool = True,
) -> dict[str, Any]:
    """Independently compute counts, paired diagnostics, and pass gates from rows."""

    def _summarize_arm(prefix: str) -> dict[str, Any]:
        by_class: dict[str, dict[str, Any]] = {}
        for cname in QUERY_CLASSES:
            sub = [r for r in rows if r["class"] == cname]
            calls_arr = np.asarray([r[f"{prefix}_calls"] for r in sub], dtype=np.float64)
            exact = sum(1 for r in sub if r[f"{prefix}_pick"] == r["truth"])
            refused = sum(1 for r in sub if r[f"{prefix}_pick"] in (ABSTAIN, TIE))
            wrong = sum(
                1 for r in sub if r[f"{prefix}_pick"] not in (ABSTAIN, TIE, r["truth"])
            )
            mistaken_for_pos = (
                sum(1 for r in sub if r[f"{prefix}_pick"] == r["pos_truth"])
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
            "physical_calls_match": phys_calls[prefix] == total_calls,
        }
        return {
            "by_class": by_class,
            "total_wrong": total_wrong,
            "total_calls": total_calls,
            "gates": gates,
            "pass": all(gates.values()),
        }

    p_sum = _summarize_arm("primary")
    c_sum = _summarize_arm("control")

    # Paired diagnostics: primary (early) vs control (full 12)
    shared_same_wrong = 0
    only_early_wrong = 0
    only_control_wrong = 0
    diff_wrong = 0
    paired_outcomes: dict[str, int] = {
        "both_refused": 0,
        "both_same_accept": 0,
        "both_diff_accept": 0,
        "early_accept_control_refuse": 0,
        "early_refuse_control_accept": 0,
    }
    for r in rows:
        pp = r["primary_pick"]
        cp = r["control_pick"]
        p_ref = pp in (ABSTAIN, TIE)
        c_ref = cp in (ABSTAIN, TIE)
        if p_ref and c_ref:
            paired_outcomes["both_refused"] += 1
        elif (not p_ref) and (not c_ref):
            if pp == cp:
                paired_outcomes["both_same_accept"] += 1
            else:
                paired_outcomes["both_diff_accept"] += 1
        elif not p_ref and c_ref:
            paired_outcomes["early_accept_control_refuse"] += 1
        else:
            paired_outcomes["early_refuse_control_accept"] += 1

        p_wrong = pp not in (ABSTAIN, TIE, r["truth"])
        c_wrong = cp not in (ABSTAIN, TIE, r["truth"])
        if p_wrong and c_wrong:
            if pp == cp:
                shared_same_wrong += 1
            else:
                diff_wrong += 1
        elif p_wrong:
            only_early_wrong += 1
        elif c_wrong:
            only_control_wrong += 1

    return {
        "primary": p_sum,
        "control": c_sum,
        "paired": {
            "outcomes": paired_outcomes,
            "shared_same_wrong_plan": shared_same_wrong,
            "only_early_wrong": only_early_wrong,
            "only_control_wrong": only_control_wrong,
            "both_diff_wrong_plan": diff_wrong,
        },
        "all_arms_pass": p_sum["pass"] and c_sum["pass"],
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
        queries["alt_sets"],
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
        rows.append(
            {
                "triplet_id": queries["triplet_ids"][i],
                "class": queries["classes"][i],
                "position": queries["positions"][i],
                "truth": queries["truths"][i],
                "pos_truth": queries["pos_truths"][i],
                "primary_pick": align_position_pick(arms["primary"]["picks"][i], swap, opaque_to_true),
                "primary_route": arms["primary"]["routes"][i],
                "primary_res": round(float(arms["primary"]["residuals"][i]), 8),
                "primary_calls": arms["primary"]["calls"][i],
                "primary_call_ids": _align_call_ids(arms["primary"]["per_call_ids"][i], opaque_to_true),
                "control_pick": align_position_pick(arms["control"]["picks"][i], swap, opaque_to_true),
                "control_route": arms["control"]["routes"][i],
                "control_res": round(float(arms["control"]["residuals"][i]), 8),
                "control_calls": arms["control"]["calls"][i],
                "control_call_ids": _align_call_ids(arms["control"]["per_call_ids"][i], opaque_to_true),
            }
        )

    phys_calls = {
        "primary": arms["primary"]["physical_calls"],
        "control": arms["control"]["physical_calls"],
    }
    scored = score_and_gate_near_miss(rows, phys_calls, data_checks_pass=data_checks_pass)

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
        "primary": scored["primary"],
        "control": scored["control"],
        "joint": {arm: joint_outcomes(rows, arm) for arm in ("primary", "control")},
        "paired": scored["paired"],
        "all_arms_pass": scored["all_arms_pass"],
        "rows": rows,
    }


def write_markdown_report(summary: dict[str, Any], out_path: Path) -> None:
    lines = [
        "# J36 Near-Miss Absent Action",
        "",
        "Tests the frozen J35 acceptance decision (`run_stop_early_arms`) on a never-indexed "
        f"near variant `M0 @ R` (`angle={NEAR_ANGLE_RAD}` rad, six identical 2x2 rotations) "
        "alongside matched positive (`M0`) and far absent (independent 9th Haar map) queries.",
        "",
        f"- **Backend:** `{summary['backend']}`",
        f"- **Seeds:** `{summary['seeds']}`",
        f"- **All seeds/arms pass:** `{summary['all_seeds_pass']}`",
        f"- **Goal rule:** exact action identity across length-3 grammar (`first/middle/last` x 4 local pairs), "
        f"not endpoint approximation. Pass per arm per seed iff `positive >= 44/48`, `far_absent refused == 48/48`, "
        f"`near_absent refused == 48/48`, zero accepted wrong, and data checks pass.",
        f"- **Config:** `dim=12`, `n_local_per_map=96`, `n_ext_indexed={N_EXT_INDEXED}`, "
        f"`n_ext_per_map={N_EXT_PER_MAP}`, `triplets=48` (`144` queries), `near_angle_rad={NEAR_ANGLE_RAD}`, "
        f"`sigma={SIGMA}`, `ridge={RIDGE}`, `noise_std={NOISE_STD}`, `tie_atol={TIE_ATOL}`, "
        f"`max_calls={MAX_CALLS}`, `comparisons_per_call={COMPARISONS_PER_CALL}`",
        "",
    ]
    for r in summary["results"]:
        paired = r["paired"]
        lines.extend(
            [
                f"## Seed {r['seed']} (primary_pass=`{r['primary']['pass']}`, "
                f"control_pass=`{r['control']['pass']}`, data=`{r['data_checks_pass']}`)",
                "",
                f"- Cluster recovery: `{r['cluster_correct']}/{r['cluster_total']}` (swap=`{r['swap']}`)",
                f"- Base LOO q95: `{r['base_q95_rad']:.6f}` rad; L3 cutoff: `{r['cutoffs_rad']['3']:.6f}` rad",
                f"- Physical lookup calls: primary=`{r['physical_lookup_calls']['primary']}`, "
                f"control=`{r['physical_lookup_calls']['control']}`",
                f"- Disjoint check: `{r['disjoint_check']}`",
                f"- Alternative-plan check: `{r['alternative_check']}`",
                f"- Paired wrong-plan breakdown: `shared_same_wrong={paired['shared_same_wrong_plan']}`, "
                f"`only_early_wrong={paired['only_early_wrong']}`, "
                f"`only_control_wrong={paired['only_control_wrong']}`, "
                f"`both_diff_wrong={paired['both_diff_wrong_plan']}`",
                f"- Matched triplets (positive/far/near) `{r['joint']}`",
                f"- Paired outcomes: `{paired['outcomes']}`",
                "",
                "| Arm | Class | Total | Exact | Refused | Wrong | Mistaken for Positive | Calls | Med | Max |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for arm_name in ("primary", "control"):
            for cname in QUERY_CLASSES:
                c = r[arm_name]["by_class"][cname]
                lines.append(
                    f"| {arm_name} | {cname} | {c['total']} | {c['exact']} | {c['refused']} | "
                    f"{c['wrong']} | {c['mistaken_for_positive']} | {c['calls']} | "
                    f"{c['median_calls']:.1f} | {c['max_calls']} |"
                )
        lines.append("")
    lines.extend(
        [
            "## Reproduction",
            "",
            "```bash",
            "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.near_miss",
            "OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_near_miss.py",
            "```",
            "",
            "## Scope and Limitations",
            "",
            "- **Synthetic identity check, not general safe planning:** close goals may be "
            "reasonable approximate plans in practice; refusing a `0.06` rad near variant is a "
            "strict identity criterion under the frozen J35 cutoff.",
            "- **Orthogonality prior:** lookup keys use `W.T` as inverse for local actions.",
            "- **Tiny fixed grammar & linear scan:** fixed length-3 grammar (`{r-a-b, a-r-b, a-b-r}`) "
            "with an 8-entry linear-scan store and opaque IDs.",
            "",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    jax.config.update("jax_enable_x64", True)
    results = [run_seed(s) for s in SEEDS]
    summary = {
        "experiment": "J36-near-miss",
        "backend": jax.default_backend(),
        "seeds": list(SEEDS),
        "config": {
            "dim": 12,
            "n_local_per_map": 96,
            "n_ext_indexed": N_EXT_INDEXED,
            "n_ext_per_map": N_EXT_PER_MAP,
            "repetitions": REPETITIONS,
            "near_angle_rad": NEAR_ANGLE_RAD,
            "sigma": SIGMA,
            "ridge": RIDGE,
            "noise_std": NOISE_STD,
            "tie_atol": TIE_ATOL,
            "max_calls": MAX_CALLS,
            "comparisons_per_call": COMPARISONS_PER_CALL,
            "schedule": [[list(pair), pos] for pair, pos in INTERLEAVED_SCHEDULE],
        },
        "all_seeds_pass": all(r["all_arms_pass"] for r in results),
        "results": results,
    }
    out_dir = Path("notes/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "near-miss.json"
    md_path = out_dir / "near-miss.md"
    json_path.write_text(json.dumps(summary, separators=(",", ":")), encoding="utf-8")
    write_markdown_report(summary, md_path)
    print(f"Wrote {json_path} ({json_path.stat().st_size} bytes) and {md_path}")
    for r in results:
        p = r["primary"]["by_class"]
        c = r["control"]["by_class"]
        print(
            f"seed={r['seed']} "
            f"p_pass={r['primary']['pass']} p_pos={p['positive']['exact']}/48 "
            f"p_far_ref={p['far_absent']['refused']}/48 p_near_ref={p['near_absent']['refused']}/48 "
            f"p_near_as_pos={p['near_absent']['mistaken_for_positive']} "
            f"c_pass={r['control']['pass']} c_pos={c['positive']['exact']}/48 "
            f"c_far_ref={c['far_absent']['refused']}/48 c_near_ref={c['near_absent']['refused']}/48 "
            f"c_near_as_pos={c['near_absent']['mistaken_for_positive']} "
            f"shared_wrong={r['paired']['shared_same_wrong_plan']} "
            f"only_early_wrong={r['paired']['only_early_wrong']}"
        )


if __name__ == "__main__":
    main()

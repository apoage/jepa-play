"""J247. Predecessor-set reverse search vs collapsed control after J246."""

import argparse
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments import converging_paths as cp
from experiments import goal_rollout as gr
from experiments import meet_goal as mg
from experiments import text_transitions as tt
from experiments import token_routing as routing
from experiments import two_relations as tr

SEEDS = (281, 282, 283)
VARIANTS = ("original", "merged")
PLANNERS = ("forward", "meet", "set", "collapse")
MISSING_SENTINEL = -2.0
REL_PROB_THRESH = 0.5
VAL_COS_THRESH = 0.80
MIN_REACHABLE = 150
MIN_UNREACHABLE = 50
ACCEPTED_CORRECT_MIN = 0.95
UNREACHABLE_ACCEPTED_MAX = 0.01
SILENT_WRONG_ALL_MAX = 0.01
BELOW_FWD_MAX = 0.02
SET_OVER_MEET_MIN = 0.40
BRANCHING_BENEFIT_MIN = 0.20

CONFIG = dict(
    seeds=list(SEEDS),
    base_experiment="J243-two-relations",
    planner_experiment="J245-meet-goal",
    stress_experiment="J246-converging-paths",
    train_graphs=tr.NUM_GRAPHS_TRAIN,
    test_graphs=tr.NUM_GRAPHS_TEST,
    nodes_per_graph=tr.NUM_NODES,
    clauses_per_graph=tr.NUM_CLAUSES,
    relations=tr.NUM_RELATIONS,
    horizon=mg.HORIZON,
    half_horizon=mg.HALF_HORIZON,
    num_plans=mg.NUM_PLANS,
    num_half_plans=mg.NUM_HALF_PLANS,
    layout="held_only",
    goal_rng_offset=mg.GOAL_RNG_OFFSET,
    merge_rng_offset=cp.MERGE_RNG_OFFSET,
    goals_per_graph=1,
    threshold=mg.THRESHOLD,
    rel_prob_threshold=REL_PROB_THRESH,
    val_cos_threshold=VAL_COS_THRESH,
    missing_sentinel=MISSING_SENTINEL,
    tie_break="lexicographic_first",
    parameters=tr.ROUTER_PARAMS,
    relation_bonus_temperature=tr.REL_BONUS_TEMP,
    dimension=tt.EMB_DIM,
    feedback="continuous_no_intermediate_id",
    external_memory=False,
    teacher=False,
    min_reachable=MIN_REACHABLE,
    min_unreachable=MIN_UNREACHABLE,
    accepted_correct_min=ACCEPTED_CORRECT_MIN,
    unreachable_accepted_max=UNREACHABLE_ACCEPTED_MAX,
    silent_wrong_all_max=SILENT_WRONG_ALL_MAX,
    below_fwd_max=BELOW_FWD_MAX,
    set_over_meet_min=SET_OVER_MEET_MIN,
    branching_benefit_min=BRANCHING_BENEFIT_MIN,
)


def digest(arr) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _l2_normalize_np(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return (x / np.maximum(norms, eps)).astype(np.float32)


def reverse_search_single(
    goal_emb: np.ndarray,
    keys_norm: np.ndarray,
    values_norm: np.ndarray,
    rel_probs: np.ndarray,
    fwd_mid: np.ndarray,
    collapse: bool,
    rel_prob_thresh: float = REL_PROB_THRESH,
    val_cos_thresh: float = VAL_COS_THRESH,
) -> tuple[np.ndarray, dict]:
    """Run depth-2 reverse search for one graph using continuous embeddings only.

    Returns (plan_sims [16], stats dict).
    """
    n_clauses = keys_norm.shape[0]
    level = [(goal_emb.astype(np.float32), ())]
    state_counts = [1, 0, 0]
    empty_requests = 0
    multi_hit_requests = 0
    clause_scans = 0

    for depth in range(1, mg.HALF_HORIZON + 1):
        next_level = []
        for state, bwd_hist in level:
            val_cos = values_norm @ state  # [24]
            for action in (0, 1):
                clause_scans += n_clauses
                mask = (rel_probs[:, action] > rel_prob_thresh) & (val_cos >= val_cos_thresh)
                hits = np.flatnonzero(mask)
                if hits.size == 0:
                    empty_requests += 1
                    continue
                if hits.size > 1:
                    multi_hit_requests += 1
                new_hist = bwd_hist + (action,)
                if collapse:
                    mean_key = _l2_normalize_np(np.mean(keys_norm[hits], axis=0))
                    next_level.append((mean_key, new_hist))
                else:
                    for idx in hits:
                        next_level.append((keys_norm[idx], new_hist))
        state_counts[depth] = len(next_level)
        level = next_level

    sims = np.full((mg.NUM_PLANS,), MISSING_SENTINEL, dtype=np.float32)
    midpoint_comparisons = 0
    for leaf_state, bwd_hist in level:
        # bwd_hist is (b3, b2); reversing suffix gives (b2, b3).
        b_idx = bwd_hist[0] * 2 + bwd_hist[1]
        cos_all = fwd_mid @ leaf_state  # compare to all 4 forward leaves
        midpoint_comparisons += mg.NUM_HALF_PLANS
        for p in range(mg.NUM_PLANS):
            if mg.PLAN_B_IDX[p] == b_idx:
                f_idx = int(mg.PLAN_F_IDX[p])
                val = float(cos_all[f_idx])
                if val > sims[p]:
                    sims[p] = val

    stats = dict(
        state_counts_by_depth=state_counts,
        empty_requests=empty_requests,
        multi_hit_requests=multi_hit_requests,
        clause_scans=clause_scans,
        midpoint_comparisons=midpoint_comparisons,
    )
    return sims, stats


def _run_reverse_batch(
    goal_embs: np.ndarray,
    keys_norm: np.ndarray,
    values_norm: np.ndarray,
    rel_probs: np.ndarray,
    fwd_mid: np.ndarray,
    collapse: bool,
) -> tuple[np.ndarray, dict]:
    n_graphs = goal_embs.shape[0]
    all_sims = np.empty((n_graphs, mg.NUM_PLANS), dtype=np.float32)
    depth_totals = np.zeros(mg.HALF_HORIZON + 1, dtype=np.int64)
    empty_total = 0
    multi_total = 0
    scans_total = 0
    comp_total = 0

    for i in range(n_graphs):
        sims, st = reverse_search_single(
            goal_embs[i],
            keys_norm[i],
            values_norm[i],
            rel_probs[i],
            fwd_mid[i],
            collapse=collapse,
        )
        all_sims[i] = sims
        depth_totals += np.array(st["state_counts_by_depth"], dtype=np.int64)
        empty_total += st["empty_requests"]
        multi_total += st["multi_hit_requests"]
        scans_total += st["clause_scans"]
        comp_total += st["midpoint_comparisons"]

    agg = dict(
        state_counts_by_depth=depth_totals.tolist(),
        mean_state_counts_by_depth=(depth_totals / n_graphs).tolist() if n_graphs > 0 else [0.0, 0.0, 0.0],
        empty_requests=int(empty_total),
        multi_hit_requests=int(multi_total),
        clause_scans=int(scans_total),
        midpoint_comparisons=int(comp_total),
    )
    return all_sims, agg


def run_all_planners(params, vocab: np.ndarray, clauses: np.ndarray, starts: np.ndarray, goals: np.ndarray) -> dict:
    """Run J245 forward/meet baselines and new set/collapse planners."""
    base = mg.run_planners(params, vocab, clauses, starts, goals)

    table = jnp.asarray(vocab, dtype=jnp.float32)
    entities = tt.l2_normalize(table[: tt.NUM_ENTITIES], axis=-1)
    c_tokens = table[jnp.asarray(clauses, dtype=jnp.int32)]
    keys, values, rel_probs = tr.encode_clauses(params, c_tokens)
    start_embs = entities[jnp.asarray(starts, dtype=jnp.int32)]
    goal_embs = entities[jnp.asarray(goals, dtype=jnp.int32)]

    # Reuse J245 depth-two forward states.
    fwd_mid, _ = mg._expand_binary_tree(start_embs, keys, values, rel_probs, mg.HALF_HORIZON, tr.REL_BONUS_TEMP)

    fwd_mid_np = np.asarray(jax.device_get(fwd_mid), dtype=np.float32)
    goal_embs_np = np.asarray(jax.device_get(goal_embs), dtype=np.float32)
    keys_norm_np = _l2_normalize_np(np.asarray(jax.device_get(keys), dtype=np.float32))
    values_norm_np = _l2_normalize_np(np.asarray(jax.device_get(values), dtype=np.float32))
    rel_probs_np = np.asarray(jax.device_get(rel_probs), dtype=np.float32)

    set_sims, set_counts = _run_reverse_batch(
        goal_embs_np, keys_norm_np, values_norm_np, rel_probs_np, fwd_mid_np, collapse=False
    )
    collapse_sims, collapse_counts = _run_reverse_batch(
        goal_embs_np, keys_norm_np, values_norm_np, rel_probs_np, fwd_mid_np, collapse=True
    )

    def _decide(sims: np.ndarray):
        choices = np.argmax(sims, axis=-1).astype(np.int32)
        accepted = np.max(sims, axis=-1) >= mg.THRESHOLD
        return choices, accepted

    set_choices, set_accepted = _decide(set_sims)
    collapse_choices, collapse_accepted = _decide(collapse_sims)

    return dict(
        sims=dict(
            forward=base["sims"]["forward"],
            meet=base["sims"]["meet"],
            set=set_sims,
            collapse=collapse_sims,
        ),
        choices=dict(
            forward=base["choices"]["forward"],
            meet=base["choices"]["meet"],
            set=set_choices,
            collapse=collapse_choices,
        ),
        accepted=dict(
            forward=base["accepted"]["forward"],
            meet=base["accepted"]["meet"],
            set=set_accepted,
            collapse=collapse_accepted,
        ),
        counts=dict(
            forward=dict(update_count_per_query=base["update_counts"]["forward"], comparisons_per_query=mg.NUM_PLANS),
            meet=dict(update_count_per_query=base["update_counts"]["meet"], comparisons_per_query=mg.NUM_PLANS),
            set=set_counts,
            collapse=collapse_counts,
        ),
    )


def compute_variant_metrics(
    choices: dict[str, np.ndarray],
    accepted: dict[str, np.ndarray],
    goals: np.ndarray,
    sym_end: np.ndarray,
) -> dict:
    """Compute per-planner metrics after symbolic execution."""
    n_graphs = goals.shape[0]
    rows = np.arange(n_graphs)
    reaches = sym_end == goals[:, None]
    reachable = np.any(reaches, axis=-1)
    unreachable = ~reachable
    n_reach = int(np.sum(reachable))
    n_unreach = int(np.sum(unreachable))

    per_planner = {}
    for name in PLANNERS:
        c = choices[name]
        a = accepted[name]
        ok = sym_end[rows, c] == goals
        acc_correct = int(np.sum(reachable & a & ok))
        false_abst = int(np.sum(reachable & (~a)))
        wrong_plans = int(np.sum(reachable & a & (~ok)))
        unreach_acc = int(np.sum(unreachable & a))
        silent_wrong_all = wrong_plans + unreach_acc
        per_planner[name] = dict(
            reachable_accepted_correct=acc_correct,
            reachable_accepted_correct_rate=float(acc_correct / n_reach) if n_reach > 0 else 0.0,
            false_abstention=false_abst,
            false_abstention_rate=float(false_abst / n_reach) if n_reach > 0 else 0.0,
            wrong_plans=wrong_plans,
            wrong_plan_rate=float(wrong_plans / n_reach) if n_reach > 0 else 0.0,
            unreachable_accepted=unreach_acc,
            unreachable_accepted_rate=float(unreach_acc / n_unreach) if n_unreach > 0 else 0.0,
            silent_wrong_all=silent_wrong_all,
            silent_wrong_all_rate=float(silent_wrong_all / n_graphs) if n_graphs > 0 else 0.0,
        )

    return dict(
        denominators=dict(total_goals=int(n_graphs), reachable=n_reach, unreachable=n_unreach),
        planners=per_planner,
    )


def evaluate_gates(
    orig_metrics: dict,
    merged_metrics: dict,
    split: bool,
    frozen: bool,
    train_cells_ok: bool,
    valid_paired_intervention: bool,
) -> dict:
    od = orig_metrics["denominators"]
    md = merged_metrics["denominators"]
    of = orig_metrics["planners"]["forward"]
    mf = merged_metrics["planners"]["forward"]
    oset = orig_metrics["planners"]["set"]
    mset = merged_metrics["planners"]["set"]
    mmeet = merged_metrics["planners"]["meet"]
    mcol = merged_metrics["planners"]["collapse"]

    prereq = dict(
        split=bool(split),
        frozen=bool(frozen),
        train_cells_ok=bool(train_cells_ok),
        valid_paired_intervention=bool(valid_paired_intervention),
        orig_enough_reachable=od["reachable"] >= MIN_REACHABLE,
        orig_enough_unreachable=od["unreachable"] >= MIN_UNREACHABLE,
        merged_enough_reachable=md["reachable"] >= MIN_REACHABLE,
        merged_enough_unreachable=md["unreachable"] >= MIN_UNREACHABLE,
        orig_forward_accepted_correct=of["reachable_accepted_correct_rate"] >= ACCEPTED_CORRECT_MIN,
        orig_forward_unreachable_accepted=of["unreachable_accepted_rate"] <= UNREACHABLE_ACCEPTED_MAX,
        merged_forward_accepted_correct=mf["reachable_accepted_correct_rate"] >= ACCEPTED_CORRECT_MIN,
        merged_forward_unreachable_accepted=mf["unreachable_accepted_rate"] <= UNREACHABLE_ACCEPTED_MAX,
    )
    checks = dict(
        orig_set_accepted_correct=oset["reachable_accepted_correct_rate"] >= ACCEPTED_CORRECT_MIN,
        orig_set_unreachable_accepted=oset["unreachable_accepted_rate"] <= UNREACHABLE_ACCEPTED_MAX,
        orig_set_silent_wrong_all=oset["silent_wrong_all_rate"] <= SILENT_WRONG_ALL_MAX,
        orig_set_not_below_fwd_2pp=(of["reachable_accepted_correct_rate"] - oset["reachable_accepted_correct_rate"]) <= BELOW_FWD_MAX,
        merged_set_accepted_correct=mset["reachable_accepted_correct_rate"] >= ACCEPTED_CORRECT_MIN,
        merged_set_unreachable_accepted=mset["unreachable_accepted_rate"] <= UNREACHABLE_ACCEPTED_MAX,
        merged_set_silent_wrong_all=mset["silent_wrong_all_rate"] <= SILENT_WRONG_ALL_MAX,
        merged_set_not_below_fwd_2pp=(mf["reachable_accepted_correct_rate"] - mset["reachable_accepted_correct_rate"]) <= BELOW_FWD_MAX,
        merged_set_over_meet_40pp=(mset["reachable_accepted_correct_rate"] - mmeet["reachable_accepted_correct_rate"]) >= SET_OVER_MEET_MIN,
    )
    branching_benefit = (mset["reachable_accepted_correct_rate"] - mcol["reachable_accepted_correct_rate"]) >= BRANCHING_BENEFIT_MIN
    prereq_ok = all(prereq.values())
    set_ok = all(checks.values())
    return dict(
        prerequisites=prereq,
        prerequisites_passed=prereq_ok,
        checks=checks,
        branching_benefit=bool(branching_benefit),
        set_minus_meet_merged_pp=float((mset["reachable_accepted_correct_rate"] - mmeet["reachable_accepted_correct_rate"]) * 100.0),
        set_minus_collapse_merged_pp=float((mset["reachable_accepted_correct_rate"] - mcol["reachable_accepted_correct_rate"]) * 100.0),
        passed=prereq_ok and set_ok,
    )


def evaluate(seed: int, fit: dict) -> dict:
    params = fit["params"]
    bank = tr.make_fresh_bank(seed)
    verb_vecs = fit["verb_vecs"]
    vocab = np.concatenate([bank, verb_vecs], axis=0).astype(np.float32)
    split = (
        len({digest(row) for row in vocab}) == tt.NUM_ENTITIES + tr.NUM_VERBS
        and len(fit["train_row_hashes"]) == tt.TRAIN_STEPS * tt.NUM_ENTITIES
        and routing.check_no_dup_entity_vectors(fit["train_row_hashes"], [bank])
    )

    test = tr.generate_test(seed)
    orig_clauses = test["held_clauses"]
    starts = test["starts"]
    # Explicitly ignore test["actions"] and test["targets"].

    goals = mg.sample_goals(orig_clauses, seed)
    merged_clauses = cp.build_merged_clauses(orig_clauses, seed)
    valid_paired = cp.verify_paired_intervention(orig_clauses, merged_clauses)

    orig_out = run_all_planners(params, vocab, orig_clauses, starts, goals)
    merged_out = run_all_planners(params, vocab, merged_clauses, starts, goals)
    for label, out in (("original", orig_out), ("merged", merged_out)):
        for k, arr in out["sims"].items():
            if not np.isfinite(arr).all():
                raise ValueError(f"Nonfinite similarities in {label}/{k} for seed {seed}")

    # Symbolic execution only after all planner decisions are committed.
    orig_sym = gr.symbolic_endpoints(orig_clauses, starts)
    merged_sym = gr.symbolic_endpoints(merged_clauses, starts)

    orig_metrics = compute_variant_metrics(orig_out["choices"], orig_out["accepted"], goals, orig_sym)
    merged_metrics = compute_variant_metrics(merged_out["choices"], merged_out["accepted"], goals, merged_sym)

    after = tt.params_fingerprint(params)
    frozen = fit["fp_trained"] == after != fit["fp_init"]
    gates = evaluate_gates(orig_metrics, merged_metrics, split, frozen, fit["train_cells_ok"], valid_paired)

    return dict(
        seed=seed,
        gates=gates,
        passed=gates["passed"],
        training={k: fit[k] for k in (
            "n_params", "first_loss", "last_loss", "fp_init", "fp_trained",
            "batch_sha256", "tables_sha256", "train_cell_counts",
            "train_cells_ok", "train_clauses_sha256",
        )},
        fp_after=after,
        counts=dict(original=orig_out["counts"], merged=merged_out["counts"]),
        sha256=dict(
            bank=digest(bank),
            verbs=digest(verb_vecs),
            original_clauses=digest(orig_clauses),
            merged_clauses=digest(merged_clauses),
            starts=digest(starts),
            goals=digest(goals),
            original=dict(
                sims={k: digest(v) for k, v in orig_out["sims"].items()},
                choices={k: digest(v) for k, v in orig_out["choices"].items()},
                accepted={k: digest(v) for k, v in orig_out["accepted"].items()},
            ),
            merged=dict(
                sims={k: digest(v) for k, v in merged_out["sims"].items()},
                choices={k: digest(v) for k, v in merged_out["choices"].items()},
                accepted={k: digest(v) for k, v in merged_out["accepted"].items()},
            ),
        ),
        metrics=dict(original=orig_metrics, merged=merged_metrics),
        original_clauses=orig_clauses.tolist(),
        merged_clauses=merged_clauses.tolist(),
        starts=starts.tolist(),
        goals=goals.tolist(),
        original=dict(
            sims={k: v.tolist() for k, v in orig_out["sims"].items()},
            choices={k: v.tolist() for k, v in orig_out["choices"].items()},
            accepted={k: v.tolist() for k, v in orig_out["accepted"].items()},
        ),
        merged=dict(
            sims={k: v.tolist() for k, v in merged_out["sims"].items()},
            choices={k: v.tolist() for k, v in merged_out["choices"].items()},
            accepted={k: v.tolist() for k, v in merged_out["accepted"].items()},
        ),
    )


def report(payload: dict) -> str:
    results = payload["results"]
    status = "PASS" if payload["passed"] else (
        "INCONCLUSIVE" if not all(r["gates"]["prerequisites_passed"] for r in results) else "FAIL"
    )
    branch_ok = all(r["gates"]["branching_benefit"] for r in results)
    lines = [
        "# J247. Predecessor-set reverse search vs collapsed control",
        "",
        f"**Overall gate:** {status} | **Branching benefit (>=20pp over collapse on merged, each seed):** {branch_ok}",
        "",
        "Uses unchanged J243 `train_seed` (256 parameters, frozen before test generation) on held-out "
        "layout only (512 graphs/seed, 1 goal/graph, exact 4-step horizon) with exact J246 original vs "
        "merged paired intervention. Compares J245 `forward` and `meet` baselines against `set` "
        "(propagating each retained normalized key separately) and `collapse` (one normalized mean key "
        "per parent/action). Missing plan score sentinel is `-2.0`.",
        "",
        "> **Disclosure:** Handwritten thresholds (`rel_prob > 0.5`, `val_cos >= 0.80`, accept `>= 0.80`) "
        "and handwritten branching over a fixed grammar and horizon. No speed claim or learned search claim.",
        "",
        "## Per-Seed Results",
        "",
        "| Seed | Variant | Planner | Reach | Unreach | AccCorr | FalseAbst | Wrong | UnreachAcc | SilentWrong/All |",
        "|---:|:---|:---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        for v in VARIANTS:
            m = r["metrics"][v]
            d = m["denominators"]
            for p in PLANNERS:
                pm = m["planners"][p]
                lines.append(
                    f"| {r['seed']} | {v} | {p} | {d['reachable']} | {d['unreachable']} | "
                    f"{pm['reachable_accepted_correct_rate']:.2%} | {pm['false_abstention_rate']:.2%} | "
                    f"{pm['wrong_plan_rate']:.2%} | {pm['unreachable_accepted_rate']:.2%} | "
                    f"{pm['silent_wrong_all_rate']:.2%} |"
                )
    lines += [
        "",
        "## Gates and Search Counts",
        "",
        "| Seed | Prereq | Pass | Set-Meet (M) | Set-Collapse (M) | BranchBenefit | Set Depths (O) | Set Depths (M) | Set Empty/Multi (M) | Scans (M) | MidCmp (M) |",
        "|---:|:---:|:---:|---:|---:|:---:|:---:|:---:|:---:|---:|---:|",
    ]
    for r in results:
        g = r["gates"]
        so = r["counts"]["original"]["set"]
        sm = r["counts"]["merged"]["set"]
        lines.append(
            f"| {r['seed']} | {g['prerequisites_passed']} | {r['passed']} | "
            f"{g['set_minus_meet_merged_pp']:+.2f}pp | {g['set_minus_collapse_merged_pp']:+.2f}pp | "
            f"{g['branching_benefit']} | {so['state_counts_by_depth']} | {sm['state_counts_by_depth']} | "
            f"{sm['empty_requests']}/{sm['multi_hit_requests']} | {sm['clause_scans']} | {sm['midpoint_comparisons']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("notes/results"))
    out = parser.parse_args().output_dir
    fits = {}
    for seed in SEEDS:
        fit = tr.train_seed(seed)
        if fit["n_params"] != CONFIG["parameters"]:
            raise ValueError(f"Unexpected parameter count: {fit['n_params']}")
        fits[seed] = fit
    results = [evaluate(seed, fits[seed]) for seed in SEEDS]
    payload = dict(
        experiment="J247-predecessor-set",
        config=CONFIG,
        config_sha256=hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest(),
        results=results,
        passed=all(row["passed"] for row in results),
        branching_benefit=all(row["gates"]["branching_benefit"] for row in results),
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "predecessor-set.json").write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False))
    (out / "predecessor-set.md").write_text(report(payload))
    print(report(payload))


if __name__ == "__main__":
    main()

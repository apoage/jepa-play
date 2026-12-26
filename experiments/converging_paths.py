"""J246. Stress-testing J245 meet-in-the-middle planning with converging paths."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments import goal_rollout as gr
from experiments import meet_goal as mg
from experiments import text_transitions as tt
from experiments import token_routing as routing
from experiments import two_relations as tr

SEEDS = (278, 279, 280)
MERGE_RNG_OFFSET = 36
MIN_REACHABLE = 150
MIN_UNREACHABLE = 50
ACCEPTED_CORRECT_MIN = 0.95
UNREACHABLE_ACCEPTED_MAX = 0.01
SILENT_WRONG_ALL_MAX = 0.01
MEET_BELOW_FWD_MAX = 0.02
VARIANTS = ("original", "merged")
PLANNERS = ("meet", "forward", "wrong_inverse")

CONFIG = dict(
    seeds=list(SEEDS),
    base_experiment="J243-two-relations",
    planner_experiment="J245-meet-goal",
    train_graphs=tr.NUM_GRAPHS_TRAIN,
    test_graphs=tr.NUM_GRAPHS_TEST,
    nodes_per_graph=tr.NUM_NODES,
    clauses_per_graph=tr.NUM_CLAUSES,
    relations=tr.NUM_RELATIONS,
    horizon=mg.HORIZON,
    half_horizon=mg.HALF_HORIZON,
    num_plans=mg.NUM_PLANS,
    layout="held_only",
    goal_rng_offset=mg.GOAL_RNG_OFFSET,
    merge_rng_offset=MERGE_RNG_OFFSET,
    goals_per_graph=1,
    threshold=mg.THRESHOLD,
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
    meet_below_fwd_max=MEET_BELOW_FWD_MAX,
)


def digest(arr) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _parse_clause(row: np.ndarray) -> tuple[int, int, int, int, int]:
    """Return (verb_slot, r, d, src, dst) for a clause row [3]."""
    t0, t1, t2 = int(row[0]), int(row[1]), int(row[2])
    if t0 >= tt.NUM_ENTITIES:
        slot, v, a, b = 0, t0, t1, t2
    elif t1 >= tt.NUM_ENTITIES:
        slot, v, a, b = 1, t1, t0, t2
    else:
        slot, v, a, b = 2, t2, t0, t1
    r, d = divmod(v - tt.NUM_ENTITIES, 2)
    src, dst = (a, b) if d == 0 else (b, a)
    return slot, r, d, src, dst


def _replace_dst(row: np.ndarray, new_dst: int) -> np.ndarray:
    """Copy clause row replacing only the destination token, preserving layout/verb/source."""
    out = row.copy()
    t0, t1, t2 = int(row[0]), int(row[1]), int(row[2])
    if t0 >= tt.NUM_ENTITIES:
        slot, v = 0, t0
    elif t1 >= tt.NUM_ENTITIES:
        slot, v = 1, t1
    else:
        slot, v = 2, t2
    d = (v - tt.NUM_ENTITIES) % 2
    if slot == 0:  # prefix: (v, a, b)
        out[2 if d == 0 else 1] = new_dst
    elif slot == 1:  # infix: (a, v, b)
        out[2 if d == 0 else 0] = new_dst
    else:  # suffix: (a, b, v)
        out[1 if d == 0 else 0] = new_dst
    return out


def build_merged_clauses(orig_clauses: np.ndarray, seed: int) -> np.ndarray:
    """Create paired converging-path clauses preserving order, direction, verbs, and sources."""
    rng = np.random.default_rng(seed * 1000 + MERGE_RNG_OFFSET)
    n_graphs = orig_clauses.shape[0]
    merged_clauses = orig_clauses.copy()

    for i in range(n_graphs):
        orig_succ = gr.parse_graph_tokens(orig_clauses[i])
        merged_succ: list[dict[int, int]] = [{}, {}]
        for r in (0, 1):
            sources = np.array(sorted(orig_succ[r].keys()), dtype=np.int32)
            assert len(sources) == tr.NUM_NODES
            other = orig_succ[1] if r == 0 else merged_succ[0]
            while True:
                perm = rng.permutation(sources)
                cand = dict(orig_succ[r])
                for p in range(0, tr.NUM_NODES, 2):
                    first_src = int(perm[p])
                    second_src = int(perm[p + 1])
                    cand[second_src] = orig_succ[r][first_src]
                if all(cand[u] != u and cand[u] != other[u] for u in cand):
                    merged_succ[r] = cand
                    break

        for c_idx in range(orig_clauses.shape[1]):
            _, r, _, src, _ = _parse_clause(orig_clauses[i, c_idx])
            merged_clauses[i, c_idx] = _replace_dst(orig_clauses[i, c_idx], merged_succ[r][src])

    return merged_clauses


def verify_paired_intervention(orig_clauses: np.ndarray, merged_clauses: np.ndarray) -> bool:
    """Verify paired intervention invariants across all graphs."""
    if orig_clauses.shape != merged_clauses.shape:
        return False
    for i in range(orig_clauses.shape[0]):
        orig_succ = [{}, {}]
        merged_succ = [{}, {}]
        for c_idx in range(orig_clauses.shape[1]):
            o_slot, o_r, o_d, o_src, o_dst = _parse_clause(orig_clauses[i, c_idx])
            m_slot, m_r, m_d, m_src, m_dst = _parse_clause(merged_clauses[i, c_idx])
            if (o_slot, o_r, o_d, o_src) != (m_slot, m_r, m_d, m_src):
                return False
            orig_succ[o_r][o_src] = o_dst
            merged_succ[m_r][m_src] = m_dst
        for r in (0, 1):
            if len(merged_succ[r]) != tr.NUM_NODES:
                return False
            if any(merged_succ[r][u] == u for u in merged_succ[r]):
                return False
            in_deg = Counter(merged_succ[r].values())
            if len(in_deg) != tr.NUM_NODES // 2 or set(in_deg.values()) != {2}:
                return False
        if any(merged_succ[0][u] == merged_succ[1][u] for u in merged_succ[0]):
            return False
    return True


def _score_summary(vals: np.ndarray) -> dict:
    if vals.size == 0:
        return dict(count=0, mean=None, min=None, p10=None, median=None, p90=None, max=None)
    return dict(
        count=int(vals.size),
        mean=float(np.mean(vals)),
        min=float(np.min(vals)),
        p10=float(np.percentile(vals, 10)),
        median=float(np.median(vals)),
        p90=float(np.percentile(vals, 90)),
        max=float(np.max(vals)),
    )


def compute_variant_metrics(
    choices: dict[str, np.ndarray],
    accepted: dict[str, np.ndarray],
    sims: dict[str, np.ndarray],
    goals: np.ndarray,
    sym_end: np.ndarray,
) -> dict:
    """Compute J245 metrics plus silent wrong among all queries and score distributions."""
    base = mg.compute_metrics(choices, accepted, goals, sym_end)
    n_graphs = goals.shape[0]
    rows = np.arange(n_graphs)
    reaches = sym_end == goals[:, None]
    reachable = np.any(reaches, axis=-1)
    unreachable = ~reachable

    for name in PLANNERS:
        pm = base["planners"][name]
        silent_wrong_all = int(pm["wrong_plans"] + pm["unreachable_accepted"])
        pm["silent_wrong_all"] = silent_wrong_all
        pm["silent_wrong_all_rate"] = float(silent_wrong_all / n_graphs) if n_graphs > 0 else 0.0

    # Score distributions of best cosine similarity for meet planner
    meet_best = np.max(sims["meet"], axis=-1)
    meet_ok = sym_end[rows, choices["meet"]] == goals
    meet_acc = accepted["meet"]
    base["meet_score_distributions"] = dict(
        reachable=_score_summary(meet_best[reachable]),
        unreachable=_score_summary(meet_best[unreachable]),
        reachable_accepted_correct=_score_summary(meet_best[reachable & meet_acc & meet_ok]),
        reachable_accepted_wrong=_score_summary(meet_best[reachable & meet_acc & (~meet_ok)]),
        reachable_abstained=_score_summary(meet_best[reachable & (~meet_acc)]),
        unreachable_accepted=_score_summary(meet_best[unreachable & meet_acc]),
        unreachable_abstained=_score_summary(meet_best[unreachable & (~meet_acc)]),
    )
    return base


def compute_reachability_shift(orig_sym_end: np.ndarray, merged_sym_end: np.ndarray, goals: np.ndarray) -> dict:
    orig_r = np.any(orig_sym_end == goals[:, None], axis=-1)
    merged_r = np.any(merged_sym_end == goals[:, None], axis=-1)
    return dict(
        orig_reach_to_merged_reach=int(np.sum(orig_r & merged_r)),
        orig_reach_to_merged_unreach=int(np.sum(orig_r & (~merged_r))),
        orig_unreach_to_merged_reach=int(np.sum((~orig_r) & merged_r)),
        orig_unreach_to_merged_unreach=int(np.sum((~orig_r) & (~merged_r))),
        changed_reachability=int(np.sum(orig_r != merged_r)),
    )


def evaluate_gates(
    orig_metrics: dict,
    merged_metrics: dict,
    orig_updates: dict,
    merged_updates: dict,
    split: bool,
    frozen: bool,
    train_cells_ok: bool,
    valid_paired_intervention: bool,
) -> dict:
    orig_j245 = mg.evaluate_gates(orig_metrics, orig_updates, split, frozen, train_cells_ok)
    od = orig_metrics["denominators"]
    md = merged_metrics["denominators"]
    mf = merged_metrics["planners"]["forward"]
    mm = merged_metrics["planners"]["meet"]

    prereq = dict(
        split=bool(split),
        frozen=bool(frozen),
        train_cells_ok=bool(train_cells_ok),
        valid_paired_intervention=bool(valid_paired_intervention),
        orig_enough_reachable=od["reachable"] >= MIN_REACHABLE,
        orig_enough_unreachable=od["unreachable"] >= MIN_UNREACHABLE,
        merged_enough_reachable=md["reachable"] >= MIN_REACHABLE,
        merged_enough_unreachable=md["unreachable"] >= MIN_UNREACHABLE,
        orig_j245_passed=bool(orig_j245["passed"]),
        merged_forward_accepted_correct=mf["reachable_accepted_correct_rate"] >= ACCEPTED_CORRECT_MIN,
        merged_forward_unreachable_accepted=mf["unreachable_accepted_rate"] <= UNREACHABLE_ACCEPTED_MAX,
        merged_meet_updates_le_12=merged_updates["meet"] <= mg.MEET_UPDATES_MAX,
        merged_forward_updates_eq_30=merged_updates["forward"] == mg.FORWARD_UPDATES_EXPECTED,
    )
    checks = dict(
        merged_meet_accepted_correct=mm["reachable_accepted_correct_rate"] >= ACCEPTED_CORRECT_MIN,
        merged_meet_unreachable_accepted=mm["unreachable_accepted_rate"] <= UNREACHABLE_ACCEPTED_MAX,
        merged_meet_silent_wrong_all=mm["silent_wrong_all_rate"] <= SILENT_WRONG_ALL_MAX,
        merged_meet_not_below_fwd_2pp=(
            mf["reachable_accepted_correct_rate"] - mm["reachable_accepted_correct_rate"]
        ) <= MEET_BELOW_FWD_MAX,
    )
    prereq_ok = all(prereq.values())
    transfer_ok = all(checks.values())
    return dict(
        prerequisites=prereq,
        prerequisites_passed=prereq_ok,
        checks=checks,
        orig_j245_gates=orig_j245,
        passed=prereq_ok and transfer_ok,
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
    merged_clauses = build_merged_clauses(orig_clauses, seed)
    valid_paired = verify_paired_intervention(orig_clauses, merged_clauses)

    orig_out = mg.run_planners(params, vocab, orig_clauses, starts, goals)
    merged_out = mg.run_planners(params, vocab, merged_clauses, starts, goals)
    for label, out in (("original", orig_out), ("merged", merged_out)):
        for k, arr in out["sims"].items():
            if not np.isfinite(arr).all():
                raise ValueError(f"Nonfinite similarities in {label}/{k} for seed {seed}")

    # Symbolic execution only after all planner decisions are committed.
    orig_sym = gr.symbolic_endpoints(orig_clauses, starts)
    merged_sym = gr.symbolic_endpoints(merged_clauses, starts)

    orig_metrics = compute_variant_metrics(
        orig_out["choices"], orig_out["accepted"], orig_out["sims"], goals, orig_sym
    )
    merged_metrics = compute_variant_metrics(
        merged_out["choices"], merged_out["accepted"], merged_out["sims"], goals, merged_sym
    )
    reach_shift = compute_reachability_shift(orig_sym, merged_sym, goals)

    after = tt.params_fingerprint(params)
    frozen = fit["fp_trained"] == after != fit["fp_init"]
    gates = evaluate_gates(
        orig_metrics,
        merged_metrics,
        orig_out["update_counts"],
        merged_out["update_counts"],
        split,
        frozen,
        fit["train_cells_ok"],
        valid_paired,
    )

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
        update_counts=dict(original=orig_out["update_counts"], merged=merged_out["update_counts"]),
        comparisons=dict(original=orig_out["comparisons"], merged=merged_out["comparisons"]),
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
        reachability_shift=reach_shift,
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
    lines = [
        "# J246. Converging paths stress test for J245 meet-in-the-middle",
        "",
        f"**Overall gate:** {status}",
        "",
        "Uses unchanged J243 `train_seed` (256 parameters, frozen before test generation) and unchanged "
        "J245 `run_planners` (threshold `0.80`) on held-out layout only (512 graphs/seed, 1 goal/graph, "
        "exact 4-step horizon). Each merged graph redirects 6 second-in-pair sources per relation to "
        "match the first-in-pair's original destination (in-degree 2 for 6 nodes, 0 for 6 nodes).",
        "",
        "> **Disclosure:** Fixed synthetic grammar, fixed threshold `0.80`, handwritten search, "
        "and new converging-path graph distribution. No speed claim or learned planning claim.",
        "",
        "## Per-Seed Summary",
        "",
        "| Seed | Variant | Reach | Unreach | Meet AccCorr | Fwd AccCorr | WrongInv Raw | Meet FalseAbst | Meet Wrong | Meet UnreachAcc | Meet SilentWrong/All | Δ(M-F) | Updates (M/F/W) |",
        "|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in results:
        for v in VARIANTS:
            m = r["metrics"][v]
            d = m["denominators"]
            pm = m["planners"]["meet"]
            pf = m["planners"]["forward"]
            pw = m["planners"]["wrong_inverse"]
            c = m["comparison"]
            u = r["update_counts"][v]
            lines.append(
                f"| {r['seed']} | {v} | {d['reachable']} | {d['unreachable']} | "
                f"{pm['reachable_accepted_correct_rate']:.2%} | {pf['reachable_accepted_correct_rate']:.2%} | "
                f"{pw['raw_reachable_correct_rate']:.2%} | {pm['false_abstention_rate']:.2%} | "
                f"{pm['wrong_plan_rate']:.2%} | {pm['unreachable_accepted_rate']:.2%} | "
                f"{pm['silent_wrong_all_rate']:.2%} | {c['meet_minus_forward_pp']:+.2f}pp | "
                f"{u['meet']}/{u['forward']}/{u['wrong_inverse']} |"
            )
    lines += [
        "",
        "## Gates and Reachability Shift",
        "",
        "| Seed | Prereq | Pass | R->R | R->U | U->R | U->U | Changed |",
        "|---:|:---:|:---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        rs = r["reachability_shift"]
        lines.append(
            f"| {r['seed']} | {r['gates']['prerequisites_passed']} | {r['passed']} | "
            f"{rs['orig_reach_to_merged_reach']} | {rs['orig_reach_to_merged_unreach']} | "
            f"{rs['orig_unreach_to_merged_reach']} | {rs['orig_unreach_to_merged_unreach']} | "
            f"{rs['changed_reachability']} |"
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
        experiment="J246-converging-paths",
        config=CONFIG,
        config_sha256=hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest(),
        results=results,
        passed=all(row["passed"] for row in results),
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "converging-paths.json").write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False))
    (out / "converging-paths.md").write_text(report(payload))
    print(report(payload))


if __name__ == "__main__":
    main()

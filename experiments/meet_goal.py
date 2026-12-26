"""J245. Meet-in-the-middle planning via frozen two-relation K/V swap."""

import argparse
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments import goal_rollout as gr
from experiments import text_transitions as tt
from experiments import token_routing as routing
from experiments import two_relations as tr

SEEDS = (275, 276, 277)
HORIZON = 4
HALF_HORIZON = 2
NUM_PLANS = 1 << HORIZON  # 16
NUM_HALF_PLANS = 1 << HALF_HORIZON  # 4
THRESHOLD = 0.80
GOAL_RNG_OFFSET = 35
MIN_REACHABLE = 300
MIN_UNREACHABLE = 50
ACCEPTED_CORRECT_MIN = 0.95
UNREACHABLE_ACCEPTED_MAX = 0.01
MEET_VS_FORWARD_TOL = 0.02
MARGIN_MIN = 0.40
MEET_UPDATES_MAX = 12
FORWARD_UPDATES_EXPECTED = 30

# Lexicographic order: 0000, 0001, ..., 1111
PLANS = gr.PLANS

# For plan p with bits (b0, b1, b2, b3):
#   forward middle state index: f_idx = b0*2 + b1
#   backward path from goal is (b3, b2), reversed to form suffix (b2, b3)
#   backward middle state index: b_idx = b3*2 + b2
PLAN_F_IDX = np.array([PLANS[p, 0] * 2 + PLANS[p, 1] for p in range(NUM_PLANS)], dtype=np.int32)
PLAN_B_IDX = np.array([PLANS[p, 3] * 2 + PLANS[p, 2] for p in range(NUM_PLANS)], dtype=np.int32)

CONFIG = dict(
    seeds=list(SEEDS),
    base_experiment="J243-two-relations",
    train_graphs=tr.NUM_GRAPHS_TRAIN,
    test_graphs=tr.NUM_GRAPHS_TEST,
    nodes_per_graph=tr.NUM_NODES,
    clauses_per_graph=tr.NUM_CLAUSES,
    relations=tr.NUM_RELATIONS,
    horizon=HORIZON,
    half_horizon=HALF_HORIZON,
    num_plans=NUM_PLANS,
    layout="held_only",
    goal_rng_offset=GOAL_RNG_OFFSET,
    goals_per_graph=1,
    threshold=THRESHOLD,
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
    meet_vs_forward_tol=MEET_VS_FORWARD_TOL,
    margin_min=MARGIN_MIN,
    meet_updates_max=MEET_UPDATES_MAX,
    forward_updates_expected=FORWARD_UPDATES_EXPECTED,
)


def digest(arr) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def sample_goals(held_clauses: np.ndarray, seed: int) -> np.ndarray:
    """Sample exactly one goal uniformly from each graph's 12 sorted nodes (including start)."""
    n_graphs = held_clauses.shape[0]
    rng = np.random.default_rng(seed * 1000 + GOAL_RNG_OFFSET)
    picks = rng.integers(0, tr.NUM_NODES, size=n_graphs)
    goals = np.empty(n_graphs, dtype=np.int32)
    for i in range(n_graphs):
        nodes = gr.graph_nodes_from_clauses(held_clauses[i])
        goals[i] = nodes[int(picks[i])]
    return goals


def _expand_binary_tree(start_embs, keys, values, rel_probs, depth: int, rel_temp: float):
    """Expand a full binary tree sharing parent states.

    Returns (leaf_states [N, 2**depth, D], update_count_per_query).
    """
    n_graphs = start_embs.shape[0]
    level = [start_embs]
    updates = 0
    zero = jnp.zeros((n_graphs,), dtype=jnp.int32)
    one = jnp.ones((n_graphs,), dtype=jnp.int32)
    for _ in range(depth):
        next_level = []
        for parent in level:
            next_level.append(tr.step_fn(parent, keys, values, rel_probs, zero, rel_temp=rel_temp))
            next_level.append(tr.step_fn(parent, keys, values, rel_probs, one, rel_temp=rel_temp))
            updates += 2
        level = next_level
    return jnp.stack(level, axis=1), updates


def run_planners(params, vocab: np.ndarray, clauses: np.ndarray, starts: np.ndarray, goals: np.ndarray):
    """Run meet, forward-only (tree), and wrong-inverse planners on embedded inputs only."""
    table = jnp.asarray(vocab, dtype=jnp.float32)
    entities = tt.l2_normalize(table[: tt.NUM_ENTITIES], axis=-1)
    c_tokens = table[jnp.asarray(clauses, dtype=jnp.int32)]  # [N, 24, 3, D]
    keys, values, rel_probs = tr.encode_clauses(params, c_tokens)
    start_embs = entities[jnp.asarray(starts, dtype=jnp.int32)]  # [N, D]
    goal_embs = entities[jnp.asarray(goals, dtype=jnp.int32)]  # [N, D]

    # Forward prefix tree (depth 2: 2+4 = 6 updates), reused for meet & wrong_inverse
    fwd_mid, fwd2_updates = _expand_binary_tree(start_embs, keys, values, rel_probs, HALF_HORIZON, tr.REL_BONUS_TEMP)

    # Backward tree from goal with swapped K/V (depth 2: 2+4 = 6 updates)
    bwd_mid, bwd2_updates = _expand_binary_tree(goal_embs, values, keys, rel_probs, HALF_HORIZON, tr.REL_BONUS_TEMP)

    # Wrong-inverse control: backward tree from goal with forward K/V (depth 2: 2+4 = 6 updates)
    wrong_mid, wrong2_updates = _expand_binary_tree(goal_embs, keys, values, rel_probs, HALF_HORIZON, tr.REL_BONUS_TEMP)

    # Full forward-only 4-step tree sharing prefixes (2+4+8+16 = 30 updates)
    fwd_full, fwd4_updates = _expand_binary_tree(start_embs, keys, values, rel_probs, HORIZON, tr.REL_BONUS_TEMP)

    fwd_mid_np = np.asarray(jax.device_get(fwd_mid), dtype=np.float32)
    bwd_mid_np = np.asarray(jax.device_get(bwd_mid), dtype=np.float32)
    wrong_mid_np = np.asarray(jax.device_get(wrong_mid), dtype=np.float32)
    fwd_full_np = np.asarray(jax.device_get(fwd_full), dtype=np.float32)
    goal_embs_np = np.asarray(jax.device_get(goal_embs), dtype=np.float32)

    # Cosine similarities for all 16 complete plans (ties -> lowest lexicographic index)
    meet_sims = np.sum(fwd_mid_np[:, PLAN_F_IDX, :] * bwd_mid_np[:, PLAN_B_IDX, :], axis=-1).astype(np.float32)
    wrong_sims = np.sum(fwd_mid_np[:, PLAN_F_IDX, :] * wrong_mid_np[:, PLAN_B_IDX, :], axis=-1).astype(np.float32)
    fwd_sims = np.einsum("nd,npd->np", goal_embs_np, fwd_full_np).astype(np.float32)

    def _decide(sims: np.ndarray):
        choices = np.argmax(sims, axis=-1).astype(np.int32)
        accepted = np.max(sims, axis=-1) >= THRESHOLD
        return choices, accepted

    meet_choices, meet_accepted = _decide(meet_sims)
    fwd_choices, fwd_accepted = _decide(fwd_sims)
    wrong_choices, wrong_accepted = _decide(wrong_sims)

    update_counts = dict(
        meet=int(fwd2_updates + bwd2_updates),
        forward=int(fwd4_updates),
        wrong_inverse=int(fwd2_updates + wrong2_updates),
    )
    comparisons = dict(meet=NUM_PLANS, forward=NUM_PLANS, wrong_inverse=NUM_PLANS)

    return dict(
        sims=dict(meet=meet_sims, forward=fwd_sims, wrong_inverse=wrong_sims),
        choices=dict(meet=meet_choices, forward=fwd_choices, wrong_inverse=wrong_choices),
        accepted=dict(meet=meet_accepted, forward=fwd_accepted, wrong_inverse=wrong_accepted),
        update_counts=update_counts,
        comparisons=comparisons,
    )


def compute_metrics(
    choices: dict[str, np.ndarray],
    accepted: dict[str, np.ndarray],
    goals: np.ndarray,
    sym_end: np.ndarray,
) -> dict:
    """Score committed plan indices against symbolic ground truth."""
    n_graphs = goals.shape[0]
    reaches = sym_end == goals[:, None]  # [N, 16]
    reachable = np.any(reaches, axis=-1)
    unreachable = ~reachable
    n_reach = int(np.sum(reachable))
    n_unreach = int(np.sum(unreachable))

    rows = np.arange(n_graphs)
    per_planner = {}
    correct_mask = {}
    acc_correct_mask = {}
    for name in ("meet", "forward", "wrong_inverse"):
        c = choices[name]
        a = accepted[name]
        ok = sym_end[rows, c] == goals
        correct_mask[name] = ok
        acc_ok = reachable & a & ok
        acc_correct_mask[name] = acc_ok

        acc_correct = int(np.sum(acc_ok))
        false_abst = int(np.sum(reachable & (~a)))
        wrong_plans = int(np.sum(reachable & a & (~ok)))
        unreach_acc = int(np.sum(unreachable & a))
        raw_reach_ok = int(np.sum(reachable & ok))

        per_planner[name] = dict(
            reachable_accepted_correct=acc_correct,
            reachable_accepted_correct_rate=float(acc_correct / n_reach) if n_reach > 0 else 0.0,
            false_abstention=false_abst,
            false_abstention_rate=float(false_abst / n_reach) if n_reach > 0 else 0.0,
            wrong_plans=wrong_plans,
            wrong_plan_rate=float(wrong_plans / n_reach) if n_reach > 0 else 0.0,
            unreachable_accepted=unreach_acc,
            unreachable_accepted_rate=float(unreach_acc / n_unreach) if n_unreach > 0 else 0.0,
            raw_reachable_correct=raw_reach_ok,
            raw_reachable_correct_rate=float(raw_reach_ok / n_reach) if n_reach > 0 else 0.0,
        )

    diff = choices["meet"] != choices["forward"]
    changed_plans = int(np.sum(diff))
    alternate_correct = int(np.sum(diff & acc_correct_mask["meet"] & acc_correct_mask["forward"]))

    meet_rate = per_planner["meet"]["reachable_accepted_correct_rate"]
    fwd_rate = per_planner["forward"]["reachable_accepted_correct_rate"]
    wrong_raw_rate = per_planner["wrong_inverse"]["raw_reachable_correct_rate"]

    return dict(
        denominators=dict(
            total_goals=int(n_graphs),
            reachable=n_reach,
            unreachable=n_unreach,
        ),
        planners=per_planner,
        comparison=dict(
            changed_plans=changed_plans,
            alternate_correct=alternate_correct,
            meet_minus_forward_pp=float((meet_rate - fwd_rate) * 100.0),
            meet_minus_wrong_inverse_raw_pp=float((meet_rate - wrong_raw_rate) * 100.0),
        ),
    )


def evaluate_gates(
    metrics: dict,
    update_counts: dict,
    split: bool,
    frozen: bool,
    train_cells_ok: bool,
) -> dict:
    d = metrics["denominators"]
    pm = metrics["planners"]["meet"]
    pf = metrics["planners"]["forward"]
    pw = metrics["planners"]["wrong_inverse"]

    prereq = dict(
        split=bool(split),
        frozen=bool(frozen),
        train_cells_ok=bool(train_cells_ok),
        enough_reachable=d["reachable"] >= MIN_REACHABLE,
        enough_unreachable=d["unreachable"] >= MIN_UNREACHABLE,
    )
    checks = dict(
        forward_accepted_correct=pf["reachable_accepted_correct_rate"] >= ACCEPTED_CORRECT_MIN,
        forward_unreachable_accepted=pf["unreachable_accepted_rate"] <= UNREACHABLE_ACCEPTED_MAX,
        meet_accepted_correct=pm["reachable_accepted_correct_rate"] >= ACCEPTED_CORRECT_MIN,
        meet_unreachable_accepted=pm["unreachable_accepted_rate"] <= UNREACHABLE_ACCEPTED_MAX,
        meet_within_2pp_of_forward=abs(pm["reachable_accepted_correct_rate"] - pf["reachable_accepted_correct_rate"]) <= MEET_VS_FORWARD_TOL,
        meet_beats_wrong_inverse_40pp=(pm["reachable_accepted_correct_rate"] - pw["raw_reachable_correct_rate"]) >= MARGIN_MIN,
        meet_updates_le_12=update_counts["meet"] <= MEET_UPDATES_MAX,
        forward_updates_eq_30=update_counts["forward"] == FORWARD_UPDATES_EXPECTED,
    )
    prereq_ok = all(prereq.values())
    transfer_ok = all(checks.values())
    return dict(
        prerequisites=prereq,
        prerequisites_passed=prereq_ok,
        checks=checks,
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
    held_clauses = test["held_clauses"]
    starts = test["starts"]
    # Explicitly ignore test["actions"] and test["targets"].

    goals = sample_goals(held_clauses, seed)
    out = run_planners(params, vocab, held_clauses, starts, goals)
    for k, arr in out["sims"].items():
        if not np.isfinite(arr).all():
            raise ValueError(f"Nonfinite similarities in {k} for seed {seed}")

    # Symbolic execution only after all planner decisions are committed.
    sym_end = gr.symbolic_endpoints(held_clauses, starts)
    metrics = compute_metrics(out["choices"], out["accepted"], goals, sym_end)

    after = tt.params_fingerprint(params)
    frozen = fit["fp_trained"] == after != fit["fp_init"]
    gates = evaluate_gates(metrics, out["update_counts"], split, frozen, fit["train_cells_ok"])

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
        update_counts=out["update_counts"],
        comparisons=out["comparisons"],
        sha256=dict(
            bank=digest(bank),
            verbs=digest(verb_vecs),
            held_clauses=digest(held_clauses),
            starts=digest(starts),
            goals=digest(goals),
            sims={k: digest(v) for k, v in out["sims"].items()},
            choices={k: digest(v) for k, v in out["choices"].items()},
            accepted={k: digest(v) for k, v in out["accepted"].items()},
        ),
        metrics=metrics,
        held_clauses=held_clauses.tolist(),
        starts=starts.tolist(),
        goals=goals.tolist(),
        sims={k: v.tolist() for k, v in out["sims"].items()},
        choices={k: v.tolist() for k, v in out["choices"].items()},
        accepted={k: v.tolist() for k, v in out["accepted"].items()},
    )


def report(payload: dict) -> str:
    results = payload["results"]
    status = "PASS" if payload["passed"] else (
        "INCONCLUSIVE" if not all(r["gates"]["prerequisites_passed"] for r in results) else "FAIL"
    )
    lines = [
        "# J245. Meet-in-the-middle planning via frozen K/V swap",
        "",
        f"**Overall gate:** {status}",
        "",
        "Uses unchanged J243 `train_seed` (256 parameters, frozen before test generation) on held-out "
        "layout only (512 graphs/seed, 1 uniformly sampled goal/graph including start, exact 4-step horizon). "
        "Compares meet-in-the-middle (`12` state updates/query, swapped K/V from goal, reversed suffix bits), "
        "forward-only 4-step tree (`30` updates/query), and wrong-inverse control (`12` updates/query, forward K/V from goal). "
        "All planners make `16` cosine comparisons and abstain below `0.80`.",
        "",
        "> **Disclosure:** Cost applies per isolated single-goal query; for all 12 goals simultaneously, "
        "the forward-only tree amortizes across goals. Relies on bijective relations, fixed synthetic grammar, "
        "exact 4-step horizon, and handwritten search. No speed claim or learned planning claim.",
        "",
        "## Per-Seed Results",
        "",
        "| Seed | Reach | Unreach | Meet AccCorr | Fwd AccCorr | WrongInv Raw | Meet UnreachAcc | Fwd UnreachAcc | Δ(M-F) | Δ(M-Wraw) | Changed | AltCorr | Updates (M/F/W) | Pass |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|",
    ]
    for r in results:
        d = r["metrics"]["denominators"]
        pm = r["metrics"]["planners"]["meet"]
        pf = r["metrics"]["planners"]["forward"]
        pw = r["metrics"]["planners"]["wrong_inverse"]
        c = r["metrics"]["comparison"]
        u = r["update_counts"]
        lines.append(
            f"| {r['seed']} | {d['reachable']} | {d['unreachable']} | "
            f"{pm['reachable_accepted_correct_rate']:.2%} | {pf['reachable_accepted_correct_rate']:.2%} | "
            f"{pw['raw_reachable_correct_rate']:.2%} | {pm['unreachable_accepted_rate']:.2%} | "
            f"{pf['unreachable_accepted_rate']:.2%} | {c['meet_minus_forward_pp']:+.2f}pp | "
            f"{c['meet_minus_wrong_inverse_raw_pp']:+.2f}pp | {c['changed_plans']} | {c['alternate_correct']} | "
            f"{u['meet']}/{u['forward']}/{u['wrong_inverse']} | {r['passed']} |"
        )
    lines += [
        "",
        "## Per-Seed Counts",
        "",
        "| Seed | Planner | AccCorr | FalseAbst | Wrong | UnreachAcc | RawReachOK |",
        "|---:|:---|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        for name in ("meet", "forward", "wrong_inverse"):
            p = r["metrics"]["planners"][name]
            lines.append(
                f"| {r['seed']} | {name} | {p['reachable_accepted_correct']} | "
                f"{p['false_abstention']} | {p['wrong_plans']} | "
                f"{p['unreachable_accepted']} | {p['raw_reachable_correct']} |"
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
        experiment="J245-meet-goal",
        config=CONFIG,
        config_sha256=hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest(),
        results=results,
        passed=all(row["passed"] for row in results),
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "meet-goal.json").write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False))
    (out / "meet-goal.md").write_text(report(payload))
    print(report(payload))


if __name__ == "__main__":
    main()

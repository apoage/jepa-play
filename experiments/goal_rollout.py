"""J244. Goal-conditioned planning via frozen two-relation text dynamics."""

import argparse
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments import text_transitions as tt
from experiments import token_routing as routing
from experiments import two_relations as tr

SEEDS = (272, 273, 274)
HORIZON = 4
NUM_PLANS = 1 << HORIZON  # 16
THRESHOLD = 0.80
MIN_COUNT = 100
ACCEPTED_CORRECT_MIN = 0.95
UNREACHABLE_ACCEPTED_MAX = 0.01
FORCED_ACC_MIN = 0.95
MARGIN_MIN = 0.40
CONTROLS = ("greedy", "zero_bonus", "goal_blind")

# Lexicographic order: 0000, 0001, ..., 1111
PLANS = np.array(
    [[(p >> (HORIZON - 1 - k)) & 1 for k in range(HORIZON)] for p in range(NUM_PLANS)],
    dtype=np.int32,
)

CONFIG = dict(
    seeds=list(SEEDS),
    base_experiment="J243-two-relations",
    train_graphs=tr.NUM_GRAPHS_TRAIN,
    test_graphs=tr.NUM_GRAPHS_TEST,
    nodes_per_graph=tr.NUM_NODES,
    clauses_per_graph=tr.NUM_CLAUSES,
    relations=tr.NUM_RELATIONS,
    horizon=HORIZON,
    num_plans=NUM_PLANS,
    layout="held_only",
    threshold=THRESHOLD,
    tie_break="lexicographic_first",
    greedy_tie_break="action_0",
    parameters=tr.ROUTER_PARAMS,
    relation_bonus_temperature=tr.REL_BONUS_TEMP,
    dimension=tt.EMB_DIM,
    feedback="continuous_no_intermediate_id",
    external_memory=False,
    teacher=False,
    controls=list(CONTROLS),
    min_unreachable_count=MIN_COUNT,
    min_forced_per_bit_count=MIN_COUNT,
    accepted_correct_min=ACCEPTED_CORRECT_MIN,
    unreachable_accepted_max=UNREACHABLE_ACCEPTED_MAX,
    forced_acc_min=FORCED_ACC_MIN,
    margin_min=MARGIN_MIN,
)


def digest(arr) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def parse_graph_tokens(clauses: np.ndarray) -> list[dict[int, int]]:
    """Reconstruct both successor permutations from clause token IDs [24, 3]."""
    succ = [{}, {}]
    for row in clauses:
        t0, t1, t2 = int(row[0]), int(row[1]), int(row[2])
        if t0 >= tt.NUM_ENTITIES:
            v, a, b = t0, t1, t2
        elif t1 >= tt.NUM_ENTITIES:
            v, a, b = t1, t0, t2
        else:
            v, a, b = t2, t0, t1
        v_off = v - tt.NUM_ENTITIES
        r, d = v_off // 2, v_off % 2
        src, dst = (a, b) if d == 0 else (b, a)
        succ[r][src] = dst
    return succ


def graph_nodes_from_clauses(clauses: np.ndarray) -> np.ndarray:
    """Return sorted array of the 12 node IDs present in clauses [24, 3]."""
    nodes = set()
    for row in clauses:
        for t in row:
            ti = int(t)
            if ti < tt.NUM_ENTITIES:
                nodes.add(ti)
    return np.array(sorted(nodes), dtype=np.int32)


def rollout_all_plans(params, vocab: np.ndarray, clauses: np.ndarray, starts: np.ndarray, rel_temp: float = tr.REL_BONUS_TEMP) -> np.ndarray:
    """Roll out all 16 binary plans from embedded starts.

    Returns L2-normalized endpoint vectors of shape [N, 16, D].
    Shared across all 12 goals for each graph; no intermediate ID feedback.
    """
    table = jnp.asarray(vocab, dtype=jnp.float32)
    entities = tt.l2_normalize(table[: tt.NUM_ENTITIES], axis=-1)
    c_tokens = table[jnp.asarray(clauses, dtype=jnp.int32)]  # [N, 24, 3, D]
    keys, values, rel_probs = tr.encode_clauses(params, c_tokens)
    start_embs = entities[jnp.asarray(starts, dtype=jnp.int32)]  # [N, D]
    plans_j = jnp.asarray(PLANS, dtype=jnp.int32)  # [16, 4]

    n_graphs = start_embs.shape[0]
    endpoints = []
    for p_idx in range(NUM_PLANS):
        state = start_embs
        for k in range(HORIZON):
            act = jnp.full((n_graphs,), plans_j[p_idx, k], dtype=jnp.int32)
            state = tr.step_fn(state, keys, values, rel_probs, act, rel_temp=rel_temp)
        endpoints.append(state)
    out = jnp.stack(endpoints, axis=1)  # [N, 16, D]
    return np.asarray(jax.device_get(out), dtype=np.float32)


def plan_exhaustive(endpoints: np.ndarray, goal_embs: np.ndarray, threshold: float = THRESHOLD):
    """Select max-cosine plan (ties first) using only endpoint and goal vectors.

    endpoints: [N, 16, D], goal_embs: [N, 12, D].
    Returns:
      sims: [N, 12, 16] cosine similarities
      choices: [N, 12] selected plan index in 0..15
      accepted: [N, 12] bool (best_cos >= threshold)
    """
    sims = np.einsum("ngd,npd->ngp", goal_embs, endpoints).astype(np.float32)
    choices = np.argmax(sims, axis=-1).astype(np.int32)
    best_cos = np.max(sims, axis=-1)
    accepted = best_cos >= threshold
    return sims, choices, accepted


def plan_greedy(params, vocab: np.ndarray, clauses: np.ndarray, starts: np.ndarray, goal_embs: np.ndarray) -> np.ndarray:
    """Four-step greedy planner: pick action 0 or 1 with higher immediate cosine (ties -> 0).

    Uses only embedded goal vectors. Returns plan indices [N, 12] in 0..15.
    """
    table = jnp.asarray(vocab, dtype=jnp.float32)
    entities = tt.l2_normalize(table[: tt.NUM_ENTITIES], axis=-1)
    c_tokens = table[jnp.asarray(clauses, dtype=jnp.int32)]
    keys, values, rel_probs = tr.encode_clauses(params, c_tokens)
    start_embs = entities[jnp.asarray(starts, dtype=jnp.int32)]  # [N, D]
    goals_j = jnp.asarray(goal_embs, dtype=jnp.float32)  # [N, 12, D]

    n_graphs, n_goals, dim = goals_j.shape
    keys_b = jnp.repeat(keys, n_goals, axis=0)
    values_b = jnp.repeat(values, n_goals, axis=0)
    rel_b = jnp.repeat(rel_probs, n_goals, axis=0)
    state = jnp.repeat(start_embs, n_goals, axis=0)
    flat_goals = goals_j.reshape(n_graphs * n_goals, dim)

    zeros = jnp.zeros((n_graphs * n_goals,), dtype=jnp.int32)
    ones = jnp.ones((n_graphs * n_goals,), dtype=jnp.int32)

    plan_bits = []
    for _ in range(HORIZON):
        s0 = tr.step_fn(state, keys_b, values_b, rel_b, zeros, rel_temp=tr.REL_BONUS_TEMP)
        s1 = tr.step_fn(state, keys_b, values_b, rel_b, ones, rel_temp=tr.REL_BONUS_TEMP)
        c0 = jnp.sum(s0 * flat_goals, axis=-1)
        c1 = jnp.sum(s1 * flat_goals, axis=-1)
        choose_1 = c1 > c0  # ties -> 0
        bit = choose_1.astype(jnp.int32)
        plan_bits.append(bit)
        state = jnp.where(choose_1[:, None], s1, s0)

    bits_arr = np.asarray(jax.device_get(jnp.stack(plan_bits, axis=-1)), dtype=np.int32)  # [N*12, 4]
    weights = np.array([1 << (HORIZON - 1 - k) for k in range(HORIZON)], dtype=np.int32)
    idx = (bits_arr @ weights).reshape(n_graphs, n_goals).astype(np.int32)
    return idx


def symbolic_endpoints(held_clauses: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Execute all 16 binary plans symbolically in ground truth. Returns [N, 16] node IDs."""
    n = len(starts)
    out = np.empty((n, NUM_PLANS), dtype=np.int32)
    for i in range(n):
        succ = parse_graph_tokens(held_clauses[i])
        s = int(starts[i])
        for p_idx in range(NUM_PLANS):
            cur = s
            for k in range(HORIZON):
                cur = succ[int(PLANS[p_idx, k])][cur]
            out[i, p_idx] = cur
    return out


def compute_metrics(
    choices: np.ndarray,
    accepted: np.ndarray,
    ctrl_choices: dict[str, np.ndarray],
    goals: np.ndarray,
    sym_end: np.ndarray,
) -> dict:
    """Score committed plan indices against symbolic ground truth."""
    n_graphs, n_goals = goals.shape
    # [N, 12, 16] bool: plan p reaches goal g
    reaches = sym_end[:, None, :] == goals[:, :, None]
    reachable = np.any(reaches, axis=-1)
    unreachable = ~reachable
    reach_0 = np.any(reaches[:, :, :8], axis=-1)  # first bit 0
    reach_1 = np.any(reaches[:, :, 8:], axis=-1)  # first bit 1
    forced_0 = reach_0 & (~reach_1)
    forced_1 = reach_1 & (~reach_0)
    both = reach_0 & reach_1

    chosen_end = np.take_along_axis(sym_end, choices, axis=-1)  # [N, 12]
    plan_correct = chosen_end == goals
    chosen_first_bit = PLANS[choices, 0]

    acc_correct = int(np.sum(reachable & accepted & plan_correct))
    false_abst = int(np.sum(reachable & (~accepted)))
    wrong_plans = int(np.sum(reachable & accepted & (~plan_correct)))
    unreach_acc = int(np.sum(unreachable & accepted))
    f0_correct = int(np.sum(forced_0 & accepted & (chosen_first_bit == 0)))
    f1_correct = int(np.sum(forced_1 & accepted & (chosen_first_bit == 1)))

    n_reach = int(np.sum(reachable))
    n_unreach = int(np.sum(unreachable))
    n_f0 = int(np.sum(forced_0))
    n_f1 = int(np.sum(forced_1))
    n_both = int(np.sum(both))

    acc_correct_rate = float(acc_correct / n_reach) if n_reach > 0 else 0.0
    false_abst_rate = float(false_abst / n_reach) if n_reach > 0 else 0.0
    wrong_plan_rate = float(wrong_plans / n_reach) if n_reach > 0 else 0.0
    unreach_acc_rate = float(unreach_acc / n_unreach) if n_unreach > 0 else 0.0
    f0_acc = float(f0_correct / n_f0) if n_f0 > 0 else 0.0
    f1_acc = float(f1_correct / n_f1) if n_f1 > 0 else 0.0

    ctrl_metrics = {}
    for name, c_idx in ctrl_choices.items():
        c_end = np.take_along_axis(sym_end, c_idx, axis=-1)
        c_ok = c_end == goals
        c_reach_ok = int(np.sum(reachable & c_ok))
        c_rate = float(c_reach_ok / n_reach) if n_reach > 0 else 0.0
        ctrl_metrics[name] = dict(
            raw_reachable_correct=c_reach_ok,
            raw_reachable_correct_rate=c_rate,
            margin_pp=float((acc_correct_rate - c_rate) * 100.0),
        )

    return dict(
        denominators=dict(
            total_goals=int(n_graphs * n_goals),
            reachable=n_reach,
            unreachable=n_unreach,
            forced_0=n_f0,
            forced_1=n_f1,
            both=n_both,
        ),
        exhaustive=dict(
            reachable_accepted_correct=acc_correct,
            reachable_accepted_correct_rate=acc_correct_rate,
            false_abstention=false_abst,
            false_abstention_rate=false_abst_rate,
            wrong_plans=wrong_plans,
            wrong_plan_rate=wrong_plan_rate,
            unreachable_accepted=unreach_acc,
            unreachable_accepted_rate=unreach_acc_rate,
            forced_0_correct=f0_correct,
            forced_0_acc=f0_acc,
            forced_1_correct=f1_correct,
            forced_1_acc=f1_acc,
        ),
        controls=ctrl_metrics,
    )


def evaluate_gates(metrics: dict, split: bool, frozen: bool, train_cells_ok: bool) -> dict:
    d = metrics["denominators"]
    ex = metrics["exhaustive"]
    prereq = dict(
        split=bool(split),
        frozen=bool(frozen),
        train_cells_ok=bool(train_cells_ok),
        enough_unreachable=d["unreachable"] >= MIN_COUNT,
        enough_forced_0=d["forced_0"] >= MIN_COUNT,
        enough_forced_1=d["forced_1"] >= MIN_COUNT,
    )
    checks = dict(
        reachable_accepted_correct=ex["reachable_accepted_correct_rate"] >= ACCEPTED_CORRECT_MIN,
        unreachable_accepted=ex["unreachable_accepted_rate"] <= UNREACHABLE_ACCEPTED_MAX,
        forced_0_acc=ex["forced_0_acc"] >= FORCED_ACC_MIN,
        forced_1_acc=ex["forced_1_acc"] >= FORCED_ACC_MIN,
    )
    for name in CONTROLS:
        margin = ex["reachable_accepted_correct_rate"] - metrics["controls"][name]["raw_reachable_correct_rate"]
        checks[f"beats_{name}_40pp"] = margin >= MARGIN_MIN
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

    # Scorer constructs goal list (all 12 graph nodes including start) and passes only embedded vectors.
    goals = np.stack([graph_nodes_from_clauses(c) for c in held_clauses], axis=0)  # [N, 12]
    entities = tt.l2_normalize(vocab[: tt.NUM_ENTITIES], axis=-1)
    goal_embs = entities[goals]  # [N, 12, D]

    # Planner: exhaustive with shared continuous rollout
    endpoints = rollout_all_plans(params, vocab, held_clauses, starts, rel_temp=tr.REL_BONUS_TEMP)
    sims, choices, accepted = plan_exhaustive(endpoints, goal_embs, threshold=THRESHOLD)
    if not np.isfinite(sims).all():
        raise ValueError(f"Nonfinite similarities for seed {seed}")

    # Controls
    zb_endpoints = rollout_all_plans(params, vocab, held_clauses, starts, rel_temp=0.0)
    _, zb_choices, _ = plan_exhaustive(zb_endpoints, goal_embs, threshold=THRESHOLD)
    greedy_choices = plan_greedy(params, vocab, held_clauses, starts, goal_embs)
    blind_choices = np.zeros_like(choices)

    ctrl_choices = {
        "greedy": greedy_choices,
        "zero_bonus": zb_choices,
        "goal_blind": blind_choices,
    }

    # Symbolic evaluator runs only after all model decisions are committed.
    sym_end = symbolic_endpoints(held_clauses, starts)
    metrics = compute_metrics(choices, accepted, ctrl_choices, goals, sym_end)

    after = tt.params_fingerprint(params)
    frozen = fit["fp_trained"] == after != fit["fp_init"]
    gates = evaluate_gates(metrics, split, frozen, fit["train_cells_ok"])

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
        sha256=dict(
            bank=digest(bank),
            verbs=digest(verb_vecs),
            held_clauses=digest(held_clauses),
            starts=digest(starts),
            goals=digest(goals),
            sims=digest(sims),
            choices=digest(choices),
            accepted=digest(accepted),
            controls={k: digest(v) for k, v in ctrl_choices.items()},
        ),
        metrics=metrics,
        held_clauses=held_clauses.tolist(),
        starts=starts.tolist(),
        goals=goals.tolist(),
        sims=sims.tolist(),
        choices=choices.tolist(),
        accepted=accepted.tolist(),
        controls={k: v.tolist() for k, v in ctrl_choices.items()},
    )


def report(payload: dict) -> str:
    results = payload["results"]
    status = "PASS" if payload["passed"] else (
        "INCONCLUSIVE" if not all(r["gates"]["prerequisites_passed"] for r in results) else "FAIL"
    )
    lines = [
        "# J244. Goal-conditioned planning via frozen two-relation rollout",
        "",
        f"**Overall gate:** {status}",
        "",
        "Uses unchanged J243 `train_seed` (256 parameters, frozen before test generation) on held-out "
        "layout only (512 graphs/seed, 12 goals/graph, exact 4-step horizon). Handwritten exhaustive search "
        "over all 16 binary plans with cosine threshold `0.80`.",
        "",
        "> **Disclosure:** Fixed synthetic grammar (24 clauses, 12 nodes, two Hamiltonian cycles), "
        "exact 4-step horizon, handwritten exhaustive search, and fixed cosine threshold `0.80`. "
        "No claim of learned search, general planning, or autonomous abstention.",
        "",
        "## Per-Seed Results",
        "",
        "| Seed | Reach | Unreach | F0 | F1 | Both | AccCorr | FalseAbst | Wrong | UnreachAcc | F0 Acc | F1 Acc | Pass |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for row in results:
        d = row["metrics"]["denominators"]
        ex = row["metrics"]["exhaustive"]
        lines.append(
            f"| {row['seed']} | {d['reachable']} | {d['unreachable']} | {d['forced_0']} | "
            f"{d['forced_1']} | {d['both']} | {ex['reachable_accepted_correct_rate']:.2%} | "
            f"{ex['false_abstention_rate']:.2%} | {ex['wrong_plan_rate']:.2%} | "
            f"{ex['unreachable_accepted_rate']:.2%} | {ex['forced_0_acc']:.2%} | "
            f"{ex['forced_1_acc']:.2%} | {row['passed']} |"
        )
    lines += [
        "",
        "## Controls (Raw Reachable Success vs Exhaustive Accepted-Correct)",
        "",
        "| Seed | Exhaustive (acc) | Greedy (raw) | Δ Greedy | Zero-bonus (raw) | Δ Zero-bonus | Goal-blind (raw) | Δ Goal-blind |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in results:
        ex_r = row["metrics"]["exhaustive"]["reachable_accepted_correct_rate"]
        cg = row["metrics"]["controls"]["greedy"]
        cz = row["metrics"]["controls"]["zero_bonus"]
        cb = row["metrics"]["controls"]["goal_blind"]
        lines.append(
            f"| {row['seed']} | {ex_r:.2%} | {cg['raw_reachable_correct_rate']:.2%} | {cg['margin_pp']:+.2f}pp | "
            f"{cz['raw_reachable_correct_rate']:.2%} | {cz['margin_pp']:+.2f}pp | "
            f"{cb['raw_reachable_correct_rate']:.2%} | {cb['margin_pp']:+.2f}pp |"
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
        experiment="J244-goal-rollout",
        config=CONFIG,
        config_sha256=hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest(),
        results=results,
        passed=all(row["passed"] for row in results),
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "goal-rollout.json").write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False))
    (out / "goal-rollout.md").write_text(report(payload))
    print(report(payload))


if __name__ == "__main__":
    main()

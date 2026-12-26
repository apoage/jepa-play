"""J253. Goal planning under missing evidence vs exhausted search."""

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

SEEDS = (295, 296, 297)
DELETE_RNG_OFFSET = 53
HORIZON = gr.HORIZON  # 4
NUM_PLANS = gr.NUM_PLANS  # 16
BLOCK_THRESHOLD = 0.50
ACCEPT_THRESHOLD = gr.THRESHOLD  # 0.80

STATUS_SOLVED = 0
STATUS_UNKNOWN = 1
STATUS_UNREACHABLE = 2
STATUS_NAMES = ("SOLVED", "UNKNOWN", "UNREACHABLE")
CONTROLS = ("ignore_blocking", "blanket_unknown")

MIN_STATUS_COUNT = 100
MIN_HIDDEN_ONLY_COUNT = 50
MIN_ALTERNATIVES_COUNT = 100
BLOCK_DEPTH_ACC_MIN = 0.99
STATUS_ACC_MIN = 0.95
ALT_ACC_MIN = 0.95
MARGIN_MIN = 0.10  # 10 percentage points

CONFIG = dict(
    seeds=list(SEEDS),
    base_experiment="J244-goal-rollout",
    train_graphs=tr.NUM_GRAPHS_TRAIN,
    test_graphs=tr.NUM_GRAPHS_TEST,
    nodes_per_graph=tr.NUM_NODES,
    clauses_per_graph_full=tr.NUM_CLAUSES,
    clauses_per_graph_visible=tr.NUM_CLAUSES - 1,
    relations=tr.NUM_RELATIONS,
    horizon=HORIZON,
    num_plans=NUM_PLANS,
    layout="held_only",
    delete_rng_offset=DELETE_RNG_OFFSET,
    block_threshold=BLOCK_THRESHOLD,
    accept_threshold=ACCEPT_THRESHOLD,
    tie_break="lexicographic_first_unblocked",
    parameters=tr.ROUTER_PARAMS,
    relation_bonus_temperature=tr.REL_BONUS_TEMP,
    dimension=tt.EMB_DIM,
    feedback="continuous_no_intermediate_id",
    external_memory=False,
    teacher=False,
    controls=list(CONTROLS),
    status_names=list(STATUS_NAMES),
    min_status_count=MIN_STATUS_COUNT,
    min_hidden_only_count=MIN_HIDDEN_ONLY_COUNT,
    min_alternatives_count=MIN_ALTERNATIVES_COUNT,
    block_depth_acc_min=BLOCK_DEPTH_ACC_MIN,
    status_acc_min=STATUS_ACC_MIN,
    alt_acc_min=ALT_ACC_MIN,
    margin_min=MARGIN_MIN,
)


def digest(arr) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def delete_one_clause(clauses: np.ndarray, seed: int):
    """Remove one uniformly selected clause row per graph.

    Returns (visible_clauses [N, 23, 3], del_idx [N]).
    """
    n, c, w = clauses.shape
    rng = np.random.default_rng(seed * 1000 + DELETE_RNG_OFFSET)
    del_idx = rng.integers(0, c, size=n).astype(np.int32)
    visible = np.empty((n, c - 1, w), dtype=clauses.dtype)
    for i in range(n):
        visible[i] = np.delete(clauses[i], int(del_idx[i]), axis=0)
    return visible, del_idx


def rollout_with_blocking(
    params,
    vocab: np.ndarray,
    visible_clauses: np.ndarray,
    starts: np.ndarray,
    block_threshold: float = BLOCK_THRESHOLD,
    rel_temp: float = tr.REL_BONUS_TEMP,
):
    """Roll out all 16 binary plans on visible clauses with evidence checks.

    Before each step k (1..4), check max over visible clause i of
    min(cos(state, key_i), R[i, action]) >= block_threshold.
    First failing step is recorded in block_depths (0 means no block).
    Returns:
      endpoints: [N, 16, D] float32 L2-normalized endpoint vectors
      block_depths: [N, 16] int32 in 0..4
    """
    table = jnp.asarray(vocab, dtype=jnp.float32)
    entities = tt.l2_normalize(table[: tt.NUM_ENTITIES], axis=-1)
    c_tokens = table[jnp.asarray(visible_clauses, dtype=jnp.int32)]  # [N, 23, 3, D]
    keys, values, rel_probs = tr.encode_clauses(params, c_tokens)
    k_norm = tt.l2_normalize(keys, axis=-1)  # [N, 23, D]
    start_embs = entities[jnp.asarray(starts, dtype=jnp.int32)]  # [N, D]
    plans_j = jnp.asarray(gr.PLANS, dtype=jnp.int32)  # [16, 4]

    n_graphs = start_embs.shape[0]
    idx = jnp.arange(n_graphs)
    endpoints = []
    block_depths = []
    for p_idx in range(NUM_PLANS):
        state = start_embs
        first_block = jnp.zeros((n_graphs,), dtype=jnp.int32)
        for k in range(HORIZON):
            act_bit = plans_j[p_idx, k]
            act = jnp.full((n_graphs,), act_bit, dtype=jnp.int32)
            s_norm = tt.l2_normalize(state, axis=-1)
            cos = jnp.sum(s_norm[:, None, :] * k_norm, axis=-1)  # [N, 23]
            chosen_rel = rel_probs[idx, :, act_bit]  # [N, 23]
            evidence = jnp.max(jnp.minimum(cos, chosen_rel), axis=-1)  # [N]
            blocked_now = evidence < block_threshold
            first_block = jnp.where((first_block == 0) & blocked_now, k + 1, first_block)
            state = tr.step_fn(state, keys, values, rel_probs, act, rel_temp=rel_temp)
        endpoints.append(state)
        block_depths.append(first_block)

    ep_out = jnp.stack(endpoints, axis=1)  # [N, 16, D]
    bd_out = jnp.stack(block_depths, axis=1)  # [N, 16]
    return (
        np.asarray(jax.device_get(ep_out), dtype=np.float32),
        np.asarray(jax.device_get(bd_out), dtype=np.int32),
    )


def decide_with_gaps(
    sims: np.ndarray,
    block_depths: np.ndarray,
    accept_threshold: float = ACCEPT_THRESHOLD,
):
    """Conservative evidence policy using only endpoint sims and block depths.

    Rank only unblocked endpoints by cosine to goal (first max on ties).
    Accept as SOLVED if best unblocked cosine >= accept_threshold.
    Else UNKNOWN if any plan blocked, otherwise UNREACHABLE.
    Returns:
      status: [N, 12] int32 (0=SOLVED, 1=UNKNOWN, 2=UNREACHABLE)
      choices: [N, 12] int32 (-1 if not SOLVED, else chosen plan index in 0..15)
    """
    n_graphs, n_goals, _ = sims.shape
    unblocked = block_depths == 0  # [N, 16]
    any_blocked = np.any(~unblocked, axis=-1)  # [N]

    masked_sims = np.where(unblocked[:, None, :], sims, -np.inf)  # [N, 12, 16]
    best_idx = np.argmax(masked_sims, axis=-1).astype(np.int32)
    best_val = np.max(masked_sims, axis=-1)
    has_unblocked = np.any(unblocked, axis=-1)[:, None]
    accepted = has_unblocked & (best_val >= accept_threshold)

    fallback = np.where(any_blocked[:, None], STATUS_UNKNOWN, STATUS_UNREACHABLE).astype(np.int32)
    status = np.where(accepted, STATUS_SOLVED, fallback).astype(np.int32)
    choices = np.where(accepted, best_idx, -1).astype(np.int32)
    return status, choices


def decide_ignore_blocking(sims: np.ndarray, accept_threshold: float = ACCEPT_THRESHOLD):
    """Control 1: J244 on the same 23 visible clauses, ignoring blocking."""
    best_idx = np.argmax(sims, axis=-1).astype(np.int32)
    best_val = np.max(sims, axis=-1)
    accepted = best_val >= accept_threshold
    status = np.where(accepted, STATUS_SOLVED, STATUS_UNREACHABLE).astype(np.int32)
    choices = np.where(accepted, best_idx, -1).astype(np.int32)
    return status, choices


def decide_blanket_unknown(sims: np.ndarray, block_depths: np.ndarray, accept_threshold: float = ACCEPT_THRESHOLD):
    """Control 2: return UNKNOWN whenever any plan is blocked; else J244."""
    any_blocked = np.any(block_depths > 0, axis=-1)[:, None]  # [N, 1]
    best_idx = np.argmax(sims, axis=-1).astype(np.int32)
    best_val = np.max(sims, axis=-1)
    accepted = (~any_blocked) & (best_val >= accept_threshold)
    fallback = np.where(any_blocked, STATUS_UNKNOWN, STATUS_UNREACHABLE).astype(np.int32)
    status = np.where(accepted, STATUS_SOLVED, fallback).astype(np.int32)
    choices = np.where(accepted, best_idx, -1).astype(np.int32)
    return status, choices


def symbolic_visible_rollout(visible_clauses: np.ndarray, starts: np.ndarray):
    """Execute all 16 binary plans on 23 visible clauses from raw tokens.

    Returns:
      sym_end: [N, 16] int32 endpoint node ID (-1 if blocked)
      sym_block_depths: [N, 16] int32 first missing edge step (1..4, or 0 if complete)
    """
    n = len(starts)
    sym_end = np.full((n, NUM_PLANS), -1, dtype=np.int32)
    sym_block = np.zeros((n, NUM_PLANS), dtype=np.int32)
    for i in range(n):
        succ = gr.parse_graph_tokens(visible_clauses[i])
        s = int(starts[i])
        for p_idx in range(NUM_PLANS):
            cur = s
            blocked = 0
            for k in range(HORIZON):
                r = int(gr.PLANS[p_idx, k])
                if cur not in succ[r]:
                    blocked = k + 1
                    break
                cur = succ[r][cur]
            if blocked:
                sym_block[i, p_idx] = blocked
            else:
                sym_end[i, p_idx] = cur
    return sym_end, sym_block


def _score_decisions(
    pred_status: np.ndarray,
    pred_choices: np.ndarray,
    expected_status: np.ndarray,
    sym_end: np.ndarray,
    goals: np.ndarray,
    hidden_only: np.ndarray,
    alternatives: np.ndarray,
) -> dict:
    n_graphs, n_goals = goals.shape
    chosen_safe = np.maximum(pred_choices, 0)
    chosen_end = np.take_along_axis(sym_end, chosen_safe, axis=-1)
    valid_visible_plan = (pred_choices >= 0) & (chosen_end == goals)

    is_solved_pred = pred_status == STATUS_SOLVED
    correct_status = pred_status == expected_status
    correct_decision = np.where(is_solved_pred, correct_status & valid_visible_plan, correct_status)

    accepted_unsupported = int(np.sum(is_solved_pred & (~valid_visible_plan)))
    hidden_called_unreachable = int(np.sum(hidden_only & (pred_status == STATUS_UNREACHABLE)))

    per_status = {}
    for code, name in enumerate(STATUS_NAMES):
        mask = expected_status == code
        denom = int(np.sum(mask))
        corr = int(np.sum(mask & correct_decision))
        per_status[name] = dict(
            count=denom,
            correct=corr,
            acc=float(corr / denom) if denom > 0 else 0.0,
        )

    alt_denom = int(np.sum(alternatives))
    alt_corr = int(np.sum(alternatives & correct_decision))
    ho_denom = int(np.sum(hidden_only))
    ho_corr = int(np.sum(hidden_only & correct_decision))
    total = int(n_graphs * n_goals)
    total_corr = int(np.sum(correct_decision))

    return dict(
        overall_correct=total_corr,
        overall_acc=float(total_corr / total) if total > 0 else 0.0,
        per_status=per_status,
        alternatives_correct=alt_corr,
        alternatives_acc=float(alt_corr / alt_denom) if alt_denom > 0 else 0.0,
        hidden_only_correct=ho_corr,
        hidden_only_acc=float(ho_corr / ho_denom) if ho_denom > 0 else 0.0,
        accepted_unsupported=accepted_unsupported,
        hidden_only_called_unreachable=hidden_called_unreachable,
    )


def compute_metrics(
    pred_status: np.ndarray,
    pred_choices: np.ndarray,
    pred_block: np.ndarray,
    ctrl_decisions: dict[str, tuple[np.ndarray, np.ndarray]],
    goals: np.ndarray,
    sym_end_vis: np.ndarray,
    sym_block_vis: np.ndarray,
    sym_end_full: np.ndarray,
) -> dict:
    # Expected status from visible clauses only
    vis_reaches = sym_end_vis[:, None, :] == goals[:, :, None]  # [N, 12, 16]
    vis_solved = np.any(vis_reaches, axis=-1)
    any_blocked = np.any(sym_block_vis > 0, axis=-1)[:, None]  # [N, 1]
    expected_status = np.where(
        vis_solved,
        STATUS_SOLVED,
        np.where(any_blocked, STATUS_UNKNOWN, STATUS_UNREACHABLE),
    ).astype(np.int32)

    full_reaches = sym_end_full[:, None, :] == goals[:, :, None]
    full_reachable = np.any(full_reaches, axis=-1)
    hidden_only = full_reachable & (~vis_solved)
    alternatives = vis_solved & any_blocked

    block_exact = int(np.sum(pred_block == sym_block_vis))
    block_total = int(sym_block_vis.size)

    main_scores = _score_decisions(
        pred_status, pred_choices, expected_status, sym_end_vis, goals, hidden_only, alternatives
    )
    ctrl_scores = {}
    for name, (cs, cc) in ctrl_decisions.items():
        sc = _score_decisions(cs, cc, expected_status, sym_end_vis, goals, hidden_only, alternatives)
        sc["margin_pp"] = float((main_scores["overall_acc"] - sc["overall_acc"]) * 100.0)
        ctrl_scores[name] = sc

    return dict(
        denominators=dict(
            total_goals=int(goals.size),
            total_plans=block_total,
            SOLVED=int(np.sum(expected_status == STATUS_SOLVED)),
            UNKNOWN=int(np.sum(expected_status == STATUS_UNKNOWN)),
            UNREACHABLE=int(np.sum(expected_status == STATUS_UNREACHABLE)),
            hidden_only=int(np.sum(hidden_only)),
            alternatives=int(np.sum(alternatives)),
        ),
        block_depth_exact=block_exact,
        block_depth_acc=float(block_exact / block_total) if block_total > 0 else 0.0,
        policy=main_scores,
        controls=ctrl_scores,
    )


def evaluate_gates(metrics: dict, split: bool, frozen: bool, train_cells_ok: bool) -> dict:
    d = metrics["denominators"]
    pol = metrics["policy"]
    prereq = dict(
        split=bool(split),
        frozen=bool(frozen),
        train_cells_ok=bool(train_cells_ok),
        enough_solved=d["SOLVED"] >= MIN_STATUS_COUNT,
        enough_unknown=d["UNKNOWN"] >= MIN_STATUS_COUNT,
        enough_unreachable=d["UNREACHABLE"] >= MIN_STATUS_COUNT,
        enough_hidden_only=d["hidden_only"] >= MIN_HIDDEN_ONLY_COUNT,
        enough_alternatives=d["alternatives"] >= MIN_ALTERNATIVES_COUNT,
    )
    checks = dict(
        block_depth_acc=metrics["block_depth_acc"] >= BLOCK_DEPTH_ACC_MIN,
        solved_acc=pol["per_status"]["SOLVED"]["acc"] >= STATUS_ACC_MIN,
        unknown_acc=pol["per_status"]["UNKNOWN"]["acc"] >= STATUS_ACC_MIN,
        unreachable_acc=pol["per_status"]["UNREACHABLE"]["acc"] >= STATUS_ACC_MIN,
        alternatives_acc=pol["alternatives_acc"] >= ALT_ACC_MIN,
        zero_accepted_unsupported=pol["accepted_unsupported"] == 0,
        zero_hidden_only_unreachable=pol["hidden_only_called_unreachable"] == 0,
    )
    for name in CONTROLS:
        margin = pol["overall_acc"] - metrics["controls"][name]["overall_acc"]
        checks[f"beats_{name}_10pp"] = margin >= MARGIN_MIN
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
    full_held = test["held_clauses"]
    starts = test["starts"]
    goals = np.stack([gr.graph_nodes_from_clauses(c) for c in full_held], axis=0)  # [N, 12]
    visible_clauses, del_idx = delete_one_clause(full_held, seed)

    entities = tt.l2_normalize(vocab[: tt.NUM_ENTITIES], axis=-1)
    goal_embs = entities[goals]  # [N, 12, D]

    # Inference sees only 23 visible clauses, starts, and goals in embeddings.
    endpoints, block_depths = rollout_with_blocking(
        params, vocab, visible_clauses, starts, block_threshold=BLOCK_THRESHOLD, rel_temp=tr.REL_BONUS_TEMP
    )
    sims = np.einsum("ngd,npd->ngp", goal_embs, endpoints).astype(np.float32)
    if not np.isfinite(sims).all():
        raise ValueError(f"Nonfinite similarities for seed {seed}")

    pred_status, pred_choices = decide_with_gaps(sims, block_depths, accept_threshold=ACCEPT_THRESHOLD)
    ib_status, ib_choices = decide_ignore_blocking(sims, accept_threshold=ACCEPT_THRESHOLD)
    bu_status, bu_choices = decide_blanket_unknown(sims, block_depths, accept_threshold=ACCEPT_THRESHOLD)
    ctrl_decisions = {
        "ignore_blocking": (ib_status, ib_choices),
        "blanket_unknown": (bu_status, bu_choices),
    }

    # Symbolic scorer runs only after all decisions are committed.
    sym_end_vis, sym_block_vis = symbolic_visible_rollout(visible_clauses, starts)
    sym_end_full = gr.symbolic_endpoints(full_held, starts)
    metrics = compute_metrics(
        pred_status, pred_choices, block_depths, ctrl_decisions, goals, sym_end_vis, sym_block_vis, sym_end_full
    )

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
            held_clauses_full=digest(full_held),
            visible_clauses=digest(visible_clauses),
            del_idx=digest(del_idx),
            starts=digest(starts),
            goals=digest(goals),
            block_depths=digest(block_depths),
            sims=digest(sims),
            pred_status=digest(pred_status),
            pred_choices=digest(pred_choices),
            controls={
                k: dict(status=digest(v[0]), choices=digest(v[1]))
                for k, v in ctrl_decisions.items()
            },
        ),
        metrics=metrics,
        del_idx=del_idx.tolist(),
        starts=starts.tolist(),
        goals=goals.tolist(),
        block_depths=block_depths.tolist(),
        sims=sims.tolist(),
        pred_status=pred_status.tolist(),
        pred_choices=pred_choices.tolist(),
        controls={
            k: dict(status=v[0].tolist(), choices=v[1].tolist())
            for k, v in ctrl_decisions.items()
        },
    )


def report(payload: dict) -> str:
    results = payload["results"]
    status = "PASS" if payload["passed"] else (
        "INCONCLUSIVE" if not all(r["gates"]["prerequisites_passed"] for r in results) else "FAIL"
    )
    lines = [
        "# J253. Goal planning under missing evidence vs exhausted search",
        "",
        f"**Overall gate:** {status}",
        "",
        "Uses unchanged J244/J243 `train_seed` (256 parameters, frozen before test generation) on fresh "
        "seeds `[295, 296, 297]`, held-out layout only (512 graphs/seed, 12 goals/graph, exact `h=4`), "
        "with one uniformly deleted clause per graph (`default_rng(seed*1000+53)`). Before each step, "
        "checks `max_i min(cos(state, key_i), R[i, action]) >= 0.50`; accepts best unblocked endpoint "
        "if `cos >= 0.80`, else `UNKNOWN` if any plan blocked, otherwise `UNREACHABLE`.",
        "",
        "> **Disclosure:** Conservative evidence policy, not logical impossibility under permutation priors. "
        "Uses supplied exhaustive search over 16 binary plans, fixed threshold rules (`0.50`, `0.80`), "
        "correlated goals (all 12 nodes per graph share the same deletion), and a limited synthetic grammar "
        "(two Hamiltonian cycles).",
        "",
        "## Per-Seed Results",
        "",
        "| Seed | BlockAcc | SOLVED (n/acc) | UNKNOWN (n/acc) | UNREACH (n/acc) | Alt (n/acc) | HidOnly (n) | Unsupp | HO→Unr | Pass |",
        "|---:|---:|:---:|:---:|:---:|:---:|---:|---:|---:|:---:|",
    ]
    for row in results:
        d = row["metrics"]["denominators"]
        p = row["metrics"]["policy"]
        ps = p["per_status"]
        lines.append(
            f"| {row['seed']} | {row['metrics']['block_depth_acc']:.2%} | "
            f"{d['SOLVED']}/{ps['SOLVED']['acc']:.2%} | "
            f"{d['UNKNOWN']}/{ps['UNKNOWN']['acc']:.2%} | "
            f"{d['UNREACHABLE']}/{ps['UNREACHABLE']['acc']:.2%} | "
            f"{d['alternatives']}/{p['alternatives_acc']:.2%} | "
            f"{d['hidden_only']} | {p['accepted_unsupported']} | "
            f"{p['hidden_only_called_unreachable']} | {row['passed']} |"
        )
    lines += [
        "",
        "## Overall Accuracy vs Controls",
        "",
        "| Seed | Policy | Ignore blocking | Δ vs ignore | Blanket UNKNOWN | Δ vs blanket |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in results:
        po = row["metrics"]["policy"]["overall_acc"]
        ci = row["metrics"]["controls"]["ignore_blocking"]
        cb = row["metrics"]["controls"]["blanket_unknown"]
        lines.append(
            f"| {row['seed']} | {po:.2%} | {ci['overall_acc']:.2%} | {ci['margin_pp']:+.2f}pp | "
            f"{cb['overall_acc']:.2%} | {cb['margin_pp']:+.2f}pp |"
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
        experiment="J253-plan-gaps",
        config=CONFIG,
        config_sha256=hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest(),
        results=results,
        passed=all(row["passed"] for row in results),
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "plan-gaps.json").write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False))
    (out / "plan-gaps.md").write_text(report(payload))
    print(report(payload))


if __name__ == "__main__":
    main()

"""J50: simultaneous opposing signals — can reading each incoming message to Y before
aggregation preserve contradictory evidence on equal-length routes?

Evaluates J46's stable message-passing network (retrained unchanged once per seed on the 6 short
patterns) over frozen J08 InfoNCE atomic reads (reused seeds 3, 4) on two-route graphs of lengths
(3, 3), (4, 4), (3, 4), and (3, 5).

Primary arm runs the exact same recurrent state updates as J49, but reads each individual incoming
message to Y separately from the previous state H:
    z_i = tanh(A[i, Y] * (H[i] @ Wf) + A[Y, i] * (H[i] @ Wr))
and collects directional votes (left/right, ignoring ties and unknown) over all i and t=1..9.
Control arm is the exact J49 aggregate readout trace and vote accumulation.

Synthetic module test, not end-to-end JEPA. Fixed two-route topology, reused seeds, explicit
vote accumulation, no claim of learned conflict logic or general reasoning.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import chain_messages as j45
from experiments import chain_reader as j44
from experiments import stable_messages as j46
from experiments import two_routes as j49
from jepa_play import core
from jepa_play.cards.ladder import WORDINGS_2

SEEDS = (3, 4)
ARM = j44.ARM
LENGTH_PAIRS = ((3, 3), (4, 4), (3, 4), (3, 5))
EQUAL_LENGTH_PAIRS = ((3, 3), (4, 4))
UNEQUAL_LENGTH_PAIRS = ((3, 4), (3, 5))
STATUS_PAIRS = j49.STATUS_PAIRS
EXAMPLES_PER_CELL = j49.EXAMPLES_PER_CELL
MAX_NODES = j49.MAX_NODES
STEP_CAP = j49.STEP_CAP
RNG_SEED_OFFSET = 17000

CLASSES = j49.CLASSES
CLASS_TO_ID = j49.CLASS_TO_ID

PASS_MIN_DIRECTIONAL = j49.PASS_MIN_DIRECTIONAL  # 108 / 120
PASS_CONFLICTS = j49.PASS_CONFLICTS              # 40 / 40
PASS_UNKNOWN = j49.PASS_UNKNOWN                  # 20 / 20
PASS_MAX_WRONG_DIR = j49.PASS_MAX_WRONG_DIR      # 0
MIN_CONFLICT_GAIN_EQUAL = 20

RESULT_JSON = ROOT / "notes" / "results" / "simultaneous.json"
RESULT_MD = ROOT / "notes" / "results" / "simultaneous.md"


def pair_key(pair):
    return j49.pair_key(pair)


def generate_queries(seed):
    """Generate 720 shuffled two-route queries (180 per length pair) with seed + 17000."""
    return j49.generate_queries(seed, length_pairs=LENGTH_PAIRS, rng_seed_offset=RNG_SEED_OFFSET)


def check_queries_integrity(queries):
    """Verify distinct names, clause counts, and exact per-length-pair status/class balance."""
    return j49.check_queries_integrity(queries, length_pairs=LENGTH_PAIRS)


def trace_separate_and_aggregate_one(params, A, x_idx, y_idx, cap=STEP_CAP):
    """Run exact J45/J49 dynamics for t=1..cap, returning both aggregate and per-sender readouts.

    Separate incoming-message readouts use the previous state H and are never fed back into H_next.
    """
    import jax
    import jax.numpy as jnp

    N = A.shape[0]
    H0 = jnp.zeros((N, j45.CHANNELS), dtype=jnp.float32).at[x_idx, 0].set(1.0)
    Wf, Wr, V, b = params["Wf"], params["Wr"], params["V"], params["b"]

    def scan_body(H, _):
        H_next = jnp.tanh((A.T @ H) @ Wf + (A @ H) @ Wr)

        # Control: exact J49 aggregate readout at Y
        hy = H_next[y_idx]
        agg_sig = jnp.any(hy != 0.0)
        agg_logits = hy @ V + b

        # Primary: per-sender incoming message readouts to Y using previous state H
        msg_f = A[:, y_idx][:, None] * (H @ Wf)
        msg_r = A[y_idx, :][:, None] * (H @ Wr)
        z = jnp.tanh(msg_f + msg_r)
        sep_sig = jnp.any(z != 0.0, axis=-1)
        sep_logits = z @ V + b

        return H_next, (agg_logits, agg_sig, sep_logits, sep_sig)

    _, (agg_logits_seq, agg_sig_seq, sep_logits_seq, sep_sig_seq) = jax.lax.scan(
        scan_body, H0, None, length=cap
    )
    return agg_logits_seq, agg_sig_seq, sep_logits_seq, sep_sig_seq


def votes_to_class(votes):
    """Map a set/iterable of directional vote tokens ('L', 'R') to class ID."""
    v = set(votes)
    if "L" in v and "R" in v:
        return CLASS_TO_ID["conflict"]
    if "L" in v:
        return CLASS_TO_ID["left"]
    if "R" in v:
        return CLASS_TO_ID["right"]
    return CLASS_TO_ID["unknown"]


def decide_control_from_trace(agg_logits_seq, agg_sig_seq):
    """Exact J49 decision and compact per-step directional vote set trace."""
    raw_preds = j45.predict_from_logits(agg_logits_seq)
    sig_np = np.asarray(agg_sig_seq, dtype=bool)
    step_traces = []
    all_votes = set()
    for t in range(len(sig_np)):
        if not sig_np[t]:
            step_traces.append([])
            continue
        p = int(raw_preds[t])
        if p == 0:
            step_traces.append(["L"])
            all_votes.add("L")
        elif p == 1:
            step_traces.append(["R"])
            all_votes.add("R")
        else:
            step_traces.append([])
    return step_traces, votes_to_class(all_votes)


def decide_primary_from_trace(sep_logits_seq, sep_sig_seq):
    """Decode per-step, per-sender incoming-message readouts into compact vote sets and class."""
    logits_np = np.asarray(sep_logits_seq, dtype=np.float32)
    sig_np = np.asarray(sep_sig_seq, dtype=bool)
    cap, n_nodes, _ = logits_np.shape
    raw_preds = j45.predict_from_logits(logits_np.reshape(-1, 3)).reshape(cap, n_nodes)

    step_traces = []
    all_votes = set()
    for t in range(cap):
        sv = set()
        for i in range(n_nodes):
            if not sig_np[t, i]:
                continue
            p = int(raw_preds[t, i])
            if p == 0:
                sv.add("L")
                all_votes.add("L")
            elif p == 1:
                sv.add("R")
                all_votes.add("R")
        step_traces.append(sorted(sv))
    return step_traces, votes_to_class(all_votes)


def compute_metrics(records, edge_stats, leakage_passed):
    """Independently compute counts, per-status metrics, paired gains/losses, and strict gates."""
    arms = ("primary", "control", "symbolic_both")

    def summarize_rows(rows):
        n = len(rows)
        truth = np.array([r["truth"] for r in rows], dtype=np.int32)
        out = {"n": n, "arms": {}, "by_status": {}}
        for arm in arms:
            pred = np.array([r[arm] for r in rows], dtype=np.int32)
            ok = pred == truth
            dir_mask = (truth == CLASS_TO_ID["left"]) | (truth == CLASS_TO_ID["right"])
            conf_mask = truth == CLASS_TO_ID["conflict"]
            unk_mask = truth == CLASS_TO_ID["unknown"]
            wrong_dir_mask = (
                ((pred == CLASS_TO_ID["left"]) | (pred == CLASS_TO_ID["right"]))
                & (pred != truth)
            )
            out["arms"][arm] = {
                "correct": int(ok.sum()),
                "total": n,
                "acc": float(ok.mean()) if n else 0.0,
                "directional_correct": int((ok & dir_mask).sum()),
                "directional_total": int(dir_mask.sum()),
                "conflict_correct": int((ok & conf_mask).sum()),
                "conflict_total": int(conf_mask.sum()),
                "unknown_correct": int((ok & unk_mask).sum()),
                "unknown_total": int(unk_mask.sum()),
                "accepted_wrong_direction": int(wrong_dir_mask.sum()),
            }

        # Paired primary vs control comparisons
        p_ok = np.array([r["primary"] == r["truth"] for r in rows], dtype=bool)
        c_ok = np.array([r["control"] == r["truth"] for r in rows], dtype=bool)
        conf_mask = truth == CLASS_TO_ID["conflict"]
        out["paired_vs_control"] = {
            "gained": int((p_ok & ~c_ok).sum()),
            "lost": int((~p_ok & c_ok).sum()),
            "net": int((p_ok & ~c_ok).sum() - (~p_ok & c_ok).sum()),
            "conflict_gain": int(
                (p_ok & conf_mask).sum() - (c_ok & conf_mask).sum()
            ),
        }

        # Same-step opposed evidence counts
        out["same_step_opposed"] = {
            "primary_rows": sum(1 for r in rows if ["L", "R"] in r["primary_trace"]),
            "primary_conflict_rows": sum(
                1 for r in rows if r["truth"] == CLASS_TO_ID["conflict"] and ["L", "R"] in r["primary_trace"]
            ),
            "control_rows": sum(1 for r in rows if ["L", "R"] in r["control_trace"]),
        }

        for sp in (f"{a}{b}" for a, b in STATUS_PAIRS):
            sp_rows = [r for r in rows if r["status_pair"] == sp]
            sp_counts = {}
            for arm in arms:
                sp_counts[arm] = {
                    c: sum(1 for r in sp_rows if r[arm] == CLASS_TO_ID[c]) for c in CLASSES
                }
            out["by_status"][sp] = {
                "n": len(sp_rows),
                "truth": CLASSES[sp_rows[0]["truth"]] if sp_rows else None,
                "predictions": sp_counts,
            }
        return out

    def arm_gate(arm_metrics):
        g = {
            "directional_ge_108_of_120": arm_metrics["directional_correct"] >= PASS_MIN_DIRECTIONAL and arm_metrics["directional_total"] == 120,
            "all_40_conflicts": arm_metrics["conflict_correct"] == PASS_CONFLICTS and arm_metrics["conflict_total"] == PASS_CONFLICTS,
            "all_20_unknown": arm_metrics["unknown_correct"] == PASS_UNKNOWN and arm_metrics["unknown_total"] == PASS_UNKNOWN,
            "zero_accepted_wrong_direction": arm_metrics["accepted_wrong_direction"] <= PASS_MAX_WRONG_DIR,
            "leakage_passed": bool(leakage_passed),
        }
        g["passed"] = all(g.values())
        return g

    by_pair = {}
    arm_pair_gates = {arm: {} for arm in arms}
    for pair in LENGTH_PAIRS:
        pk = pair_key(pair)
        p_rows = [r for r in records if tuple(r["lengths"]) == pair]
        summary = summarize_rows(p_rows)
        gates = {arm: arm_gate(summary["arms"][arm]) for arm in arms}
        summary["gates"] = gates
        by_pair[pk] = summary
        for arm in arms:
            arm_pair_gates[arm][pk] = gates[arm]["passed"]

    overall = summarize_rows(records)
    arm_passed = {
        arm: all(arm_pair_gates[arm].values()) and bool(leakage_passed)
        for arm in arms
    }
    equal_conflict_gains = {
        pair_key(p): by_pair[pair_key(p)]["paired_vs_control"]["conflict_gain"]
        for p in EQUAL_LENGTH_PAIRS
    }
    improvement_claim = (
        arm_passed["primary"]
        and all(v >= MIN_CONFLICT_GAIN_EQUAL for v in equal_conflict_gains.values())
    )
    return {
        "n": len(records),
        "overall": overall,
        "by_pair": by_pair,
        "edges": edge_stats,
        "gates": {
            "by_arm_and_pair": arm_pair_gates,
            "by_arm": arm_passed,
            "equal_conflict_gains": equal_conflict_gains,
            "improvement_claim": improvement_claim,
            "leakage_passed": bool(leakage_passed),
        },
    }


def evaluate_seed(seed, data_root, checkpoint_root):
    import equinox as eqx
    import jax
    import jax.numpy as jnp

    t0 = time.perf_counter()

    # 1. Train J46 stable message net unchanged once per seed on 6 short patterns.
    stable_params, stable_train = j46.train_stable_message_net(seed)
    n_params = j45.count_params(stable_params)

    # 2. Load frozen J08 InfoNCE checkpoint and data (seeds 3, 4).
    table = j44._load_j08_table(seed, data_root)
    cards = table["cards"]
    answers = table["answers"]
    answer_index = {a: i for i, a in enumerate(answers)}
    centered_vectors = (
        np.asarray(table["answer_vectors"], dtype=np.float32)
        - np.asarray(table["mean"], dtype=np.float32)
    )
    train_texts = [table["texts"][i] for i in np.flatnonzero(table["train"])]
    vocabulary = core.make_vocabulary(train_texts)
    config = j44.j08.config_of(ARM)
    empty_params = core.start(config, jax.random.key(0))[0]
    ckpt_path = Path(checkpoint_root) / "tiny_core" / f"{ARM}_seed{seed}.eqx"
    frozen_params = eqx.tree_deserialise_leaves(ckpt_path, empty_params)

    wording_info = j44.check_wording_in_training(cards)
    train_recipes = {c["recipe"] for c in cards if c["split"] == "train"}
    train_fact_lengths = {len(r[0]) for r in train_recipes if r and isinstance(r[0], tuple)}
    full_graph_lengths = [l1 + l2 for l1, l2 in LENGTH_PAIRS]
    full_length_in_train = sum(1 for L in full_graph_lengths if L in train_fact_lengths)

    # 3. Generate 720 shuffled queries and deduplicate identical clauses for atomic reads.
    queries = generate_queries(seed)
    integrity = check_queries_integrity(queries)

    unique_clauses = []
    clause_to_id = {}
    for q in queries:
        for cl in q["clauses"]:
            if cl not in clause_to_id:
                clause_to_id[cl] = len(unique_clauses)
                unique_clauses.append(cl)

    atomic_question = WORDINGS_2[1][1].format(on="on the left")
    atomic_texts = [f"{cl}. {atomic_question}" for cl in unique_clauses]
    atomic_names = [j44.extract_surface_names(cl) for cl in unique_clauses]
    atomic_num, atomic_unk, atomic_trunc = j44.encode_and_check(atomic_texts, vocabulary)
    atomic_pred_vec = j44.run_frozen_core(frozen_params, config, atomic_num)
    pair_idx = np.array([[answer_index[a], answer_index[b]] for a, b in atomic_names], dtype=np.int32)
    pair_cand_vec = centered_vectors[pair_idx]
    clause_win = j44.rank_candidates_jax(atomic_pred_vec, pair_cand_vec)

    leakage = {
        "W2_1_in_train": wording_info["W2_1_in_train"],
        "full_length_matches_in_train": full_length_in_train,
        "unknown_tokens_atomic": atomic_unk,
        "truncated_atomic": atomic_trunc,
        "unique_clauses_evaluated": len(unique_clauses),
        "integrity": integrity,
        "passed": (
            full_length_in_train == 0
            and atomic_unk == 0
            and atomic_trunc == 0
            and integrity["distinct_names_ok"]
            and integrity["clause_count_ok"]
            and integrity["balance_ok"]
        ),
    }

    # 4. Build predicted adjacency matrices and endpoints ONLY.
    pred_edges_by_q = []
    edge_correct = 0
    edge_total = 0
    edge_ties = 0
    A_pred_list = []
    x_list = []
    y_list = []
    for q in queries:
        edges_pred = []
        for cl, g_edge in zip(q["clauses"], q["gold_edges"]):
            cid = clause_to_id[cl]
            a, b = atomic_names[cid]
            pw = int(clause_win[cid])
            edge_total += 1
            if pw == -1:
                edge_ties += 1
            else:
                directed = (a, b) if pw == 0 else (b, a)
                edges_pred.append(directed)
                if directed == g_edge:
                    edge_correct += 1
        pred_edges_by_q.append(edges_pred)
        x_name, y_name = j44.parse_surface_question(q["question"])
        A_p, xi, yi = j45.build_adjacency_matrix(edges_pred, x_name, y_name, max_nodes=MAX_NODES)
        A_pred_list.append(A_p)
        x_list.append(xi)
        y_list.append(yi)

    A_arr = jnp.asarray(np.stack(A_pred_list, axis=0))
    x_arr = jnp.asarray(np.array(x_list, dtype=np.int32))
    y_arr = jnp.asarray(np.array(y_list, dtype=np.int32))

    # 5. Run shared dynamics for t=1..9 with both separate (primary) and aggregate (control) readouts.
    run_both = jax.jit(
        lambda a, x, y: jax.vmap(
            lambda ai, xi, yi: trace_separate_and_aggregate_one(stable_params, ai, xi, yi, STEP_CAP)
        )(a, x, y)
    )
    agg_logits, agg_sig, sep_logits, sep_sig = run_both(A_arr, x_arr, y_arr)
    agg_logits_np = np.asarray(agg_logits, dtype=np.float32)
    agg_sig_np = np.asarray(agg_sig, dtype=bool)
    sep_logits_np = np.asarray(sep_logits, dtype=np.float32)
    sep_sig_np = np.asarray(sep_sig, dtype=bool)

    records = []
    for i, q in enumerate(queries):
        ctrl_trace, ctrl_pred = decide_control_from_trace(agg_logits_np[i], agg_sig_np[i])
        prim_trace, prim_pred = decide_primary_from_trace(sep_logits_np[i], sep_sig_np[i])
        x_name, y_name = j44.parse_surface_question(q["question"])
        sym_pred = j49.symbolic_both_directions(pred_edges_by_q[i], x_name, y_name)
        records.append({
            "query_id": int(q["query_id"]),
            "graph_id": int(q["graph_id"]),
            "lengths": q["lengths"],
            "status_pair": q["status_pair"],
            "masks": q["masks"],
            "truth": int(q["truth"]),
            "primary": int(prim_pred),
            "control": int(ctrl_pred),
            "symbolic_both": int(sym_pred),
            "primary_trace": prim_trace,
            "control_trace": ctrl_trace,
        })

    edge_stats = {
        "correct": edge_correct,
        "total": edge_total,
        "acc": float(edge_correct / edge_total) if edge_total else 0.0,
        "ties": edge_ties,
    }
    metrics = compute_metrics(records, edge_stats, leakage["passed"])
    elapsed = time.perf_counter() - t0
    return {
        "seed": seed,
        "elapsed_seconds": round(elapsed, 3),
        "n_params": n_params,
        "train_stable": stable_train,
        "leakage": leakage,
        "metrics": metrics,
        "records": records,
    }


def render_markdown(payload):
    lines = [
        "# J50: Simultaneous Opposing Signals (Separate Incoming Readouts vs Aggregate)",
        "",
        "## Summary",
        "",
        f"- Primary gate (both seeds AND all 4 length pairs): **{'PASS' if payload['primary_passed'] else 'FAIL'}**",
        f"- Control gate (J49 aggregate, both seeds AND all 4 length pairs): **{'PASS' if payload['control_passed'] else 'FAIL'}**",
        f"- Improvement claim (primary passes all cells AND >=20 more conflicts vs control on each equal-length cell): **{'PASS' if payload['improvement_claim'] else 'FAIL'}**",
        f"- Arm: `{payload['config']['arm']}`, reused J08 seeds=`{payload['config']['seeds']}`, length pairs=`{payload['config']['length_pairs']}`, rng offset=`{payload['config']['rng_seed_offset']}`, step cap=`{payload['config']['step_cap']}`, max nodes=`{payload['config']['max_nodes']}`",
        "- Disclosures: reused seeds (3, 4), fixed two-route topology, explicit per-sender vote accumulation (not learned conflict logic), no general reasoning claim.",
        "",
        "## Training, Leakage & Edge Accuracy",
        "",
        "| Seed | Params | Stable ok | Full-len in train | Unk | Trunc | Unique clauses | Balance | Edge acc | Edge ties | Elapsed (s) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in payload["config"]["seeds"]:
        sr = payload["seeds"][str(s)]
        lk = sr["leakage"]
        ts = sr["train_stable"]
        es = sr["metrics"]["edges"]
        lines.append(
            f"| {s} | {sr['n_params']} | {ts['train_correct']}/{ts['train_total']} "
            f"| {lk['full_length_matches_in_train']} | {lk['unknown_tokens_atomic']} | {lk['truncated_atomic']} "
            f"| {lk['unique_clauses_evaluated']} | {lk['integrity']['balance_ok']} "
            f"| {es['correct']}/{es['total']} ({es['acc']:.3f}) | {es['ties']} | {sr['elapsed_seconds']} |"
        )

    lines.extend([
        "",
        "## Per-Seed & Per-Length-Pair Gates (180 queries each)",
        "",
        "| Seed | Lengths | Primary Dir/120 | Conf/40 | Unk/20 | Wrong | Gate | Control Dir/120 | Conf/40 | Unk/20 | Wrong | Gate | Gain/Loss (net) | Conf gain | Same-step opposed (P/C) | Sym Both/180 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for s in payload["config"]["seeds"]:
        sr = payload["seeds"][str(s)]
        for pair in LENGTH_PAIRS:
            pk = pair_key(pair)
            bp = sr["metrics"]["by_pair"][pk]
            pm = bp["arms"]["primary"]
            cm = bp["arms"]["control"]
            sb = bp["arms"]["symbolic_both"]
            pv = bp["paired_vs_control"]
            sso = bp["same_step_opposed"]
            pg = "PASS" if bp["gates"]["primary"]["passed"] else "FAIL"
            cg = "PASS" if bp["gates"]["control"]["passed"] else "FAIL"
            lines.append(
                f"| {s} | ({pk}) "
                f"| {pm['directional_correct']}/{pm['directional_total']} | {pm['conflict_correct']}/{pm['conflict_total']} | {pm['unknown_correct']}/{pm['unknown_total']} | {pm['accepted_wrong_direction']} | {pg} "
                f"| {cm['directional_correct']}/{cm['directional_total']} | {cm['conflict_correct']}/{cm['conflict_total']} | {cm['unknown_correct']}/{cm['unknown_total']} | {cm['accepted_wrong_direction']} | {cg} "
                f"| +{pv['gained']}/-{pv['lost']} ({pv['net']:+d}) | {pv['conflict_gain']:+d} "
                f"| {sso['primary_conflict_rows']}/{sso['control_rows']} | {sb['correct']}/{sb['total']} |"
            )

    lines.extend([
        "",
        "## Per-Status Counts (Primary / Control, 20 each per length pair)",
        "",
        "| Seed | Lengths | Status | Truth | Primary L/R/U/C | Control L/R/U/C |",
        "| --- | --- | --- | --- | --- | --- |",
    ])
    for s in payload["config"]["seeds"]:
        sr = payload["seeds"][str(s)]
        for pair in LENGTH_PAIRS:
            pk = pair_key(pair)
            bs = sr["metrics"]["by_pair"][pk]["by_status"]
            for a, b in STATUS_PAIRS:
                sp = f"{a}{b}"
                entry = bs[sp]
                pc = entry["predictions"]["primary"]
                cc = entry["predictions"]["control"]
                lines.append(
                    f"| {s} | ({pk}) | {sp} | {entry['truth']} "
                    f"| {pc['left']}/{pc['right']}/{pc['unknown']}/{pc['conflict']} "
                    f"| {cc['left']}/{cc['right']}/{cc['unknown']}/{cc['conflict']} |"
                )

    lines.extend([
        "",
        "## What changed",
        "",
        "For seed 3 with two three-step routes, both methods flagged all 40 conflicts. "
        "The aggregate method also flagged all 20 agreeing rightward cases as conflicts. "
        "Separate readouts corrected those false alarms, but the conflict gain was zero "
        "in this cell, below the required 20.",
        "",
        "## Costs & Reproduce",
        "",
        "Both arms share nine state updates per question. The separate readout projects "
        "eight padded sender slots per update (72 per question), versus one endpoint "
        "per update (9 per question). Timing covers the whole experiment.",
        "",
        f"- Total elapsed seconds: `{payload['elapsed_seconds']}`",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.simultaneous --data-root .data --checkpoint-root .checkpoints",
        "OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_simultaneous.py tests/test_two_routes.py",
        "```",
        "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / ".data")
    parser.add_argument("--checkpoint-root", type=Path, default=ROOT / ".checkpoints")
    parser.add_argument("--out-json", type=Path, default=RESULT_JSON)
    parser.add_argument("--out-md", type=Path, default=RESULT_MD)
    args = parser.parse_args()

    t_all = time.perf_counter()
    seeds_out = {}
    primary_passed = True
    control_passed = True
    improvement_claim = True
    n_params = None
    for seed in SEEDS:
        sr = evaluate_seed(seed, args.data_root, args.checkpoint_root)
        seeds_out[str(seed)] = sr
        n_params = sr["n_params"]
        if not sr["metrics"]["gates"]["by_arm"]["primary"]:
            primary_passed = False
        if not sr["metrics"]["gates"]["by_arm"]["control"]:
            control_passed = False
        if not sr["metrics"]["gates"]["improvement_claim"]:
            improvement_claim = False

    payload = {
        "experiment": "J50-simultaneous",
        "config": {
            "arm": ARM,
            "seeds": list(SEEDS),
            "length_pairs": [list(p) for p in LENGTH_PAIRS],
            "equal_length_pairs": [list(p) for p in EQUAL_LENGTH_PAIRS],
            "unequal_length_pairs": [list(p) for p in UNEQUAL_LENGTH_PAIRS],
            "status_pairs": [f"{a}{b}" for a, b in STATUS_PAIRS],
            "examples_per_cell": EXAMPLES_PER_CELL,
            "max_nodes": MAX_NODES,
            "step_cap": STEP_CAP,
            "rng_seed_offset": RNG_SEED_OFFSET,
            "classes": list(CLASSES),
            "thresholds": {
                "min_directional": PASS_MIN_DIRECTIONAL,
                "conflicts": PASS_CONFLICTS,
                "unknown": PASS_UNKNOWN,
                "max_wrong_direction": PASS_MAX_WRONG_DIR,
                "min_conflict_gain_equal": MIN_CONFLICT_GAIN_EQUAL,
            },
        },
        "n_params": n_params,
        "elapsed_seconds": round(time.perf_counter() - t_all, 3),
        "primary_passed": primary_passed,
        "control_passed": control_passed,
        "improvement_claim": improvement_claim,
        "seeds": seeds_out,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(render_markdown(payload), encoding="utf-8")
    print(
        f"J50 primary_passed={primary_passed} control_passed={control_passed} "
        f"improvement_claim={improvement_claim} elapsed={payload['elapsed_seconds']}s -> {args.out_json}"
    )


if __name__ == "__main__":
    main()

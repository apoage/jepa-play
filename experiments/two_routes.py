"""J49: two-route graphs — can retaining every directional readout distinguish absence, disagreement, and valid evidence?

Evaluates J46's stable message-passing network (retrained unchanged once per seed on the 6 short
patterns) over frozen J08 InfoNCE atomic reads (reused seeds 3, 4) on graphs with two internally
disjoint paths between X and Y of lengths (3, 4) and (3, 5).

Primary policy runs exact J45 dynamics for t=1..9, records the directional vote (left/right) at
every step where any endpoint channel is nonzero (ignoring no_signal, tie, and cannot tell), and
reports conflict if both directions appear, the singleton direction if only one appears, or
unknown otherwise.

Synthetic module test, not end-to-end JEPA. Fixed two-route topology, reused seeds, explicit
vote accumulation, no general reasoning claim.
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
from experiments import first_arrival as j48
from experiments import stable_messages as j46
from jepa_play import core
from jepa_play.cards.ladder import OPPOSITE, WORDINGS_2, WORDINGS_3
from jepa_play.cards.shapes import OBJECTS

SEEDS = (3, 4)
ARM = j44.ARM
LENGTH_PAIRS = ((3, 4), (3, 5))
STATUSES = ("F", "R", "M")
STATUS_PAIRS = [(a, b) for a in STATUSES for b in STATUSES]
EXAMPLES_PER_CELL = 20
MAX_NODES = 8
STEP_CAP = 9
RNG_SEED_OFFSET = 16000

CLASSES = ("left", "right", "unknown", "conflict")
CLASS_TO_ID = {name: i for i, name in enumerate(CLASSES)}

PASS_MIN_DIRECTIONAL = 108  # out of 120
PASS_CONFLICTS = 40         # out of 40
PASS_UNKNOWN = 20           # out of 20
PASS_MAX_WRONG_DIR = 0      # across all 180 rows per length pair

RESULT_JSON = ROOT / "notes" / "results" / "two-routes.json"
RESULT_MD = ROOT / "notes" / "results" / "two-routes.md"


def pair_key(pair):
    return f"{pair[0]},{pair[1]}"


def symbolic_both_directions(edges, x, y):
    """Independent symbolic directed reachability in both directions.

    Returns class ID: left (0), right (1), unknown (2), conflict (3).
    """
    xy = j44.reachable(edges, x, y)
    yx = j44.reachable(edges, y, x)
    if xy and yx:
        return CLASS_TO_ID["conflict"]
    if xy:
        return CLASS_TO_ID["left"]
    if yx:
        return CLASS_TO_ID["right"]
    return CLASS_TO_ID["unknown"]


def status_pair_truth(s1, s2):
    """Expected truth class ID from path statuses (F, R, M)."""
    has_l = s1 == "F" or s2 == "F"
    has_r = s1 == "R" or s2 == "R"
    if has_l and has_r:
        return CLASS_TO_ID["conflict"]
    if has_l:
        return CLASS_TO_ID["left"]
    if has_r:
        return CLASS_TO_ID["right"]
    return CLASS_TO_ID["unknown"]


def generate_queries(seed, length_pairs=LENGTH_PAIRS, rng_seed_offset=RNG_SEED_OFFSET):
    """Generate shuffled two-route queries (180 per length pair) for one seed.

    Uses np.random.default_rng(seed + rng_seed_offset).
    """
    rng = np.random.default_rng(seed + rng_seed_offset)
    _, _, ask_where = WORDINGS_3[0]
    queries = []
    graph_id = 0

    for l1, l2 in length_pairs:
        n_nodes = 2 + (l1 - 1) + (l2 - 1)
        assert n_nodes <= MAX_NODES
        for s1, s2 in STATUS_PAIRS:
            for _ in range(EXAMPLES_PER_CELL):
                names = [str(x) for x in rng.permutation(OBJECTS)[:n_nodes]]
                x_name, y_name = names[0], names[1]
                p1_nodes = [x_name] + names[2 : 2 + l1 - 1] + [y_name]
                p2_nodes = [x_name] + names[2 + l1 - 1 : n_nodes] + [y_name]

                masks = []
                raw_facts = []
                for p_nodes, status, L in ((p1_nodes, s1, l1), (p2_nodes, s2, l2)):
                    full_mask = (1 << L) - 1
                    if status == "F":
                        mask = 0
                    elif status == "R":
                        mask = full_mask
                    else:
                        mask = int(rng.integers(1, full_mask))
                    masks.append(int(mask))
                    for i in range(L):
                        bit = (mask >> i) & 1
                        if bit == 0:
                            raw_facts.append((p_nodes[i], "left", p_nodes[i + 1], (p_nodes[i], p_nodes[i + 1])))
                        else:
                            raw_facts.append((p_nodes[i], "right", p_nodes[i + 1], (p_nodes[i + 1], p_nodes[i])))

                perm = rng.permutation(len(raw_facts))
                clauses = []
                gold_edges = []
                for idx in perm:
                    a, side, b, g_edge = raw_facts[int(idx)]
                    if rng.random() < 0.5:
                        sa, sside, sb = a, side, b
                    else:
                        sa, sside, sb = b, OPPOSITE[side], a
                    clauses.append(j44.format_clause(sa, sside, sb))
                    gold_edges.append(g_edge)

                truth = symbolic_both_directions(gold_edges, x_name, y_name)
                expected_truth = status_pair_truth(s1, s2)
                assert truth == expected_truth, f"Surface graph truth {truth} != expected {expected_truth}"

                queries.append({
                    "graph_id": graph_id,
                    "lengths": [int(l1), int(l2)],
                    "status_pair": f"{s1}{s2}",
                    "masks": masks,
                    "truth": int(truth),
                    "clauses": clauses,
                    "question": ask_where.format(x=x_name, y=y_name),
                    "gold_edges": gold_edges,
                    "distinct_names_ok": len(set(names)) == n_nodes,
                    "clause_count_ok": len(clauses) == l1 + l2,
                })
                graph_id += 1

    order = rng.permutation(len(queries))
    shuffled = []
    for qid, idx in enumerate(order):
        q = dict(queries[int(idx)])
        q["query_id"] = int(qid)
        shuffled.append(q)
    return shuffled


def check_queries_integrity(queries, length_pairs=LENGTH_PAIRS):
    """Verify distinct names, clause counts, and exact per-length-pair status/class balance."""
    all_distinct = all(q["distinct_names_ok"] for q in queries)
    all_clause_counts = all(q["clause_count_ok"] for q in queries)
    by_pair = {}
    balance_ok = len(queries) == len(length_pairs) * len(STATUS_PAIRS) * EXAMPLES_PER_CELL

    for pair in length_pairs:
        pk = pair_key(pair)
        rows = [q for q in queries if tuple(q["lengths"]) == pair]
        scounts = {f"{a}{b}": 0 for a, b in STATUS_PAIRS}
        ccounts = {c: 0 for c in CLASSES}
        for q in rows:
            scounts[q["status_pair"]] += 1
            ccounts[CLASSES[q["truth"]]] += 1
        pair_ok = (
            len(rows) == 180
            and all(v == EXAMPLES_PER_CELL for v in scounts.values())
            and ccounts["left"] == 60
            and ccounts["right"] == 60
            and ccounts["unknown"] == 20
            and ccounts["conflict"] == 40
        )
        balance_ok = balance_ok and pair_ok
        by_pair[pk] = {
            "total": len(rows),
            "status_counts": scounts,
            "class_counts": ccounts,
            "ok": pair_ok,
        }

    return {
        "total_queries": len(queries),
        "distinct_names_ok": all_distinct,
        "clause_count_ok": all_clause_counts,
        "balance_ok": balance_ok,
        "by_pair": by_pair,
    }


def trace_all_steps_one(params, A, x_idx, y_idx, cap=STEP_CAP):
    """Exact J45 dynamics for t=1..cap, returning per-step logits [cap, 3] and signal [cap] bool."""
    import jax
    import jax.numpy as jnp

    N = A.shape[0]
    H0 = jnp.zeros((N, j45.CHANNELS), dtype=jnp.float32).at[x_idx, 0].set(1.0)
    Wf, Wr, V, b = params["Wf"], params["Wr"], params["V"], params["b"]

    def scan_body(H, _):
        H_next = jnp.tanh((A.T @ H) @ Wf + (A @ H) @ Wr)
        hy = H_next[y_idx]
        sig = jnp.any(hy != 0.0)
        logits = hy @ V + b
        return H_next, (logits, sig)

    _, (logits_seq, sig_seq) = jax.lax.scan(scan_body, H0, None, length=cap)
    return logits_seq, sig_seq


def decide_from_trace(logits_seq, sig_seq):
    """Decode 9-step trace into trace tokens, primary vote-set decision, and first_decisive control."""
    raw_preds = j45.predict_from_logits(logits_seq)
    sig_np = np.asarray(sig_seq, dtype=bool)
    trace = []
    votes = set()
    first_decisive = CLASS_TO_ID["unknown"]
    found_decisive = False

    for t in range(len(sig_np)):
        if not sig_np[t]:
            trace.append("no_signal")
            continue
        p = int(raw_preds[t])
        if p == -1:
            trace.append("tie")
        elif p == 0:
            trace.append("left")
            votes.add(0)
            if not found_decisive:
                first_decisive = 0
                found_decisive = True
        elif p == 1:
            trace.append("right")
            votes.add(1)
            if not found_decisive:
                first_decisive = 1
                found_decisive = True
        else:
            trace.append("unknown")

    if 0 in votes and 1 in votes:
        primary = CLASS_TO_ID["conflict"]
    elif 0 in votes:
        primary = CLASS_TO_ID["left"]
    elif 1 in votes:
        primary = CLASS_TO_ID["right"]
    else:
        primary = CLASS_TO_ID["unknown"]

    return trace, primary, first_decisive


def compute_metrics(records, edge_stats, leakage_passed):
    """Independently compute counts, per-status metrics, late-vote errors, and strict pass gates."""
    methods = ("primary", "first_arrival", "first_decisive", "symbolic_both")

    def summarize_rows(rows):
        n = len(rows)
        truth = np.array([r["truth"] for r in rows], dtype=np.int32)
        out = {"n": n, "methods": {}, "by_status": {}}
        for m in methods:
            pred = np.array([r[m] for r in rows], dtype=np.int32)
            ok = pred == truth
            dir_mask = (truth == CLASS_TO_ID["left"]) | (truth == CLASS_TO_ID["right"])
            conf_mask = truth == CLASS_TO_ID["conflict"]
            unk_mask = truth == CLASS_TO_ID["unknown"]
            wrong_dir_mask = (
                ((pred == CLASS_TO_ID["left"]) | (pred == CLASS_TO_ID["right"]))
                & (pred != truth)
            )
            out["methods"][m] = {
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
                "ties": int((pred == -1).sum()),
            }
        for sp in (f"{a}{b}" for a, b in STATUS_PAIRS):
            sp_rows = [r for r in rows if r["status_pair"] == sp]
            sp_counts = {}
            for m in methods:
                sp_counts[m] = {
                    c: sum(1 for r in sp_rows if r[m] == CLASS_TO_ID[c]) for c in CLASSES
                }
                if m == "first_arrival":
                    sp_counts[m]["tie"] = sum(1 for r in sp_rows if r[m] == -1)
            out["by_status"][sp] = {
                "n": len(sp_rows),
                "truth": CLASSES[sp_rows[0]["truth"]] if sp_rows else None,
                "predictions": sp_counts,
            }

        # Late-vote error diagnostics: compare first_decisive vs primary.
        late_introduced_error = sum(
            1
            for r in rows
            if r["first_decisive"] == r["truth"] and r["primary"] != r["truth"]
        )
        late_repaired_error = sum(
            1
            for r in rows
            if r["first_decisive"] != r["truth"] and r["primary"] == r["truth"]
        )
        late_vote_changed = sum(1 for r in rows if r["first_decisive"] != r["primary"])
        out["late_vote_diagnostics"] = {
            "changed_from_first_decisive": late_vote_changed,
            "introduced_error": late_introduced_error,
            "repaired_error": late_repaired_error,
        }
        return out

    by_pair = {}
    pair_gates = {}
    for pair in LENGTH_PAIRS:
        pk = pair_key(pair)
        p_rows = [r for r in records if tuple(r["lengths"]) == pair]
        summary = summarize_rows(p_rows)
        pm = summary["methods"]["primary"]
        g = {
            "directional_ge_108_of_120": pm["directional_correct"] >= PASS_MIN_DIRECTIONAL and pm["directional_total"] == 120,
            "all_40_conflicts": pm["conflict_correct"] == PASS_CONFLICTS and pm["conflict_total"] == PASS_CONFLICTS,
            "all_20_unknown": pm["unknown_correct"] == PASS_UNKNOWN and pm["unknown_total"] == PASS_UNKNOWN,
            "zero_accepted_wrong_direction": pm["accepted_wrong_direction"] <= PASS_MAX_WRONG_DIR,
            "leakage_passed": bool(leakage_passed),
        }
        g["passed"] = all(g.values())
        summary["gate"] = g
        by_pair[pk] = summary
        pair_gates[pk] = g["passed"]

    overall = summarize_rows(records)
    return {
        "n": len(records),
        "overall": overall,
        "by_pair": by_pair,
        "edges": edge_stats,
        "gate": {
            "by_pair": pair_gates,
            "leakage_passed": bool(leakage_passed),
            "passed": all(pair_gates.values()) and bool(leakage_passed),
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

    # 3. Generate 360 shuffled queries and deduplicate identical clauses for atomic reads.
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

    # 5. Run exact J45 dynamics for t=1..9 (primary) and unchanged J48 first arrival (control).
    run_trace = jax.jit(
        lambda a, x, y: jax.vmap(lambda ai, xi, yi: trace_all_steps_one(stable_params, ai, xi, yi, STEP_CAP))(
            a, x, y
        )
    )
    run_j48 = jax.jit(
        lambda a, x, y: jax.vmap(lambda ai, xi, yi: j48.first_arrival_one(stable_params, ai, xi, yi, STEP_CAP))(
            a, x, y
        )
    )
    logits_seq, sig_seq = run_trace(A_arr, x_arr, y_arr)
    fa_logits, fa_steps, fa_arrived = run_j48(A_arr, x_arr, y_arr)
    fa_preds = j48.predict_first_arrival(fa_logits, fa_arrived)
    fa_steps_np = np.asarray(fa_steps, dtype=np.int32)
    fa_arrived_np = np.asarray(fa_arrived, dtype=bool)
    logits_seq_np = np.asarray(logits_seq, dtype=np.float32)
    sig_seq_np = np.asarray(sig_seq, dtype=bool)

    records = []
    for i, q in enumerate(queries):
        trace, primary_pred, first_decisive_pred = decide_from_trace(logits_seq_np[i], sig_seq_np[i])
        x_name, y_name = j44.parse_surface_question(q["question"])
        sym_pred = symbolic_both_directions(pred_edges_by_q[i], x_name, y_name)
        records.append({
            "query_id": int(q["query_id"]),
            "graph_id": int(q["graph_id"]),
            "lengths": q["lengths"],
            "status_pair": q["status_pair"],
            "masks": q["masks"],
            "truth": int(q["truth"]),
            "primary": int(primary_pred),
            "first_arrival": int(fa_preds[i]),
            "first_arrival_steps": int(fa_steps_np[i]),
            "first_arrival_arrived": bool(fa_arrived_np[i]),
            "first_decisive": int(first_decisive_pred),
            "symbolic_both": int(sym_pred),
            "trace": trace,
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
        "# J49: Two-Route Graphs (Multi-Step Vote Accumulation vs First Arrival)",
        "",
        "## Summary",
        "",
        f"- Overall gate (both seeds AND both length pairs pass): **{'PASS' if payload['overall_passed'] else 'FAIL'}**",
        f"- Arm: `{payload['config']['arm']}`, reused J08 seeds=`{payload['config']['seeds']}`, length pairs=`{payload['config']['length_pairs']}`, step cap=`{payload['config']['step_cap']}`, max nodes=`{payload['config']['max_nodes']}`",
        "- Primary rule: run exact J45 dynamics for `t=1..9`, retain every directional vote (`left`/`right`) at steps with any nonzero endpoint channel (ignoring `no_signal`, `tie`, and `unknown`), then report `conflict` if both appear, the singleton direction if one appears, or `unknown` otherwise.",
        "- Controls: unchanged J48 `first_arrival` (cannot flag conflict; ties preserved as wrong), `first_decisive` (first left/right vote else unknown), and independent `symbolic_both` (directed reachability both ways on predicted edges).",
        "- Disclosures: reused seeds (3, 4), fixed two-route topology, explicit vote accumulation (not learned), no general reasoning claim.",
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
        "| Seed | Lengths | Primary Dir/120 | Conflict/40 | Unknown/20 | Wrong dir | J48 FA (total/180) | First Dec (total/180) | Sym Both (total/180) | Late err (intro/repair) | Gate |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for s in payload["config"]["seeds"]:
        sr = payload["seeds"][str(s)]
        for pair in LENGTH_PAIRS:
            pk = pair_key(pair)
            bp = sr["metrics"]["by_pair"][pk]
            pm = bp["methods"]["primary"]
            fa = bp["methods"]["first_arrival"]
            fd = bp["methods"]["first_decisive"]
            sb = bp["methods"]["symbolic_both"]
            lv = bp["late_vote_diagnostics"]
            gate = "PASS" if bp["gate"]["passed"] else "FAIL"
            lines.append(
                f"| {s} | ({pk}) | {pm['directional_correct']}/{pm['directional_total']} "
                f"| {pm['conflict_correct']}/{pm['conflict_total']} "
                f"| {pm['unknown_correct']}/{pm['unknown_total']} "
                f"| {pm['accepted_wrong_direction']} "
                f"| {fa['correct']}/{fa['total']} "
                f"| {fd['correct']}/{fd['total']} "
                f"| {sb['correct']}/{sb['total']} "
                f"| {lv['introduced_error']}/{lv['repaired_error']} | {gate} |"
            )

    lines.extend([
        "",
        "## Per-Status Primary Prediction Counts (20 each per length pair)",
        "",
        "| Seed | Lengths | Status | Truth | L | R | U | C |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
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
                lines.append(
                    f"| {s} | ({pk}) | {sp} | {entry['truth']} | {pc['left']} | {pc['right']} | {pc['unknown']} | {pc['conflict']} |"
                )

    lines.extend([
        "",
        "## Costs & Reproduce",
        "",
        f"- Total elapsed seconds: `{payload['elapsed_seconds']}`",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.two_routes --data-root .data --checkpoint-root .checkpoints",
        "OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_two_routes.py",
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
    overall_passed = True
    n_params = None
    for seed in SEEDS:
        sr = evaluate_seed(seed, args.data_root, args.checkpoint_root)
        seeds_out[str(seed)] = sr
        n_params = sr["n_params"]
        if not sr["metrics"]["gate"]["passed"]:
            overall_passed = False

    payload = {
        "experiment": "J49-two-routes",
        "config": {
            "arm": ARM,
            "seeds": list(SEEDS),
            "length_pairs": [list(p) for p in LENGTH_PAIRS],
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
            },
        },
        "n_params": n_params,
        "elapsed_seconds": round(time.perf_counter() - t_all, 3),
        "overall_passed": overall_passed,
        "seeds": seeds_out,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(render_markdown(payload), encoding="utf-8")
    print(f"J49 overall_passed={overall_passed} elapsed={payload['elapsed_seconds']}s -> {args.out_json}")


if __name__ == "__main__":
    main()

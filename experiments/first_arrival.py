"""J48: first-arrival stopping rule on variable-length trees with distracting branches.

Removes J47's supplied horizon L by stopping at the first message-passing update t in 1..9
where any component of H[Y] is nonzero (exact, no tolerance). If no arrival occurs by t=9,
returns 'cannot tell'. Not learned halting.

Reuses experiments/{chain_reader,chain_messages,stable_messages}.py unchanged.
Synthetic module test, not end-to-end JEPA. No claim of general reasoning, wall-time gain,
autonomous discovery of logic, or JEPA superiority.
"""
import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import chain_messages as j45
from experiments import chain_reader as j44
from experiments import stable_messages as j46
from jepa_play import core
from jepa_play.cards.ladder import OPPOSITE, WORDINGS_2, WORDINGS_3
from jepa_play.cards.shapes import OBJECTS

SEEDS = (3, 4)
ARM = j44.ARM
LENGTHS = (3, 4, 5, 6, 7, 8)
MAX_NODES = 11
STEP_CAP = 9
EXAMPLES_PER_CELL = 20
CLASSES = j44.CLASSES
CLASS_TO_ID = j44.CLASS_TO_ID
CONNECTED_CLASSES = ("left", "right", "cannot tell")

RNG_SEED_OFFSET = 15000

PASS_MIN_CONNECTED_CLASS_CORRECT = 108  # out of 120
PASS_MIN_CONNECTED_MARGIN_PP = 15.0     # >= 15 pp (54/360) over fixed_9 and fixed_2
PASS_DISCONNECTED_TOTAL = 360
PASS_UNIFORM_CONNECTED_TOTAL = 240

RESULT_JSON = ROOT / "notes" / "results" / "first-arrival.json"
RESULT_MD = ROOT / "notes" / "results" / "first-arrival.md"


def undirected_distance(edges, start, target):
    """Shortest undirected distance between start and target, or None if disconnected."""
    adj = {}
    for u, v in edges:
        adj.setdefault(u, []).append(v)
        adj.setdefault(v, []).append(u)
    seen = {start}
    q = deque([(start, 0)])
    while q:
        node, dist = q.popleft()
        if node == target:
            return dist
        for nxt in adj.get(node, ()):
            if nxt not in seen:
                seen.add(nxt)
                q.append((nxt, dist + 1))
    return None


def generate_queries(seed):
    """Generate 720 shuffled queries (360 connected + 360 disconnected) for one seed.

    Uses default_rng(seed + 15000).
    For each L in 3..8 and each truth class (left/right/cannot tell), draws 20 trees:
    - 11 distinct names permuted from OBJECTS.
    - Main path 0..L: all forward / all backward / uniformly drawn mixed mask (1..2**L-2).
    - Leaf nodes L+1..8 attached independently to random internal nodes 1..L-1, random dir.
    - Disconnected edge 9-10 with random orientation.
    - Each statement randomly mirrored (p=0.5), all 9 clauses shuffled.
    - Two matched questions per graph: (0 -> L) connected, (0 -> 10) disconnected.
    - All 720 queries shuffled at the end.
    """
    rng = np.random.default_rng(seed + RNG_SEED_OFFSET)
    _, _, ask_where = WORDINGS_3[0]
    queries = []
    graph_id = 0

    for L in LENGTHS:
        full_mask = (1 << L) - 1
        for cname in CONNECTED_CLASSES:
            for _ in range(EXAMPLES_PER_CELL):
                names = [str(x) for x in rng.permutation(OBJECTS)[:MAX_NODES]]
                if cname == "left":
                    mask = 0
                    conn_truth = CLASS_TO_ID["left"]
                elif cname == "right":
                    mask = full_mask
                    conn_truth = CLASS_TO_ID["right"]
                else:
                    mask = int(rng.integers(1, full_mask))
                    conn_truth = CLASS_TO_ID["cannot tell"]

                raw_facts = []
                # Main path edges: nodes 0..L
                for i in range(L):
                    bit = (mask >> i) & 1
                    if bit == 0:
                        raw_facts.append((names[i], "left", names[i + 1], (names[i], names[i + 1])))
                    else:
                        raw_facts.append((names[i], "right", names[i + 1], (names[i + 1], names[i])))

                # Distracting leaf branches: nodes L+1..8 attached to internal nodes 1..L-1
                for leaf in range(L + 1, 9):
                    parent = int(rng.integers(1, L))
                    if rng.random() < 0.5:
                        raw_facts.append((names[leaf], "left", names[parent], (names[leaf], names[parent])))
                    else:
                        raw_facts.append((names[parent], "left", names[leaf], (names[parent], names[leaf])))

                # Separate disconnected edge: 9-10
                if rng.random() < 0.5:
                    raw_facts.append((names[9], "left", names[10], (names[9], names[10])))
                else:
                    raw_facts.append((names[10], "left", names[9], (names[10], names[9])))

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

                distinct_ok = len(set(names)) == MAX_NODES
                clause_count_ok = len(clauses) == 9

                # Two matched questions: connected (0 -> L) and disconnected (0 -> 10)
                q_conn = ask_where.format(x=names[0], y=names[L])
                q_disc = ask_where.format(x=names[0], y=names[10])

                queries.append({
                    "graph_id": graph_id,
                    "edges": int(L),
                    "mask": int(mask),
                    "connected": True,
                    "conn_class": cname,
                    "truth": int(conn_truth),
                    "gold_distance": int(L),
                    "clauses": clauses,
                    "question": q_conn,
                    "gold_edges": gold_edges,
                    "distinct_names_ok": distinct_ok,
                    "clause_count_ok": clause_count_ok,
                })
                queries.append({
                    "graph_id": graph_id,
                    "edges": int(L),
                    "mask": int(mask),
                    "connected": False,
                    "conn_class": cname,
                    "truth": int(CLASS_TO_ID["cannot tell"]),
                    "gold_distance": None,
                    "clauses": list(clauses),
                    "question": q_disc,
                    "gold_edges": list(gold_edges),
                    "distinct_names_ok": distinct_ok,
                    "clause_count_ok": clause_count_ok,
                })
                graph_id += 1

    # Shuffle all 720 queries; do not sort into path order or share decisions.
    order = rng.permutation(len(queries))
    shuffled = []
    for qid, idx in enumerate(order):
        q = dict(queries[int(idx)])
        q["query_id"] = qid
        shuffled.append(q)
    return shuffled


def check_queries_integrity(queries):
    """Verify 11 distinct names, 9 clauses, and paired balance."""
    all_distinct = all(q["distinct_names_ok"] for q in queries)
    all_nine_clauses = all(q["clause_count_ok"] for q in queries)
    conn = [q for q in queries if q["connected"]]
    disc = [q for q in queries if not q["connected"]]
    class_counts = {c: 0 for c in CONNECTED_CLASSES}
    for q in conn:
        class_counts[CLASSES[q["truth"]]] += 1
    by_len_conn = {str(L): 0 for L in LENGTHS}
    by_len_disc = {str(L): 0 for L in LENGTHS}
    for q in conn:
        by_len_conn[str(q["edges"])] += 1
    for q in disc:
        by_len_disc[str(q["edges"])] += 1
    expected_per_class = len(LENGTHS) * EXAMPLES_PER_CELL
    expected_per_len = len(CONNECTED_CLASSES) * EXAMPLES_PER_CELL
    paired_ok = (
        len(conn) == len(LENGTHS) * len(CONNECTED_CLASSES) * EXAMPLES_PER_CELL
        and len(disc) == len(conn)
        and all(v == expected_per_class for v in class_counts.values())
        and all(v == expected_per_len for v in by_len_conn.values())
        and all(v == expected_per_len for v in by_len_disc.values())
    )
    return {
        "total_queries": len(queries),
        "connected_count": len(conn),
        "disconnected_count": len(disc),
        "distinct_names_ok": all_distinct,
        "nine_clauses_ok": all_nine_clauses,
        "paired_balance_ok": paired_ok,
        "connected_class_counts": class_counts,
        "by_length_connected": by_len_conn,
        "by_length_disconnected": by_len_disc,
    }


def first_arrival_one(params, A, x_idx, y_idx, cap=STEP_CAP):
    """Exact first-arrival message passing using jax.lax.while_loop.

    H0 is zeros except H0[x_idx, 0] = 1.0.
    Hnext = tanh((A.T @ H) @ Wf + (A @ H) @ Wr).
    Stops at first t in 1..cap where any(H[y_idx] != 0.0) (exact, no tolerance).
    Returns (logits [3], step_count int32, arrived bool).
    """
    import jax
    import jax.numpy as jnp

    N = A.shape[0]
    H0 = jnp.zeros((N, j45.CHANNELS), dtype=jnp.float32).at[x_idx, 0].set(1.0)
    Wf, Wr = params["Wf"], params["Wr"]

    def cond_fun(carry):
        H, t, arrived = carry
        return (~arrived) & (t < cap)

    def body_fun(carry):
        H, t, _ = carry
        H_next = jnp.tanh((A.T @ H) @ Wf + (A @ H) @ Wr)
        hit = jnp.any(H_next[y_idx] != 0.0)
        return (H_next, t + jnp.int32(1), hit)

    H_final, steps, arrived = jax.lax.while_loop(
        cond_fun, body_fun, (H0, jnp.int32(0), jnp.bool_(False))
    )
    logits = H_final[y_idx] @ params["V"] + params["b"]
    return logits, steps, arrived


def predict_first_arrival(logits, arrived):
    """Use J45 tie rule when arrived, else return cannot tell (2)."""
    raw = j45.predict_from_logits(logits)
    arrived_np = np.asarray(arrived, dtype=bool)
    cannot_tell = CLASS_TO_ID["cannot tell"]
    return np.where(arrived_np, raw, cannot_tell).astype(np.int32)


def compute_metrics(records, edge_stats, leakage_passed):
    """Independently compute counts, accuracies, paired margins, arrival diagnostics, and gates."""
    methods = ("primary", "fixed_9", "fixed_2", "bfs")
    conn = [r for r in records if r["connected"]]
    disc = [r for r in records if not r["connected"]]

    def summarize_subset(rows):
        n = len(rows)
        truth = np.array([r["truth"] for r in rows], dtype=np.int32)
        out = {"n": n, "methods": {}, "paired_primary_minus": {}}
        correct_map = {}
        for m in methods:
            pred = np.array([r[m] for r in rows], dtype=np.int32)
            ok = pred == truth
            correct_map[m] = ok
            per_class = {}
            for cid, cname in enumerate(CLASSES):
                mask = truth == cid
                per_class[cname] = {
                    "correct": int(ok[mask].sum()),
                    "total": int(mask.sum()),
                    "acc": float(ok[mask].mean()) if mask.any() else 0.0,
                }
            out["methods"][m] = {
                "correct": int(ok.sum()),
                "total": n,
                "acc": float(ok.mean()) if n else 0.0,
                "ties": int((pred == -1).sum()),
                "per_class": per_class,
            }
        p_ok = correct_map["primary"]
        p_acc = float(p_ok.mean()) if n else 0.0
        for ctrl in ("fixed_9", "fixed_2", "bfs"):
            c_ok = correct_map[ctrl]
            c_acc = float(c_ok.mean()) if n else 0.0
            out["paired_primary_minus"][ctrl] = {
                "net": int(p_ok.sum() - c_ok.sum()),
                "diff_acc": round(p_acc - c_acc, 6),
                "diff_pp": round((p_acc - c_acc) * 100.0, 3),
                "wins": int((p_ok & ~c_ok).sum()),
                "losses": int((~p_ok & c_ok).sum()),
            }
        return out

    overall_summary = summarize_subset(records)
    conn_summary = summarize_subset(conn)
    disc_summary = summarize_subset(disc)

    # Disconnected check: all 360 no arrival and refused (cannot tell).
    disc_no_arrival = sum(1 for r in disc if not r["arrived"])
    disc_refused = sum(1 for r in disc if r["primary"] == CLASS_TO_ID["cannot tell"])
    disc_no_arrival_and_refused = sum(
        1 for r in disc if (not r["arrived"]) and r["primary"] == CLASS_TO_ID["cannot tell"]
    )

    # Uniform connected check: all 240 stop at exact distance L.
    unif_conn = [r for r in conn if r["truth"] in (CLASS_TO_ID["left"], CLASS_TO_ID["right"])]
    unif_exact_step = sum(1 for r in unif_conn if r["arrived"] and r["steps"] == r["edges"])

    # Mixed connected arrival vs timeout.
    mixed_conn = [r for r in conn if r["truth"] == CLASS_TO_ID["cannot tell"]]
    mixed_arrived = sum(1 for r in mixed_conn if r["arrived"])
    mixed_timeout = len(mixed_conn) - mixed_arrived
    mixed_exact_step = sum(1 for r in mixed_conn if r["arrived"] and r["steps"] == r["edges"])

    # Step stats.
    def step_stats(rows):
        if not rows:
            return {"mean": 0.0, "min": 0, "max": 0}
        s = [r["steps"] for r in rows]
        return {"mean": round(float(np.mean(s)), 4), "min": int(min(s)), "max": int(max(s))}

    # Per-length breakdown.
    by_length = {}
    for L in LENGTHS:
        l_rows = [r for r in records if r["edges"] == L]
        l_conn = [r for r in l_rows if r["connected"]]
        l_disc = [r for r in l_rows if not r["connected"]]
        l_mixed = [r for r in l_conn if r["truth"] == CLASS_TO_ID["cannot tell"]]
        by_length[str(L)] = {
            "connected": summarize_subset(l_conn),
            "disconnected": {
                "n": len(l_disc),
                "no_arrival_and_refused": sum(
                    1 for r in l_disc if (not r["arrived"]) and r["primary"] == CLASS_TO_ID["cannot tell"]
                ),
            },
            "mixed_arrived": sum(1 for r in l_mixed if r["arrived"]),
            "mixed_timeout": sum(1 for r in l_mixed if not r["arrived"]),
            "steps_connected": step_stats(l_conn),
            "steps_disconnected": step_stats(l_disc),
        }

    # Gates (exact integer counts and pp margins).
    pc = conn_summary["methods"]["primary"]["per_class"]
    gate_classes = {
        cname: pc[cname]["correct"] >= PASS_MIN_CONNECTED_CLASS_CORRECT
        for cname in CONNECTED_CLASSES
    }
    min_net_15pp = int(np.ceil(len(conn) * PASS_MIN_CONNECTED_MARGIN_PP / 100.0)) if conn else 0
    gate_margins = {
        ctrl: conn_summary["paired_primary_minus"][ctrl]["net"] >= min_net_15pp
        for ctrl in ("fixed_9", "fixed_2")
    }
    gate_disc = (len(disc) == PASS_DISCONNECTED_TOTAL) and (disc_no_arrival_and_refused == PASS_DISCONNECTED_TOTAL)
    gate_unif = (len(unif_conn) == PASS_UNIFORM_CONNECTED_TOTAL) and (unif_exact_step == PASS_UNIFORM_CONNECTED_TOTAL)

    passed = (
        all(gate_classes.values())
        and all(gate_margins.values())
        and gate_disc
        and gate_unif
        and bool(leakage_passed)
    )

    return {
        "n": len(records),
        "overall": overall_summary,
        "connected": conn_summary,
        "disconnected": {
            **disc_summary,
            "no_arrival": disc_no_arrival,
            "refused": disc_refused,
            "no_arrival_and_refused": disc_no_arrival_and_refused,
        },
        "arrival_diagnostics": {
            "uniform_connected_total": len(unif_conn),
            "uniform_exact_distance_steps": unif_exact_step,
            "mixed_connected_total": len(mixed_conn),
            "mixed_arrived": mixed_arrived,
            "mixed_timeout": mixed_timeout,
            "mixed_exact_distance_steps": mixed_exact_step,
            "steps_all": step_stats(records),
            "steps_connected": step_stats(conn),
            "steps_disconnected": step_stats(disc),
            "steps_mixed": step_stats(mixed_conn),
        },
        "by_length": by_length,
        "edges": edge_stats,
        "gate": {
            "connected_classes_ge_108_of_120": gate_classes,
            "connected_margin_ge_15pp_net": min_net_15pp,
            "connected_margins_ge_15pp": gate_margins,
            "disconnected_all_no_arrival_and_refused": gate_disc,
            "uniform_connected_all_exact_distance": gate_unif,
            "leakage_passed": bool(leakage_passed),
            "passed": passed,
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

    # 3. Generate 720 shuffled queries and deduplicate identical clause strings for atomic reads.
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

    full_length_in_train = sum(1 for L in LENGTHS if L in train_fact_lengths)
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
            and integrity["nine_clauses_ok"]
            and integrity["paired_balance_ok"]
        ),
    }

    # 4. Build predicted adjacency matrices and endpoints ONLY (no target/mask/L/connectivity).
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
    cap_arr = jnp.full((len(queries),), STEP_CAP, dtype=jnp.int32)
    two_arr = jnp.full((len(queries),), 2, dtype=jnp.int32)

    # Vmapped while_loop over 720 queries; actual batched compute executes until max step in batch.
    run_primary = jax.jit(
        lambda a, x, y: jax.vmap(lambda ai, xi, yi: first_arrival_one(stable_params, ai, xi, yi, STEP_CAP))(
            a, x, y
        )
    )
    run_fixed = jax.jit(
        lambda a, x, y, s: jax.vmap(lambda ai, xi, yi, si: j45.forward_one(stable_params, ai, xi, yi, si))(
            a, x, y, s
        )
    )

    p_logits, p_steps, p_arrived = run_primary(A_arr, x_arr, y_arr)
    p_steps_np = np.asarray(p_steps, dtype=np.int32)
    p_arrived_np = np.asarray(p_arrived, dtype=bool)
    primary_preds = predict_first_arrival(p_logits, p_arrived_np)

    fixed_9_preds = j45.predict_from_logits(run_fixed(A_arr, x_arr, y_arr, cap_arr))
    fixed_2_preds = j45.predict_from_logits(run_fixed(A_arr, x_arr, y_arr, two_arr))

    records = []
    for i, q in enumerate(queries):
        x_name, y_name = j44.parse_surface_question(q["question"])
        bfs_pred = CLASS_TO_ID[j44.decide_from_edges(pred_edges_by_q[i], x_name, y_name)]
        records.append({
            "query_id": int(q["query_id"]),
            "graph_id": int(q["graph_id"]),
            "edges": int(q["edges"]),
            "connected": bool(q["connected"]),
            "truth": int(q["truth"]),
            "primary": int(primary_preds[i]),
            "fixed_9": int(fixed_9_preds[i]),
            "fixed_2": int(fixed_2_preds[i]),
            "bfs": int(bfs_pred),
            "steps": int(p_steps_np[i]),
            "arrived": bool(p_arrived_np[i]),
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
        "# J48: First-Arrival Stopping Rule on Variable-Length Trees",
        "",
        "## Summary",
        "",
        f"- Overall gate (both seeds pass): **{'PASS' if payload['overall_passed'] else 'FAIL'}**",
        f"- Arm: `{payload['config']['arm']}`, reused J08 seeds=`{payload['config']['seeds']}`, lengths=`{payload['config']['lengths']}`, step cap=`{payload['config']['step_cap']}`, nodes=`{payload['config']['max_nodes']}`",
        "- Stopping rule: hand-set exact rule stopping at first update `t = 1..9` where any component of `H[Y]` is nonzero (no tolerance). If no arrival by `t=9`, returns `cannot tell`.",
        "- Batching note: `first_arrival_one` uses `jax.lax.while_loop` vmapped over all 720 queries; logical `steps` are per-query, while batched GPU compute runs until the longest-running query in the batch reaches `t=9` (no wall-time gain claim).",
        "- Disclosures: reused seeds (3, 4), fixed tree topology (main path `0..L`, leaf branches `L+1..8` off internal nodes `1..L-1`, separate edge `9-10`), hand-set stopping rule, exact-zero-state dependence (`H == 0.0` with no bias and `tanh(0)=0`), no learned halting, and no general reasoning claim.",
        "",
        "## Training & Leakage Checks",
        "",
        "| Seed | Params | Stable ok | W2[1] trained | Full-len in train | Unk | Trunc | Unique clauses | Distinct names | 9 clauses | Paired balance | Leakage |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in payload["config"]["seeds"]:
        sr = payload["seeds"][str(s)]
        lk = sr["leakage"]
        ig = lk["integrity"]
        ts = sr["train_stable"]
        lines.append(
            f"| {s} | {sr['n_params']} | {ts['train_correct']}/{ts['train_total']} "
            f"| {lk['W2_1_in_train']} | {lk['full_length_matches_in_train']} "
            f"| {lk['unknown_tokens_atomic']} | {lk['truncated_atomic']} | {lk['unique_clauses_evaluated']} "
            f"| {ig['distinct_names_ok']} | {ig['nine_clauses_ok']} | {ig['paired_balance_ok']} | {lk['passed']} |"
        )

    lines.extend([
        "",
        "## Connected Queries (out of 360) & Controls",
        "",
        "| Seed | Primary | Fixed 9 | Fixed 2 | BFS | P-F9 (W/L) | P-F2 (W/L) | L/R/CT (Primary) | Gate |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for s in payload["config"]["seeds"]:
        sr = payload["seeds"][str(s)]
        m = sr["metrics"]
        c = m["connected"]
        ms = c["methods"]
        pf9 = c["paired_primary_minus"]["fixed_9"]
        pf2 = c["paired_primary_minus"]["fixed_2"]
        pc = ms["primary"]["per_class"]
        gate = "PASS" if m["gate"]["passed"] else "FAIL"
        lines.append(
            f"| {s} "
            f"| {ms['primary']['correct']}/360 ({ms['primary']['acc']:.3f}) "
            f"| {ms['fixed_9']['correct']}/360 ({ms['fixed_9']['acc']:.3f}) "
            f"| {ms['fixed_2']['correct']}/360 ({ms['fixed_2']['acc']:.3f}) "
            f"| {ms['bfs']['correct']}/360 ({ms['bfs']['acc']:.3f}) "
            f"| {pf9['net']:+d} ({pf9['diff_pp']:+.1f}pp, {pf9['wins']}/{pf9['losses']}) "
            f"| {pf2['net']:+d} ({pf2['diff_pp']:+.1f}pp, {pf2['wins']}/{pf2['losses']}) "
            f"| {pc['left']['correct']}/{pc['right']['correct']}/{pc['cannot tell']['correct']} | {gate} |"
        )

    lines.extend([
        "",
        "## Disconnected, Arrival & Edge Diagnostics",
        "",
        "| Seed | Disc no-arrival & refused | Uniform exact step | Mixed arrived / timeout | Mean steps (conn/disc/mixed) | Edge acc | Edge ties |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ])
    for s in payload["config"]["seeds"]:
        sr = payload["seeds"][str(s)]
        m = sr["metrics"]
        d = m["disconnected"]
        ad = m["arrival_diagnostics"]
        es = m["edges"]
        lines.append(
            f"| {s} "
            f"| {d['no_arrival_and_refused']}/{d['n']} "
            f"| {ad['uniform_exact_distance_steps']}/{ad['uniform_connected_total']} "
            f"| {ad['mixed_arrived']}/{ad['mixed_timeout']} "
            f"| {ad['steps_connected']['mean']:.2f} / {ad['steps_disconnected']['mean']:.2f} / {ad['steps_mixed']['mean']:.2f} "
            f"| {es['correct']}/{es['total']} ({es['acc']:.3f}) | {es['ties']} |"
        )

    lines.extend([
        "",
        "## Per-Length Connected Accuracy & Mixed Arrival",
        "",
        "| Seed | L | Primary (conn/60) | Fixed 9 | Fixed 2 | BFS | Disc refused/60 | Mixed arrived/timeout | Mean steps (conn) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for s in payload["config"]["seeds"]:
        sr = payload["seeds"][str(s)]
        for L in LENGTHS:
            bl = sr["metrics"]["by_length"][str(L)]
            cm = bl["connected"]["methods"]
            lines.append(
                f"| {s} | {L} "
                f"| {cm['primary']['correct']}/60 "
                f"| {cm['fixed_9']['correct']}/60 "
                f"| {cm['fixed_2']['correct']}/60 "
                f"| {cm['bfs']['correct']}/60 "
                f"| {bl['disconnected']['no_arrival_and_refused']}/{bl['disconnected']['n']} "
                f"| {bl['mixed_arrived']}/{bl['mixed_timeout']} "
                f"| {bl['steps_connected']['mean']:.2f} |"
            )

    lines.extend([
        "",
        "## Reproduce",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.first_arrival --data-root .data --checkpoint-root .checkpoints",
        "OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_first_arrival.py",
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
        "experiment": "J48-first-arrival",
        "config": {
            "arm": ARM,
            "seeds": list(SEEDS),
            "lengths": list(LENGTHS),
            "max_nodes": MAX_NODES,
            "step_cap": STEP_CAP,
            "examples_per_cell": EXAMPLES_PER_CELL,
            "classes": list(CLASSES),
            "rng_seed_offset": RNG_SEED_OFFSET,
            "thresholds": {
                "min_connected_class_correct": PASS_MIN_CONNECTED_CLASS_CORRECT,
                "min_connected_margin_pp": PASS_MIN_CONNECTED_MARGIN_PP,
                "disconnected_total": PASS_DISCONNECTED_TOTAL,
                "uniform_connected_total": PASS_UNIFORM_CONNECTED_TOTAL,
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
    print(f"J48 overall_passed={overall_passed} elapsed={payload['elapsed_seconds']}s -> {args.out_json}")


if __name__ == "__main__":
    main()

"""J51: frontier-gated private fact-store reads on variable-length trees.

Measures a hand-written lookup policy gated by learned J46 direction states.
Compares two arms using the exact same private fact store per question:
- control: unpruned frontier (expand all newly discovered names)
- primary: pruned frontier (expand only newly discovered names predicted left or right)

Reuses experiments/{chain_reader,chain_messages,stable_messages,first_arrival}.py unchanged.
Synthetic module test, not end-to-end JEPA. Explicit hand-written policy; no claim of
trained retrieval, runtime speedup, general reasoning, or safety on cyclic graphs.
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
from jepa_play.cards.ladder import WORDINGS_2

SEEDS = j48.SEEDS
ARM = j48.ARM
LENGTHS = j48.LENGTHS
MAX_NODES = j48.MAX_NODES
STEP_CAP = j48.STEP_CAP
CLASSES = j48.CLASSES
CLASS_TO_ID = j48.CLASS_TO_ID
CONNECTED_CLASSES = j48.CONNECTED_CLASSES
QUERY_SEED_OFFSET = 500
MAX_CALL_RATIO = 0.90

RESULT_JSON = ROOT / "notes" / "results" / "frontier-reads.json"
RESULT_MD = ROOT / "notes" / "results" / "frontier-reads.md"


class PrivateFactStore:
    """Private per-question fact store indexed by incident object name.

    Only exposes lookup(name), returning (directed_edge, clause) rows matching name
    in shuffled surface order. Tracks call and returned-row counts (including repeats).
    Never exposes graph metadata, node lists, labels, mask, distance, or unrelated edges.
    """

    def __init__(self, indexed_rows):
        self._index = {k: tuple(v) for k, v in indexed_rows.items()}
        self.calls = 0
        self.rows_returned = 0
        self.requested_names = []

    @classmethod
    def from_clauses(cls, clauses, clause_to_edge):
        """Build a private store from shuffled surface clauses and predicted edges."""
        index = {}
        for cl in clauses:
            edge = clause_to_edge.get(cl)
            a, b = j44.extract_surface_names(cl)
            row = (edge, cl)
            index.setdefault(a, []).append(row)
            if b != a:
                index.setdefault(b, []).append(row)
        return cls(index)

    def lookup(self, name):
        """Return matching facts with predicted directions for one object name."""
        self.calls += 1
        self.requested_names.append(name)
        rows = self._index.get(name, ())
        self.rows_returned += len(rows)
        return list(rows)


def _one_sync_step_np(params, A_np, H_np):
    """One synchronous J48 recurrence step in JAX, returning updated H as float32 numpy."""
    import jax.numpy as jnp

    A = jnp.asarray(A_np, dtype=jnp.float32)
    H = jnp.asarray(H_np, dtype=jnp.float32)
    H_next = jnp.tanh((A.T @ H) @ params["Wf"] + (A @ H) @ params["Wr"])
    return np.asarray(H_next, dtype=np.float32)


def _read_logits_np(params, H_np, indices):
    """Read J45 logits for the given node indices in JAX."""
    import jax.numpy as jnp

    if not indices:
        return np.zeros((0, len(CLASSES)), dtype=np.float32)
    H_sel = jnp.asarray(H_np[indices], dtype=jnp.float32)
    logits = H_sel @ params["V"] + params["b"]
    return np.asarray(logits, dtype=np.float32)


def run_frontier_policy(
    store,
    x_name,
    y_name,
    params,
    prune,
    step_cap=STEP_CAP,
    record_trace=False,
):
    """Execute the frontier lookup policy on a single private store.

    Fresh state per call. Requests each frontier name once per round, never revisits.
    Runs one synchronous J48 recurrence step per round on the observed predicted adjacency.
    """
    seen_to_idx = {x_name: 0}
    visited = set()
    edges = set()
    frontier = [x_name]
    H = np.zeros((1, j45.CHANNELS), dtype=np.float32)
    H[0, 0] = 1.0

    rounds = 0
    readout_ties = 0
    pred = CLASS_TO_ID["cannot tell"]
    trace = [] if record_trace else None
    left_id = CLASS_TO_ID["left"]
    right_id = CLASS_TO_ID["right"]

    while frontier and rounds < step_cap:
        rounds += 1
        round_frontier = [nm for nm in frontier if nm not in visited]
        if not round_frontier:
            break

        new_names = []
        round_rows = 0
        for nm in round_frontier:
            visited.add(nm)
            rows = store.lookup(nm)
            round_rows += len(rows)
            for edge, _cl in rows:
                if edge is None:
                    continue
                u, v = edge
                edges.add((u, v))
                for end in (u, v):
                    if end not in seen_to_idx:
                        seen_to_idx[end] = len(seen_to_idx)
                        new_names.append(end)

        n_nodes = len(seen_to_idx)
        A = np.zeros((n_nodes, n_nodes), dtype=np.float32)
        for u, v in edges:
            A[seen_to_idx[u], seen_to_idx[v]] = 1.0

        if n_nodes > H.shape[0]:
            pad = np.zeros((n_nodes - H.shape[0], j45.CHANNELS), dtype=np.float32)
            H = np.concatenate([H, pad], axis=0)

        H = _one_sync_step_np(params, A, H)

        new_indices = [seen_to_idx[nm] for nm in new_names]
        logits = _read_logits_np(params, H, new_indices)
        preds = j45.predict_from_logits(logits) if new_names else np.zeros((0,), dtype=np.int32)
        readout_ties += int(np.count_nonzero(preds == -1))
        new_preds = list(zip(new_names, [int(p) for p in preds]))

        found_y = None
        for nm, p in new_preds:
            if nm == y_name:
                found_y = p
                break

        if found_y is not None:
            pred = found_y
            next_frontier = []
        elif prune:
            next_frontier = [nm for nm, p in new_preds if p in (left_id, right_id)]
        else:
            next_frontier = [nm for nm, _p in new_preds]

        if record_trace:
            trace.append({
                "round": rounds,
                "frontier": list(round_frontier),
                "rows": round_rows,
                "distinct_facts": len(edges),
                "discovered": [
                    {"name": nm, "pred": ("tie" if p == -1 else CLASSES[p])}
                    for nm, p in new_preds
                ],
                "next_frontier": list(next_frontier),
                "answered": (found_y is not None),
            })

        if found_y is not None:
            break
        frontier = next_frontier

    return {
        "pred": int(pred),
        "readout_ties": readout_ties,
        "calls": int(store.calls),
        "rows": int(store.rows_returned),
        "distinct_facts": int(len(edges)),
        "rounds": int(rounds),
        "requested_names": list(store.requested_names),
        "trace": trace,
    }


def compute_metrics(records, edge_stats, leakage_passed, stable_train):
    """Independently compute per-arm accuracy, resource counts, paired stats, and gate."""
    n = len(records)
    conn = [r for r in records if r["connected"]]
    disc = [r for r in records if not r["connected"]]

    def arm_stats(rows, arm):
        truth = np.array([r["truth"] for r in rows], dtype=np.int32)
        pred = np.array([r[f"{arm}_pred"] for r in rows], dtype=np.int32)
        ok = pred == truth
        per_class = {}
        for cid, cname in enumerate(CLASSES):
            mask = truth == cid
            per_class[cname] = {
                "correct": int(ok[mask].sum()),
                "total": int(mask.sum()),
                "acc": float(ok[mask].mean()) if mask.any() else 0.0,
            }
        return {
            "correct": int(ok.sum()),
            "total": len(rows),
            "acc": float(ok.mean()) if rows else 0.0,
            "ties": sum(r[f"{arm}_ties"] for r in rows),
            "per_class": per_class,
            "calls": int(sum(r[f"{arm}_calls"] for r in rows)),
            "rows": int(sum(r[f"{arm}_rows"] for r in rows)),
            "distinct_facts": int(sum(r[f"{arm}_facts"] for r in rows)),
            "rounds": int(sum(r[f"{arm}_rounds"] for r in rows)),
            "mean_calls": round(float(np.mean([r[f"{arm}_calls"] for r in rows])), 4) if rows else 0.0,
            "mean_rows": round(float(np.mean([r[f"{arm}_rows"] for r in rows])), 4) if rows else 0.0,
            "mean_facts": round(float(np.mean([r[f"{arm}_facts"] for r in rows])), 4) if rows else 0.0,
            "mean_rounds": round(float(np.mean([r[f"{arm}_rounds"] for r in rows])), 4) if rows else 0.0,
        }

    overall = {arm: arm_stats(records, arm) for arm in ("primary", "control")}
    connected = {arm: arm_stats(conn, arm) for arm in ("primary", "control")}
    disconnected = {arm: arm_stats(disc, arm) for arm in ("primary", "control")}

    p_calls = overall["primary"]["calls"]
    c_calls = overall["control"]["calls"]
    call_ratio = (p_calls / c_calls) if c_calls else 0.0
    call_increases = sum(1 for r in records if r["primary_calls"] > r["control_calls"])
    call_decreases = sum(1 for r in records if r["primary_calls"] < r["control_calls"])
    call_equal = sum(1 for r in records if r["primary_calls"] == r["control_calls"])

    p_ok = np.array([r["primary_pred"] == r["truth"] for r in records], dtype=bool)
    c_ok = np.array([r["control_pred"] == r["truth"] for r in records], dtype=bool)
    paired_errors = {
        "primary_only_wrong": int((~p_ok & c_ok).sum()),
        "control_only_wrong": int((p_ok & ~c_ok).sum()),
        "both_wrong": int((~p_ok & ~c_ok).sum()),
        "both_right": int((p_ok & c_ok).sum()),
    }

    by_length = {}
    for L in LENGTHS:
        l_rows = [r for r in records if r["edges"] == L]
        by_length[str(L)] = {
            "n": len(l_rows),
            "primary_calls": int(sum(r["primary_calls"] for r in l_rows)),
            "control_calls": int(sum(r["control_calls"] for r in l_rows)),
            "primary_correct": int(sum(1 for r in l_rows if r["primary_pred"] == r["truth"])),
            "control_correct": int(sum(1 for r in l_rows if r["control_pred"] == r["truth"])),
        }

    perfect_edges = (
        edge_stats["total"] > 0
        and edge_stats["correct"] == edge_stats["total"]
        and edge_stats["ties"] == 0
    )
    stable_ok = (
        stable_train["train_correct"] == 6
        and stable_train["train_total"] == 6
    )
    gate = {
        "primary_all_correct": overall["primary"]["correct"] == n and n > 0,
        "control_all_correct": overall["control"]["correct"] == n and n > 0,
        "primary_calls_le_90pct": (c_calls > 0) and (p_calls * 10 <= c_calls * 9),
        "no_per_query_call_increases": call_increases == 0,
        "leakage_passed": bool(leakage_passed),
        "perfect_edge_reads": bool(perfect_edges),
        "no_ties": (overall["primary"]["ties"] == 0 and overall["control"]["ties"] == 0),
        "stable_6_of_6": bool(stable_ok),
    }
    gate["passed"] = all(gate.values())

    return {
        "n": n,
        "overall": overall,
        "connected": connected,
        "disconnected": disconnected,
        "call_comparison": {
            "primary_calls": p_calls,
            "control_calls": c_calls,
            "ratio": round(call_ratio, 6),
            "saved_calls": c_calls - p_calls,
            "saved_pct": round((1.0 - call_ratio) * 100.0, 2) if c_calls else 0.0,
            "per_query_increases": call_increases,
            "per_query_decreases": call_decreases,
            "per_query_equal": call_equal,
        },
        "paired_errors": paired_errors,
        "by_length": by_length,
        "edges": edge_stats,
        "gate": gate,
    }


def evaluate_seed(seed, data_root, checkpoint_root):
    import equinox as eqx
    import jax

    t0 = time.perf_counter()

    # 1. Fit unchanged J46 stable message net once per seed on 6 short patterns.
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

    # 3. Generate 720 shuffled queries using J48.generate_queries(seed + 500).
    queries = j48.generate_queries(seed + QUERY_SEED_OFFSET)
    integrity = j48.check_queries_integrity(queries)

    # Offline store indexing: batch/cache J44 frozen atomic edge reads with J48 checks.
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

    clause_to_edge = {}
    for cl, cid in clause_to_id.items():
        a, b = atomic_names[cid]
        pw = int(clause_win[cid])
        clause_to_edge[cl] = None if pw == -1 else ((a, b) if pw == 0 else (b, a))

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

    # 4. Run both arms on fresh private stores per question. No gold passed to policy.
    edge_correct = 0
    edge_total = 0
    edge_ties = 0
    records = []
    example_trace = None

    for q in queries:
        for cl, g_edge in zip(q["clauses"], q["gold_edges"]):
            edge_total += 1
            pred_edge = clause_to_edge[cl]
            if pred_edge is None:
                edge_ties += 1
            elif pred_edge == g_edge:
                edge_correct += 1

        x_name, y_name = j44.parse_surface_question(q["question"])
        want_trace = (
            example_trace is None
            and q["connected"]
            and q["conn_class"] == "cannot tell"
            and q["edges"] >= 5
        )
        store_p = PrivateFactStore.from_clauses(q["clauses"], clause_to_edge)
        store_c = PrivateFactStore.from_clauses(q["clauses"], clause_to_edge)
        res_p = run_frontier_policy(store_p, x_name, y_name, stable_params, prune=True, record_trace=want_trace)
        res_c = run_frontier_policy(store_c, x_name, y_name, stable_params, prune=False, record_trace=want_trace)

        if want_trace:
            example_trace = {
                "query_id": int(q["query_id"]),
                "edges": int(q["edges"]),
                "connected": bool(q["connected"]),
                "truth": CLASSES[q["truth"]],
                "question": q["question"],
                "primary": res_p["trace"],
                "control": res_c["trace"],
                "primary_calls": res_p["calls"],
                "control_calls": res_c["calls"],
            }

        records.append({
            "query_id": int(q["query_id"]),
            "edges": int(q["edges"]),
            "connected": bool(q["connected"]),
            "truth": int(q["truth"]),
            "primary_ties": res_p["readout_ties"],
            "control_ties": res_c["readout_ties"],
            "primary_pred": res_p["pred"],
            "control_pred": res_c["pred"],
            "primary_calls": res_p["calls"],
            "control_calls": res_c["calls"],
            "primary_rows": res_p["rows"],
            "control_rows": res_c["rows"],
            "primary_facts": res_p["distinct_facts"],
            "control_facts": res_c["distinct_facts"],
            "primary_rounds": res_p["rounds"],
            "control_rounds": res_c["rounds"],
        })

    edge_stats = {
        "correct": edge_correct,
        "total": edge_total,
        "acc": float(edge_correct / edge_total) if edge_total else 0.0,
        "ties": edge_ties,
    }
    metrics = compute_metrics(records, edge_stats, leakage["passed"], stable_train)
    elapsed = time.perf_counter() - t0
    return {
        "seed": seed,
        "query_seed": seed + QUERY_SEED_OFFSET,
        "elapsed_seconds": round(elapsed, 3),
        "n_params": n_params,
        "train_stable": stable_train,
        "leakage": leakage,
        "metrics": metrics,
        "example_trace": example_trace,
        "records": records,
    }


def render_markdown(payload):
    lines = [
        "# J51: Frontier-Gated Private Fact-Store Reads on Trees",
        "",
        "## Summary",
        "",
        f"- Overall gate (both seeds pass): **{'PASS' if payload['overall_passed'] else 'FAIL'}**",
        "- Ties include every newly discovered name in both policies, including intermediate pruning decisions.",
        f"- Arm: `{payload['config']['arm']}`, reused J08 seeds=`{payload['config']['seeds']}`, query seed offset=`+{payload['config']['query_seed_offset']}` (720 queries/seed), step cap=`{payload['config']['step_cap']}`",
        "- Policy: explicit hand-written frontier lookup policy. Private per-question store exposes only `lookup(name)` returning shuffled matching surface clauses and frozen J44 predicted directions. Fresh state per arm/question; never revisits.",
        "- Arms: `primary` expands only newly discovered names predicted `left`/`right`; `control` expands all newly discovered names. Both stop immediately after the round discovering `Y` or return `cannot tell` on empty frontier / cap 9.",
        "- Limitations: hand-written policy (not trained retrieval), no runtime speedup claim, reused checkpoints/seeds (3, 4), fixed tree topology, and **unsafe on cyclic graphs** (pruning a mixed prefix can hide an alternative consistent path around a cycle).",
        "",
        "## Accuracy, Integrity & Gate",
        "",
        "| Seed | Stable | Edge acc (ties) | Leakage | Primary (720) | Control (720) | Ties (P/C) | Call ratio (P/C) | Inc | Gate |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in payload["config"]["seeds"]:
        sr = payload["seeds"][str(s)]
        m = sr["metrics"]
        cc = m["call_comparison"]
        ts = sr["train_stable"]
        es = m["edges"]
        ov = m["overall"]
        lines.append(
            f"| {s} | {ts['train_correct']}/{ts['train_total']} "
            f"| {es['correct']}/{es['total']} ({es['ties']}) "
            f"| {sr['leakage']['passed']} "
            f"| {ov['primary']['correct']}/{ov['primary']['total']} "
            f"| {ov['control']['correct']}/{ov['control']['total']} "
            f"| {ov['primary']['ties']}/{ov['control']['ties']} "
            f"| {cc['ratio']:.4f} ({cc['primary_calls']}/{cc['control_calls']}) "
            f"| {cc['per_query_increases']} "
            f"| {'PASS' if m['gate']['passed'] else 'FAIL'} |"
        )

    lines.extend([
        "",
        "## Connected by Class & Disconnected",
        "",
        "| Seed | Arm | Left (120) | Right (120) | Cannot tell (120) | Disconnected (360) | Paired errors (P/C/Both) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ])
    for s in payload["config"]["seeds"]:
        sr = payload["seeds"][str(s)]
        m = sr["metrics"]
        pe = m["paired_errors"]
        for arm in ("primary", "control"):
            pc = m["connected"][arm]["per_class"]
            dc = m["disconnected"][arm]
            lines.append(
                f"| {s} | {arm} "
                f"| {pc['left']['correct']}/{pc['left']['total']} "
                f"| {pc['right']['correct']}/{pc['right']['total']} "
                f"| {pc['cannot tell']['correct']}/{pc['cannot tell']['total']} "
                f"| {dc['correct']}/{dc['total']} "
                f"| {pe['primary_only_wrong']}/{pe['control_only_wrong']}/{pe['both_wrong']} |"
            )

    lines.extend([
        "",
        "## Resource Totals (720 queries/seed)",
        "",
        "| Seed | Arm | Calls (mean) | Rows (mean) | Distinct facts (mean) | Rounds (mean) | Saved calls |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ])
    for s in payload["config"]["seeds"]:
        sr = payload["seeds"][str(s)]
        m = sr["metrics"]
        cc = m["call_comparison"]
        for arm in ("primary", "control"):
            ov = m["overall"][arm]
            saved = f"{cc['saved_calls']} ({cc['saved_pct']:.1f}%)" if arm == "primary" else "-"
            lines.append(
                f"| {s} | {arm} "
                f"| {ov['calls']} ({ov['mean_calls']:.2f}) "
                f"| {ov['rows']} ({ov['mean_rows']:.2f}) "
                f"| {ov['distinct_facts']} ({ov['mean_facts']:.2f}) "
                f"| {ov['rounds']} ({ov['mean_rounds']:.2f}) "
                f"| {saved} |"
            )

    for s in payload["config"]["seeds"]:
        tr = payload["seeds"][str(s)].get("example_trace")
        if not tr:
            continue
        lines.extend([
            "",
            f"## Example Trace (Seed {s}, Query {tr['query_id']}, L={tr['edges']}, truth={tr['truth']})",
            "",
            f"- Question: `{tr['question']}`",
            f"- Primary calls: {tr['primary_calls']} | Control calls: {tr['control_calls']}",
            "",
            "| Round | Primary frontier | Primary discovered | Primary next | Control frontier | Control next |",
            "| --- | --- | --- | --- | --- | --- |",
        ])
        max_r = max(len(tr["primary"]), len(tr["control"]))
        for i in range(max_r):
            pr = tr["primary"][i] if i < len(tr["primary"]) else None
            cr = tr["control"][i] if i < len(tr["control"]) else None
            p_f = ",".join(pr["frontier"]) if pr else "-"
            p_d = ", ".join(f"{d['name']}:{d['pred']}" for d in pr["discovered"]) if pr else "-"
            p_n = ",".join(pr["next_frontier"]) if pr else "-"
            c_f = ",".join(cr["frontier"]) if cr else "-"
            c_n = ",".join(cr["next_frontier"]) if cr else "-"
            lines.append(f"| {i + 1} | {p_f} | {p_d} | {p_n} | {c_f} | {c_n} |")

    lines.extend([
        "",
        "## Reproduce",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.frontier_reads --data-root .data --checkpoint-root .checkpoints",
        "OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_frontier_reads.py",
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
        "experiment": "J51-frontier-reads",
        "config": {
            "arm": ARM,
            "seeds": list(SEEDS),
            "query_seed_offset": QUERY_SEED_OFFSET,
            "lengths": list(LENGTHS),
            "max_nodes": MAX_NODES,
            "step_cap": STEP_CAP,
            "classes": list(CLASSES),
            "max_call_ratio": MAX_CALL_RATIO,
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
    print(f"J51 overall_passed={overall_passed} elapsed={payload['elapsed_seconds']}s -> {args.out_json}")


if __name__ == "__main__":
    main()

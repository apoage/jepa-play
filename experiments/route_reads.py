"""J52: route-preserving selective lookups on two-route graphs.

Avoids J51 first-hit blindness on J50 two-route questions by enumerating simple paths
breadth first from X with a per-question incident lookup cache and path-local learned
J46 direction states.

Compares three arms using fresh private incident stores per question:
- primary: BFS simple-path search dropping non-target extensions predicted unknown or tie
- exhaustive: matched BFS simple-path search continuing all non-target extensions
- j51: unchanged J51 pruned first-hit frontier policy (no conflict output)

Reuses experiments/{chain_reader,chain_messages,stable_messages,two_routes,simultaneous,frontier_reads}.py
unchanged. Synthetic module test, not end-to-end JEPA. Fixed two-route topology, explicit
search/aggregation, and offline atomic indexing; no claim of runtime speedup or general reasoning.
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
from experiments import frontier_reads as j51
from experiments import simultaneous as j50
from experiments import stable_messages as j46
from experiments import two_routes as j49
from jepa_play import core
from jepa_play.cards.ladder import WORDINGS_2

SEEDS = (3, 4)
ARM = j44.ARM
LENGTH_PAIRS = j50.LENGTH_PAIRS
EQUAL_LENGTH_PAIRS = j50.EQUAL_LENGTH_PAIRS
UNEQUAL_LENGTH_PAIRS = j50.UNEQUAL_LENGTH_PAIRS
STATUS_PAIRS = j49.STATUS_PAIRS
EXAMPLES_PER_CELL = j49.EXAMPLES_PER_CELL
MAX_NODES = j49.MAX_NODES
STEP_CAP = 9
RNG_SEED_OFFSET = 18000

CLASSES = j49.CLASSES
CLASS_TO_ID = j49.CLASS_TO_ID
MAX_CALL_RATIO = 0.95

RESULT_JSON = ROOT / "notes" / "results" / "route-reads.json"
RESULT_MD = ROOT / "notes" / "results" / "route-reads.md"


def pair_key(pair):
    return j49.pair_key(pair)


def generate_queries(seed):
    """Generate 720 shuffled two-route queries (180 per length pair) with seed + 18000."""
    return j49.generate_queries(seed, length_pairs=LENGTH_PAIRS, rng_seed_offset=RNG_SEED_OFFSET)


def check_queries_integrity(queries):
    """Verify distinct names, clause counts, and exact per-length-pair status/class balance."""
    return j49.check_queries_integrity(queries, length_pairs=LENGTH_PAIRS)


def _step_path_state_np(params, h_np, forward):
    """Propagate a single path-local state along one predicted directed edge in JAX."""
    import jax.numpy as jnp

    h = jnp.asarray(h_np, dtype=jnp.float32)
    W = params["Wf"] if forward else params["Wr"]
    h_next = jnp.tanh(h @ W)
    return np.asarray(h_next, dtype=np.float32)


def _read_logits_np(params, h_np):
    """Read J45 logits for a single path-local state vector in JAX."""
    import jax.numpy as jnp

    h = jnp.asarray(h_np[None, :], dtype=jnp.float32)
    logits = h @ params["V"] + params["b"]
    return np.asarray(logits, dtype=np.float32)


def run_route_policy(
    store,
    x_name,
    y_name,
    params,
    prune,
    step_cap=STEP_CAP,
):
    """BFS simple-path search over a private incident fact store with per-question caching.

    - Starts at (x_name,) with J48 start marker h[0] = 1.0.
    - Caches each requested name's returned rows once per question.
    - Never expands y_name; stops each path when it reaches y_name and records left/right votes.
    - If prune is True, drops non-target extensions predicted unknown or tie.
    - Returns left (0), right (1), unknown (2), or conflict (3).
    """
    cache = {}
    left_id = j45.CLASSES.index("left")
    right_id = j45.CLASSES.index("right")

    def get_rows(name):
        if name not in cache:
            cache[name] = store.lookup(name)
        return cache[name]

    h0 = np.zeros((j45.CHANNELS,), dtype=np.float32)
    h0[0] = 1.0

    # Queue entries: (current_node, depth, h_state, visited_frozenset)
    queue = deque([(x_name, 0, h0, frozenset([x_name]))])
    votes = set()
    readouts = 0
    readout_ties = 0
    distinct_edges = set()
    paths_reached_y = 0

    while queue:
        curr, depth, h_curr, visited = queue.popleft()
        if curr == y_name or depth >= step_cap:
            continue

        rows = get_rows(curr)
        for edge, _cl in rows:
            if edge is None:
                continue
            u, v = edge
            if curr == u:
                nxt = v
                forward = True
            elif curr == v:
                nxt = u
                forward = False
            else:
                continue

            if nxt in visited:
                continue

            distinct_edges.add((u, v))
            h_next = _step_path_state_np(params, h_curr, forward)
            logits = _read_logits_np(params, h_next)
            pred_arr = j45.predict_from_logits(logits)
            p = int(pred_arr[0])
            readouts += 1
            if p == -1:
                readout_ties += 1

            if nxt == y_name:
                paths_reached_y += 1
                if p == left_id:
                    votes.add("L")
                elif p == right_id:
                    votes.add("R")
                # Never expand Y.
                continue

            if prune and p not in (left_id, right_id):
                continue

            if depth + 1 < step_cap:
                queue.append((nxt, depth + 1, h_next, visited | {nxt}))

    pred = j50.votes_to_class(votes)
    return {
        "pred": int(pred),
        "votes": sorted(votes),
        "readouts": int(readouts),
        "readout_ties": int(readout_ties),
        "calls": int(store.calls),
        "rows": int(store.rows_returned),
        "distinct_facts": int(len(distinct_edges)),
        "paths_reached_y": int(paths_reached_y),
        "requested_names": list(store.requested_names),
    }


def _j51_pred_to_j52(j51_pred):
    """Map J51 class ID (left=0, right=1, cannot tell=2, tie=-1) to J52 ID."""
    return int(j51_pred)


def compute_metrics(records, edge_stats, leakage_passed, stable_train):
    """Independently compute per-arm accuracy, resource counts, J51 conflict breakdown, and gate."""
    n = len(records)
    arms = ("primary", "exhaustive", "j51")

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
            "ties": int(sum(r[f"{arm}_ties"] for r in rows)),
            "readouts": int(sum(r[f"{arm}_readouts"] for r in rows)),
            "per_class": per_class,
            "calls": int(sum(r[f"{arm}_calls"] for r in rows)),
            "rows": int(sum(r[f"{arm}_rows"] for r in rows)),
            "distinct_facts": int(sum(r[f"{arm}_facts"] for r in rows)),
            "mean_calls": round(float(np.mean([r[f"{arm}_calls"] for r in rows])), 4) if rows else 0.0,
            "mean_rows": round(float(np.mean([r[f"{arm}_rows"] for r in rows])), 4) if rows else 0.0,
            "mean_readouts": round(float(np.mean([r[f"{arm}_readouts"] for r in rows])), 4) if rows else 0.0,
        }

    overall = {arm: arm_stats(records, arm) for arm in arms}
    by_pair = {}
    for pair in LENGTH_PAIRS:
        pk = pair_key(pair)
        p_rows = [r for r in records if tuple(r["lengths"]) == pair]
        by_pair[pk] = {arm: arm_stats(p_rows, arm) for arm in arms}
        by_pair[pk]["n"] = len(p_rows)

    p_calls = overall["primary"]["calls"]
    e_calls = overall["exhaustive"]["calls"]
    call_ratio = (p_calls / e_calls) if e_calls else 0.0
    call_increases = sum(1 for r in records if r["primary_calls"] > r["exhaustive_calls"])
    call_decreases = sum(1 for r in records if r["primary_calls"] < r["exhaustive_calls"])
    call_equal = sum(1 for r in records if r["primary_calls"] == r["exhaustive_calls"])

    p_ok = np.array([r["primary_pred"] == r["truth"] for r in records], dtype=bool)
    e_ok = np.array([r["exhaustive_pred"] == r["truth"] for r in records], dtype=bool)
    paired_errors = {
        "primary_only_wrong": int((~p_ok & e_ok).sum()),
        "exhaustive_only_wrong": int((p_ok & ~e_ok).sum()),
        "both_wrong": int((~p_ok & ~e_ok).sum()),
        "both_right": int((p_ok & e_ok).sum()),
    }

    # J51 missed conflicts split: silent direction vs abstain/tie, equal vs staggered.
    def conflict_breakdown(rows):
        conf_rows = [r for r in rows if r["truth"] == CLASS_TO_ID["conflict"]]
        silent_left = sum(1 for r in conf_rows if r["j51_pred"] == CLASS_TO_ID["left"])
        silent_right = sum(1 for r in conf_rows if r["j51_pred"] == CLASS_TO_ID["right"])
        abstain_unknown = sum(1 for r in conf_rows if r["j51_pred"] == CLASS_TO_ID["unknown"])
        abstain_tie = sum(1 for r in conf_rows if r["j51_pred"] == -1)
        return {
            "total": len(conf_rows),
            "silent_direction": silent_left + silent_right,
            "silent_left": silent_left,
            "silent_right": silent_right,
            "abstain_or_tie": abstain_unknown + abstain_tie,
            "abstain_unknown": abstain_unknown,
            "tie": abstain_tie,
        }

    eq_rows = [r for r in records if tuple(r["lengths"]) in EQUAL_LENGTH_PAIRS]
    st_rows = [r for r in records if tuple(r["lengths"]) in UNEQUAL_LENGTH_PAIRS]
    j51_conflicts = {
        "all": conflict_breakdown(records),
        "equal": conflict_breakdown(eq_rows),
        "staggered": conflict_breakdown(st_rows),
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
        "exhaustive_all_correct": overall["exhaustive"]["correct"] == n and n > 0,
        "primary_calls_le_95pct": (e_calls > 0) and (p_calls * 100 <= e_calls * 95),
        "no_per_query_call_increases": call_increases == 0,
        "zero_atomic_ties": edge_stats["ties"] == 0,
        "zero_primary_exhaustive_ties": (
            overall["primary"]["ties"] == 0 and overall["exhaustive"]["ties"] == 0
        ),
        "perfect_atomic_reads": bool(perfect_edges),
        "leakage_passed": bool(leakage_passed),
        "stable_6_of_6": bool(stable_ok),
    }
    gate["passed"] = all(gate.values())

    return {
        "n": n,
        "overall": overall,
        "by_pair": by_pair,
        "call_comparison": {
            "primary_calls": p_calls,
            "exhaustive_calls": e_calls,
            "j51_calls": overall["j51"]["calls"],
            "ratio": round(call_ratio, 6),
            "saved_calls": e_calls - p_calls,
            "saved_pct": round((1.0 - call_ratio) * 100.0, 2) if e_calls else 0.0,
            "per_query_increases": call_increases,
            "per_query_decreases": call_decreases,
            "per_query_equal": call_equal,
        },
        "paired_errors": paired_errors,
        "j51_conflicts": j51_conflicts,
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
    full_graph_lengths = [l1 + l2 for l1, l2 in LENGTH_PAIRS]
    full_length_in_train = sum(1 for L in full_graph_lengths if L in train_fact_lengths)

    # 3. Generate 720 shuffled two-route queries with J49 generator (offset 18000).
    queries = generate_queries(seed)
    integrity = check_queries_integrity(queries)

    # Offline store indexing: batch/cache J44 frozen atomic edge reads.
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

    # 4. Run all three arms on fresh private stores per question. No gold passed to policy.
    edge_correct = 0
    edge_total = 0
    edge_ties = 0
    records = []

    for q in queries:
        for cl, g_edge in zip(q["clauses"], q["gold_edges"]):
            edge_total += 1
            pred_edge = clause_to_edge[cl]
            if pred_edge is None:
                edge_ties += 1
            elif pred_edge == g_edge:
                edge_correct += 1

        x_name, y_name = j44.parse_surface_question(q["question"])
        store_p = j51.PrivateFactStore.from_clauses(q["clauses"], clause_to_edge)
        store_e = j51.PrivateFactStore.from_clauses(q["clauses"], clause_to_edge)
        store_j = j51.PrivateFactStore.from_clauses(q["clauses"], clause_to_edge)

        res_p = run_route_policy(store_p, x_name, y_name, stable_params, prune=True, step_cap=STEP_CAP)
        res_e = run_route_policy(store_e, x_name, y_name, stable_params, prune=False, step_cap=STEP_CAP)
        res_j = j51.run_frontier_policy(store_j, x_name, y_name, stable_params, prune=True, step_cap=STEP_CAP, record_trace=True)

        records.append({
            "query_id": int(q["query_id"]),
            "lengths": q["lengths"],
            "status_pair": q["status_pair"],
            "truth": int(q["truth"]),
            "primary_pred": res_p["pred"],
            "exhaustive_pred": res_e["pred"],
            "j51_pred": _j51_pred_to_j52(res_j["pred"]),
            "primary_ties": res_p["readout_ties"],
            "exhaustive_ties": res_e["readout_ties"],
            "j51_ties": res_j["readout_ties"],
            "primary_readouts": res_p["readouts"],
            "exhaustive_readouts": res_e["readouts"],
            "j51_readouts": sum(len(step["discovered"]) for step in res_j["trace"]),
            "primary_calls": res_p["calls"],
            "exhaustive_calls": res_e["calls"],
            "j51_calls": res_j["calls"],
            "primary_rows": res_p["rows"],
            "exhaustive_rows": res_e["rows"],
            "j51_rows": res_j["rows"],
            "primary_facts": res_p["distinct_facts"],
            "exhaustive_facts": res_e["distinct_facts"],
            "j51_facts": res_j["distinct_facts"],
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
        "rng_seed": seed + RNG_SEED_OFFSET,
        "elapsed_seconds": round(elapsed, 3),
        "n_params": n_params,
        "train_stable": stable_train,
        "leakage": leakage,
        "metrics": metrics,
        "records": records,
    }


def render_markdown(payload):
    lines = [
        "# J52: Route-Preserving Selective Lookups on Two-Route Graphs",
        "",
        "## Summary",
        "",
        f"- Overall gate (both seeds pass): **{'PASS' if payload['overall_passed'] else 'FAIL'}**",
        f"- Arm: `{payload['config']['arm']}`, reused J08 seeds=`{payload['config']['seeds']}`, length pairs=`{payload['config']['length_pairs']}`, rng offset=`+{payload['config']['rng_seed_offset']}` (720 queries/seed), step cap=`{payload['config']['step_cap']}`",
        "- Policy: explicit BFS simple-path search over a fresh private incident `lookup(name)` store per question/arm with per-question name caching and path-local learned J46 direction states (`tanh(h @ Wf)` or `Wr`). Collects all left/right votes arriving at Y (never expands Y); both=conflict, none=unknown.",
        "- Arms: `primary` drops non-target extensions predicted unknown or tie; `exhaustive` continues all non-target extensions; `j51` is unchanged J51 pruned first-hit (no conflict output).",
        "- Disclosures: fixed two-route topology, explicit search and vote aggregation (not trained retrieval or learned conflict logic), offline atomic indexing, reused seeds (3, 4), no runtime speedup or general reasoning claim.",
        "",
        "## Accuracy, Integrity & Gate",
        "",
        "| Seed | Stable | Atomic acc (ties) | Leakage | Primary (720) | Exhaustive (720) | J51 (720) | Ties (P/E/J) | Call ratio (P/E) | Inc | Gate |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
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
            f"| {ov['exhaustive']['correct']}/{ov['exhaustive']['total']} "
            f"| {ov['j51']['correct']}/{ov['j51']['total']} "
            f"| {ov['primary']['ties']}/{ov['exhaustive']['ties']}/{ov['j51']['ties']} "
            f"| {cc['ratio']:.4f} ({cc['primary_calls']}/{cc['exhaustive_calls']}) "
            f"| {cc['per_query_increases']} "
            f"| {'PASS' if m['gate']['passed'] else 'FAIL'} |"
        )

    lines.extend([
        "",
        "## J51 Missed Conflicts (Silent Direction vs Abstain/Tie)",
        "",
        "| Seed | Split | Total conflicts | Silent left | Silent right | Silent total | Abstain unknown | Tie | Abstain/tie total |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for s in payload["config"]["seeds"]:
        jc = payload["seeds"][str(s)]["metrics"]["j51_conflicts"]
        for split in ("all", "equal", "staggered"):
            d = jc[split]
            lines.append(
                f"| {s} | {split} | {d['total']} | {d['silent_left']} | {d['silent_right']} "
                f"| {d['silent_direction']} | {d['abstain_unknown']} | {d['tie']} | {d['abstain_or_tie']} |"
            )

    lines.extend([
        "",
        "## Resource Totals (720 queries/seed)",
        "",
        "| Seed | Arm | Calls (mean) | Rows (mean) | Readouts (mean) | Distinct facts | Saved vs Exhaustive |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ])
    for s in payload["config"]["seeds"]:
        sr = payload["seeds"][str(s)]
        m = sr["metrics"]
        cc = m["call_comparison"]
        for arm in ("primary", "exhaustive", "j51"):
            ov = m["overall"][arm]
            saved = f"{cc['saved_calls']} ({cc['saved_pct']:.2f}%)" if arm == "primary" else "-"
            lines.append(
                f"| {s} | {arm} "
                f"| {ov['calls']} ({ov['mean_calls']:.2f}) "
                f"| {ov['rows']} ({ov['mean_rows']:.2f}) "
                f"| {ov['readouts']} ({ov['mean_readouts']:.2f}) "
                f"| {ov['distinct_facts']} "
                f"| {saved} |"
            )

    lines.extend([
        "",
        "## Reproduce",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.route_reads --data-root .data --checkpoint-root .checkpoints",
        "OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_route_reads.py",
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
        "experiment": "J52-route-reads",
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
            "max_call_ratio": MAX_CALL_RATIO,
        },
        "n_params": n_params,
        "elapsed_seconds": round(time.perf_counter() - t_all, 3),
        "overall_passed": overall_passed,
        "seeds": seeds_out,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(render_markdown(payload), encoding="utf-8")
    print(f"J52 overall_passed={overall_passed} elapsed={payload['elapsed_seconds']}s -> {args.out_json}")


if __name__ == "__main__":
    main()

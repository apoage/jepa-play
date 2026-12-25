"""J53: contradictory evidence before the target (internal junction).

Tests whether tracking directional votes per discovered node during J52's selective
simple-path BFS flags an internal junction conflict (X-Z paths F/R or R/F) even when
one final edge Z-Y hides the conflict from endpoint-only (Y) votes.

Reuses experiments/{chain_reader,chain_messages,stable_messages,two_routes,simultaneous,
frontier_reads,route_reads}.py unchanged.
- Base: J49 two_routes.generate_queries(seed, length_pairs=((3,3),(3,4)), rng_seed_offset=19000)
  (360 base questions per seed).
- Paired extension: old target becomes internal junction Z; append one edge between Z and
  a fresh unused vocabulary name Y, once forward (Z->Y) and once reverse (Y->Z), giving
  720 queries per seed. Query asks X vs Y.
- Primary policy: same J52 selective simple-path BFS (step cap 9, per-question cache,
  never expand Y, prune=True), accumulating directional votes per discovered name from
  all path-local readouts. If ANY discovered name receives both L and R, flag conflict;
  otherwise return J52 endpoint output at Y.
- Control policy: unchanged J52 primary (endpoint-only votes at Y) on a separate fresh
  incident store per question.

Synthetic module test, not end-to-end JEPA. Fixed junction topology, explicit safety
rule and aggregation, offline atomic indexing, reused seeds (3, 4). No claim of general
inconsistency detection or runtime speedup.
"""
import argparse
import json
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import chain_messages as j45
from experiments import chain_reader as j44
from experiments import frontier_reads as j51
from experiments import route_reads as j52
from experiments import simultaneous as j50
from experiments import stable_messages as j46
from experiments import two_routes as j49
from jepa_play import core
from jepa_play.cards.ladder import OPPOSITE, WORDINGS_2, WORDINGS_3
from jepa_play.cards.shapes import OBJECTS

SEEDS = (3, 4)
ARM = j44.ARM
LENGTH_PAIRS = ((3, 3), (3, 4))
EQUAL_LENGTH_PAIRS = ((3, 3),)
UNEQUAL_LENGTH_PAIRS = ((3, 4),)
STATUS_PAIRS = j49.STATUS_PAIRS
EXAMPLES_PER_CELL = j49.EXAMPLES_PER_CELL
MAX_NODES = 8  # (3,4) base has 7 nodes + 1 fresh Y = 8
STEP_CAP = j52.STEP_CAP
BASE_RNG_OFFSET = 19000
EXT_RNG_OFFSET = 19500

CLASSES = j49.CLASSES
CLASS_TO_ID = j49.CLASS_TO_ID
SORTED_VOCAB = tuple(sorted(str(x) for x in OBJECTS))

RESULT_JSON = ROOT / "notes" / "results" / "junction.json"
RESULT_MD = ROOT / "notes" / "results" / "junction.md"


def pair_key(pair):
    return j49.pair_key(pair)


def junction_truth(s1, s2, tail_forward):
    """Explicit safety rule truth class ID from X-Z path statuses and Z-Y tail direction."""
    has_l = s1 == "F" or s2 == "F"
    has_r = s1 == "R" or s2 == "R"
    if has_l and has_r:
        return CLASS_TO_ID["conflict"]
    if has_l and tail_forward:
        return CLASS_TO_ID["left"]
    if has_r and not tail_forward:
        return CLASS_TO_ID["right"]
    return CLASS_TO_ID["unknown"]


def symbolic_junction_truth(edges, x_name, z_name, y_name):
    """Independent symbolic verification using directed reachability and cycle checks on gold."""
    xz = j44.reachable(edges, x_name, z_name)
    zx = j44.reachable(edges, z_name, x_name)
    zy = j44.reachable(edges, z_name, y_name)
    yz = j44.reachable(edges, y_name, z_name)
    if xz and zx:
        return CLASS_TO_ID["conflict"]
    if xz and zy:
        return CLASS_TO_ID["left"]
    if zx and yz:
        return CLASS_TO_ID["right"]
    return CLASS_TO_ID["unknown"]


def _has_directed_cycle(edges):
    adj = defaultdict(list)
    nodes = set()
    for u, v in edges:
        adj[u].append(v)
        nodes.add(u)
        nodes.add(v)
    state = {}  # 0=unvisited, 1=visiting, 2=done

    def dfs(u):
        state[u] = 1
        for v in adj[u]:
            st = state.get(v, 0)
            if st == 1:
                return True
            if st == 0 and dfs(v):
                return True
        state[u] = 2
        return False

    for n in nodes:
        if state.get(n, 0) == 0 and dfs(n):
            return True
    return False


def generate_queries(seed):
    """Generate 720 paired junction queries (360 base * 2 tail directions) for one seed."""
    base_queries = j49.generate_queries(
        seed,
        length_pairs=LENGTH_PAIRS,
        rng_seed_offset=BASE_RNG_OFFSET,
    )
    rng = np.random.default_rng(seed + EXT_RNG_OFFSET)
    _, _, ask_where = WORDINGS_3[0]
    queries = []

    for bq in base_queries:
        x_name, z_name = j44.parse_surface_question(bq["question"])
        used_names = set()
        for u, v in bq["gold_edges"]:
            used_names.add(u)
            used_names.add(v)
        used_names.add(x_name)
        used_names.add(z_name)

        unused_pool = [name for name in SORTED_VOCAB if name not in used_names]
        y_name = unused_pool[int(rng.integers(0, len(unused_pool)))]

        base_id = int(bq["query_id"])
        l1, l2 = bq["lengths"]
        s1, s2 = bq["status_pair"][0], bq["status_pair"][1]

        for tail_forward in (True, False):
            tail_edge = (z_name, y_name) if tail_forward else (y_name, z_name)
            flip = int(rng.integers(0, 2))
            if flip == 0:
                tail_clause = j44.format_clause(tail_edge[0], "left", tail_edge[1])
            else:
                tail_clause = j44.format_clause(tail_edge[1], OPPOSITE["left"], tail_edge[0])

            clauses = list(bq["clauses"]) + [tail_clause]
            gold_edges = list(bq["gold_edges"]) + [tail_edge]
            perm = rng.permutation(len(clauses))
            clauses = [clauses[i] for i in perm]
            gold_edges = [gold_edges[i] for i in perm]

            truth = junction_truth(s1, s2, tail_forward)
            sym_truth = symbolic_junction_truth(gold_edges, x_name, z_name, y_name)
            assert truth == sym_truth, f"Truth mismatch on base {base_id}: {truth} vs {sym_truth}"

            queries.append({
                "base_id": base_id,
                "lengths": [int(l1), int(l2)],
                "status_pair": bq["status_pair"],
                "tail_forward": bool(tail_forward),
                "truth": int(truth),
                "question": ask_where.format(x=x_name, y=y_name),
                "clauses": clauses,
                "gold_edges": gold_edges,
                "_gold_junction": z_name,
            })

    order = rng.permutation(len(queries))
    shuffled = []
    for qid, idx in enumerate(order):
        item = dict(queries[idx])
        item["query_id"] = qid
        shuffled.append(item)
    return shuffled


def check_queries_integrity(queries):
    """Verify distinct names, edge/node counts, Y degree 1, cycle consistency, and class balance."""
    distinct_names_ok = True
    clause_count_ok = True
    tail_degree_ok = True
    symbolic_ok = True
    cycle_check_ok = True
    counts = defaultdict(int)
    class_counts = defaultdict(int)
    base_pairs = defaultdict(list)

    for q in queries:
        l1, l2 = q["lengths"]
        expected_edges = l1 + l2 + 1
        expected_nodes = l1 + l2 + 1  # 2 (X,Z) + (l1-1) + (l2-1) + 1 (Y) = l1 + l2 + 1
        if len(q["clauses"]) != expected_edges or len(q["gold_edges"]) != expected_edges:
            clause_count_ok = False

        x_name, y_name = j44.parse_surface_question(q["question"])
        z_name = q["_gold_junction"]
        nodes = set()
        y_deg = 0
        for u, v in q["gold_edges"]:
            nodes.add(u)
            nodes.add(v)
            if u == y_name or v == y_name:
                y_deg += 1
        if len(nodes) != expected_nodes or len(nodes) > MAX_NODES:
            distinct_names_ok = False
        if x_name == y_name or x_name == z_name or y_name == z_name:
            distinct_names_ok = False
        if y_deg != 1:
            tail_degree_ok = False

        sym = symbolic_junction_truth(q["gold_edges"], x_name, z_name, y_name)
        if sym != q["truth"]:
            symbolic_ok = False

        has_cyc = _has_directed_cycle(q["gold_edges"])
        expect_cyc = q["truth"] == CLASS_TO_ID["conflict"]
        if has_cyc != expect_cyc:
            cycle_check_ok = False

        key = (pair_key(q["lengths"]), q["status_pair"], q["tail_forward"])
        counts[key] += 1
        class_counts[q["truth"]] += 1
        base_pairs[q["base_id"]].append(q["tail_forward"])

    balance_ok = (
        len(queries) == 720
        and len(base_pairs) == 360
        and all(sorted(v) == [False, True] for v in base_pairs.values())
        and all(
            counts[(pair_key(lp), f"{a}{b}", tf)] == EXAMPLES_PER_CELL
            for lp in LENGTH_PAIRS
            for a, b in STATUS_PAIRS
            for tf in (True, False)
        )
        and class_counts[CLASS_TO_ID["conflict"]] == 160
        and class_counts[CLASS_TO_ID["left"]] == 120
        and class_counts[CLASS_TO_ID["right"]] == 120
        and class_counts[CLASS_TO_ID["unknown"]] == 320
    )

    return {
        "n_queries": len(queries),
        "n_base_queries": len(base_pairs),
        "distinct_names_ok": distinct_names_ok,
        "clause_count_ok": clause_count_ok,
        "tail_degree_ok": tail_degree_ok,
        "symbolic_ok": symbolic_ok,
        "cycle_check_ok": cycle_check_ok,
        "balance_ok": balance_ok,
        "class_counts": {CLASSES[k]: int(class_counts[k]) for k in range(len(CLASSES))},
    }


def run_junction_policy(store, x_name, y_name, params, step_cap=STEP_CAP):
    """J52 selective simple-path BFS accumulating directional votes per discovered name.

    If ANY discovered name receives both L and R votes from path-local readouts,
    flag conflict (3). Otherwise return J52 endpoint output at Y.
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

    queue = deque([(x_name, 0, h0, frozenset([x_name]))])
    votes_by_name = defaultdict(set)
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
            h_next = j52._step_path_state_np(params, h_curr, forward)
            logits = j52._read_logits_np(params, h_next)
            p = int(j45.predict_from_logits(logits)[0])
            readouts += 1
            if p == -1:
                readout_ties += 1
            elif p == left_id:
                votes_by_name[nxt].add("L")
            elif p == right_id:
                votes_by_name[nxt].add("R")

            if nxt == y_name:
                paths_reached_y += 1
                # Never expand Y.
                continue

            if p not in (left_id, right_id):
                continue

            if depth + 1 < step_cap:
                queue.append((nxt, depth + 1, h_next, visited | {nxt}))

    conflict_nodes = sum(1 for v in votes_by_name.values() if "L" in v and "R" in v)
    endpoint_votes = votes_by_name.get(y_name, set())
    if conflict_nodes > 0:
        pred = CLASS_TO_ID["conflict"]
    else:
        pred = j50.votes_to_class(endpoint_votes)

    return {
        "pred": int(pred),
        "endpoint_votes": sorted(endpoint_votes),
        "conflict_nodes": int(conflict_nodes),
        "readouts": int(readouts),
        "readout_ties": int(readout_ties),
        "calls": int(store.calls),
        "rows": int(store.rows_returned),
        "distinct_facts": int(len(distinct_edges)),
        "paths_reached_y": int(paths_reached_y),
        "requested_names": list(store.requested_names),
    }


def compute_metrics(records, edge_stats, leakage_passed, stable_train):
    """Independently compute per-arm metrics, conflict breakdowns, and gate."""
    n = len(records)
    arms = ("primary", "control")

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

    def conflict_breakdown(rows):
        conf_rows = [r for r in rows if r["truth"] == CLASS_TO_ID["conflict"]]
        silent_left = sum(1 for r in conf_rows if r["control_pred"] == CLASS_TO_ID["left"])
        silent_right = sum(1 for r in conf_rows if r["control_pred"] == CLASS_TO_ID["right"])
        unknown = sum(1 for r in conf_rows if r["control_pred"] == CLASS_TO_ID["unknown"])
        flagged = sum(1 for r in conf_rows if r["control_pred"] == CLASS_TO_ID["conflict"])
        return {
            "total": len(conf_rows),
            "flagged_conflict": flagged,
            "silent_direction": silent_left + silent_right,
            "silent_left": silent_left,
            "silent_right": silent_right,
            "unknown": unknown,
        }

    eq_rows = [r for r in records if tuple(r["lengths"]) in EQUAL_LENGTH_PAIRS]
    st_rows = [r for r in records if tuple(r["lengths"]) in UNEQUAL_LENGTH_PAIRS]
    control_conflicts = {
        "all": conflict_breakdown(records),
        "equal": conflict_breakdown(eq_rows),
        "staggered": conflict_breakdown(st_rows),
    }

    false_flags = sum(
        1 for r in records
        if r["truth"] != CLASS_TO_ID["conflict"] and r["primary_pred"] == CLASS_TO_ID["conflict"]
    )
    call_increases = sum(1 for r in records if r["primary_calls"] > r["control_calls"])
    primary_conflict_ok = sum(
        1 for r in records
        if r["truth"] == CLASS_TO_ID["conflict"] and r["primary_pred"] == CLASS_TO_ID["conflict"]
    )
    perfect_edges = (
        edge_stats["total"] > 0
        and edge_stats["correct"] == edge_stats["total"]
        and edge_stats["ties"] == 0
    )
    stable_ok = stable_train["train_correct"] == 6 and stable_train["train_total"] == 6

    gate = {
        "primary_all_correct": overall["primary"]["correct"] == n and n == 720,
        "primary_conflicts_160": primary_conflict_ok == 160,
        "no_false_flags": false_flags == 0,
        "no_call_increases_vs_control": call_increases == 0,
        "perfect_atomic_reads": bool(perfect_edges),
        "zero_intermediate_final_ties": (
            overall["primary"]["ties"] == 0 and overall["control"]["ties"] == 0
        ),
        "leakage_passed": bool(leakage_passed),
        "stable_6_of_6": bool(stable_ok),
    }
    gate["passed"] = all(gate.values())

    return {
        "n": n,
        "overall": overall,
        "by_pair": by_pair,
        "control_conflicts": control_conflicts,
        "false_flags": false_flags,
        "call_comparison": {
            "primary_calls": overall["primary"]["calls"],
            "control_calls": overall["control"]["calls"],
            "per_query_increases": call_increases,
            "per_query_decreases": sum(1 for r in records if r["primary_calls"] < r["control_calls"]),
            "per_query_equal": sum(1 for r in records if r["primary_calls"] == r["control_calls"]),
        },
        "edges": edge_stats,
        "gate": gate,
    }


def evaluate_seed(seed, data_root, checkpoint_root):
    import equinox as eqx
    import jax

    t0 = time.perf_counter()

    # 1. Fit unchanged J46 stable message net once per seed.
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
    full_graph_lengths = [l1 + l2 + 1 for l1, l2 in LENGTH_PAIRS]
    full_length_in_train = sum(1 for L in full_graph_lengths if L in train_fact_lengths)

    # 3. Generate 720 paired junction queries.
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
            and integrity["tail_degree_ok"]
            and integrity["symbolic_ok"]
            and integrity["cycle_check_ok"]
            and integrity["balance_ok"]
        ),
    }

    # 4. Run primary and control on fresh private stores per question. No gold passed to policy.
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
        store_c = j51.PrivateFactStore.from_clauses(q["clauses"], clause_to_edge)

        res_p = run_junction_policy(store_p, x_name, y_name, stable_params, step_cap=STEP_CAP)
        res_c = j52.run_route_policy(store_c, x_name, y_name, stable_params, prune=True, step_cap=STEP_CAP)

        records.append({
            "query_id": int(q["query_id"]),
            "base_id": int(q["base_id"]),
            "lengths": q["lengths"],
            "status_pair": q["status_pair"],
            "tail_forward": bool(q["tail_forward"]),
            "truth": int(q["truth"]),
            "primary_pred": res_p["pred"],
            "control_pred": res_c["pred"],
            "primary_ties": res_p["readout_ties"],
            "control_ties": res_c["readout_ties"],
            "primary_readouts": res_p["readouts"],
            "control_readouts": res_c["readouts"],
            "primary_calls": res_p["calls"],
            "control_calls": res_c["calls"],
            "primary_rows": res_p["rows"],
            "control_rows": res_c["rows"],
            "primary_facts": res_p["distinct_facts"],
            "control_facts": res_c["distinct_facts"],
            "primary_conflict_nodes": res_p["conflict_nodes"],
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
        "base_rng_seed": seed + BASE_RNG_OFFSET,
        "ext_rng_seed": seed + EXT_RNG_OFFSET,
        "elapsed_seconds": round(elapsed, 3),
        "n_params": n_params,
        "train_stable": stable_train,
        "leakage": leakage,
        "metrics": metrics,
        "records": records,
    }


def render_markdown(payload):
    lines = [
        "# J53: Contradictory Evidence Before the Target (Internal Junction)",
        "",
        "## Summary",
        "",
        f"- Overall gate (both seeds pass): **{'PASS' if payload['overall_passed'] else 'FAIL'}**",
        f"- Arm: `{payload['config']['arm']}`, reused J08 seeds=`{payload['config']['seeds']}`, base length pairs=`{payload['config']['length_pairs']}`, base rng offset=`+{payload['config']['base_rng_offset']}`, ext rng offset=`+{payload['config']['ext_rng_offset']}` (720 paired queries/seed), step cap=`{payload['config']['step_cap']}`",
        "- Topology: old target becomes internal junction Z; one edge between Z and fresh unused name Y is appended once forward and once reverse per base question. Query asks X vs Y.",
        "- Primary: J52 selective simple-path BFS accumulating directional votes per discovered name; flags conflict if ANY discovered name receives both L and R, else J52 endpoint output at Y.",
        "- Control: unchanged J52 primary (endpoint-only votes at Y) on a separate fresh incident store per question.",
        "- Scope: narrow claim limited to this fixed junction topology and explicit safety rule. Not general inconsistency detection, not end-to-end JEPA, no runtime speedup claim.",
        "",
        "## Accuracy, Integrity & Gate",
        "",
        "| Seed | Stable | Atomic acc (ties) | Leakage | Primary (720) | Control (720) | Conflicts P/C (160) | False flags | Ties (P/C) | Call inc | Gate |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in payload["config"]["seeds"]:
        sr = payload["seeds"][str(s)]
        m = sr["metrics"]
        ts = sr["train_stable"]
        es = m["edges"]
        ov = m["overall"]
        cc = m["call_comparison"]
        p_conf = ov["primary"]["per_class"]["conflict"]["correct"]
        c_conf = ov["control"]["per_class"]["conflict"]["correct"]
        lines.append(
            f"| {s} | {ts['train_correct']}/{ts['train_total']} "
            f"| {es['correct']}/{es['total']} ({es['ties']}) "
            f"| {sr['leakage']['passed']} "
            f"| {ov['primary']['correct']}/{ov['primary']['total']} "
            f"| {ov['control']['correct']}/{ov['control']['total']} "
            f"| {p_conf}/{c_conf} "
            f"| {m['false_flags']} "
            f"| {ov['primary']['ties']}/{ov['control']['ties']} "
            f"| {cc['per_query_increases']} "
            f"| {'PASS' if m['gate']['passed'] else 'FAIL'} |"
        )

    lines.extend([
        "",
        "## Control on Corrupt (Conflict) Queries",
        "",
        "| Seed | Split | Total | Flagged conflict | Silent left | Silent right | Silent total | Unknown |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for s in payload["config"]["seeds"]:
        cc = payload["seeds"][str(s)]["metrics"]["control_conflicts"]
        for split in ("all", "equal", "staggered"):
            d = cc[split]
            lines.append(
                f"| {s} | {split} | {d['total']} | {d['flagged_conflict']} "
                f"| {d['silent_left']} | {d['silent_right']} | {d['silent_direction']} | {d['unknown']} |"
            )

    lines.extend([
        "",
        "## Clean Queries by Class (Primary / Control)",
        "",
        "| Seed | Class | Primary | Control |",
        "| --- | --- | --- | --- |",
    ])
    for s in payload["config"]["seeds"]:
        ov = payload["seeds"][str(s)]["metrics"]["overall"]
        for cname in ("left", "right", "unknown"):
            pc = ov["primary"]["per_class"][cname]
            cc = ov["control"]["per_class"][cname]
            lines.append(
                f"| {s} | {cname} | {pc['correct']}/{pc['total']} | {cc['correct']}/{cc['total']} |"
            )

    lines.extend([
        "",
        "## Equal vs Staggered & Resource Totals",
        "",
        "| Seed | Pair | Arm | Correct/Total | Calls (mean) | Readouts (mean) |",
        "| --- | --- | --- | --- | --- | --- |",
    ])
    for s in payload["config"]["seeds"]:
        bp = payload["seeds"][str(s)]["metrics"]["by_pair"]
        for pair in LENGTH_PAIRS:
            pk = pair_key(pair)
            for arm in ("primary", "control"):
                d = bp[pk][arm]
                lines.append(
                    f"| {s} | ({pk}) | {arm} | {d['correct']}/{d['total']} "
                    f"| {d['calls']} ({d['mean_calls']:.2f}) | {d['readouts']} ({d['mean_readouts']:.2f}) |"
                )

    lines.extend([
        "",
        "## Reproduce",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.junction --data-root .data --checkpoint-root .checkpoints",
        "OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_junction.py",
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
        "experiment": "J53-junction",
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
            "base_rng_offset": BASE_RNG_OFFSET,
            "ext_rng_offset": EXT_RNG_OFFSET,
            "classes": list(CLASSES),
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
    print(f"J53 overall_passed={overall_passed} elapsed={payload['elapsed_seconds']}s -> {args.out_json}")


if __name__ == "__main__":
    main()

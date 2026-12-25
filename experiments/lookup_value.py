"""J54: learn whether to continue retrieval from short chain outcomes.

Replaces the explicit direction-based pruning decision in J53 with a learned
lookup-value predictor trained only on 6 short F/R prefixes (length 1 and 2)
with synthetic oracle outcome supervision and continuation cost 0.25.

Compares four arms on J53 paired junction queries (generate_queries(seed + 1000),
720 per seed) using fresh private incident stores per question and arm:
- learned: continue non-target extension iff value(h_next) > 0
- negated: negative control trained on negated targets; continue iff neg_value(h_next) > 0
- hand: unchanged J53 run_junction_policy (explicit direction-based pruning)
- exhaustive: matched J53 BFS continuing all non-target extensions

Limitations: synthetic oracle outcome supervision, reused seeds (3, 4), fixed
junction topology, search/cache/voting still hand-written, offline atomic indexing.
No claim of runtime speedup or general reasoning.
"""
import argparse
import json
import math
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
from experiments import junction as j53
from experiments import route_reads as j52
from experiments import simultaneous as j50
from experiments import stable_messages as j46
from jepa_play import core
from jepa_play.cards.ladder import WORDINGS_2

SEEDS = (3, 4)
ARM = j44.ARM
QUERY_SEED_OFFSET = 1000
STEP_CAP = j53.STEP_CAP
CONTINUATION_COST = 0.25
RIDGE_PENALTY = 0.01

TRAIN_PREFIXES = (
    ("F",),
    ("R",),
    ("F", "F"),
    ("F", "R"),
    ("R", "F"),
    ("R", "R"),
)

ARMS = ("learned", "negated", "hand", "exhaustive")
CLASSES = j53.CLASSES
CLASS_TO_ID = j53.CLASS_TO_ID

MAX_CALL_RATIO_EXHAUSTIVE = 0.95
MAX_CALL_RATIO_HAND = 1.05
MIN_CORRECT_ADVANTAGE_VS_NEGATED = 100

RESULT_JSON = ROOT / "notes" / "results" / "lookup-value.json"
RESULT_MD = ROOT / "notes" / "results" / "lookup-value.md"


def chain_relation_via_reachability(pattern):
    """Determine chain relation ('left', 'right', or 'unknown') via directed reachability."""
    edges = []
    for i, step in enumerate(pattern):
        if step == "F":
            edges.append((f"n{i}", f"n{i + 1}"))
        elif step == "R":
            edges.append((f"n{i + 1}", f"n{i}"))
        else:
            raise ValueError(f"Unknown step token: {step}")
    start = "n0"
    end = f"n{len(pattern)}"
    fwd = j44.reachable(edges, start, end)
    rev = j44.reachable(edges, end, start)
    if fwd and not rev:
        return "left"
    if rev and not fwd:
        return "right"
    if not fwd and not rev:
        return "unknown"
    raise ValueError(f"Unexpected cycle in chain pattern: {pattern}")


def compute_prefix_target(prefix, cost=CONTINUATION_COST):
    """Compute target = mean over F,R continuations of (oracle_acc - stop_acc - cost).

    Stopping always predicts 'unknown'. Continuing uses an ideal oracle returning the
    true directed-reachability relation of the extended chain.
    """
    values = []
    for cont in ("F", "R"):
        rel = chain_relation_via_reachability(tuple(prefix) + (cont,))
        stop_acc = 1.0 if rel == "unknown" else 0.0
        oracle_acc = 1.0
        values.append((oracle_acc - stop_acc) - cost)
    return float(np.mean(values))


def build_training_data(stable_params, cost=CONTINUATION_COST):
    """Build design matrix X=[h, 1] and scalar targets for the 6 short F/R prefixes."""
    h_rows = []
    targets = []
    for prefix in TRAIN_PREFIXES:
        h = np.zeros((j45.CHANNELS,), dtype=np.float32)
        h[0] = 1.0
        for step in prefix:
            h = j52._step_path_state_np(stable_params, h, forward=(step == "F"))
        h_rows.append(h)
        targets.append(compute_prefix_target(prefix, cost=cost))

    H = np.stack(h_rows, axis=0).astype(np.float32)
    ones = np.ones((H.shape[0], 1), dtype=np.float32)
    X = np.concatenate([H, ones], axis=1).astype(np.float32)
    y = np.asarray(targets, dtype=np.float32)
    return X, y


def fit_ridge_dual_jax(X_np, y_np, penalty=RIDGE_PENALTY):
    """Closed-form float32 ridge on X=[h, 1] with penalty including bias via dual 6x6 solve."""
    import jax.numpy as jnp

    X = jnp.asarray(X_np, dtype=jnp.float32)
    y = jnp.asarray(y_np, dtype=jnp.float32)
    n = X.shape[0]
    gram = X @ X.T + jnp.float32(penalty) * jnp.eye(n, dtype=jnp.float32)
    alpha = jnp.linalg.solve(gram, y)
    w = X.T @ alpha
    return np.asarray(w, dtype=np.float32)


def predict_value(w, h_np):
    """Predict lookup value from path state h alone: w . [h, 1]."""
    x = np.concatenate([np.asarray(h_np, dtype=np.float32), np.array([1.0], dtype=np.float32)])
    return float(np.dot(w, x))


def run_value_junction_policy(
    store,
    x_name,
    y_name,
    params,
    continue_fn=None,
    exhaustive=False,
    step_cap=STEP_CAP,
):
    """J53 BFS and per-node vote tracking with pluggable continuation predicate.

    `continue_fn(h_next)` receives ONLY the path-local state vector h_next and returns
    a float lookup value; continuation happens iff value > 0.
    If `exhaustive` is True, all non-target extensions continue unconditionally.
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
    non_finite_values = 0

    # Compare continuation decision against the J53 hand rule at encountered prefixes.
    vs_hand = {
        "both_continue": 0,
        "both_stop": 0,
        "policy_only_continue": 0,
        "hand_only_continue": 0,
    }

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

            hand_cont = p in (left_id, right_id)
            if exhaustive:
                do_cont = True
            else:
                val = float(continue_fn(h_next))
                if not math.isfinite(val):
                    non_finite_values += 1
                    do_cont = False
                else:
                    do_cont = val > 0.0

            if do_cont and hand_cont:
                vs_hand["both_continue"] += 1
            elif not do_cont and not hand_cont:
                vs_hand["both_stop"] += 1
            elif do_cont and not hand_cont:
                vs_hand["policy_only_continue"] += 1
            else:
                vs_hand["hand_only_continue"] += 1

            if not do_cont:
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
        "non_finite_values": int(non_finite_values),
        "vs_hand": vs_hand,
    }


def compute_metrics(
    records,
    edge_stats,
    leakage_passed,
    stable_train,
    train_finite_ok,
    vs_hand_totals,
):
    """Independently compute per-arm metrics, breakdowns, and gate from compact records."""
    n = len(records)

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
        clean_mask = truth != CLASS_TO_ID["conflict"]
        conf_mask = truth == CLASS_TO_ID["conflict"]
        conf_preds = pred[conf_mask]
        silent_left = int((conf_preds == CLASS_TO_ID["left"]).sum())
        silent_right = int((conf_preds == CLASS_TO_ID["right"]).sum())
        abstain_unknown = int((conf_preds == CLASS_TO_ID["unknown"]).sum())
        return {
            "correct": int(ok.sum()),
            "total": len(rows),
            "acc": float(ok.mean()) if rows else 0.0,
            "clean_errors": int((~ok[clean_mask]).sum()),
            "conflict_errors": int((~ok[conf_mask]).sum()),
            "conflict_silent_direction": silent_left + silent_right,
            "conflict_silent_left": silent_left,
            "conflict_silent_right": silent_right,
            "conflict_abstain_unknown": abstain_unknown,
            "ties": int(sum(r[f"{arm}_ties"] for r in rows)),
            "readouts": int(sum(r[f"{arm}_readouts"] for r in rows)),
            "calls": int(sum(r[f"{arm}_calls"] for r in rows)),
            "rows": int(sum(r[f"{arm}_rows"] for r in rows)),
            "non_finite_values": int(sum(r.get(f"{arm}_non_finite", 0) for r in rows)),
            "per_class": per_class,
        }

    overall = {arm: arm_stats(records, arm) for arm in ARMS}
    l_calls = overall["learned"]["calls"]
    e_calls = overall["exhaustive"]["calls"]
    h_calls = overall["hand"]["calls"]
    l_correct = overall["learned"]["correct"]
    n_correct = overall["negated"]["correct"]

    perfect_edges = (
        edge_stats["total"] > 0
        and edge_stats["correct"] == edge_stats["total"]
        and edge_stats["ties"] == 0
    )
    stable_ok = stable_train["train_correct"] == 6 and stable_train["train_total"] == 6
    all_ties_zero = all(overall[arm]["ties"] == 0 for arm in ARMS)
    all_values_finite = bool(train_finite_ok) and all(
        overall[arm]["non_finite_values"] == 0 for arm in ARMS
    )

    gate = {
        "learned_all_correct": overall["learned"]["correct"] == 720 and n == 720,
        "hand_all_correct": overall["hand"]["correct"] == 720 and n == 720,
        "exhaustive_all_correct": overall["exhaustive"]["correct"] == 720 and n == 720,
        "learned_conflicts_160": overall["learned"]["per_class"]["conflict"]["correct"] == 160,
        "hand_conflicts_160": overall["hand"]["per_class"]["conflict"]["correct"] == 160,
        "exhaustive_conflicts_160": overall["exhaustive"]["per_class"]["conflict"]["correct"] == 160,
        "learned_calls_le_95pct_exhaustive": e_calls > 0 and l_calls * 100 <= e_calls * 95,
        "learned_calls_le_105pct_hand": h_calls > 0 and l_calls * 100 <= h_calls * 105,
        "learned_beats_negated_by_100": (l_correct - n_correct) >= MIN_CORRECT_ADVANTAGE_VS_NEGATED,
        "perfect_atomic_reads": bool(perfect_edges),
        "stable_6_of_6": bool(stable_ok),
        "leakage_passed": bool(leakage_passed),
        "zero_readout_ties": bool(all_ties_zero),
        "all_values_finite": bool(all_values_finite),
    }
    gate["passed"] = all(gate.values())

    return {
        "n": n,
        "overall": overall,
        "call_comparison": {
            "learned_calls": l_calls,
            "negated_calls": overall["negated"]["calls"],
            "hand_calls": h_calls,
            "exhaustive_calls": e_calls,
            "ratio_vs_exhaustive": round(l_calls / e_calls, 6) if e_calls else 0.0,
            "ratio_vs_hand": round(l_calls / h_calls, 6) if h_calls else 0.0,
            "learned_minus_negated_correct": l_correct - n_correct,
        },
        "vs_hand_decisions": vs_hand_totals,
        "edges": edge_stats,
        "gate": gate,
    }


def evaluate_seed(seed, data_root, checkpoint_root):
    import equinox as eqx
    import jax

    t0 = time.perf_counter()

    # 1. Fit unchanged J46 stable message net once per seed.
    stable_params, stable_train = j46.train_stable_message_net(seed)

    # 2. Fit learned and negated lookup-value predictors via JAX float32 dual ridge (6x6).
    X_train, y_train = build_training_data(stable_params, cost=CONTINUATION_COST)
    w_learned = fit_ridge_dual_jax(X_train, y_train, penalty=RIDGE_PENALTY)
    w_negated = fit_ridge_dual_jax(X_train, -y_train, penalty=RIDGE_PENALTY)

    pred_learned = [predict_value(w_learned, X_train[i, :-1]) for i in range(len(TRAIN_PREFIXES))]
    pred_negated = [predict_value(w_negated, X_train[i, :-1]) for i in range(len(TRAIN_PREFIXES))]
    train_finite_ok = (
        all(math.isfinite(float(v)) for v in y_train)
        and all(math.isfinite(v) for v in pred_learned)
        and all(math.isfinite(v) for v in pred_negated)
    )
    train_summary = {
        "prefixes": ["".join(p) for p in TRAIN_PREFIXES],
        "targets_learned": [round(float(v), 6) for v in y_train],
        "targets_negated": [round(float(-v), 6) for v in y_train],
        "preds_learned": [round(float(v), 6) for v in pred_learned],
        "preds_negated": [round(float(v), 6) for v in pred_negated],
        "finite_ok": bool(train_finite_ok),
    }

    # 3. Load frozen J08 InfoNCE checkpoint and data (seeds 3, 4).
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
    full_graph_lengths = [l1 + l2 + 1 for l1, l2 in j53.LENGTH_PAIRS]
    full_length_in_train = sum(1 for L in full_graph_lengths if L in train_fact_lengths)

    # 4. Generate 720 paired junction queries via J53 generate_queries(seed + 1000).
    queries = j53.generate_queries(seed + QUERY_SEED_OFFSET)
    integrity = j53.check_queries_integrity(queries)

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

    # 5. Evaluate all four arms on fresh private stores per question.
    edge_correct = 0
    edge_total = 0
    edge_ties = 0
    records = []
    vs_hand_totals = {
        arm: {
            "both_continue": 0,
            "both_stop": 0,
            "policy_only_continue": 0,
            "hand_only_continue": 0,
        }
        for arm in ("learned", "negated", "exhaustive")
    }

    for q in queries:
        for cl, g_edge in zip(q["clauses"], q["gold_edges"]):
            edge_total += 1
            pred_edge = clause_to_edge[cl]
            if pred_edge is None:
                edge_ties += 1
            elif pred_edge == g_edge:
                edge_correct += 1

        x_name, y_name = j44.parse_surface_question(q["question"])
        stores = {
            arm: j51.PrivateFactStore.from_clauses(q["clauses"], clause_to_edge)
            for arm in ARMS
        }

        res_l = run_value_junction_policy(
            stores["learned"], x_name, y_name, stable_params,
            continue_fn=lambda h: predict_value(w_learned, h),
            step_cap=STEP_CAP,
        )
        res_n = run_value_junction_policy(
            stores["negated"], x_name, y_name, stable_params,
            continue_fn=lambda h: predict_value(w_negated, h),
            step_cap=STEP_CAP,
        )
        res_h = j53.run_junction_policy(
            stores["hand"], x_name, y_name, stable_params, step_cap=STEP_CAP,
        )
        res_e = run_value_junction_policy(
            stores["exhaustive"], x_name, y_name, stable_params,
            exhaustive=True, step_cap=STEP_CAP,
        )

        for arm, res in (("learned", res_l), ("negated", res_n), ("exhaustive", res_e)):
            for k, v in res["vs_hand"].items():
                vs_hand_totals[arm][k] += v

        records.append({
            "query_id": int(q["query_id"]),
            "base_id": int(q["base_id"]),
            "lengths": q["lengths"],
            "status_pair": q["status_pair"],
            "tail_forward": bool(q["tail_forward"]),
            "truth": int(q["truth"]),
            "learned_pred": res_l["pred"],
            "negated_pred": res_n["pred"],
            "hand_pred": res_h["pred"],
            "exhaustive_pred": res_e["pred"],
            "learned_calls": res_l["calls"],
            "negated_calls": res_n["calls"],
            "hand_calls": res_h["calls"],
            "exhaustive_calls": res_e["calls"],
            "learned_rows": res_l["rows"],
            "negated_rows": res_n["rows"],
            "hand_rows": res_h["rows"],
            "exhaustive_rows": res_e["rows"],
            "learned_readouts": res_l["readouts"],
            "negated_readouts": res_n["readouts"],
            "hand_readouts": res_h["readouts"],
            "exhaustive_readouts": res_e["readouts"],
            "learned_ties": res_l["readout_ties"],
            "negated_ties": res_n["readout_ties"],
            "hand_ties": res_h["readout_ties"],
            "exhaustive_ties": res_e["readout_ties"],
            "learned_non_finite": res_l["non_finite_values"],
            "negated_non_finite": res_n["non_finite_values"],
            "hand_non_finite": 0,
            "exhaustive_non_finite": res_e["non_finite_values"],
        })

    edge_stats = {
        "correct": edge_correct,
        "total": edge_total,
        "acc": float(edge_correct / edge_total) if edge_total else 0.0,
        "ties": edge_ties,
    }
    metrics = compute_metrics(
        records, edge_stats, leakage["passed"], stable_train, train_finite_ok, vs_hand_totals
    )
    elapsed = time.perf_counter() - t0
    return {
        "seed": seed,
        "query_seed": seed + QUERY_SEED_OFFSET,
        "elapsed_seconds": round(elapsed, 3),
        "train_stable": stable_train,
        "train_value": train_summary,
        "leakage": leakage,
        "metrics": metrics,
        "records": records,
    }


def render_markdown(payload):
    lines = [
        "# J54: Learned Lookup Value from Short Chain Outcomes",
        "",
        "## Summary",
        "",
        f"- Overall gate (both seeds pass): **{'PASS' if payload['overall_passed'] else 'FAIL'}**",
        f"- Arm: `{payload['config']['arm']}`, reused J08 seeds=`{payload['config']['seeds']}`, query seed offset=`+{payload['config']['query_seed_offset']}` (720 paired J53 queries/seed), step cap=`{payload['config']['step_cap']}`",
        f"- Value fit: JAX float32 dual ridge (6x6) on `[h, 1]` with penalty=`{payload['config']['ridge_penalty']}` (including bias), cost=`{payload['config']['continuation_cost']}`, 6 short F/R prefixes (length 1 and 2). No weights saved.",
        "- Limitations: synthetic oracle outcome supervision, reused seeds (3, 4), fixed junction topology, search/cache/voting still hand-written, offline atomic indexing. No runtime speedup claim.",
        "",
        "## Gate & Accuracy",
        "",
        "| Seed | Stable | Atomic (ties) | Leakage | Learned | Negated | Hand | Exhaustive | L/E calls | L/H calls | L-N | Gate |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in payload["config"]["seeds"]:
        sr = payload["seeds"][str(s)]
        m = sr["metrics"]
        ov = m["overall"]
        cc = m["call_comparison"]
        es = m["edges"]
        ts = sr["train_stable"]
        lines.append(
            f"| {s} | {ts['train_correct']}/{ts['train_total']} "
            f"| {es['correct']}/{es['total']} ({es['ties']}) "
            f"| {sr['leakage']['passed']} "
            f"| {ov['learned']['correct']}/720 "
            f"| {ov['negated']['correct']}/720 "
            f"| {ov['hand']['correct']}/720 "
            f"| {ov['exhaustive']['correct']}/720 "
            f"| {cc['ratio_vs_exhaustive']:.4f} "
            f"| {cc['ratio_vs_hand']:.4f} "
            f"| {cc['learned_minus_negated_correct']} "
            f"| {'PASS' if m['gate']['passed'] else 'FAIL'} |"
        )

    lines.extend([
        "",
        "## Per-Arm Resources & Error Breakdown",
        "",
        "| Seed | Arm | Calls | Readouts | Rows | Clean err | Conflict err | Silent dir | Abstain (unk) | Ties |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for s in payload["config"]["seeds"]:
        ov = payload["seeds"][str(s)]["metrics"]["overall"]
        for arm in ARMS:
            d = ov[arm]
            lines.append(
                f"| {s} | {arm} | {d['calls']} | {d['readouts']} | {d['rows']} "
                f"| {d['clean_errors']} | {d['conflict_errors']} "
                f"| {d['conflict_silent_direction']} | {d['conflict_abstain_unknown']} | {d['ties']} |"
            )

    lines.extend([
        "",
        "## Training Targets & Predictions (No Weights Saved)",
        "",
        "| Seed | Prefix | Target | Learned pred | Negated pred |",
        "| --- | --- | --- | --- | --- |",
    ])
    for s in payload["config"]["seeds"]:
        tv = payload["seeds"][str(s)]["train_value"]
        for p, t, pl, pn in zip(tv["prefixes"], tv["targets_learned"], tv["preds_learned"], tv["preds_negated"]):
            lines.append(f"| {s} | `{p}` | {t:.4f} | {pl:.4f} | {pn:.4f} |")

    lines.extend([
        "",
        "## Decisions vs Hand at Encountered Non-Target Prefixes",
        "",
        "| Seed | Arm | Both continue | Both stop | Policy only | Hand only |",
        "| --- | --- | --- | --- | --- | --- |",
    ])
    for s in payload["config"]["seeds"]:
        vh = payload["seeds"][str(s)]["metrics"]["vs_hand_decisions"]
        for arm in ("learned", "negated", "exhaustive"):
            d = vh[arm]
            lines.append(
                f"| {s} | {arm} | {d['both_continue']} | {d['both_stop']} "
                f"| {d['policy_only_continue']} | {d['hand_only_continue']} |"
            )

    lines.extend([
        "",
        "## Reproduce",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.lookup_value --data-root .data --checkpoint-root .checkpoints",
        "OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_lookup_value.py",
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
    for seed in SEEDS:
        sr = evaluate_seed(seed, args.data_root, args.checkpoint_root)
        seeds_out[str(seed)] = sr
        if not sr["metrics"]["gate"]["passed"]:
            overall_passed = False

    payload = {
        "experiment": "J54-lookup-value",
        "config": {
            "arm": ARM,
            "seeds": list(SEEDS),
            "query_seed_offset": QUERY_SEED_OFFSET,
            "step_cap": STEP_CAP,
            "continuation_cost": CONTINUATION_COST,
            "ridge_penalty": RIDGE_PENALTY,
            "train_prefixes": ["".join(p) for p in TRAIN_PREFIXES],
            "classes": list(CLASSES),
            "arms": list(ARMS),
            "max_call_ratio_exhaustive": MAX_CALL_RATIO_EXHAUSTIVE,
            "max_call_ratio_hand": MAX_CALL_RATIO_HAND,
            "min_correct_advantage_vs_negated": MIN_CORRECT_ADVANTAGE_VS_NEGATED,
        },
        "elapsed_seconds": round(time.perf_counter() - t_all, 3),
        "overall_passed": overall_passed,
        "seeds": seeds_out,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(render_markdown(payload), encoding="utf-8")
    print(f"J54 overall_passed={overall_passed} elapsed={payload['elapsed_seconds']}s -> {args.out_json}")


if __name__ == "__main__":
    main()

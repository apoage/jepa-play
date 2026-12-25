"""J55: goal-specific lookup-value heads for directed proof search.

Tests whether a goal-specific outcome predictor (trained only on J54's 6 short
F/R prefixes with binary directed-proof indicator minus 0.25) uses fewer store
calls than J54's generic lookup-value head while still finding every requested
proof on J48 variable-length trees (all 720 queries/seed including disconnected).

Each question is paired with BOTH goals ('left' and 'right') = 1440 trials/seed.
Binary task: SUPPORT (1) iff directed proof of requested direction, else UNPROVEN (0).
Three arms using unchanged J54 run_value_junction_policy and fresh private stores:
- matching: value head matching the supplied goal for continuation
- swapped: value head for the opposite direction for continuation
- generic: original J54 generic learned head (reuses identical trace across paired goals,
  counting calls for both)

Same answer decoder for all arms: SUPPORT iff J54 prediction equals requested direction.
Limitations: fixed tree topology, external goal selector, synthetic oracle outcome
supervision, reused J08 seeds (3, 4), explicit BFS/cache/vote search, offline atomic
indexing. Single-sided search is unsafe on conflicts; no general retrieval or speedup claim.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import chain_reader as j44
from experiments import first_arrival as j48
from experiments import frontier_reads as j51
from experiments import lookup_value as j54
from experiments import route_reads as j52
from experiments import stable_messages as j46
from experiments import chain_messages as j45
from jepa_play import core
from jepa_play.cards.ladder import WORDINGS_2

SEEDS = (3, 4)
ARM = j44.ARM
QUERY_SEED_OFFSET = 5000
STEP_CAP = j48.STEP_CAP
CONTINUATION_COST = j54.CONTINUATION_COST
RIDGE_PENALTY = j54.RIDGE_PENALTY
TRAIN_PREFIXES = j54.TRAIN_PREFIXES

GOALS = ("left", "right")
ARMS = ("matching", "swapped", "generic")

MAX_CALL_RATIO_GENERIC = 0.75
MIN_SUPPORT_ADVANTAGE_VS_SWAPPED = 200
MIN_MATCHING_PAIRED_DIFF = 600
EXPECTED_TRIALS_PER_SEED = 1440
EXPECTED_SUPPORTS_PER_SEED = 240
EXPECTED_QUESTIONS_PER_SEED = 720

RESULT_JSON = ROOT / "notes" / "results" / "goal-reads.json"
RESULT_MD = ROOT / "notes" / "results" / "goal-reads.md"


def compute_goal_prefix_target(prefix, goal, cost=CONTINUATION_COST):
    """Mean over F/R single-edge continuations of 1[chain proves goal] - cost."""
    if goal not in GOALS:
        raise ValueError(f"Unknown goal: {goal}")
    values = []
    for cont in ("F", "R"):
        rel = j54.chain_relation_via_reachability(tuple(prefix) + (cont,))
        indicator = 1.0 if rel == goal else 0.0
        values.append(indicator - cost)
    return float(np.mean(values))


def build_goal_training_data(stable_params, goal, cost=CONTINUATION_COST):
    """Build X=[h, 1] and binary-proof targets for the 6 short F/R prefixes."""
    h_rows = []
    targets = []
    for prefix in TRAIN_PREFIXES:
        h = np.zeros((j45.CHANNELS,), dtype=np.float32)
        h[0] = 1.0
        for step in prefix:
            h = j52._step_path_state_np(stable_params, h, forward=(step == "F"))
        h_rows.append(h)
        targets.append(compute_goal_prefix_target(prefix, goal, cost=cost))

    H = np.stack(h_rows, axis=0).astype(np.float32)
    ones = np.ones((H.shape[0], 1), dtype=np.float32)
    X = np.concatenate([H, ones], axis=1).astype(np.float32)
    y = np.asarray(targets, dtype=np.float32)
    return X, y


def decode_support(j54_pred, goal):
    """Binary decoder: SUPPORT (1) iff J54 prediction equals requested direction."""
    return 1 if int(j54_pred) == j54.CLASS_TO_ID[goal] else 0


def request_set_mask(requested_names, sorted_names):
    """Encode set of queried names as an integer bitmask over sorted_names."""
    name_to_bit = {name: i for i, name in enumerate(sorted_names)}
    mask = 0
    for name in set(requested_names):
        if name in name_to_bit:
            mask |= 1 << name_to_bit[name]
    return int(mask)


def compute_metrics(records, edge_stats, leakage_passed, stable_train, train_finite_ok):
    """Independently compute per-arm metrics, breakdowns, paired set changes, and gate."""
    n_trials = len(records)

    def arm_stats(rows, arm):
        truth = np.array([r["truth_support"] for r in rows], dtype=np.int32)
        pred = np.array([r[f"{arm}_support"] for r in rows], dtype=np.int32)
        ok = pred == truth
        sup_mask = truth == 1
        unp_mask = truth == 0
        tp = int((pred[sup_mask] == 1).sum())
        fn = int((pred[sup_mask] == 0).sum())
        fp = int((pred[unp_mask] == 1).sum())
        tn = int((pred[unp_mask] == 0).sum())
        return {
            "correct": int(ok.sum()),
            "total": len(rows),
            "acc": float(ok.mean()) if rows else 0.0,
            "support_total": int(sup_mask.sum()),
            "support_tp": tp,
            "support_fn": fn,
            "support_recall": float(tp / sup_mask.sum()) if sup_mask.any() else 0.0,
            "unproven_total": int(unp_mask.sum()),
            "unproven_tn": tn,
            "unproven_fp": fp,
            "calls": int(sum(r[f"{arm}_calls"] for r in rows)),
            "rows": int(sum(r[f"{arm}_rows"] for r in rows)),
            "readouts": int(sum(r[f"{arm}_readouts"] for r in rows)),
            "ties": int(sum(r[f"{arm}_ties"] for r in rows)),
            "non_finite_values": int(sum(r.get(f"{arm}_non_finite", 0) for r in rows)),
        }

    overall = {arm: arm_stats(records, arm) for arm in ARMS}
    by_goal = {
        g: {arm: arm_stats([r for r in records if r["goal"] == g], arm) for arm in ARMS}
        for g in GOALS
    }
    by_connected = {
        "connected": {
            arm: arm_stats([r for r in records if r["connected"]], arm) for arm in ARMS
        },
        "disconnected": {
            arm: arm_stats([r for r in records if not r["connected"]], arm) for arm in ARMS
        },
    }
    by_truth = {
        cname: {
            arm: arm_stats([r for r in records if j48.CLASSES[r["truth_class"]] == cname], arm)
            for arm in ARMS
        }
        for cname in j48.CONNECTED_CLASSES
    }

    # Individual call increases: matching_calls > generic_calls
    matching_increases = sum(
        1 for r in records if r["matching_calls"] > r["generic_calls"]
    )

    # Paired set changes across left/right goals for each query_id
    by_qid = {}
    for r in records:
        by_qid.setdefault(r["query_id"], {})[r["goal"]] = r

    paired_diff = {arm: 0 for arm in ARMS}
    paired_questions = 0
    for qid, pair in by_qid.items():
        if "left" in pair and "right" in pair:
            paired_questions += 1
            for arm in ARMS:
                if pair["left"][f"{arm}_mask"] != pair["right"][f"{arm}_mask"]:
                    paired_diff[arm] += 1

    m_calls = overall["matching"]["calls"]
    g_calls = overall["generic"]["calls"]
    m_tp = overall["matching"]["support_tp"]
    s_tp = overall["swapped"]["support_tp"]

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
        "matching_all_1440_correct": (
            n_trials == EXPECTED_TRIALS_PER_SEED
            and overall["matching"]["correct"] == EXPECTED_TRIALS_PER_SEED
            and overall["matching"]["support_tp"] == EXPECTED_SUPPORTS_PER_SEED
        ),
        "generic_all_1440_correct": (
            n_trials == EXPECTED_TRIALS_PER_SEED
            and overall["generic"]["correct"] == EXPECTED_TRIALS_PER_SEED
            and overall["generic"]["support_tp"] == EXPECTED_SUPPORTS_PER_SEED
        ),
        "matching_calls_le_75pct_generic": g_calls > 0 and m_calls * 100 <= g_calls * 75,
        "no_individual_increase_vs_generic": matching_increases == 0,
        "matching_beats_swapped_by_200_supports": (m_tp - s_tp) >= MIN_SUPPORT_ADVANTAGE_VS_SWAPPED,
        "matching_paired_diff_ge_600": (
            paired_questions == EXPECTED_QUESTIONS_PER_SEED
            and paired_diff["matching"] >= MIN_MATCHING_PAIRED_DIFF
        ),
        "generic_paired_diff_zero": paired_diff["generic"] == 0,
        "perfect_atomic_reads": bool(perfect_edges),
        "stable_6_of_6": bool(stable_ok),
        "leakage_passed": bool(leakage_passed),
        "zero_readout_ties": bool(all_ties_zero),
        "all_values_finite": bool(all_values_finite),
    }
    gate["passed"] = all(gate.values())

    return {
        "n_trials": n_trials,
        "n_questions": paired_questions,
        "overall": overall,
        "by_goal": by_goal,
        "by_connected": by_connected,
        "by_truth": by_truth,
        "call_comparison": {
            "matching_calls": m_calls,
            "swapped_calls": overall["swapped"]["calls"],
            "generic_calls": g_calls,
            "ratio_vs_generic": round(m_calls / g_calls, 6) if g_calls else 0.0,
            "matching_increases_vs_generic": int(matching_increases),
            "matching_minus_swapped_supports": int(m_tp - s_tp),
        },
        "paired_set_changes": paired_diff,
        "edges": edge_stats,
        "gate": gate,
    }


def evaluate_seed(seed, data_root, checkpoint_root):
    import equinox as eqx
    import jax

    t0 = time.perf_counter()

    # 1. Fit unchanged J46 stable message net once per seed.
    stable_params, stable_train = j46.train_stable_message_net(seed)

    # 2. Fit goal-specific (left, right) and generic J54 value heads (JAX float32 dual ridge).
    X_left, y_left = build_goal_training_data(stable_params, "left", cost=CONTINUATION_COST)
    X_right, y_right = build_goal_training_data(stable_params, "right", cost=CONTINUATION_COST)
    X_gen, y_gen = j54.build_training_data(stable_params, cost=CONTINUATION_COST)

    w_heads = {
        "left": j54.fit_ridge_dual_jax(X_left, y_left, penalty=RIDGE_PENALTY),
        "right": j54.fit_ridge_dual_jax(X_right, y_right, penalty=RIDGE_PENALTY),
    }
    w_generic = j54.fit_ridge_dual_jax(X_gen, y_gen, penalty=RIDGE_PENALTY)

    pred_left = [j54.predict_value(w_heads["left"], X_left[i, :-1]) for i in range(len(TRAIN_PREFIXES))]
    pred_right = [j54.predict_value(w_heads["right"], X_right[i, :-1]) for i in range(len(TRAIN_PREFIXES))]
    pred_gen = [j54.predict_value(w_generic, X_gen[i, :-1]) for i in range(len(TRAIN_PREFIXES))]

    train_finite_ok = (
        all(math.isfinite(float(v)) for v in y_left)
        and all(math.isfinite(float(v)) for v in y_right)
        and all(math.isfinite(float(v)) for v in y_gen)
        and all(math.isfinite(v) for v in pred_left)
        and all(math.isfinite(v) for v in pred_right)
        and all(math.isfinite(v) for v in pred_gen)
    )
    train_summary = {
        "prefixes": ["".join(p) for p in TRAIN_PREFIXES],
        "targets_left": [round(float(v), 6) for v in y_left],
        "targets_right": [round(float(v), 6) for v in y_right],
        "targets_generic": [round(float(v), 6) for v in y_gen],
        "preds_left": [round(float(v), 6) for v in pred_left],
        "preds_right": [round(float(v), 6) for v in pred_right],
        "preds_generic": [round(float(v), 6) for v in pred_gen],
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
    full_length_in_train = sum(1 for L in j48.LENGTHS if L in train_fact_lengths)

    # 4. Generate 720 J48 queries using generate_queries(seed + 5000).
    queries = j48.generate_queries(seed + QUERY_SEED_OFFSET)
    integrity = j48.check_queries_integrity(queries)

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
            and integrity["nine_clauses_ok"]
            and integrity["paired_balance_ok"]
        ),
    }

    # 5. Evaluate all three arms on paired goals (left, right) per query.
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

        # Generic arm does not depend on goal; reuse identical trace across paired goals,
        # counting calls for both trials.
        store_gen = j51.PrivateFactStore.from_clauses(q["clauses"], clause_to_edge)
        res_gen = j54.run_value_junction_policy(
            store_gen, x_name, y_name, stable_params,
            continue_fn=lambda h: j54.predict_value(w_generic, h),
            step_cap=STEP_CAP,
        )

        # Matching and swapped arms depend on goal; run fresh private store per (question, goal, arm).
        per_goal_res = {}
        for goal in GOALS:
            other_goal = "right" if goal == "left" else "left"
            store_m = j51.PrivateFactStore.from_clauses(q["clauses"], clause_to_edge)
            store_s = j51.PrivateFactStore.from_clauses(q["clauses"], clause_to_edge)
            res_m = j54.run_value_junction_policy(
                store_m, x_name, y_name, stable_params,
                continue_fn=lambda h, g=goal: j54.predict_value(w_heads[g], h),
                step_cap=STEP_CAP,
            )
            res_s = j54.run_value_junction_policy(
                store_s, x_name, y_name, stable_params,
                continue_fn=lambda h, g=other_goal: j54.predict_value(w_heads[g], h),
                step_cap=STEP_CAP,
            )
            per_goal_res[goal] = (res_m, res_s)

        # Compute sorted names for compact bitmasks AFTER all policies ran.
        names_set = set()
        for cl in q["clauses"]:
            a, b = j44.extract_surface_names(cl)
            names_set.add(a)
            names_set.add(b)
        sorted_names = sorted(names_set)
        mask_gen = request_set_mask(res_gen["requested_names"], sorted_names)

        truth_cname = j48.CLASSES[q["truth"]]
        for goal in GOALS:
            res_m, res_s = per_goal_res[goal]
            truth_support = 1 if truth_cname == goal else 0
            records.append({
                "query_id": int(q["query_id"]),
                "graph_id": int(q["graph_id"]),
                "edges": int(q["edges"]),
                "connected": bool(q["connected"]),
                "truth_class": int(q["truth"]),
                "goal": goal,
                "truth_support": int(truth_support),
                "matching_pred": int(res_m["pred"]),
                "swapped_pred": int(res_s["pred"]),
                "generic_pred": int(res_gen["pred"]),
                "matching_support": decode_support(res_m["pred"], goal),
                "swapped_support": decode_support(res_s["pred"], goal),
                "generic_support": decode_support(res_gen["pred"], goal),
                "matching_calls": int(res_m["calls"]),
                "swapped_calls": int(res_s["calls"]),
                "generic_calls": int(res_gen["calls"]),
                "matching_rows": int(res_m["rows"]),
                "swapped_rows": int(res_s["rows"]),
                "generic_rows": int(res_gen["rows"]),
                "matching_readouts": int(res_m["readouts"]),
                "swapped_readouts": int(res_s["readouts"]),
                "generic_readouts": int(res_gen["readouts"]),
                "matching_ties": int(res_m["readout_ties"]),
                "swapped_ties": int(res_s["readout_ties"]),
                "generic_ties": int(res_gen["readout_ties"]),
                "matching_non_finite": int(res_m["non_finite_values"]),
                "swapped_non_finite": int(res_s["non_finite_values"]),
                "generic_non_finite": int(res_gen["non_finite_values"]),
                "matching_mask": request_set_mask(res_m["requested_names"], sorted_names),
                "swapped_mask": request_set_mask(res_s["requested_names"], sorted_names),
                "generic_mask": mask_gen,
            })

    edge_stats = {
        "correct": edge_correct,
        "total": edge_total,
        "acc": float(edge_correct / edge_total) if edge_total else 0.0,
        "ties": edge_ties,
    }
    metrics = compute_metrics(records, edge_stats, leakage["passed"], stable_train, train_finite_ok)
    elapsed = time.perf_counter() - t0
    return {
        "seed": seed,
        "query_seed": seed + QUERY_SEED_OFFSET,
        "elapsed_seconds": round(elapsed, 3),
        "train_stable": stable_train,
        "train_value": train_summary,
        "leakage": leakage,
        "metrics": metrics,
        "record_fields": list(records[0].keys()) if records else [],
        "records": [[r[k] for k in records[0].keys()] for r in records] if records else [],
    }


def render_markdown(payload):
    same = total = 0
    for seed in payload["seeds"].values():
        rows = [dict(zip(seed["record_fields"], r)) for r in seed["records"]]
        for a, b in zip(rows[::2], rows[1::2]):
            total += 1
            same += (a["matching_mask"] | b["matching_mask"]) == a["generic_mask"]
    lines = [
        "# J55: Goal-Specific Lookup-Value Heads",
        "",
        "## Summary",
        "",
        f"- Overall gate (both seeds pass): **{'PASS' if payload['overall_passed'] else 'FAIL'}**",
        f"- Arm: `{payload['config']['arm']}`, reused J08 seeds=`{payload['config']['seeds']}`, query seed offset=`+{payload['config']['query_seed_offset']}` (720 J48 queries/seed x 2 goals = 1440 trials/seed), step cap=`{payload['config']['step_cap']}`",
        f"- Value fit: JAX float32 dual ridge (6x6) on `[h, 1]` with penalty=`{payload['config']['ridge_penalty']}` (incl bias), cost=`{payload['config']['continuation_cost']}`, 6 short F/R prefixes. Binary target = mean over F/R continuations of `1[chain proves goal] - 0.25`. No weights saved.",
        f"- Counts are per single-goal trial. The generic trace runs once per question and is charged to each goal. Across {same} of {total} pairs, both goal-specific searches together requested exactly the same set of names as one generic search.",
        "- Limitations: fixed tree topology, external goal selector, synthetic oracle outcome supervision, reused seeds (3, 4), explicit BFS/cache/vote search, offline atomic indexing. Single-sided search is unsafe on conflicts; no general retrieval or speedup claim.",
        "",
        "## Gate & Accuracy",
        "",
        "| Seed | Stable | Atomic (ties) | Leakage | Matching | Swapped | Generic | M/G calls | Inc vs G | M-S sup | Diff M/S/G | Gate |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in payload["config"]["seeds"]:
        sr = payload["seeds"][str(s)]
        m = sr["metrics"]
        ov = m["overall"]
        cc = m["call_comparison"]
        pd = m["paired_set_changes"]
        es = m["edges"]
        ts = sr["train_stable"]
        lines.append(
            f"| {s} | {ts['train_correct']}/{ts['train_total']} "
            f"| {es['correct']}/{es['total']} ({es['ties']}) "
            f"| {sr['leakage']['passed']} "
            f"| {ov['matching']['correct']}/1440 "
            f"| {ov['swapped']['correct']}/1440 "
            f"| {ov['generic']['correct']}/1440 "
            f"| {cc['ratio_vs_generic']:.4f} "
            f"| {cc['matching_increases_vs_generic']} "
            f"| {cc['matching_minus_swapped_supports']} "
            f"| {pd['matching']}/{pd['swapped']}/{pd['generic']} "
            f"| {'PASS' if m['gate']['passed'] else 'FAIL'} |"
        )

    lines.extend([
        "",
        "## Per-Arm Resources & Support Recall",
        "",
        "| Seed | Arm | Calls | Readouts | Rows | Support TP/Total | Recall | Unproven FP | Ties |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for s in payload["config"]["seeds"]:
        ov = payload["seeds"][str(s)]["metrics"]["overall"]
        for arm in ARMS:
            d = ov[arm]
            lines.append(
                f"| {s} | {arm} | {d['calls']} | {d['readouts']} | {d['rows']} "
                f"| {d['support_tp']}/{d['support_total']} | {d['support_recall']:.4f} "
                f"| {d['unproven_fp']} | {d['ties']} |"
            )

    lines.extend([
        "",
        "## Breakdown by Goal",
        "",
        "| Seed | Goal | Arm | Correct/720 | Support TP/120 | Calls |",
        "| --- | --- | --- | --- | --- | --- |",
    ])
    for s in payload["config"]["seeds"]:
        bg = payload["seeds"][str(s)]["metrics"]["by_goal"]
        for g in GOALS:
            for arm in ARMS:
                d = bg[g][arm]
                lines.append(
                    f"| {s} | {g} | {arm} | {d['correct']}/{d['total']} "
                    f"| {d['support_tp']}/{d['support_total']} | {d['calls']} |"
                )

    lines.extend([
        "",
        "## Breakdown by Connectivity",
        "",
        "| Seed | Subset | Arm | Correct/720 | Support TP/Total | Calls |",
        "| --- | --- | --- | --- | --- | --- |",
    ])
    for s in payload["config"]["seeds"]:
        bc = payload["seeds"][str(s)]["metrics"]["by_connected"]
        for sub in ("connected", "disconnected"):
            for arm in ARMS:
                d = bc[sub][arm]
                lines.append(
                    f"| {s} | {sub} | {arm} | {d['correct']}/{d['total']} "
                    f"| {d['support_tp']}/{d['support_total']} | {d['calls']} |"
                )

    lines.extend([
        "",
        "## Training Targets & Predictions (No Weights Saved)",
        "",
        "| Seed | Prefix | Left tgt | Left pred | Right tgt | Right pred | Generic tgt | Generic pred |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for s in payload["config"]["seeds"]:
        tv = payload["seeds"][str(s)]["train_value"]
        for i, p in enumerate(tv["prefixes"]):
            lines.append(
                f"| {s} | `{p}` | {tv['targets_left'][i]:.4f} | {tv['preds_left'][i]:.4f} "
                f"| {tv['targets_right'][i]:.4f} | {tv['preds_right'][i]:.4f} "
                f"| {tv['targets_generic'][i]:.4f} | {tv['preds_generic'][i]:.4f} |"
            )

    lines.extend([
        "",
        "## Reproduce",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.goal_reads --data-root .data --checkpoint-root .checkpoints",
        "OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_goal_reads.py",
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
        "experiment": "J55-goal-reads",
        "config": {
            "arm": ARM,
            "seeds": list(SEEDS),
            "query_seed_offset": QUERY_SEED_OFFSET,
            "step_cap": STEP_CAP,
            "continuation_cost": CONTINUATION_COST,
            "ridge_penalty": RIDGE_PENALTY,
            "train_prefixes": ["".join(p) for p in TRAIN_PREFIXES],
            "goals": list(GOALS),
            "arms": list(ARMS),
            "max_call_ratio_generic": MAX_CALL_RATIO_GENERIC,
            "min_support_advantage_vs_swapped": MIN_SUPPORT_ADVANTAGE_VS_SWAPPED,
            "min_matching_paired_diff": MIN_MATCHING_PAIRED_DIFF,
        },
        "elapsed_seconds": round(time.perf_counter() - t_all, 3),
        "overall_passed": overall_passed,
        "seeds": seeds_out,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(render_markdown(payload), encoding="utf-8")
    print(f"J55 overall_passed={overall_passed} elapsed={payload['elapsed_seconds']}s -> {args.out_json}")


if __name__ == "__main__":
    main()

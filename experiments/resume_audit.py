"""J58: Resume skipped branches without replaying proof steps (resume audit).

J57 showed that conditional endpoint auditing reduces store calls relative to
generic search, but repeats path readouts during stage 2 because it restarts
BFS from X over the shared name cache. J58 keeps the exact same decisions and
underlying store calls while preserving stage-1 deferred continuation states,
per-name votes, and name cache so stage 2 resumes only from deferred states.

Reuses unchanged:
- J52 route_reads.generate_queries(seed + 7000) (720 two-route queries/seed)
- J52 route_reads.check_queries_integrity and atomic/leakage checks
- J56 proof_audit.run_proof_audit_pair as unchanged 'restarted' control
- J55 goal_reads ridge heads (matching left/right) and J54 generic ridge head
- Frozen J08 infonce seeds (3, 4) and stable J46 fit once per seed

Three arms on paired goals ('left', 'right') = 1440 trials/seed:
- resumed: stage 1 matching BFS preserving rejected non-target continuations
  in a deferred queue (node, depth, h, visited), votes, and name cache; on
  provisional SUPPORT, evaluates generic value on deferred states and continues
  generic BFS from positive ones without replaying paths
- restarted: unchanged J56 proof_audit.run_proof_audit_pair
- generic: J54 generic on a fresh store (trace reused across paired goals,
  billed to both as in J55/J56/J57)

Assumption (disclosed and checked offline): matching continuations are a subset
of generic continuations. Checked offline by comparing requested name sets and
stage answers against generic on audited trials.

Limitations: fixed two-route topology, external goal selector, synthetic oracle
outcome supervision, reused J08 seeds (3, 4), explicit BFS/cache/vote/resume
search, offline atomic indexing. No general safety or runtime speedup claim.
"""
import argparse
import json
import math
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

import equinox as eqx
import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import chain_messages as j45
from experiments import chain_reader as j44
from experiments import frontier_reads as j51
from experiments import goal_reads as j55
from experiments import lookup_value as j54
from experiments import proof_audit as j56
from experiments import route_reads as j52
from experiments import stable_messages as j46
from jepa_play import core
from jepa_play.cards.ladder import WORDINGS_2

SEEDS = (3, 4)
ARM = j44.ARM
QUERY_SEED_OFFSET = 7000
STEP_CAP = j52.STEP_CAP

GOALS = j56.GOALS
ARMS = ("resumed", "restarted", "generic")
OUT_UNPROVEN = j56.OUT_UNPROVEN
OUT_SUPPORT = j56.OUT_SUPPORT
OUT_CONFLICT = j56.OUT_CONFLICT

MAX_CALL_RATIO_GENERIC = 0.85
MAX_READOUT_RATIO_RESTARTED = 0.80
EXPECTED_QUESTIONS_PER_SEED = 720
EXPECTED_TRIALS_PER_SEED = 1440
EXPECTED_CLEAN_SUPPORTS_PER_SEED = 480
EXPECTED_CONFLICTS_PER_SEED = 320

EQUAL_PAIR_SET = {tuple(p) for p in j52.EQUAL_LENGTH_PAIRS}
STAGGERED_PAIR_SET = {tuple(p) for p in j52.UNEQUAL_LENGTH_PAIRS}

RESULT_JSON = ROOT / "notes" / "results" / "resume-audit.json"
RESULT_MD = ROOT / "notes" / "results" / "resume-audit.md"


def length_bucket(lengths):
    """Classify a query's length pair as 'equal' or 'staggered'."""
    pair = tuple(int(v) for v in lengths)
    if pair in EQUAL_PAIR_SET:
        return "equal"
    if pair in STAGGERED_PAIR_SET:
        return "staggered"
    return "other"


def run_resumed_audit_pair(
    store,
    x_name,
    y_name,
    stable_params,
    w_goal,
    w_generic,
    goal,
    step_cap=STEP_CAP,
    *,
    on_state=None,
    on_stage_boundary=None,
):
    """Run stage 1 (matching) and resume deferred branches for stage 2 (generic).

    Preserves rejected non-target continuations (nxt, depth, h_next, visited),
    per-name votes, and the per-trial name cache. On provisional SUPPORT, only
    evaluates generic value on deferred states and continues BFS from those
    scoring > 0. Never replays already-extended paths.
    """
    cached = j56.CachedFactStore(store)
    name_cache = {}
    left_id = j45.CLASSES.index("left")
    right_id = j45.CLASSES.index("right")

    def get_rows(name):
        if name not in name_cache:
            name_cache[name] = cached.lookup(name)
        return name_cache[name]

    def expand_loop(queue, votes_by_name, continue_fn, deferred_out=None, stage=1):
        readouts = 0
        readout_ties = 0
        non_finite = 0
        value_evals = 0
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

                h_next = j52._step_path_state_np(stable_params, h_curr, forward)
                logits = j52._read_logits_np(stable_params, h_next)
                p = int(j45.predict_from_logits(logits)[0])
                readouts += 1
                if on_state is not None:
                    on_state(np.array(h_next, dtype=np.float32, copy=True), stage, bool(nxt == y_name))
                if p == -1:
                    readout_ties += 1
                elif p == left_id:
                    votes_by_name[nxt].add("L")
                elif p == right_id:
                    votes_by_name[nxt].add("R")

                if nxt == y_name:
                    # Never expand Y.
                    continue

                if depth + 1 >= step_cap:
                    continue

                val = float(continue_fn(h_next))
                value_evals += 1
                if not math.isfinite(val):
                    non_finite += 1
                    do_cont = False
                else:
                    do_cont = val > 0.0

                next_state = (nxt, depth + 1, h_next, visited | {nxt})
                if do_cont:
                    queue.append(next_state)
                elif deferred_out is not None:
                    deferred_out.append(next_state)

        return readouts, readout_ties, non_finite, value_evals

    def votes_to_pred(votes_by_name):
        conflict_nodes = sum(1 for v in votes_by_name.values() if "L" in v and "R" in v)
        if conflict_nodes > 0:
            return j52.CLASS_TO_ID["conflict"]
        return j54.j50.votes_to_class(votes_by_name.get(y_name, set()))

    # Stage 1: matching head BFS, capturing rejected continuations.
    h0 = np.zeros((j45.CHANNELS,), dtype=np.float32)
    h0[0] = 1.0
    votes = defaultdict(set)
    q1 = deque([(x_name, 0, h0, frozenset([x_name]))])
    deferred = []

    s1_readouts, s1_ties, s1_non_finite, s1_val_evals = expand_loop(
        q1, votes, lambda h: j54.predict_value(w_goal, h), deferred_out=deferred, stage=1
    )
    s1_pred = votes_to_pred(votes)
    s1_out = j56.decode_outcome(s1_pred, goal)
    s1_calls = int(cached.calls)
    s1_rows = int(cached.rows_returned)
    s1_hits = int(cached.hits)

    peak_deferred_states = len(deferred)
    peak_deferred_vec_bytes = sum(int(s[2].nbytes) for s in deferred)

    # Stage 2: resume from deferred states only on provisional SUPPORT.
    if s1_out == OUT_CONFLICT:
        resumed_out = OUT_CONFLICT
        s2_ran = 0
        s2_out = -1
        s2_new_calls = 0
        s2_new_rows = 0
        s2_new_hits = 0
        s2_readouts = 0
        s2_ties = 0
        s2_non_finite = 0
        s2_deferred_val_evals = 0
        s2_expand_val_evals = 0
    elif s1_out == OUT_SUPPORT:
        s2_ran = 1
        if on_stage_boundary is not None:
            on_stage_boundary(1, int(s1_out))
        q2 = deque()
        s2_deferred_val_evals = 0
        s2_non_finite_init = 0
        for state in deferred:
            val = float(j54.predict_value(w_generic, state[2]))
            s2_deferred_val_evals += 1
            if not math.isfinite(val):
                s2_non_finite_init += 1
            elif val > 0.0:
                q2.append(state)

        s2_readouts, s2_ties, s2_nf_exp, s2_expand_val_evals = expand_loop(
            q2, votes, lambda h: j54.predict_value(w_generic, h), deferred_out=None, stage=2
        )
        s2_non_finite = s2_non_finite_init + s2_nf_exp
        s2_pred = votes_to_pred(votes)
        s2_out = j56.decode_outcome(s2_pred, goal)
        s2_new_calls = int(cached.calls) - s1_calls
        s2_new_rows = int(cached.rows_returned) - s1_rows
        s2_new_hits = int(cached.hits) - s1_hits

        if s2_out == OUT_CONFLICT:
            resumed_out = OUT_CONFLICT
        elif s2_out == OUT_SUPPORT:
            resumed_out = OUT_SUPPORT
        else:
            resumed_out = OUT_UNPROVEN
    else:
        resumed_out = OUT_UNPROVEN
        s2_ran = 0
        s2_out = -1
        s2_new_calls = 0
        s2_new_rows = 0
        s2_new_hits = 0
        s2_readouts = 0
        s2_ties = 0
        s2_non_finite = 0
        s2_deferred_val_evals = 0
        s2_expand_val_evals = 0

    return {
        "s1_out": int(s1_out),
        "resumed_out": int(resumed_out),
        "s1_calls": s1_calls,
        "s1_rows": s1_rows,
        "s1_hits": s1_hits,
        "s1_readouts": s1_readouts,
        "s1_ties": s1_ties,
        "s1_non_finite": s1_non_finite,
        "s1_val_evals": s1_val_evals,
        "s2_ran": s2_ran,
        "s2_out": int(s2_out),
        "s2_new_calls": s2_new_calls,
        "s2_new_rows": s2_new_rows,
        "s2_new_hits": s2_new_hits,
        "s2_readouts": s2_readouts,
        "s2_ties": s2_ties,
        "s2_non_finite": s2_non_finite,
        "s2_deferred_val_evals": s2_deferred_val_evals,
        "s2_expand_val_evals": s2_expand_val_evals,
        "peak_deferred_states": int(peak_deferred_states),
        "peak_deferred_vec_bytes": int(peak_deferred_vec_bytes),
        "resumed_calls": int(cached.calls),
        "resumed_rows": int(cached.rows_returned),
        "resumed_hits": int(cached.hits),
        "resumed_readouts": s1_readouts + s2_readouts,
        "resumed_ties": s1_ties + s2_ties,
        "resumed_non_finite": s1_non_finite + s2_non_finite,
        "resumed_val_evals": s1_val_evals + s2_deferred_val_evals + s2_expand_val_evals,
        "requested_names": list(cached.requested_names),
    }


def compute_metrics(
    records, edge_stats, leakage_passed, stable_train, train_finite_ok, subset_check
):
    """Independently compute per-arm metrics, deferred/trigger stats, and gate."""
    n_trials = len(records)

    def arm_stats(rows, arm):
        total = len(rows)
        safe_ok = 0
        clean_support_total = 0
        clean_support_tp = 0
        conflict_total = 0
        conflict_flagged = 0
        conflict_abstained = 0
        conflict_endorsed = 0
        calls = 0
        hits = 0
        rows_ret = 0
        readouts = 0
        ties = 0
        non_finite = 0
        for r in rows:
            out = int(r[f"{arm}_out"])
            tc = int(r["truth_class"])
            goal = r["goal"]
            truth_name = j52.CLASSES[tc]
            if j56.is_safe_and_correct(out, tc, goal):
                safe_ok += 1
            if truth_name == "conflict":
                conflict_total += 1
                if out == OUT_CONFLICT:
                    conflict_flagged += 1
                elif out == OUT_UNPROVEN:
                    conflict_abstained += 1
                elif out == OUT_SUPPORT:
                    conflict_endorsed += 1
            elif truth_name == goal:
                clean_support_total += 1
                if out == OUT_SUPPORT:
                    clean_support_tp += 1
            calls += int(r[f"{arm}_calls"])
            hits += int(r.get(f"{arm}_hits", 0))
            rows_ret += int(r[f"{arm}_rows"])
            readouts += int(r[f"{arm}_readouts"])
            ties += int(r[f"{arm}_ties"])
            non_finite += int(r[f"{arm}_non_finite"])

        return {
            "total": total,
            "safe_correct": safe_ok,
            "safe_acc": float(safe_ok / total) if total else 0.0,
            "clean_support_total": clean_support_total,
            "clean_support_tp": clean_support_tp,
            "conflict_total": conflict_total,
            "conflict_flagged": conflict_flagged,
            "conflict_abstained": conflict_abstained,
            "conflict_endorsed": conflict_endorsed,
            "calls": calls,
            "hits": hits,
            "rows": rows_ret,
            "readouts": readouts,
            "ties": ties,
            "non_finite": non_finite,
        }

    overall = {arm: arm_stats(records, arm) for arm in ARMS}
    by_trigger = {}
    for label, flag in (("s2_ran", 1), ("s2_skipped", 0)):
        sub = [r for r in records if int(r["resumed_s2_ran"]) == flag]
        by_trigger[label] = {
            "trials": len(sub),
            "resumed_calls": int(sum(r["resumed_calls"] for r in sub)),
            "restarted_calls": int(sum(r["restarted_calls"] for r in sub)),
            "generic_calls": int(sum(r["generic_calls"] for r in sub)),
            "resumed_readouts": int(sum(r["resumed_readouts"] for r in sub)),
            "restarted_readouts": int(sum(r["restarted_readouts"] for r in sub)),
            "generic_readouts": int(sum(r["generic_readouts"] for r in sub)),
            "s1_val_evals": int(sum(r["resumed_s1_val_evals"] for r in sub)),
            "s2_deferred_val_evals": int(sum(r["resumed_s2_deferred_val_evals"] for r in sub)),
            "s2_expand_val_evals": int(sum(r["resumed_s2_expand_val_evals"] for r in sub)),
            "peak_deferred_states": int(max((r["peak_deferred_states"] for r in sub), default=0)),
            "peak_deferred_vec_bytes": int(max((r["peak_deferred_vec_bytes"] for r in sub), default=0)),
        }

    s1_mismatch = sum(1 for r in records if r["resumed_s1_out"] != r["restarted_s1_out"])
    final_mismatch = sum(1 for r in records if r["resumed_out"] != r["restarted_out"])
    call_mismatch = sum(1 for r in records if r["resumed_calls"] != r["restarted_calls"])
    readout_inc_vs_generic = sum(1 for r in records if r["resumed_readouts"] > r["generic_readouts"])
    readout_inc_vs_restarted = sum(1 for r in records if r["resumed_readouts"] > r["restarted_readouts"])

    res = overall["resumed"]
    rst = overall["restarted"]
    gen = overall["generic"]

    call_ratio_gen = float(res["calls"] / gen["calls"]) if gen["calls"] > 0 else float("inf")
    readout_ratio_gen = float(res["readouts"] / gen["readouts"]) if gen["readouts"] > 0 else float("inf")
    readout_ratio_rst = float(res["readouts"] / rst["readouts"]) if rst["readouts"] > 0 else float("inf")

    perfect_edges = (
        edge_stats["total"] > 0
        and edge_stats["correct"] == edge_stats["total"]
        and edge_stats["ties"] == 0
    )
    stable_ok = stable_train["train_correct"] == 6 and stable_train["train_total"] == 6
    all_ties_zero = all(overall[arm]["ties"] == 0 for arm in ARMS)
    all_values_finite = bool(train_finite_ok) and all(
        overall[arm]["non_finite"] == 0 for arm in ARMS
    )

    def all_safe_1440(a):
        return (
            n_trials == EXPECTED_TRIALS_PER_SEED
            and a["safe_correct"] == EXPECTED_TRIALS_PER_SEED
            and a["clean_support_total"] == EXPECTED_CLEAN_SUPPORTS_PER_SEED
            and a["clean_support_tp"] == EXPECTED_CLEAN_SUPPORTS_PER_SEED
            and a["conflict_total"] == EXPECTED_CONFLICTS_PER_SEED
            and a["conflict_flagged"] == EXPECTED_CONFLICTS_PER_SEED
            and a["conflict_endorsed"] == 0
        )

    gate = {
        "identical_s1_out_vs_restarted": s1_mismatch == 0,
        "identical_final_out_vs_restarted": final_mismatch == 0,
        "identical_calls_vs_restarted": call_mismatch == 0,
        "resumed_1440_safe_and_320_flags": all_safe_1440(res),
        "restarted_1440_safe_and_320_flags": all_safe_1440(rst),
        "generic_1440_safe_and_320_flags": all_safe_1440(gen),
        "resumed_calls_le_85pct_generic": call_ratio_gen <= MAX_CALL_RATIO_GENERIC,
        "resumed_readouts_lt_generic": res["readouts"] < gen["readouts"],
        "resumed_readouts_le_80pct_restarted": readout_ratio_rst <= MAX_READOUT_RATIO_RESTARTED,
        "zero_readout_increases_vs_generic": readout_inc_vs_generic == 0,
        "zero_readout_increases_vs_restarted": readout_inc_vs_restarted == 0,
        "perfect_atomic_edges": perfect_edges,
        "stable_6_of_6": stable_ok,
        "leakage_passed": bool(leakage_passed),
        "zero_ties": all_ties_zero,
        "finite_values": all_values_finite,
    }

    return {
        "overall": overall,
        "by_trigger": by_trigger,
        "s1_out_mismatches": int(s1_mismatch),
        "final_out_mismatches": int(final_mismatch),
        "call_mismatches": int(call_mismatch),
        "readout_inc_vs_generic": int(readout_inc_vs_generic),
        "readout_inc_vs_restarted": int(readout_inc_vs_restarted),
        "resumed_call_ratio_vs_generic": call_ratio_gen,
        "resumed_readout_ratio_vs_generic": readout_ratio_gen,
        "resumed_readout_ratio_vs_restarted": readout_ratio_rst,
        "subset_check": subset_check,
        "edge_stats": edge_stats,
        "gate": gate,
        "passed": all(gate.values()),
    }


def evaluate_seed(seed, data_root, checkpoint_root):
    t0 = time.perf_counter()

    # 1. Fit unchanged stable J46 message function once per seed.
    stable_params, stable_train = j46.train_stable_message_net(seed)

    # 2. Fit unchanged J55 goal-specific heads and J54 generic head.
    w_heads = {}
    train_finite_ok = True
    for goal in GOALS:
        Xg, yg = j55.build_goal_training_data(stable_params, goal)
        wg = j54.fit_ridge_dual_jax(Xg, yg, penalty=j54.RIDGE_PENALTY)
        if not bool(np.all(np.isfinite(wg))):
            train_finite_ok = False
        w_heads[goal] = wg

    X_gen, y_gen = j54.build_training_data(stable_params)
    w_generic = j54.fit_ridge_dual_jax(X_gen, y_gen, penalty=j54.RIDGE_PENALTY)
    if not bool(np.all(np.isfinite(w_generic))):
        train_finite_ok = False

    # 3. Load frozen J08 infonce checkpoint and build offline atomic index.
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
    full_length_in_train = sum(1 for L in (6, 7) if L in train_fact_lengths)

    # 4. Generate J52 queries (seed + 7000) and run J52 integrity/leakage checks.
    queries = j52.generate_queries(seed + QUERY_SEED_OFFSET)
    integrity = j52.check_queries_integrity(queries)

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
            and len(queries) == EXPECTED_QUESTIONS_PER_SEED
            and all(bool(v) for v in integrity.values() if isinstance(v, bool))
        ),
    }

    # 5. Evaluate paired goals (left, right) per query.
    edge_correct = 0
    edge_total = 0
    edge_ties = 0
    records = []

    audited_trials = 0
    name_set_exact = 0
    name_set_subset = 0
    stage_answer_match = 0

    for q in queries:
        for cl, g_edge in zip(q["clauses"], q["gold_edges"]):
            edge_total += 1
            pred_edge = clause_to_edge[cl]
            if pred_edge is None:
                edge_ties += 1
            elif pred_edge == g_edge:
                edge_correct += 1

        x_name, y_name = j44.parse_surface_question(q["question"])
        l_bucket = length_bucket(q["lengths"])

        # Generic arm does not depend on goal; reuse trace across paired goals,
        # charging both trials as in J55/J56/J57.
        store_gen = j51.PrivateFactStore.from_clauses(q["clauses"], clause_to_edge)
        res_gen = j54.run_value_junction_policy(
            store_gen, x_name, y_name, stable_params,
            continue_fn=lambda h: j54.predict_value(w_generic, h),
            step_cap=STEP_CAP,
        )
        gen_names = set(res_gen["requested_names"])

        for goal in GOALS:
            store_res = j51.PrivateFactStore.from_clauses(q["clauses"], clause_to_edge)
            res = run_resumed_audit_pair(
                store_res, x_name, y_name, stable_params,
                w_heads[goal], w_generic, goal, step_cap=STEP_CAP,
            )

            store_rst = j51.PrivateFactStore.from_clauses(q["clauses"], clause_to_edge)
            rst = j56.run_proof_audit_pair(
                store_rst, x_name, y_name, stable_params,
                w_heads[goal], w_generic, goal, step_cap=STEP_CAP,
            )
            gen_out = j56.decode_outcome(res_gen["pred"], goal)

            if res["s2_ran"]:
                audited_trials += 1
                res_names = set(res["requested_names"])
                if res_names.issubset(gen_names):
                    name_set_subset += 1
                if res_names == gen_names:
                    name_set_exact += 1
                if res["resumed_out"] == int(gen_out):
                    stage_answer_match += 1

            records.append({
                "query_id": int(q["query_id"]),
                "truth_class": int(q["truth"]),
                "length_bucket": l_bucket,
                "goal": goal,
                "resumed_s1_out": res["s1_out"],
                "resumed_s2_ran": res["s2_ran"],
                "resumed_out": res["resumed_out"],
                "resumed_calls": res["resumed_calls"],
                "resumed_rows": res["resumed_rows"],
                "resumed_hits": res["resumed_hits"],
                "resumed_readouts": res["resumed_readouts"],
                "resumed_s1_val_evals": res["s1_val_evals"],
                "resumed_s2_deferred_val_evals": res["s2_deferred_val_evals"],
                "resumed_s2_expand_val_evals": res["s2_expand_val_evals"],
                "peak_deferred_states": res["peak_deferred_states"],
                "peak_deferred_vec_bytes": res["peak_deferred_vec_bytes"],
                "resumed_ties": res["resumed_ties"],
                "resumed_non_finite": res["resumed_non_finite"],
                "restarted_s1_out": rst["unaudited_out"],
                "restarted_out": rst["audited_out"],
                "restarted_calls": rst["audited_calls"],
                "restarted_rows": rst["audited_rows"],
                "restarted_hits": rst["audited_hits"],
                "restarted_readouts": rst["audited_readouts"],
                "restarted_ties": rst["audited_ties"],
                "restarted_non_finite": rst["audited_non_finite"],
                "generic_out": int(gen_out),
                "generic_calls": int(res_gen["calls"]),
                "generic_rows": int(res_gen["rows"]),
                "generic_hits": 0,
                "generic_readouts": int(res_gen["readouts"]),
                "generic_ties": int(res_gen["readout_ties"]),
                "generic_non_finite": int(res_gen["non_finite_values"]),
            })

    subset_check = {
        "audited_trials": audited_trials,
        "requested_names_subset_of_generic": name_set_subset,
        "requested_names_equal_generic": name_set_exact,
        "final_answer_matches_generic": stage_answer_match,
    }
    edge_stats = {
        "correct": edge_correct,
        "total": edge_total,
        "acc": float(edge_correct / edge_total) if edge_total else 0.0,
        "ties": edge_ties,
    }
    metrics = compute_metrics(
        records, edge_stats, leakage["passed"], stable_train, train_finite_ok, subset_check
    )
    elapsed = time.perf_counter() - t0
    return {
        "seed": seed,
        "query_seed": seed + QUERY_SEED_OFFSET,
        "elapsed_seconds": round(elapsed, 3),
        "train_stable": stable_train,
        "train_finite_ok": bool(train_finite_ok),
        "leakage": leakage,
        "metrics": metrics,
        "record_fields": list(records[0].keys()) if records else [],
        "records": [[r[k] for k in records[0].keys()] for r in records] if records else [],
    }


def render_markdown(payload):
    lines = [
        "# J58: Resume Audit (Resume Skipped Branches Without Replaying Proof Steps)",
        "",
        "## Summary",
        "",
        f"- Overall gate (both seeds pass): **{'PASS' if payload['overall_passed'] else 'FAIL'}**",
        f"- Arm: `{payload['config']['arm']}`, reused J08 seeds=`{payload['config']['seeds']}`, query seed offset=`+{payload['config']['query_seed_offset']}` (720 J52 two-route queries/seed x 2 goals = 1440 trials/seed), step cap=`{payload['config']['step_cap']}`",
        "- Primary (`resumed`): stage 1 J55 `matching` BFS preserving rejected non-target continuations in a deferred queue `(node, depth, h, visited)`, per-name votes, and name cache; on provisional `SUPPORT`, evaluates J54 `generic` value on deferred states and continues BFS from positive ones without replaying paths.",
        "- Controls: `restarted` (unchanged J56 `run_proof_audit_pair`), `generic` (J54 generic on fresh store; trace reused across paired goals, billed to both as in J55/J56/J57).",
        "- Disclosed assumption: matching continuations are a subset of generic continuations; checked offline via requested name sets and stage answers on audited trials.",
        "- Limitations: fixed two-route topology, external goal selector, synthetic oracle outcome supervision, reused J08 seeds (3, 4), explicit BFS/cache/vote/resume search, offline atomic indexing. No general safety or runtime speedup claim.",
        "",
        "## Gate & Summary",
        "",
        "| Seed | Stable | Atomic (ties) | Integrity | Resumed Safe | Restarted Safe | Generic Safe | R/G Calls | R/G Readouts | R/Rst Readouts | Inc vs G | Inc vs Rst | Gate |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s_key, sd in payload["seeds"].items():
        m = sd["metrics"]
        ov = m["overall"]
        es = m["edge_stats"]
        st = sd["train_stable"]
        lines.append(
            f"| {s_key} | {st['train_correct']}/{st['train_total']} | "
            f"{es['correct']}/{es['total']} ({es['ties']}) | {sd['leakage']['passed']} | "
            f"{ov['resumed']['safe_correct']}/{ov['resumed']['total']} | "
            f"{ov['restarted']['safe_correct']}/{ov['restarted']['total']} | "
            f"{ov['generic']['safe_correct']}/{ov['generic']['total']} | "
            f"{m['resumed_call_ratio_vs_generic']:.4f} | "
            f"{m['resumed_readout_ratio_vs_generic']:.4f} | "
            f"{m['resumed_readout_ratio_vs_restarted']:.4f} | "
            f"{m['readout_inc_vs_generic']} | {m['readout_inc_vs_restarted']} | "
            f"{'PASS' if m['passed'] else 'FAIL'} |"
        )

    lines += [
        "",
        "## Per-Arm Cost & Conflict Handling",
        "",
        "| Seed | Arm | Calls | Hits | Rows | Readouts | Clean Sup TP/480 | Conf Flag | Conf Endorse | Ties |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s_key, sd in payload["seeds"].items():
        ov = sd["metrics"]["overall"]
        for arm in ARMS:
            a = ov[arm]
            lines.append(
                f"| {s_key} | {arm} | {a['calls']} | {a['hits']} | {a['rows']} | {a['readouts']} | "
                f"{a['clean_support_tp']}/{a['clean_support_total']} | {a['conflict_flagged']} | "
                f"{a['conflict_endorsed']} | {a['ties']} |"
            )

    lines += [
        "",
        "## Deferred Queue & Value Evaluations by Trigger (`resumed`)",
        "",
        "| Seed | Trigger | Trials | Res Calls | Rst Calls | Gen Calls | Res Readouts | Rst Readouts | Gen Readouts | S1 Val Evals | S2 Def Val Evals | S2 Exp Val Evals | Peak Def States | Peak Def Vec Bytes |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s_key, sd in payload["seeds"].items():
        for trig in ("s2_ran", "s2_skipped"):
            t = sd["metrics"]["by_trigger"][trig]
            lines.append(
                f"| {s_key} | {trig} | {t['trials']} | {t['resumed_calls']} | {t['restarted_calls']} | "
                f"{t['generic_calls']} | {t['resumed_readouts']} | {t['restarted_readouts']} | "
                f"{t['generic_readouts']} | {t['s1_val_evals']} | {t['s2_deferred_val_evals']} | "
                f"{t['s2_expand_val_evals']} | {t['peak_deferred_states']} | {t['peak_deferred_vec_bytes']} |"
            )

    lines += [
        "",
        "## Offline Subset Assumption Check (Audited Trials)",
        "",
        "| Seed | Audited Trials | Names Subset of Generic | Names Equal Generic | Final Answer Matches Generic |",
        "| --- | --- | --- | --- | --- |",
    ]
    for s_key, sd in payload["seeds"].items():
        sc = sd["metrics"]["subset_check"]
        lines.append(
            f"| {s_key} | {sc['audited_trials']} | {sc['requested_names_subset_of_generic']} | "
            f"{sc['requested_names_equal_generic']} | {sc['final_answer_matches_generic']} |"
        )

    lines += [
        "",
        "## Reproduce",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.resume_audit --data-root .data --checkpoint-root .checkpoints",
        "OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_resume_audit.py",
        "```",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, default=RESULT_JSON)
    parser.add_argument("--out-md", type=Path, default=RESULT_MD)
    args = parser.parse_args()

    seeds_out = {}
    for seed in SEEDS:
        seeds_out[str(seed)] = evaluate_seed(seed, args.data_root, args.checkpoint_root)

    payload = {
        "experiment": "J58-resume-audit",
        "config": {
            "arm": ARM,
            "seeds": list(SEEDS),
            "query_seed_offset": QUERY_SEED_OFFSET,
            "step_cap": STEP_CAP,
            "max_call_ratio_generic": MAX_CALL_RATIO_GENERIC,
            "max_readout_ratio_restarted": MAX_READOUT_RATIO_RESTARTED,
        },
        "overall_passed": all(sd["metrics"]["passed"] for sd in seeds_out.values()),
        "seeds": seeds_out,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, separators=(",", ":")))
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(render_markdown(payload))

    size_bytes = args.out_json.stat().st_size
    print(f"J58 overall_passed={payload['overall_passed']} json_bytes={size_bytes}")
    for s_key, sd in seeds_out.items():
        m = sd["metrics"]
        ov = m["overall"]
        print(
            f"  seed={s_key} passed={m['passed']} "
            f"res={ov['resumed']['safe_correct']}/{ov['resumed']['total']} "
            f"rst={ov['restarted']['safe_correct']}/{ov['restarted']['total']} "
            f"gen={ov['generic']['safe_correct']}/{ov['generic']['total']} "
            f"r/g_calls={m['resumed_call_ratio_vs_generic']:.4f} "
            f"r/g_ro={m['resumed_readout_ratio_vs_generic']:.4f} "
            f"r/rst_ro={m['resumed_readout_ratio_vs_restarted']:.4f} "
            f"inc_g={m['readout_inc_vs_generic']} inc_rst={m['readout_inc_vs_restarted']}"
        )


if __name__ == "__main__":
    main()

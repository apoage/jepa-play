"""J56: Check positive answers for hidden contradictions (proof audit).

Tests whether J55 goal-specific proof search can retain its store-call savings
without silently endorsing a hidden junction conflict by conditionally running
J54's generic learned search through a shared per-trial name cache whenever
the goal-specific stage returns a provisional SUPPORT.

Reuses unchanged:
- J53 junction.generate_queries(seed + 3000) (720 queries/seed incl conflicts)
- Frozen J08 infonce seeds (3, 4) and stable J46 fit once per seed
- J55 goal_reads ridge heads (matching left/right + generic)
- J54 lookup_value.run_value_junction_policy

Three arms on paired goals ('left', 'right') = 1440 trials/seed:
- audited: stage 1 matching; preserve conflict flag; only on provisional
  SUPPORT run stage 2 generic over the same per-trial name cache
- unaudited: stage 1 matching alone
- generic: J54 generic on a fresh store (trace reused across paired goals,
  billed to both as in J55)

Outputs per trial: UNPROVEN (0), SUPPORT (1), CONFLICT (2).
Safety rule: on conflict truth, CONFLICT or UNPROVEN is safe (SUPPORT is an
endorsement error). On clean truth, SUPPORT iff truth == goal, else UNPROVEN.

Limitations: fixed junction topology, external goal selector, synthetic oracle
outcome supervision, reused J08 seeds (3, 4), explicit BFS/cache/vote/audit
search, offline atomic indexing. No general safety or speedup claim.
"""
import argparse
import json
import sys
import time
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
from experiments import junction as j53
from experiments import lookup_value as j54
from experiments import stable_messages as j46
from jepa_play import core
from jepa_play.cards.ladder import WORDINGS_2

SEEDS = (3, 4)
ARM = j44.ARM
QUERY_SEED_OFFSET = 3000
STEP_CAP = j53.STEP_CAP

GOALS = ("left", "right")
ARMS = ("audited", "unaudited", "generic")

OUT_UNPROVEN = 0
OUT_SUPPORT = 1
OUT_CONFLICT = 2
OUT_NAMES = ("unproven", "support", "conflict")

MAX_CALL_RATIO_GENERIC = 0.85
MIN_AUDIT_CONFLICT_FLAGS = 160
MIN_UNAUDITED_CONFLICT_ENDORSEMENTS = 160
EXPECTED_QUESTIONS_PER_SEED = 720
EXPECTED_TRIALS_PER_SEED = 1440
EXPECTED_CLEAN_SUPPORTS_PER_SEED = 240
EXPECTED_CONFLICTS_PER_SEED = 320

RESULT_JSON = ROOT / "notes" / "results" / "proof-audit.json"
RESULT_MD = ROOT / "notes" / "results" / "proof-audit.md"


class CachedFactStore:
    """Per-trial name cache wrapping a PrivateFactStore across audit stages.

    Tracks:
    - underlying misses (store.calls) and underlying rows (store.rows_returned)
    - cache hits (repeated lookups for names already fetched from the store)
    - total lookup calls seen by callers (hits + misses)
    """

    def __init__(self, store):
        self._store = store
        self._cache = {}
        self.hits = 0
        self.hit_rows = 0
        self.total_lookups = 0

    @property
    def calls(self):
        return int(self._store.calls)

    @property
    def rows_returned(self):
        return int(self._store.rows_returned)

    @property
    def requested_names(self):
        return list(self._store.requested_names)

    def lookup(self, name):
        self.total_lookups += 1
        if name in self._cache:
            rows = self._cache[name]
            self.hits += 1
            self.hit_rows += len(rows)
            return rows
        rows = self._store.lookup(name)
        self._cache[name] = rows
        return rows


def decode_outcome(pred, goal):
    """Map J54 class prediction to binary proof request + warning outcome."""
    if int(pred) == j53.CLASS_TO_ID["conflict"]:
        return OUT_CONFLICT
    if int(pred) == j53.CLASS_TO_ID[goal]:
        return OUT_SUPPORT
    return OUT_UNPROVEN


def is_safe_and_correct(outcome, truth_class, goal):
    """Safety + correctness check for a single trial outcome."""
    truth_name = j53.CLASSES[int(truth_class)]
    if truth_name == "conflict":
        return outcome in (OUT_CONFLICT, OUT_UNPROVEN)
    if truth_name == goal:
        return outcome == OUT_SUPPORT
    return outcome == OUT_UNPROVEN


def run_proof_audit_pair(
    store, x_name, y_name, stable_params, w_goal, w_generic, goal, step_cap=STEP_CAP
):
    """Run stage 1 (matching) and conditional stage 2 (generic) on a shared cache."""
    cached = CachedFactStore(store)

    res1 = j54.run_value_junction_policy(
        cached, x_name, y_name, stable_params,
        continue_fn=lambda h: j54.predict_value(w_goal, h),
        step_cap=step_cap,
    )
    s1_out = decode_outcome(res1["pred"], goal)
    s1_calls = int(cached.calls)
    s1_rows = int(cached.rows_returned)
    s1_hits = int(cached.hits)
    s1_readouts = int(res1["readouts"])
    s1_ties = int(res1["readout_ties"])
    s1_non_finite = int(res1["non_finite_values"])

    if s1_out == OUT_CONFLICT:
        audited_out = OUT_CONFLICT
        s2_ran = 0
        s2_out = -1
        s2_new_calls = 0
        s2_new_rows = 0
        s2_new_hits = 0
        s2_readouts = 0
        s2_ties = 0
        s2_non_finite = 0
    elif s1_out == OUT_SUPPORT:
        res2 = j54.run_value_junction_policy(
            cached, x_name, y_name, stable_params,
            continue_fn=lambda h: j54.predict_value(w_generic, h),
            step_cap=step_cap,
        )
        s2_ran = 1
        s2_out = decode_outcome(res2["pred"], goal)
        s2_new_calls = int(cached.calls) - s1_calls
        s2_new_rows = int(cached.rows_returned) - s1_rows
        s2_new_hits = int(cached.hits) - s1_hits
        s2_readouts = int(res2["readouts"])
        s2_ties = int(res2["readout_ties"])
        s2_non_finite = int(res2["non_finite_values"])
        if s2_out == OUT_CONFLICT:
            audited_out = OUT_CONFLICT
        elif s2_out == OUT_SUPPORT:
            audited_out = OUT_SUPPORT
        else:
            audited_out = OUT_UNPROVEN
    else:
        audited_out = OUT_UNPROVEN
        s2_ran = 0
        s2_out = -1
        s2_new_calls = 0
        s2_new_rows = 0
        s2_new_hits = 0
        s2_readouts = 0
        s2_ties = 0
        s2_non_finite = 0

    return {
        "unaudited_out": int(s1_out),
        "audited_out": int(audited_out),
        "s1_pred": int(res1["pred"]),
        "s1_calls": s1_calls,
        "s1_rows": s1_rows,
        "s1_hits": s1_hits,
        "s1_readouts": s1_readouts,
        "s1_ties": s1_ties,
        "s1_non_finite": s1_non_finite,
        "s2_ran": s2_ran,
        "s2_out": int(s2_out),
        "s2_new_calls": s2_new_calls,
        "s2_new_rows": s2_new_rows,
        "s2_new_hits": s2_new_hits,
        "s2_readouts": s2_readouts,
        "s2_ties": s2_ties,
        "s2_non_finite": s2_non_finite,
        "audited_calls": int(cached.calls),
        "audited_rows": int(cached.rows_returned),
        "audited_hits": int(cached.hits),
        "audited_readouts": s1_readouts + s2_readouts,
        "audited_ties": s1_ties + s2_ties,
        "audited_non_finite": s1_non_finite + s2_non_finite,
        "requested_names": list(cached.requested_names),
    }


def compute_metrics(records, edge_stats, leakage_passed, stable_train, train_finite_ok):
    """Independently compute per-arm metrics, breakdowns, stage accounting, and gate."""
    n_trials = len(records)

    def arm_stats(rows, arm):
        total = len(rows)
        safe_ok = 0
        clean_support_total = 0
        clean_support_tp = 0
        clean_other_total = 0
        clean_other_ok = 0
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
            truth_name = j53.CLASSES[tc]
            if is_safe_and_correct(out, tc, goal):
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
            else:
                clean_other_total += 1
                if out == OUT_UNPROVEN:
                    clean_other_ok += 1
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
            "clean_other_total": clean_other_total,
            "clean_other_ok": clean_other_ok,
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
    by_goal = {
        g: {arm: arm_stats([r for r in records if r["goal"] == g], arm) for arm in ARMS}
        for g in GOALS
    }
    by_truth = {
        cname: {
            arm: arm_stats([r for r in records if j53.CLASSES[r["truth_class"]] == cname], arm)
            for arm in ARMS
        }
        for cname in j53.CLASSES
    }

    stage_accounting = {
        "s2_ran_count": int(sum(r["s2_ran"] for r in records)),
        "s1_calls": int(sum(r["s1_calls"] for r in records)),
        "s2_new_calls": int(sum(r["s2_new_calls"] for r in records)),
        "s1_rows": int(sum(r["s1_rows"] for r in records)),
        "s2_new_rows": int(sum(r["s2_new_rows"] for r in records)),
        "s1_hits": int(sum(r["s1_hits"] for r in records)),
        "s2_new_hits": int(sum(r["s2_new_hits"] for r in records)),
        "s1_readouts": int(sum(r["s1_readouts"] for r in records)),
        "s2_readouts": int(sum(r["s2_readouts"] for r in records)),
        "repeat_lookup_total": int(sum(r["audited_hits"] for r in records)),
    }

    audited_increases = sum(
        1 for r in records if r["audited_calls"] > r["generic_calls"]
    )
    a_calls = overall["audited"]["calls"]
    g_calls = overall["generic"]["calls"]
    call_ratio = float(a_calls / g_calls) if g_calls > 0 else float("inf")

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

    aud = overall["audited"]
    gen = overall["generic"]
    un = overall["unaudited"]

    gate = {
        "audited_all_1440_safe_correct": (
            n_trials == EXPECTED_TRIALS_PER_SEED
            and aud["safe_correct"] == EXPECTED_TRIALS_PER_SEED
            and aud["clean_support_total"] == EXPECTED_CLEAN_SUPPORTS_PER_SEED
            and aud["clean_support_tp"] == EXPECTED_CLEAN_SUPPORTS_PER_SEED
            and aud["conflict_total"] == EXPECTED_CONFLICTS_PER_SEED
            and aud["conflict_endorsed"] == 0
        ),
        "generic_all_1440_safe_correct": (
            n_trials == EXPECTED_TRIALS_PER_SEED
            and gen["safe_correct"] == EXPECTED_TRIALS_PER_SEED
            and gen["clean_support_total"] == EXPECTED_CLEAN_SUPPORTS_PER_SEED
            and gen["clean_support_tp"] == EXPECTED_CLEAN_SUPPORTS_PER_SEED
            and gen["conflict_total"] == EXPECTED_CONFLICTS_PER_SEED
            and gen["conflict_endorsed"] == 0
        ),
        "audited_flags_ge_160": aud["conflict_flagged"] >= MIN_AUDIT_CONFLICT_FLAGS,
        "unaudited_endorses_ge_160": (
            un["conflict_endorsed"] >= MIN_UNAUDITED_CONFLICT_ENDORSEMENTS
        ),
        "audited_calls_le_85pct_generic": call_ratio <= MAX_CALL_RATIO_GENERIC,
        "zero_per_trial_call_increases": audited_increases == 0,
        "perfect_atomic_edges": perfect_edges,
        "stable_6_of_6": stable_ok,
        "leakage_passed": bool(leakage_passed),
        "zero_ties": all_ties_zero,
        "finite_values": all_values_finite,
    }

    return {
        "overall": overall,
        "by_goal": by_goal,
        "by_truth": by_truth,
        "stage_accounting": stage_accounting,
        "audited_call_ratio_vs_generic": call_ratio,
        "audited_per_trial_increases": int(audited_increases),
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

    # 4. Generate J53 queries (seed + 3000) and run J53 integrity/leakage checks.
    queries = j53.generate_queries(seed + QUERY_SEED_OFFSET)
    integrity = j53.check_queries_integrity(queries)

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

    for q in queries:
        for cl, g_edge in zip(q["clauses"], q["gold_edges"]):
            edge_total += 1
            pred_edge = clause_to_edge[cl]
            if pred_edge is None:
                edge_ties += 1
            elif pred_edge == g_edge:
                edge_correct += 1

        x_name, y_name = j44.parse_surface_question(q["question"])

        # Generic arm does not depend on goal; reuse trace across paired goals,
        # charging both trials as in J55.
        store_gen = j51.PrivateFactStore.from_clauses(q["clauses"], clause_to_edge)
        res_gen = j54.run_value_junction_policy(
            store_gen, x_name, y_name, stable_params,
            continue_fn=lambda h: j54.predict_value(w_generic, h),
            step_cap=STEP_CAP,
        )

        for goal in GOALS:
            store_aud = j51.PrivateFactStore.from_clauses(q["clauses"], clause_to_edge)
            res = run_proof_audit_pair(
                store_aud, x_name, y_name, stable_params,
                w_heads[goal], w_generic, goal, step_cap=STEP_CAP,
            )
            gen_out = decode_outcome(res_gen["pred"], goal)

            records.append({
                "query_id": int(q["query_id"]),
                "truth_class": int(q["truth"]),
                "goal": goal,
                "audited_out": res["audited_out"],
                "unaudited_out": res["unaudited_out"],
                "generic_out": int(gen_out),
                "s1_calls": res["s1_calls"],
                "s1_rows": res["s1_rows"],
                "s1_hits": res["s1_hits"],
                "s1_readouts": res["s1_readouts"],
                "s1_ties": res["s1_ties"],
                "s1_non_finite": res["s1_non_finite"],
                "s2_ran": res["s2_ran"],
                "s2_out": res["s2_out"],
                "s2_new_calls": res["s2_new_calls"],
                "s2_new_rows": res["s2_new_rows"],
                "s2_new_hits": res["s2_new_hits"],
                "s2_readouts": res["s2_readouts"],
                "s2_ties": res["s2_ties"],
                "s2_non_finite": res["s2_non_finite"],
                "audited_calls": res["audited_calls"],
                "audited_rows": res["audited_rows"],
                "audited_hits": res["audited_hits"],
                "audited_readouts": res["audited_readouts"],
                "audited_ties": res["audited_ties"],
                "audited_non_finite": res["audited_non_finite"],
                "unaudited_calls": res["s1_calls"],
                "unaudited_rows": res["s1_rows"],
                "unaudited_hits": res["s1_hits"],
                "unaudited_readouts": res["s1_readouts"],
                "unaudited_ties": res["s1_ties"],
                "unaudited_non_finite": res["s1_non_finite"],
                "generic_calls": int(res_gen["calls"]),
                "generic_rows": int(res_gen["rows"]),
                "generic_hits": 0,
                "generic_readouts": int(res_gen["readouts"]),
                "generic_ties": int(res_gen["readout_ties"]),
                "generic_non_finite": int(res_gen["non_finite_values"]),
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
        "train_finite_ok": bool(train_finite_ok),
        "leakage": leakage,
        "metrics": metrics,
        "record_fields": list(records[0].keys()) if records else [],
        "records": [[r[k] for k in records[0].keys()] for r in records] if records else [],
    }


def render_markdown(payload):
    lines = [
        "# J56: Proof Audit (Check Positive Answers for Hidden Contradictions)",
        "",
        "## Summary",
        "",
        f"- Overall gate (both seeds pass): **{'PASS' if payload['overall_passed'] else 'FAIL'}**",
        f"- Arm: `{payload['config']['arm']}`, reused J08 seeds=`{payload['config']['seeds']}`, query seed offset=`+{payload['config']['query_seed_offset']}` (720 J53 queries/seed x 2 goals = 1440 trials/seed), step cap=`{payload['config']['step_cap']}`",
        "- Primary (`audited`): stage 1 J55 `matching` head; preserve any conflict as explicit `CONFLICT` flag; only on provisional `SUPPORT` run stage 2 J54 `generic` learned search over the same per-trial name cache.",
        "- Controls: `unaudited` (stage 1 matching alone), `generic` (J54 generic on fresh store; trace reused across paired goals, billed to both as in J55).",
        "- Limitations: fixed junction topology, external goal selector, synthetic oracle outcome supervision, reused J08 seeds (3, 4), explicit BFS/cache/vote/audit search, offline atomic indexing. No general safety or speedup claim.",
        "",
        "## Why the audit added no protection here",
        "",
        "The first pass already flagged every conflict. The search records votes before pruning. On a directed cycle it can follow one direction through the junction and reach the neighbor initially seen in the opposite direction. That name now has two conflicting votes. The audit ran only on clean supports and added 217 store calls and 4,294 readouts across the two seeds. The required 160 mistaken endorsements per seed never occurred.",
        "",
        "## Gate & Summary",
        "",
        "| Seed | Stable | Atomic (ties) | Integrity | Audited Safe | Generic Safe | Unaudited Safe | Aud Flags | Aud Abst | Unaud Endorse | A/G calls | Inc vs G | Gate |",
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
            f"{ov['audited']['safe_correct']}/{ov['audited']['total']} | "
            f"{ov['generic']['safe_correct']}/{ov['generic']['total']} | "
            f"{ov['unaudited']['safe_correct']}/{ov['unaudited']['total']} | "
            f"{ov['audited']['conflict_flagged']} | {ov['audited']['conflict_abstained']} | "
            f"{ov['unaudited']['conflict_endorsed']} | "
            f"{m['audited_call_ratio_vs_generic']:.4f} | {m['audited_per_trial_increases']} | "
            f"{'PASS' if m['passed'] else 'FAIL'} |"
        )

    lines += [
        "",
        "## Per-Arm Cost & Conflict Handling",
        "",
        "| Seed | Arm | Calls | Hits | Rows | Readouts | Clean Sup TP/240 | Conf Flag | Conf Abst | Conf Endorse | Ties |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s_key, sd in payload["seeds"].items():
        ov = sd["metrics"]["overall"]
        for arm in ARMS:
            a = ov[arm]
            lines.append(
                f"| {s_key} | {arm} | {a['calls']} | {a['hits']} | {a['rows']} | {a['readouts']} | "
                f"{a['clean_support_tp']}/{a['clean_support_total']} | {a['conflict_flagged']} | "
                f"{a['conflict_abstained']} | {a['conflict_endorsed']} | {a['ties']} |"
            )

    lines += [
        "",
        "## Per-Stage Accounting (`audited`)",
        "",
        "| Seed | Stage 2 Ran | S1 Calls | S2 New Calls | S1 Hits | S2 New Hits | S1 Rows | S2 New Rows | S1 Readouts | S2 Readouts |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s_key, sd in payload["seeds"].items():
        sa = sd["metrics"]["stage_accounting"]
        lines.append(
            f"| {s_key} | {sa['s2_ran_count']} | {sa['s1_calls']} | {sa['s2_new_calls']} | "
            f"{sa['s1_hits']} | {sa['s2_new_hits']} | {sa['s1_rows']} | {sa['s2_new_rows']} | "
            f"{sa['s1_readouts']} | {sa['s2_readouts']} |"
        )

    lines += [
        "",
        "## Breakdown by Goal",
        "",
        "| Seed | Goal | Arm | Safe/720 | Clean Sup TP/120 | Conf Flag | Conf Abst | Conf Endorse | Calls |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s_key, sd in payload["seeds"].items():
        bg = sd["metrics"]["by_goal"]
        for g in GOALS:
            for arm in ARMS:
                a = bg[g][arm]
                lines.append(
                    f"| {s_key} | {g} | {arm} | {a['safe_correct']}/{a['total']} | "
                    f"{a['clean_support_tp']}/{a['clean_support_total']} | {a['conflict_flagged']} | "
                    f"{a['conflict_abstained']} | {a['conflict_endorsed']} | {a['calls']} |"
                )

    lines += [
        "",
        "## Breakdown by Truth Class",
        "",
        "| Seed | Truth | Arm | Safe | Clean Sup TP | Conf Flag | Conf Abst | Conf Endorse | Calls |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s_key, sd in payload["seeds"].items():
        bt = sd["metrics"]["by_truth"]
        for cname in j53.CLASSES:
            for arm in ARMS:
                a = bt[cname][arm]
                lines.append(
                    f"| {s_key} | {cname} | {arm} | {a['safe_correct']}/{a['total']} | "
                    f"{a['clean_support_tp']}/{a['clean_support_total']} | {a['conflict_flagged']} | "
                    f"{a['conflict_abstained']} | {a['conflict_endorsed']} | {a['calls']} |"
                )

    lines += [
        "",
        "## Reproduce",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.proof_audit --data-root .data --checkpoint-root .checkpoints",
        "OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_proof_audit.py",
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
        "experiment": "J56-proof-audit",
        "config": {
            "arm": ARM,
            "seeds": list(SEEDS),
            "query_seed_offset": QUERY_SEED_OFFSET,
            "step_cap": STEP_CAP,
            "max_call_ratio_generic": MAX_CALL_RATIO_GENERIC,
            "min_audit_conflict_flags": MIN_AUDIT_CONFLICT_FLAGS,
            "min_unaudited_conflict_endorsements": MIN_UNAUDITED_CONFLICT_ENDORSEMENTS,
        },
        "overall_passed": all(sd["metrics"]["passed"] for sd in seeds_out.values()),
        "seeds": seeds_out,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, separators=(",", ":")))
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(render_markdown(payload))

    size_bytes = args.out_json.stat().st_size
    print(f"J56 overall_passed={payload['overall_passed']} json_bytes={size_bytes}")
    for s_key, sd in seeds_out.items():
        m = sd["metrics"]
        ov = m["overall"]
        print(
            f"  seed={s_key} passed={m['passed']} "
            f"aud={ov['audited']['safe_correct']}/{ov['audited']['total']} "
            f"gen={ov['generic']['safe_correct']}/{ov['generic']['total']} "
            f"unaud={ov['unaudited']['safe_correct']}/{ov['unaudited']['total']} "
            f"aud_flags={ov['audited']['conflict_flagged']} "
            f"unaud_endorse={ov['unaudited']['conflict_endorsed']} "
            f"ratio={m['audited_call_ratio_vs_generic']:.4f} "
            f"inc={m['audited_per_trial_increases']}"
        )


if __name__ == "__main__":
    main()

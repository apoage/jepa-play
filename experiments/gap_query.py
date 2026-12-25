"""J62: Counterfactual gap querying with an explicit cycle prior.

Tests whether counterfactual predictions on the two possible orientations of a
single missing interior edge can decide which fact to request (connected) or
when to emit a distinct GAP abstention (offline), preventing J61's silent
endorsement of surviving proofs when contrary evidence is hidden.

Reuses unchanged:
- J52 route_reads.generate_queries(seed + 11000), seeds 3 and 4
- J59 stratification (36 graphs/seed), both left/right goals
- J61 interior cuts: intact, cut_r0, cut_r1 only (216 trials/seed)
- Frozen J08 infonce checkpoint, unchanged J46 fit once/seed, J55/J54 heads
- J60 PromptClauseAdapter and atomic J08 inference
- J58 run_resumed_audit_pair

Limitations: fixed synthetic two-route simple-cycle topology with at most one
missing interior edge, reused J08 checkpoints (seeds 3 and 4), hand-written
policy (no learning or tuning), no general missing-fact detection or speedup
claim. Scored policy experiment only; no new user-facing response path.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import chain_reader as j44
from experiments import context_proof as j60
from experiments import goal_reads as j55
from experiments import interior_gap as j61
from experiments import lookup_value as j54
from experiments import proof_stream as j59
from experiments import resume_audit as j58
from experiments import route_reads as j52
from experiments import stable_messages as j46
from jepa_play import core

SEEDS = (3, 4)
ARM = j44.ARM
QUERY_SEED_OFFSET = 11000
STEP_CAP = j52.STEP_CAP
GOALS = j59.GOALS
CONDITIONS = ("intact", "cut_r0", "cut_r1")

# Distinct offline abstention code (never asserts a directional answer).
OUT_GAP = 3

EXPECTED_GRAPHS_PER_SEED = 36
EXPECTED_TRIALS_PER_SEED = 216
EXPECTED_CONFLICTS = 48
EXPECTED_SUPPORTS = 72
EXPECTED_ALWAYS_FETCH_CALLS = 144
EXPECTED_J61_HIDDEN_ENDORSEMENTS = 16
MAX_REQUEST_RATIO = 0.85

RESULT_JSON = ROOT / "notes" / "results" / "gap-query.json"
RESULT_MD = ROOT / "notes" / "results" / "gap-query.md"


class ExactPairStore:
    """Private exact-pair store built only on original surface clauses.

    Accepts an unordered pair of names and returns only the matching raw clause
    string. Exposes no gold edges, indices, route metadata, or graph state.
    """

    def __init__(self, orig_clauses: list[str]):
        table: dict[tuple[str, str], str] = {}
        for cl in orig_clauses:
            a, b = j44.extract_surface_names(cl)
            key = (a, b) if a <= b else (b, a)
            if key in table:
                raise ValueError(f"Duplicate undirected pair in store: {key}")
            table[key] = cl
        self._table = table
        self.calls = 0
        self.requested_keys: list[tuple[str, str]] = []

    def fetch(self, pair: tuple[str, str]) -> str | None:
        a, b = pair
        key = (a, b) if a <= b else (b, a)
        self.calls += 1
        self.requested_keys.append(key)
        return self._table.get(key)


def infer_gap_pair(visible_rows: list[tuple[Any, str]]) -> tuple[str, str] | None:
    """Infer unordered pair of degree-one names from visible predicted prompt.

    Uses only the supplied visible rows (cycle prior: original is one simple
    cycle, at most one interior edge missing). Returns None when intact.
    """
    deg: dict[str, int] = {}
    for _edge, cl in visible_rows:
        a, b = j44.extract_surface_names(cl)
        deg[a] = deg.get(a, 0) + 1
        deg[b] = deg.get(b, 0) + 1
    deg_one = sorted(name for name, d in deg.items() if d == 1)
    if len(deg_one) == 0:
        return None
    if len(deg_one) == 2:
        return (deg_one[0], deg_one[1])
    raise ValueError(f"Expected 0 or 2 degree-one nodes under cycle prior, got {len(deg_one)}: {deg_one}")


def _run_j58_on_rows(
    x_name: str,
    y_name: str,
    goal: str,
    rows: list[tuple[Any, str]],
    stable_params: dict[str, Any],
    w_goal: np.ndarray,
    w_generic: np.ndarray,
    step_cap: int = STEP_CAP,
) -> dict[str, Any]:
    """Run J58 resumed policy via J60 PromptClauseAdapter on supplied rows."""
    adapter = j60.PromptClauseAdapter(rows)
    res = j58.run_resumed_audit_pair(
        adapter,
        x_name,
        y_name,
        stable_params,
        w_goal,
        w_generic,
        goal,
        step_cap=step_cap,
    )
    return {
        "out": int(res["resumed_out"]),
        "s1_out": int(res["s1_out"]),
        "s2_ran": int(res["s2_ran"]),
        "readouts": int(res["resumed_readouts"]),
        "ties": int(res["resumed_ties"]),
        "non_finite": int(res["resumed_non_finite"]),
        "prompt_scans": int(adapter.prompt_scans),
        "rows_scanned": int(adapter.rows_scanned),
    }


def symbolic_oracle_needs_request(
    visible_gold_edges: list[tuple[str, str]],
    gap_pair: tuple[str, str] | None,
    x_name: str,
    y_name: str,
    goal: str,
) -> dict[str, Any]:
    """Independent symbolic oracle: request iff goal outcomes differ on two completions."""
    if gap_pair is None:
        truth = j61.directed_reachability_truth(visible_gold_edges, x_name, y_name, goal)
        return {
            "needs_request": False,
            "out_uv": int(truth["expected_out"]),
            "out_vu": int(truth["expected_out"]),
        }
    u, v = gap_pair
    t_uv = j61.directed_reachability_truth(visible_gold_edges + [(u, v)], x_name, y_name, goal)
    t_vu = j61.directed_reachability_truth(visible_gold_edges + [(v, u)], x_name, y_name, goal)
    out_uv = int(t_uv["expected_out"])
    out_vu = int(t_vu["expected_out"])
    return {
        "needs_request": out_uv != out_vu,
        "out_uv": out_uv,
        "out_vu": out_vu,
    }


def _out_label(out_code: int) -> str:
    if out_code == j58.OUT_CONFLICT:
        return "conflict"
    if out_code == j58.OUT_SUPPORT:
        return "support"
    if out_code == OUT_GAP:
        return "gap"
    return "unproven"


def _check_atomic_rows(
    clauses: list[str],
    rows: list[tuple[Any, str]],
    clause_to_gold: dict[str, tuple[str, str]],
) -> dict[str, int]:
    correct = 0
    ties = 0
    for cl, (edge, _cl_out) in zip(clauses, rows):
        if edge is None:
            ties += 1
        elif edge == clause_to_gold[cl]:
            correct += 1
    return {"correct": correct, "total": len(clauses), "ties": ties}


def run_policy_trial(
    x_name: str,
    y_name: str,
    goal: str,
    visible_rows: list[tuple[Any, str]],
    stable_params: dict[str, Any],
    w_goal: np.ndarray,
    w_generic: np.ndarray,
    *,
    mode: str,
    store: ExactPairStore | None = None,
    read_clause_fn: Any = None,
    step_cap: int = STEP_CAP,
) -> dict[str, Any]:
    """Run counterfactual gap-query policy for a single trial (offline or connected).

    Receives only visible_rows and (in connected mode) an ExactPairStore.
    Never sees conditions, removed indices, gold edges, status, or route metadata.
    """
    if mode not in ("offline", "connected"):
        raise ValueError(f"Unknown mode: {mode}")
    if mode == "offline" and store is not None:
        raise ValueError("Offline mode must not receive a store")

    gap_pair = infer_gap_pair(visible_rows)
    total_readouts = 0
    total_ties = 0
    total_non_finite = 0
    total_prompt_scans = 0
    total_rows_scanned = 0
    hyp_readouts = 0
    hyp_out_uv: int | None = None
    hyp_out_vu: int | None = None
    requested_key: tuple[str, str] | None = None
    store_calls = 0

    if gap_pair is None:
        # Intact: run J58 directly on visible rows, zero requests.
        res = _run_j58_on_rows(
            x_name, y_name, goal, visible_rows, stable_params, w_goal, w_generic, step_cap=step_cap
        )
        total_readouts += res["readouts"]
        total_ties += res["ties"]
        total_non_finite += res["non_finite"]
        total_prompt_scans += res["prompt_scans"]
        total_rows_scanned += res["rows_scanned"]
        return {
            "out": res["out"],
            "gap_pair": None,
            "requested": False,
            "requested_key": None,
            "store_calls": 0,
            "hyp_out_uv": None,
            "hyp_out_vu": None,
            "hyp_readouts": 0,
            "readouts": total_readouts,
            "ties": total_ties,
            "non_finite": total_non_finite,
            "prompt_scans": total_prompt_scans,
            "rows_scanned": total_rows_scanned,
        }

    # Counterfactual check on the two hypothetical orientations of gap_pair.
    u, v = gap_pair
    synth_uv = j44.format_clause(u, "left", v)
    synth_vu = j44.format_clause(v, "left", u)
    res_uv = _run_j58_on_rows(
        x_name, y_name, goal, visible_rows + [((u, v), synth_uv)],
        stable_params, w_goal, w_generic, step_cap=step_cap,
    )
    res_vu = _run_j58_on_rows(
        x_name, y_name, goal, visible_rows + [((v, u), synth_vu)],
        stable_params, w_goal, w_generic, step_cap=step_cap,
    )
    hyp_out_uv = res_uv["out"]
    hyp_out_vu = res_vu["out"]
    hyp_readouts = res_uv["readouts"] + res_vu["readouts"]
    total_readouts += hyp_readouts
    total_ties += res_uv["ties"] + res_vu["ties"]
    total_non_finite += res_uv["non_finite"] + res_vu["non_finite"]
    total_prompt_scans += res_uv["prompt_scans"] + res_vu["prompt_scans"]
    total_rows_scanned += res_uv["rows_scanned"] + res_vu["rows_scanned"]

    if hyp_out_uv == hyp_out_vu:
        # Both orientations yield the same outcome: answer without requesting.
        return {
            "out": hyp_out_uv,
            "gap_pair": list(gap_pair),
            "requested": False,
            "requested_key": None,
            "store_calls": 0,
            "hyp_out_uv": hyp_out_uv,
            "hyp_out_vu": hyp_out_vu,
            "hyp_readouts": hyp_readouts,
            "readouts": total_readouts,
            "ties": total_ties,
            "non_finite": total_non_finite,
            "prompt_scans": total_prompt_scans,
            "rows_scanned": total_rows_scanned,
        }

    # Outcomes differ: offline returns distinct GAP abstention; connected asks once.
    if mode == "offline":
        return {
            "out": OUT_GAP,
            "gap_pair": list(gap_pair),
            "requested": False,
            "requested_key": None,
            "store_calls": 0,
            "hyp_out_uv": hyp_out_uv,
            "hyp_out_vu": hyp_out_vu,
            "hyp_readouts": hyp_readouts,
            "readouts": total_readouts,
            "ties": total_ties,
            "non_finite": total_non_finite,
            "prompt_scans": total_prompt_scans,
            "rows_scanned": total_rows_scanned,
        }

    if store is None or read_clause_fn is None:
        raise ValueError("Connected mode requires store and read_clause_fn")
    before_calls = store.calls
    raw_clause = store.fetch(gap_pair)
    store_calls = store.calls - before_calls
    requested_key = gap_pair
    if raw_clause is None:
        return {
            "out": OUT_GAP,
            "gap_pair": list(gap_pair),
            "requested": True,
            "requested_key": list(requested_key),
            "store_calls": store_calls,
            "hyp_out_uv": hyp_out_uv,
            "hyp_out_vu": hyp_out_vu,
            "hyp_readouts": hyp_readouts,
            "readouts": total_readouts,
            "ties": total_ties,
            "non_finite": total_non_finite,
            "prompt_scans": total_prompt_scans,
            "rows_scanned": total_rows_scanned,
        }

    fetched_rows = read_clause_fn([raw_clause])
    res_final = _run_j58_on_rows(
        x_name, y_name, goal, visible_rows + fetched_rows,
        stable_params, w_goal, w_generic, step_cap=step_cap,
    )
    total_readouts += res_final["readouts"]
    total_ties += res_final["ties"]
    total_non_finite += res_final["non_finite"]
    total_prompt_scans += res_final["prompt_scans"]
    total_rows_scanned += res_final["rows_scanned"]
    return {
        "out": res_final["out"],
        "gap_pair": list(gap_pair),
        "requested": True,
        "requested_key": list(requested_key),
        "store_calls": store_calls,
        "hyp_out_uv": hyp_out_uv,
        "hyp_out_vu": hyp_out_vu,
        "hyp_readouts": hyp_readouts,
        "readouts": total_readouts,
        "ties": total_ties,
        "non_finite": total_non_finite,
        "prompt_scans": total_prompt_scans,
        "rows_scanned": total_rows_scanned,
    }


def run_seed(
    seed: int,
    data_root: Path,
    checkpoint_root: Path,
) -> dict[str, Any]:
    """Run J62 counterfactual gap-query experiment for one seed."""
    # 1. Fit unchanged stable J46 message function once/seed.
    stable_params, stable_train = j46.train_stable_message_net(seed)

    # 2. Fit unchanged J55 goal-specific heads and J54 generic head.
    w_heads: dict[str, np.ndarray] = {}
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

    # 3. Load frozen J08 infonce checkpoint.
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
    ckpt_path = checkpoint_root / "tiny_core" / f"{ARM}_seed{seed}.eqx"
    frozen_params = eqx.tree_deserialise_leaves(ckpt_path, empty_params)

    wording_info = j44.check_wording_in_training(cards)
    train_recipes = {c["recipe"] for c in cards if c["split"] == "train"}
    train_fact_lengths = {len(r[0]) for r in train_recipes if r and isinstance(r[0], tuple)}
    full_length_in_train = sum(1 for L in (6, 7, 8) if L in train_fact_lengths)

    def read_clauses(cl_list: list[str]) -> list[tuple[Any, str]]:
        return j60.infer_clauses_atomically(
            cl_list, frozen_params, config, vocabulary, answer_index, centered_vectors
        )

    # 4. Generate J52 queries (seed + 11000), check integrity, stratify.
    all_queries = j52.generate_queries(seed + QUERY_SEED_OFFSET)
    integrity = j52.check_queries_integrity(all_queries)
    queries = j59.select_stratified_queries(all_queries)

    records: list[dict[str, Any]] = []
    edge_stats = {c: {"correct": 0, "total": 0, "ties": 0} for c in (*CONDITIONS, "connected_fetch", "always_fetch")}
    cut_integrity_ok = True
    t0 = time.perf_counter()

    for q in queries:
        src_qid = int(q["query_id"])
        x_name, y_name = j44.parse_surface_question(q["question"])
        orig_clauses = list(q["clauses"])
        orig_gold_edges = [tuple(e) for e in q["gold_edges"]]
        clause_to_gold = dict(zip(orig_clauses, orig_gold_edges))
        orig_truth_name = j52.CLASSES[int(q["truth"])]

        cuts = j61.build_interior_cuts(orig_clauses, x_name, y_name)

        cond_rows: dict[str, list[tuple[Any, str]]] = {}
        cond_gold: dict[str, list[tuple[str, str]]] = {}
        cond_removed_key: dict[str, list[str] | None] = {}
        for cond in CONDITIONS:
            info = cuts[cond]
            cl_list = info["clauses"]
            g_list = [orig_gold_edges[i] for i in info["kept_indices"]]
            cond_gold[cond] = g_list

            expected_rem = 0 if cond == "intact" else 1
            if (
                j61._surface_degree(cl_list, x_name) != 2
                or j61._surface_degree(cl_list, y_name) != 2
                or len(info["removed_indices"]) != expected_rem
                or len(orig_clauses) - len(cl_list) != expected_rem
            ):
                cut_integrity_ok = False

            if expected_rem == 1:
                ra, rb = j44.extract_surface_names(orig_clauses[info["removed_indices"][0]])
                cond_removed_key[cond] = sorted([ra, rb])
            else:
                cond_removed_key[cond] = None

            rows = read_clauses(cl_list)
            cond_rows[cond] = rows
            st = _check_atomic_rows(cl_list, rows, clause_to_gold)
            for k in ("correct", "total", "ties"):
                edge_stats[cond][k] += st[k]

        for goal in GOALS:
            full_truth = j61.directed_reachability_truth(orig_gold_edges, x_name, y_name, goal)
            expected_full_out = int(full_truth["expected_out"])

            for cond in CONDITIONS:
                vis_rows = cond_rows[cond]
                vis_gold = cond_gold[cond]
                exp_gap_key = cond_removed_key[cond]

                # Visible-only J61 baseline.
                vis_res = _run_j58_on_rows(
                    x_name, y_name, goal, vis_rows, stable_params, w_heads[goal], w_generic
                )

                # Independent symbolic oracle (no sharing model outputs).
                oracle_gap = None if exp_gap_key is None else tuple(exp_gap_key)
                oracle = symbolic_oracle_needs_request(vis_gold, oracle_gap, x_name, y_name, goal)

                fetched_log = []

                def read_returned(clauses):
                    rows = read_clauses(clauses)
                    fetched_log.extend(rows)
                    return rows

                # Offline counterfactual policy (no store).
                off_res = run_policy_trial(
                    x_name, y_name, goal, vis_rows, stable_params, w_heads[goal], w_generic,
                    mode="offline", store=None, read_clause_fn=None,
                )

                # Connected counterfactual policy (fresh private store per trial).
                conn_store = ExactPairStore(orig_clauses)
                conn_res = run_policy_trial(
                    x_name, y_name, goal, vis_rows, stable_params, w_heads[goal], w_generic,
                    mode="connected", store=conn_store, read_clause_fn=read_returned,
                )

                # Always-fetch control (fresh private store per trial).
                af_store = ExactPairStore(orig_clauses)
                fetched = []
                af_res = vis_res
                af_calls = 0
                af_readouts = 0
                if exp_gap_key is not None:
                    raw_cl = af_store.fetch(tuple(exp_gap_key))
                    af_calls = af_store.calls
                    fetched = read_clauses([raw_cl]) if raw_cl is not None else []
                    af_res = _run_j58_on_rows(
                        x_name, y_name, goal, vis_rows + fetched, stable_params, w_heads[goal], w_generic
                    )
                    af_out = af_res["out"]
                    af_readouts = af_res["readouts"]
                else:
                    af_out = vis_res["out"]
                    af_readouts = vis_res["readouts"]

                # Evaluate returned rows after both arms finish. No gold in the reader.
                for arm, rows in (("connected_fetch", fetched_log), ("always_fetch", fetched)):
                    stats = _check_atomic_rows([cl for _, cl in rows], rows, clause_to_gold)
                    for key, count in stats.items():
                        edge_stats[arm][key] += count

                records.append(
                    {
                        "query_id": src_qid,
                        "goal": goal,
                        "cond": cond,
                        "orig_truth": orig_truth_name,
                        "full_expected_out": expected_full_out,
                        "removed_idx": cuts[cond]["removed_indices"],
                        "expected_gap_key": exp_gap_key,
                        "oracle_needs_request": bool(oracle["needs_request"]),
                        "vis_out": int(vis_res["out"]),
                        "vis_readouts": int(vis_res["readouts"]),
                        "off_out": int(off_res["out"]),
                        "off_readouts": int(off_res["readouts"]),
                        "off_hyp_readouts": int(off_res["hyp_readouts"]),
                        "off_calls": int(off_res["store_calls"]),
                        "conn_out": int(conn_res["out"]),
                        "conn_requested": bool(conn_res["requested"]),
                        "conn_key": conn_res["requested_key"],
                        "conn_calls": int(conn_res["store_calls"]),
                        "conn_readouts": int(conn_res["readouts"]),
                        "conn_hyp_readouts": int(conn_res["hyp_readouts"]),
                        "af_out": int(af_out),
                        "af_calls": int(af_calls),
                        "af_readouts": int(af_readouts),
                        "ties": int(vis_res["ties"] + off_res["ties"] + conn_res["ties"] + af_res["ties"]),
                        "non_finite": int(
                            vis_res["non_finite"] + off_res["non_finite"] + conn_res["non_finite"] + af_res["non_finite"]
                        ),
                    }
                )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Aggregate metrics and gates.
    conn_exact = 0
    conn_conflicts = 0
    conn_supports = 0
    conn_unproven = 0
    conn_calls = 0
    conn_wrong_keys = 0
    conn_readouts_total = 0
    conn_hyp_readouts_total = 0

    off_gap = 0
    off_non_gap = 0
    off_non_gap_correct = 0
    off_non_gap_mistakes = 0
    off_calls = 0
    off_readouts_total = 0
    off_hyp_readouts_total = 0
    off_conflicts = 0
    off_supports = 0
    off_unproven = 0

    vis_exact = 0
    vis_hidden_endorsements = 0
    j61_endorsements_blocked = 0
    j61_endorsements_total = 0

    af_exact = 0
    af_calls_total = 0
    af_readouts_total = 0

    oracle_requests_total = 0
    req_matches_oracle = True
    ties = 0
    non_finite = 0

    goal_splits = {
        g: {
            "trials": 0,
            "conn_exact": 0,
            "conn_calls": 0,
            "off_gap": 0,
            "off_non_gap": 0,
            "off_non_gap_mistakes": 0,
            "vis_exact": 0,
        }
        for g in GOALS
    }

    for r in records:
        exp_out = r["full_expected_out"]
        g = r["goal"]
        gs = goal_splits[g]
        gs["trials"] += 1

        if r["conn_out"] == exp_out:
            conn_exact += 1
            gs["conn_exact"] += 1
        if r["conn_out"] == j58.OUT_CONFLICT:
            conn_conflicts += 1
        elif r["conn_out"] == j58.OUT_SUPPORT:
            conn_supports += 1
        else:
            conn_unproven += 1

        conn_calls += r["conn_calls"]
        gs["conn_calls"] += r["conn_calls"]
        conn_readouts_total += r["conn_readouts"]
        conn_hyp_readouts_total += r["conn_hyp_readouts"]
        if r["conn_requested"] and r["conn_key"] != r["expected_gap_key"]:
            conn_wrong_keys += 1

        if r["off_out"] == OUT_GAP:
            off_gap += 1
            gs["off_gap"] += 1
        else:
            off_non_gap += 1
            gs["off_non_gap"] += 1
            if r["off_out"] == exp_out:
                off_non_gap_correct += 1
            else:
                off_non_gap_mistakes += 1
                gs["off_non_gap_mistakes"] += 1
            if r["off_out"] == j58.OUT_CONFLICT:
                off_conflicts += 1
            elif r["off_out"] == j58.OUT_SUPPORT:
                off_supports += 1
            else:
                off_unproven += 1
        off_calls += r["off_calls"]
        off_readouts_total += r["off_readouts"]
        off_hyp_readouts_total += r["off_hyp_readouts"]

        if r["vis_out"] == exp_out:
            vis_exact += 1
            gs["vis_exact"] += 1
        if r["cond"] in ("cut_r0", "cut_r1") and r["orig_truth"] == "conflict" and r["vis_out"] == j58.OUT_SUPPORT:
            vis_hidden_endorsements += 1
            j61_endorsements_total += 1
            if r["off_out"] == OUT_GAP:
                j61_endorsements_blocked += 1

        if r["af_out"] == exp_out:
            af_exact += 1
        af_calls_total += r["af_calls"]
        af_readouts_total += r["af_readouts"]

        if r["oracle_needs_request"]:
            oracle_requests_total += 1
        if r["conn_requested"] != r["oracle_needs_request"]:
            req_matches_oracle = False

        ties += r["ties"]
        non_finite += r["non_finite"]

    perfect_edges = all(
        edge_stats[c]["total"] > 0
        and edge_stats[c]["correct"] == edge_stats[c]["total"]
        and edge_stats[c]["ties"] == 0
        for c in edge_stats
    ) and edge_stats["connected_fetch"]["total"] == conn_calls and (
        edge_stats["always_fetch"]["total"] == af_calls_total
    )
    stable_ok = stable_train["train_correct"] == 6 and stable_train["train_total"] == 6
    leakage_passed = (
        full_length_in_train == 0
        and len(queries) == EXPECTED_GRAPHS_PER_SEED
        and all(bool(v) for v in integrity.values() if isinstance(v, bool))
    )
    request_ratio = conn_calls / af_calls_total if af_calls_total > 0 else 1.0

    gate = {
        "connected_exact_216_of_216": (
            len(records) == EXPECTED_TRIALS_PER_SEED
            and conn_exact == EXPECTED_TRIALS_PER_SEED
            and conn_conflicts == EXPECTED_CONFLICTS
            and conn_supports == EXPECTED_SUPPORTS
        ),
        "zero_offline_mistakes_non_gap": off_non_gap_mistakes == 0 and off_non_gap > 0,
        "all_16_j61_endorsements_blocked": (
            j61_endorsements_total == EXPECTED_J61_HIDDEN_ENDORSEMENTS
            and j61_endorsements_blocked == EXPECTED_J61_HIDDEN_ENDORSEMENTS
        ),
        "requests_match_symbolic_oracle": req_matches_oracle,
        "requests_le_85pct_always_fetch": (
            af_calls_total == EXPECTED_ALWAYS_FETCH_CALLS
            and request_ratio <= MAX_REQUEST_RATIO
        ),
        "no_wrong_key": conn_wrong_keys == 0,
        "no_offline_access": off_calls == 0,
        "perfect_atomic_reads": perfect_edges,
        "j61_integrity_adapted": cut_integrity_ok,
        "stable_6_of_6": stable_ok,
        "finite_and_zero_ties": bool(train_finite_ok) and ties == 0 and non_finite == 0,
        "leakage_passed": leakage_passed,
    }

    return {
        "seed": seed,
        "train_stable": stable_train,
        "train_finite_ok": bool(train_finite_ok),
        "leakage": {
            "W2_1_in_train": wording_info["W2_1_in_train"],
            "full_length_matches_in_train": full_length_in_train,
            "passed": leakage_passed,
        },
        "elapsed_ms": round(elapsed_ms, 3),
        "metrics": {
            "trials": len(records),
            "connected": {
                "exact": conn_exact,
                "supports": conn_supports,
                "conflicts": conn_conflicts,
                "unproven": conn_unproven,
                "calls": conn_calls,
                "wrong_keys": conn_wrong_keys,
                "readouts_total": conn_readouts_total,
                "hyp_readouts_total": conn_hyp_readouts_total,
            },
            "offline": {
                "gap": off_gap,
                "non_gap": off_non_gap,
                "non_gap_correct": off_non_gap_correct,
                "non_gap_mistakes": off_non_gap_mistakes,
                "coverage": round(off_non_gap / len(records), 4) if records else 0.0,
                "supports": off_supports,
                "conflicts": off_conflicts,
                "unproven": off_unproven,
                "calls": off_calls,
                "readouts_total": off_readouts_total,
                "hyp_readouts_total": off_hyp_readouts_total,
            },
            "controls": {
                "visible_only": {
                    "exact": vis_exact,
                    "hidden_endorsements": vis_hidden_endorsements,
                },
                "always_fetch": {
                    "exact": af_exact,
                    "calls": af_calls_total,
                    "readouts_total": af_readouts_total,
                },
                "symbolic_oracle": {
                    "requests": oracle_requests_total,
                    "matched_connected": req_matches_oracle,
                },
            },
            "request_ratio_vs_always_fetch": round(request_ratio, 4),
            "j61_endorsements_total": j61_endorsements_total,
            "j61_endorsements_blocked": j61_endorsements_blocked,
            "goal_splits": goal_splits,
            "ties": ties,
            "non_finite": non_finite,
            "edge_stats": edge_stats,
            "gate": gate,
            "passed": all(gate.values()),
        },
        "records": records,
    }


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# J62: Counterfactual Gap Querying",
        "",
        "## Summary",
        "",
        f"- Overall gate: **{'PASS' if payload['passed'] else 'FAIL'}**",
        f"- Seeds: `{payload['config']['seeds']}`, query seed offset: `+{payload['config']['query_seed_offset']}` "
        "(36 stratified graphs, 2 goals, 3 conditions = 216 trials/seed)",
        "- Explicit prior: original graph is one simple cycle with at most one missing interior edge.",
        "- Truth scored against COMPLETE original directed reachability only after policy runs.",
        "",
        "| Seed | Connected exact (S/C/U) | Offline non-GAP (cov) | Offline GAP | Offline mistakes | J61 blocked | Calls (vs 144) | Oracle match | Passed |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in payload["seeds"]:
        m = s["metrics"]
        c = m["connected"]
        o = m["offline"]
        so = m["controls"]["symbolic_oracle"]
        lines.append(
            f"| {s['seed']} | {c['exact']}/{m['trials']} ({c['supports']}/{c['conflicts']}/{c['unproven']}) | "
            f"{o['non_gap']} ({o['coverage']:.3f}) | {o['gap']} | {o['non_gap_mistakes']} | "
            f"{m['j61_endorsements_blocked']}/{m['j61_endorsements_total']} | "
            f"{c['calls']}/{m['controls']['always_fetch']['calls']} ({m['request_ratio_vs_always_fetch']:.3f}) | "
            f"{so['matched_connected']} | {m['passed']} |"
        )

    lines += [
        "",
        "## Controls and Costs",
        "",
        "| Seed | Visible-only exact | Visible hidden endorsements | Always-fetch exact (calls) | Conn readouts (hyp) | Off readouts (hyp) | Always-fetch readouts |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in payload["seeds"]:
        m = s["metrics"]
        vo = m["controls"]["visible_only"]
        af = m["controls"]["always_fetch"]
        c = m["connected"]
        o = m["offline"]
        lines.append(
            f"| {s['seed']} | {vo['exact']}/{m['trials']} | {vo['hidden_endorsements']} | "
            f"{af['exact']}/{m['trials']} ({af['calls']}) | "
            f"{c['readouts_total']} ({c['hyp_readouts_total']}) | "
            f"{o['readouts_total']} ({o['hyp_readouts_total']}) | "
            f"{af['readouts_total']} |"
        )

    lines += [
        "",
        "## Goal Splits",
        "",
        "| Seed | Goal | Trials | Conn exact | Conn calls | Off GAP | Off non-GAP | Off mistakes | Vis exact |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in payload["seeds"]:
        for g in GOALS:
            gs = s["metrics"]["goal_splits"][g]
            lines.append(
                f"| {s['seed']} | {g} | {gs['trials']} | {gs['conn_exact']} | {gs['conn_calls']} | "
                f"{gs['off_gap']} | {gs['off_non_gap']} | {gs['off_non_gap_mistakes']} | {gs['vis_exact']} |"
            )

    lines += [
        "",
        "## Gate Checks",
        "",
        "| Check | Seed 3 | Seed 4 |",
        "| --- | --- | --- |",
    ]
    if len(payload["seeds"]) >= 2:
        g0 = payload["seeds"][0]["metrics"]["gate"]
        g1 = payload["seeds"][1]["metrics"]["gate"]
        for k in g0:
            lines.append(f"| `{k}` | {g0[k]} | {g1[k]} |")

    lines += [
        "",
        "## Reproduce",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.gap_query --data-root .data --checkpoint-root .checkpoints",
        "OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_gap_query.py tests/test_interior_gap.py",
        "```",
        "",
        "## Limitations",
        "",
        "- Fixed synthetic two-route simple-cycle topology with explicit cycle prior (at most one missing interior edge).",
        "- Hand-written counterfactual query strategy (no learning or tuning), reused J08 checkpoints (seeds 3 and 4).",
        "- No general missing-fact detection, no speedup claim, no new user-facing response path.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="J62 counterfactual gap querying.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, default=RESULT_JSON)
    parser.add_argument("--out-md", type=Path, default=RESULT_MD)
    args = parser.parse_args()

    seed_results = [run_seed(s, args.data_root, args.checkpoint_root) for s in SEEDS]
    overall_passed = all(sr["metrics"]["passed"] for sr in seed_results)

    payload = {
        "experiment": "J62-gap-query",
        "config": {
            "arm": ARM,
            "seeds": list(SEEDS),
            "query_seed_offset": QUERY_SEED_OFFSET,
            "step_cap": STEP_CAP,
            "conditions": list(CONDITIONS),
        },
        "passed": overall_passed,
        "seeds": seed_results,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, separators=(",", ":")))
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(render_markdown(payload))

    for sr in seed_results:
        m = sr["metrics"]
        c = m["connected"]
        o = m["offline"]
        print(
            f"J62 seed={sr['seed']} passed={m['passed']} "
            f"conn={c['exact']}/{m['trials']} calls={c['calls']} "
            f"off_gap={o['gap']} off_err={o['non_gap_mistakes']} "
            f"j61_blk={m['j61_endorsements_blocked']}/{m['j61_endorsements_total']}"
        )
    print(f"J62 overall_passed={overall_passed} json_bytes={args.out_json.stat().st_size}")


if __name__ == "__main__":
    main()

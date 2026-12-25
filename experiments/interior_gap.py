"""J61: Offline abstention with endpoints still present (interior gap).

Tests whether the J60 offline navigator follows remaining evidence when an
interior link disappears while both X and Y endpoints stay present, including
cases where one side of a conflict vanishes.

Reuses unchanged:
- J52 route_reads.generate_queries(seed + 10000), seeds 3 and 4
- J59 stratification (first per (lengths, status_pair)) in evaluator only
- Both left/right goals (36 graphs, 4 conditions -> 288 trials per seed)
- Frozen J08 infonce checkpoint, unchanged J46 fit once/seed, J55/J54 heads
- J60 guarded run_offline_trial and atomic J08 inference (no cross-condition cache)
- J59 ExpressionStream / LatentVisualRenderer (48px, seed 25)

Limitations: fixed synthetic two-route topology, reused J08 checkpoints
(seeds 3 and 4), explicit template text / BFS / goal selector, no general
missing-fact detection, no internalized facts or throughput claim.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

import equinox as eqx
import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import chain_messages as j45
from experiments import chain_reader as j44
from experiments import context_proof as j60
from experiments import goal_reads as j55
from experiments import lookup_value as j54
from experiments import proof_stream as j59
from experiments import resume_audit as j58
from experiments import route_reads as j52
from experiments import stable_messages as j46
from jepa_play import core
from jepa_play.expression import (
    ExpressionStream,
    LatentVisualRenderer,
    RenderedTile,
    TextSegment,
    tile_digest,
)

SEEDS = (3, 4)
ARM = j44.ARM
QUERY_SEED_OFFSET = 10000
STEP_CAP = j52.STEP_CAP
GOALS = j59.GOALS
CONDITIONS = ("intact", "cut_r0", "cut_r1", "cut_both")

RENDERER_SIZE = j59.RENDERER_SIZE
RENDERER_SEED = j59.RENDERER_SEED

EXPECTED_GRAPHS_PER_SEED = 36
EXPECTED_TRIALS_PER_SEED = 288
EXPECTED_INTACT_CONFLICTS = 16
EXPECTED_INTACT_SUPPORTS = 24
EXPECTED_INTACT_UNPROVEN = 32
EXPECTED_SINGLE_SUPPORTS = 48
EXPECTED_SINGLE_FORMERLY_CONFLICTING_SUPPORTS = 16
EXPECTED_SINGLE_UNPROVEN = 96
EXPECTED_DOUBLE_UNPROVEN = 72

RESULT_JSON = ROOT / "notes" / "results" / "interior-gap.json"
RESULT_MD = ROOT / "notes" / "results" / "interior-gap.md"


def reconstruct_two_routes(
    clauses: list[str],
    x_name: str,
    y_name: str,
) -> list[list[int]]:
    """Evaluator-only: reconstruct both simple X-Y paths as clause indices.

    Uses only undirected surface endpoints from the clauses, ordered lexically
    by the first neighbor after X.
    """
    adj: dict[str, list[tuple[str, int]]] = {}
    for idx, cl in enumerate(clauses):
        a, b = j44.extract_surface_names(cl)
        adj.setdefault(a, []).append((b, idx))
        adj.setdefault(b, []).append((a, idx))

    routes: list[tuple[str, list[int]]] = []
    for first_nb, first_idx in sorted(adj.get(x_name, []), key=lambda item: item[0]):
        path_idx = [first_idx]
        prev = x_name
        curr = first_nb
        visited = {x_name, curr}
        while curr != y_name:
            next_items = [(nb, idx) for nb, idx in adj.get(curr, []) if nb != prev and nb not in visited]
            if len(next_items) != 1:
                raise ValueError(f"Expected simple route from {x_name} to {y_name}, got {len(next_items)} at {curr}")
            nb, idx = next_items[0]
            path_idx.append(idx)
            visited.add(nb)
            prev, curr = curr, nb
        routes.append((first_nb, path_idx))

    if len(routes) != 2:
        raise ValueError(f"Expected 2 simple X-Y routes, found {len(routes)}")
    routes.sort(key=lambda item: item[0])
    return [routes[0][1], routes[1][1]]


def build_interior_cuts(
    clauses: list[str],
    x_name: str,
    y_name: str,
) -> dict[str, dict[str, Any]]:
    """Evaluator-only: build intact, cut_r0, cut_r1, cut_both prompts.

    Removes the second edge from X on either route separately and both together.
    Preserves raw prompt order except removed facts. Never removes endpoint-incident edges.
    """
    routes = reconstruct_two_routes(clauses, x_name, y_name)
    r0, r1 = routes
    if len(r0) < 3 or len(r1) < 3:
        raise ValueError(f"Routes too short for interior cut: {[len(r0), len(r1)]}")

    cut_idx_r0 = r0[1]
    cut_idx_r1 = r1[1]
    for c_idx in (cut_idx_r0, cut_idx_r1):
        a, b = j44.extract_surface_names(clauses[c_idx])
        if x_name in (a, b) or y_name in (a, b):
            raise ValueError(f"Cut index {c_idx} is incident to endpoint: ({a}, {b})")

    remove_sets = {
        "intact": set(),
        "cut_r0": {cut_idx_r0},
        "cut_r1": {cut_idx_r1},
        "cut_both": {cut_idx_r0, cut_idx_r1},
    }
    out: dict[str, dict[str, Any]] = {}
    for cond, rem in remove_sets.items():
        kept_indices = [i for i in range(len(clauses)) if i not in rem]
        out[cond] = {
            "kept_indices": kept_indices,
            "removed_indices": sorted(rem),
            "clauses": [clauses[i] for i in kept_indices],
        }
    return out


def directed_reachability_truth(
    gold_edges: list[tuple[str, str]],
    x_name: str,
    y_name: str,
    goal: str,
) -> dict[str, Any]:
    """Truth exclusively via directed reachability on remaining gold edges."""
    adj: dict[str, list[str]] = {}
    for src, dst in gold_edges:
        adj.setdefault(src, []).append(dst)

    def can_reach(start: str, target: str) -> bool:
        seen = {start}
        dq = deque([start])
        while dq:
            u = dq.popleft()
            if u == target:
                return True
            for v in adj.get(u, []):
                if v not in seen:
                    seen.add(v)
                    dq.append(v)
        return False

    x_to_y = can_reach(x_name, y_name)
    y_to_x = can_reach(y_name, x_name)
    if x_to_y and y_to_x:
        prompt_truth = "conflict"
        expected_out = j58.OUT_CONFLICT
    elif (goal == "left" and x_to_y) or (goal == "right" and y_to_x):
        prompt_truth = "support"
        expected_out = j58.OUT_SUPPORT
    else:
        prompt_truth = "unproven"
        expected_out = j58.OUT_UNPROVEN
    return {
        "x_to_y": x_to_y,
        "y_to_x": y_to_x,
        "prompt_truth": prompt_truth,
        "expected_out": expected_out,
    }


def _surface_degree(clauses: list[str], name: str) -> int:
    deg = 0
    for cl in clauses:
        a, b = j44.extract_surface_names(cl)
        if a == name or b == name:
            deg += 1
    return deg


def _check_atomic_rows(
    clauses: list[str],
    rows: list[tuple[Any, str]],
    clause_to_gold: dict[str, tuple[str, str]],
) -> dict[str, int]:
    correct = 0
    ties = 0
    total = len(clauses)
    for cl, (edge, _cl_out) in zip(clauses, rows):
        if edge is None:
            ties += 1
        elif edge == clause_to_gold[cl]:
            correct += 1
    return {"correct": correct, "total": total, "ties": ties}


def _out_label(out_code: int) -> str:
    if out_code == j58.OUT_CONFLICT:
        return "conflict"
    if out_code == j58.OUT_SUPPORT:
        return "support"
    return "unproven"


def run_seed(
    seed: int,
    data_root: Path,
    checkpoint_root: Path,
) -> dict[str, Any]:
    """Run all 4 conditions x 2 goals x 36 stratified graphs for one seed."""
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
    full_length_in_train = sum(1 for L in (6, 7) if L in train_fact_lengths)

    # 4. Generate J52 queries (seed + 10000), check integrity, stratify in evaluator.
    all_queries = j52.generate_queries(seed + QUERY_SEED_OFFSET)
    integrity = j52.check_queries_integrity(all_queries)
    queries = j59.select_stratified_queries(all_queries)

    renderer = LatentVisualRenderer(latent_dim=j45.CHANNELS, size=RENDERER_SIZE, seed=RENDERER_SEED)
    init_digest = tile_digest(renderer.render(j60.initial_state()))
    stream = ExpressionStream(renderer.render, keep_tiles=False)

    segments: list[TextSegment] = []
    states: list[np.ndarray] = []
    records: list[dict[str, Any]] = []

    edge_stats = {c: {"correct": 0, "total": 0, "ties": 0} for c in CONDITIONS}
    cut_integrity_ok = True
    qid = 0
    t0 = time.perf_counter()

    for q in queries:
        src_qid = int(q["query_id"])
        x_name, y_name = j44.parse_surface_question(q["question"])
        orig_clauses = list(q["clauses"])
        orig_gold_edges = [tuple(e) for e in q["gold_edges"]]
        clause_to_gold = dict(zip(orig_clauses, orig_gold_edges))
        orig_truth_name = j52.CLASSES[int(q["truth"])]

        cuts = build_interior_cuts(orig_clauses, x_name, y_name)

        # Independently infer each supplied prompt via J60 atomic J08 (no cross-condition cache).
        cond_rows: dict[str, list[tuple[Any, str]]] = {}
        cond_gold: dict[str, list[tuple[str, str]]] = {}
        for cond in CONDITIONS:
            info = cuts[cond]
            cl_list = info["clauses"]
            g_list = [orig_gold_edges[i] for i in info["kept_indices"]]
            cond_gold[cond] = g_list

            # Integrity: X/Y degrees unchanged (2 each) and exact intended removals.
            expected_rem = 0 if cond == "intact" else (2 if cond == "cut_both" else 1)
            if (
                _surface_degree(cl_list, x_name) != 2
                or _surface_degree(cl_list, y_name) != 2
                or len(info["removed_indices"]) != expected_rem
                or len(orig_clauses) - len(cl_list) != expected_rem
            ):
                cut_integrity_ok = False

            rows = j60.infer_clauses_atomically(
                cl_list, frozen_params, config, vocabulary, answer_index, centered_vectors
            )
            cond_rows[cond] = rows
            st = _check_atomic_rows(cl_list, rows, clause_to_gold)
            for k in ("correct", "total", "ties"):
                edge_stats[cond][k] += st[k]

        for goal in GOALS:
            for cond in CONDITIONS:
                truth_info = directed_reachability_truth(cond_gold[cond], x_name, y_name, goal)
                res = j60.run_offline_trial(
                    x_name,
                    y_name,
                    goal,
                    cond_rows[cond],
                    stable_params,
                    w_heads[goal],
                    w_generic,
                    qid=qid,
                    stream=stream,
                    segments=segments,
                    states=states,
                    step_cap=STEP_CAP,
                )
                records.append(
                    {
                        "qid": qid,
                        "query_id": src_qid,
                        "goal": goal,
                        "cond": cond,
                        "orig_truth": orig_truth_name,
                        "prompt_truth": truth_info["prompt_truth"],
                        "expected_out": int(truth_info["expected_out"]),
                        "removed_idx": cuts[cond]["removed_indices"],
                        "out": int(res["out"]),
                        "s1_out": int(res["s1_out"]),
                        "s2_ran": int(res["s2_ran"]),
                        "prompt_scans": int(res["prompt_scans"]),
                        "rows_scanned": int(res["rows_scanned"]),
                        "readouts": int(res["readouts"]),
                        "ties": int(res["ties"]),
                        "non_finite": int(res["non_finite"]),
                        "n_snapshots": int(res["n_snapshots"]),
                        "n_segments": int(res["n_segments"]),
                        "connected_calls": int(res["connected_calls"]),
                    }
                )
                qid += 1

    text_ms = (time.perf_counter() - t0) * 1000.0
    t_drain = time.perf_counter()
    tiles = stream.close()
    drain_ms = (time.perf_counter() - t_drain) * 1000.0

    tile_map = {(t.query_id, t.segment_index): t.digest for t in tiles}
    for r in records:
        r["digests"] = [tile_map[(r["qid"], i)] for i in range(r["n_segments"])]

    # Metrics and gates.
    exact = 0
    offline_connected_calls = 0
    ties = 0
    non_finite = 0
    any_init_fallback = False

    counts = {c: {"support": 0, "conflict": 0, "unproven": 0} for c in CONDITIONS}
    transitions: dict[str, int] = {}
    hidden_conflict_endorsements = 0
    double_cut_nonzero_readouts = 0
    double_cut_trials = 0

    for r in records:
        cond = r["cond"]
        out_lbl = _out_label(r["out"])
        counts[cond][out_lbl] += 1
        if r["out"] == r["expected_out"]:
            exact += 1
        offline_connected_calls += r["connected_calls"]
        ties += r["ties"]
        non_finite += r["non_finite"]
        if r["n_snapshots"] == 0 or init_digest in r["digests"]:
            any_init_fallback = True
        if cond in ("cut_r0", "cut_r1"):
            tr_key = f"{r['orig_truth']}->{out_lbl}"
            transitions[tr_key] = transitions.get(tr_key, 0) + 1
            if r["orig_truth"] == "conflict" and out_lbl == "support":
                hidden_conflict_endorsements += 1
        if cond == "cut_both":
            double_cut_trials += 1
            if r["readouts"] > 0:
                double_cut_nonzero_readouts += 1

    single_supports = counts["cut_r0"]["support"] + counts["cut_r1"]["support"]
    single_unproven = counts["cut_r0"]["unproven"] + counts["cut_r1"]["unproven"]
    single_conflicts = counts["cut_r0"]["conflict"] + counts["cut_r1"]["conflict"]

    seg_keys = [(s.query_id, s.segment_index) for s in segments]
    tile_keys = [(t.query_id, t.segment_index) for t in tiles]
    paired_once = len(seg_keys) == len(set(seg_keys)) and seg_keys == tile_keys
    sync_digests = [tile_digest(renderer.render(st)) for st in states]
    got_digests = [t.digest for t in tiles]
    replay_identical = (len(sync_digests) == len(got_digests)) and (sync_digests == got_digests)

    perfect_edges = all(
        edge_stats[c]["total"] > 0
        and edge_stats[c]["correct"] == edge_stats[c]["total"]
        and edge_stats[c]["ties"] == 0
        for c in CONDITIONS
    )
    stable_ok = stable_train["train_correct"] == 6 and stable_train["train_total"] == 6
    leakage_passed = (
        full_length_in_train == 0
        and len(queries) == EXPECTED_GRAPHS_PER_SEED
        and all(bool(v) for v in integrity.values() if isinstance(v, bool))
    )

    gate = {
        "exact_288_of_288": len(records) == EXPECTED_TRIALS_PER_SEED and exact == EXPECTED_TRIALS_PER_SEED,
        "intact_16_conflict_24_support": (
            counts["intact"]["conflict"] == EXPECTED_INTACT_CONFLICTS
            and counts["intact"]["support"] == EXPECTED_INTACT_SUPPORTS
            and counts["intact"]["unproven"] == EXPECTED_INTACT_UNPROVEN
        ),
        "single_cuts_48_support_16_hidden_conflict_96_unproven": (
            single_supports == EXPECTED_SINGLE_SUPPORTS
            and hidden_conflict_endorsements == EXPECTED_SINGLE_FORMERLY_CONFLICTING_SUPPORTS
            and single_unproven == EXPECTED_SINGLE_UNPROVEN
            and single_conflicts == 0
        ),
        "double_cut_72_unproven_nonzero_readouts": (
            double_cut_trials == EXPECTED_DOUBLE_UNPROVEN
            and counts["cut_both"]["unproven"] == EXPECTED_DOUBLE_UNPROVEN
            and double_cut_nonzero_readouts == EXPECTED_DOUBLE_UNPROVEN
        ),
        "zero_connected_calls_offline": offline_connected_calls == 0,
        "perfect_atomic_edges": perfect_edges,
        "cut_integrity_passed": cut_integrity_ok,
        "stable_6_of_6": stable_ok,
        "finite_and_zero_ties": bool(train_finite_ok) and ties == 0 and non_finite == 0,
        "paired_once_by_id": paired_once,
        "replay_byte_identical": replay_identical,
        "no_initial_state_fallback": not any_init_fallback,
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
        "timing_ms": {
            "text_ms": round(text_ms, 3),
            "drain_ms": round(drain_ms, 3),
        },
        "metrics": {
            "trials": len(records),
            "exact_correct": exact,
            "counts": counts,
            "single_supports": single_supports,
            "single_unproven": single_unproven,
            "single_conflicts": single_conflicts,
            "hidden_conflict_endorsements": hidden_conflict_endorsements,
            "double_cut_nonzero_readouts": double_cut_nonzero_readouts,
            "transitions_single_cut": dict(sorted(transitions.items())),
            "offline_connected_calls": offline_connected_calls,
            "ties": ties,
            "non_finite": non_finite,
            "segments_total": len(segments),
            "tiles_total": len(tiles),
            "distinct_digests": len(set(got_digests)),
            "initial_state_digest": init_digest,
            "any_initial_state_fallback": any_init_fallback,
            "edge_stats": edge_stats,
            "gate": gate,
            "passed": all(gate.values()),
        },
        "records": records,
    }


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# J61: Offline Abstention with Endpoints Still Present (Interior Gap)",
        "",
        "## Summary",
        "",
        f"- Overall gate: **{'PASS' if payload['passed'] else 'FAIL'}**",
        f"- Seeds: `{payload['config']['seeds']}`, query seed offset: `+{payload['config']['query_seed_offset']}` (36 stratified graphs, 2 goals, 4 conditions = 288 trials/seed)",
        f"- Renderer: `LatentVisualRenderer(latent_dim={j45.CHANNELS}, size={payload['config']['renderer_size']}, seed={payload['config']['renderer_seed']})`",
        "",
        "| Seed | Exact | Intact (S/C/U) | Single cuts (S/C/U) | Hidden-conflict endorsements | Double cut (U, nonzero readouts) | Segments | Passed |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in payload["seeds"]:
        m = s["metrics"]
        ic = m["counts"]["intact"]
        dc = m["counts"]["cut_both"]
        lines.append(
            f"| {s['seed']} | {m['exact_correct']}/{m['trials']} | "
            f"{ic['support']}/{ic['conflict']}/{ic['unproven']} | "
            f"{m['single_supports']}/{m['single_conflicts']}/{m['single_unproven']} | "
            f"{m['hidden_conflict_endorsements']} | "
            f"{dc['unproven']} ({m['double_cut_nonzero_readouts']}) | "
            f"{m['segments_total']} | {m['passed']} |"
        )

    lines += [
        "",
        "## Prompt Truth vs Hidden Conflict",
        "",
        "Per seed, eight conflicting graphs each produced two prompts with one link removed. "
        "Each of these 16 prompts was tested in both directions. The navigator supported the surviving direction "
        "16 times and abstained on the opposite direction 16 times. It flagged no conflicts in these 32 trials. "
        "The answers agree with the visible evidence, but they give no warning about the missing contrary evidence.",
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
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.interior_gap --data-root .data --checkpoint-root .checkpoints",
        "OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_interior_gap.py tests/test_context_proof.py",
        "```",
        "",
        "## Limitations",
        "",
        "- Fixed synthetic two-route topology, reused J08 checkpoints (seeds 3 and 4).",
        "- Explicit template text, BFS search, and external goal selector.",
        "- No general missing-fact detection: the navigator reasons only over supplied prompt edges.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="J61 offline abstention with interior gaps.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, default=RESULT_JSON)
    parser.add_argument("--out-md", type=Path, default=RESULT_MD)
    args = parser.parse_args()

    seed_results = [run_seed(s, args.data_root, args.checkpoint_root) for s in SEEDS]
    overall_passed = all(sr["metrics"]["passed"] for sr in seed_results)

    payload = {
        "experiment": "J61-interior-gap",
        "config": {
            "arm": ARM,
            "seeds": list(SEEDS),
            "query_seed_offset": QUERY_SEED_OFFSET,
            "step_cap": STEP_CAP,
            "renderer_size": RENDERER_SIZE,
            "renderer_seed": RENDERER_SEED,
            "latent_dim": j45.CHANNELS,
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
        print(
            f"J61 seed={sr['seed']} passed={m['passed']} "
            f"exact={m['exact_correct']}/{m['trials']} "
            f"single_S={m['single_supports']} hidden_C={m['hidden_conflict_endorsements']} "
            f"double_U={m['counts']['cut_both']['unproven']} "
            f"double_nz={m['double_cut_nonzero_readouts']}"
        )
    print(f"J61 overall_passed={overall_passed} json_bytes={args.out_json.stat().st_size}")


if __name__ == "__main__":
    main()

"""J235: Can the continuous state ask for a missing link and resume?

Repeats the exact unchanged J234 training core (J232 soft token-routing
encoder, 50,950 params) and 2-parameter absence head on new seeds 253, 254,
255. Freezes all parameters before test generation. Compares identical frozen
reasoning offline and with a local store (teacher absent).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np

from experiments import crossed_paths as cp
from experiments import missing_link as ml
from experiments import text_transitions as tt
from experiments import token_routing as routing
from experiments import unseen_names as un

SEEDS = (253, 254, 255)
CASES = 512
STEPS = 8
ARMS = ("control", "crossed")
STORE_RNG_OFFSET = 17
CONDITIONS = ("complete", "irrelevant", "missing")
ALL_MODES = (
    "offline_complete",
    "clean_complete",
    "offline_irrelevant",
    "clean_irrelevant",
    "offline_missing",
    "clean_missing",
    "unavailable_missing",
    "broken_missing",
)

CONFIG = dict(
    seeds=list(SEEDS),
    cases=CASES,
    steps=STEPS,
    paths=2,
    nodes_per_path=12,
    crossed_edge=4,
    prompt_offset=8,
    entity_offset=5,
    head_bank_offset=ml.HEAD_BANK_OFFSET,
    store_rng_offset=STORE_RNG_OFFSET,
    batch_offset=4,
    binding_offset=ml.CONFIG["binding_offset"],
    train_steps=tt.TRAIN_STEPS,
    train_cycles=tt.TRAIN_CYCLES,
    batch_size=tt.BATCH_SIZE,
    learning_rate=tt.LEARNING_RATE,
    head_lr=ml.HEAD_LR,
    head_steps=ml.HEAD_STEPS,
    core_parameters=50950,
    head_parameters=2,
    attention_temperature=tt.ATTN_TEMP,
    dimension=tt.EMB_DIM,
    arms=list(ARMS),
    modes=list(ALL_MODES),
    complete_min=0.98,
    irrelevant_min=0.98,
    offline_missing_min=0.95,
    unavailable_missing_min=0.95,
    clean_missing_min=0.95,
    clean_vs_broken_margin_min=0.40,
    silent_max=0.01,
)


def flip_clause(row: np.ndarray) -> np.ndarray:
    """Swap entities and flip verb so directed edge orientation is preserved."""
    t0, verb, t2 = int(row[0]), int(row[1]), int(row[2])
    if verb == tt.VERB_FOLLOWS:
        new_verb = tt.VERB_PRECEDES
    elif verb == tt.VERB_PRECEDES:
        new_verb = tt.VERB_FOLLOWS
    else:
        raise ValueError(f"Unknown verb token: {verb}")
    return np.array([t2, new_verb, t0], dtype=np.int32)


def edge_source(row: np.ndarray) -> int:
    """Return the directed source entity ID for a clause row."""
    t0, verb, t2 = int(row[0]), int(row[1]), int(row[2])
    if verb == tt.VERB_FOLLOWS:
        return t0
    if verb == tt.VERB_PRECEDES:
        return t2
    raise ValueError(f"Unknown verb token: {verb}")


def build_stores(seed: int, clauses: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build one shuffled, randomly rerendered 22-edge store per arm and pair.

    Uses numpy default_rng(seed * 1000 + 17) in arm then case order.
    Returns (stores [2, N, 22, 3], store_sources [2, N, 22]).
    """
    rng = np.random.default_rng(seed * 1000 + STORE_RNG_OFFSET)
    n_arms, n_cases, n_edges, _ = clauses.shape
    stores = np.empty((n_arms, n_cases, n_edges, 3), dtype=np.int32)
    store_sources = np.empty((n_arms, n_cases, n_edges), dtype=np.int32)
    for arm_idx in range(n_arms):
        for i in range(n_cases):
            perm = rng.permutation(n_edges)
            flips = rng.integers(0, 2, size=n_edges)
            for j, src_idx in enumerate(perm):
                row = clauses[arm_idx, i, src_idx]
                out_row = flip_clause(row) if flips[j] == 1 else row.copy()
                stores[arm_idx, i, j] = out_row
                store_sources[arm_idx, i, j] = edge_source(out_row)
    return stores, store_sources


def make_unavailable_store(
    stores: np.ndarray,
    store_sources: np.ndarray,
    missing_sources: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove the required source edge from each case's store (22 -> 21 edges)."""
    n, n_edges, _ = stores.shape
    out_stores = np.empty((n, n_edges - 1, 3), dtype=np.int32)
    out_sources = np.empty((n, n_edges - 1), dtype=np.int32)
    for i in range(n):
        req = int(missing_sources[i])
        keep = [j for j in range(n_edges) if int(store_sources[i, j]) != req]
        if len(keep) != n_edges - 1:
            raise ValueError(f"Expected {n_edges - 1} kept store edges for case {i}, got {len(keep)}")
        out_stores[i] = stores[i, keep]
        out_sources[i] = store_sources[i, keep]
    return out_stores, out_sources


def make_store_callback(
    store_keys: jnp.ndarray,
    store_values: jnp.ndarray,
    w: float,
    b: float,
) -> Callable[[np.ndarray, jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray, np.ndarray, np.ndarray]]:
    """Return a callback that scans encoded store keys for the requested rows only.

    Args:
      row_indices: 1D int array of requesting case indices [M].
      query_states: [M, D] continuous states.

    Returns:
      selected_slots: [M] int32 argmax cosine slot in the store.
      best_cos: [M] float32 highest cosine similarity.
      abstain: [M] bool whether J234 detector flags missing in the store.
      next_states: [M, D] float32 normalized value vector for non-abstaining rows.
    """
    k_norm = tt.l2_normalize(store_keys, axis=-1)

    def callback(
        row_indices: np.ndarray, query_states: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        idx = jnp.asarray(row_indices, dtype=jnp.int32)
        q_norm = tt.l2_normalize(query_states, axis=-1)
        keys_sel = k_norm[idx]  # [M, S, D]
        vals_sel = store_values[idx]  # [M, S, D]
        cos = jnp.sum(q_norm[:, None, :] * keys_sel, axis=-1)  # [M, S]
        slots = jnp.argmax(cos, axis=-1).astype(jnp.int32)  # [M]
        best_cos = jnp.max(cos, axis=-1)  # [M]
        abstain = (w * best_cos + b) >= 0.0
        m_range = jnp.arange(idx.shape[0], dtype=jnp.int32)
        picked = vals_sel[m_range, slots]  # [M, D]
        next_states = tt.l2_normalize(picked, axis=-1)
        return slots, best_cos, abstain, next_states

    return callback


def run_rollout(
    params: dict[str, jnp.ndarray],
    head: dict[str, jnp.ndarray],
    vocab: np.ndarray,
    clauses: np.ndarray,
    starts: np.ndarray,
    store_callback: Callable | None = None,
    steps: int = STEPS,
    observer: Callable[[np.ndarray], None] | None = None,
) -> dict[str, np.ndarray]:
    """Run continuous 8-step rollout with optional store callback on predicted gap.

    No entity IDs or graph metadata are fed into the model or callback.
    """
    table = jnp.asarray(vocab, dtype=jnp.float32)
    e_norm = tt.l2_normalize(table[: tt.NUM_ENTITIES], axis=-1)
    n, num_clauses, _ = clauses.shape
    c_embs = table[jnp.asarray(clauses, dtype=jnp.int32)].reshape(n, num_clauses, 3 * tt.EMB_DIM)
    keys, values = routing.encode_clauses(params, c_embs)
    k_norm = tt.l2_normalize(keys, axis=-1)

    cur = np.array(
        jax.device_get(tt.l2_normalize(table[jnp.asarray(starts, dtype=jnp.int32)], axis=-1)),
        dtype=np.float32,
        copy=True,
    )
    keys_np = np.asarray(jax.device_get(keys), dtype=np.float32)
    k_norm_np = np.asarray(jax.device_get(k_norm), dtype=np.float32)
    values_np = np.asarray(jax.device_get(values), dtype=np.float32)
    e_norm_np = np.asarray(jax.device_get(e_norm), dtype=np.float32)

    w = float(jax.device_get(head["w"]))
    b = float(jax.device_get(head["b"]))

    active = np.ones(n, dtype=bool)
    abstained = np.zeros(n, dtype=bool)
    queried = np.zeros(n, dtype=bool)
    calls = np.zeros(n, dtype=np.int32)
    query_hops = np.zeros(n, dtype=np.int32)
    query_sources = np.full(n, -1, dtype=np.int32)
    selected_slots = np.full(n, -1, dtype=np.int32)
    query_best_cos = np.full(n, np.nan, dtype=np.float32)

    for step_idx in range(steps):
        active_rows = np.flatnonzero(active)
        if active_rows.size == 0:
            break

        cur_act = cur[active_rows]
        s_norm = cur_act / np.maximum(np.linalg.norm(cur_act, axis=-1, keepdims=True), 1e-12)
        cos = np.sum(s_norm[:, None, :] * k_norm_np[active_rows], axis=-1)
        mc = np.max(cos, axis=-1)
        missing_pred = (w * mc + b) >= 0.0

        # Rows that continue with normal prompt step
        cont_local = np.flatnonzero(~missing_pred)
        if cont_local.size > 0:
            cont_rows = active_rows[cont_local]
            nxt = jax.device_get(
                tt.step_fn(
                    jnp.asarray(cur[cont_rows], dtype=jnp.float32),
                    jnp.asarray(keys_np[cont_rows], dtype=jnp.float32),
                    jnp.asarray(values_np[cont_rows], dtype=jnp.float32),
                )
            )
            cur[cont_rows] = np.asarray(nxt, dtype=np.float32)

        # Rows where gap is predicted before update
        gap_local = np.flatnonzero(missing_pred)
        if gap_local.size == 0:
            continue
        gap_rows = active_rows[gap_local]

        if store_callback is None:
            abstained[gap_rows] = True
            active[gap_rows] = False
            query_hops[gap_rows] = step_idx + 1
            nearest = np.argmax(s_norm[gap_local] @ e_norm_np.T, axis=-1).astype(np.int32)
            query_sources[gap_rows] = nearest
            continue

        # Already queried once -> stop on any further gap
        already = queried[gap_rows]
        if already.any():
            stop_rows = gap_rows[already]
            abstained[stop_rows] = True
            active[stop_rows] = False

        req_mask = ~already
        if req_mask.any():
            req_rows = gap_rows[req_mask]
            req_local = gap_local[req_mask]
            queried[req_rows] = True
            calls[req_rows] += 1
            query_hops[req_rows] = step_idx + 1
            nearest = np.argmax(s_norm[req_local] @ e_norm_np.T, axis=-1).astype(np.int32)
            query_sources[req_rows] = nearest

            slots_j, best_cos_j, abstain_j, next_states_j = store_callback(
                req_rows, jnp.asarray(cur[req_rows], dtype=jnp.float32)
            )
            slots = np.asarray(jax.device_get(slots_j), dtype=np.int32)
            best_cos = np.asarray(jax.device_get(best_cos_j), dtype=np.float32)
            store_abstain = np.asarray(jax.device_get(abstain_j), dtype=bool)
            next_states = np.asarray(jax.device_get(next_states_j), dtype=np.float32)

            selected_slots[req_rows] = slots
            query_best_cos[req_rows] = best_cos

            if store_abstain.any():
                abs_rows = req_rows[store_abstain]
                abstained[abs_rows] = True
                active[abs_rows] = False

            res_mask = ~store_abstain
            if res_mask.any():
                res_rows = req_rows[res_mask]
                cur[res_rows] = next_states[res_mask]

    final_norm = cur / np.maximum(np.linalg.norm(cur, axis=-1, keepdims=True), 1e-12)
    final_ids = np.argmax(final_norm @ e_norm_np.T, axis=-1).astype(np.int32)
    # Mark abstained rows with -1 so they are never scored as an answer
    final_ids = np.where(abstained, -1, final_ids).astype(np.int32)

    if observer is not None:
        observer(np.array(cur, dtype=np.float32, copy=True))

    return {
        "final_ids": final_ids,
        "abstained": abstained,
        "calls": calls,
        "query_hops": query_hops,
        "query_sources": query_sources,
        "selected_slots": selected_slots,
        "query_best_cos": query_best_cos,
    }


def score_mode(
    mode: str,
    out: dict[str, np.ndarray],
    targets: np.ndarray,
    hops: np.ndarray,
    missing_sources: np.ndarray,
    store_sources: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute exact pass/fail metrics for one mode."""
    n = len(targets)
    final_ids = np.asarray(out["final_ids"], dtype=np.int32)
    abstained = np.asarray(out["abstained"], dtype=bool)
    calls = np.asarray(out["calls"], dtype=np.int32)
    q_hops = np.asarray(out["query_hops"], dtype=np.int32)
    q_src = np.asarray(out["query_sources"], dtype=np.int32)
    sel_slots = np.asarray(out["selected_slots"], dtype=np.int32)
    target_end = targets[:, -1]

    endpoint_ok = (~abstained) & (final_ids == target_end)
    zero_calls = calls == 0
    one_call = calls == 1

    if mode in ("offline_complete", "clean_complete", "offline_irrelevant", "clean_irrelevant"):
        exact = endpoint_ok & zero_calls
        return {
            "n": int(n),
            "exact_count": int(np.sum(exact)),
            "exact": float(np.mean(exact)),
            "endpoint_count": int(np.sum(endpoint_ok)),
            "endpoint_acc": float(np.mean(endpoint_ok)),
            "zero_call_count": int(np.sum(zero_calls)),
            "total_calls": int(np.sum(calls)),
            "abstained_count": int(np.sum(abstained)),
        }

    if mode == "offline_missing":
        exact = abstained & (q_hops == hops) & (q_src == missing_sources) & zero_calls
        silent = ~abstained
        per_h = _per_h_stats(hops, exact, silent)
        return {
            "n": int(n),
            "exact_count": int(np.sum(exact)),
            "exact": float(np.mean(exact)),
            "silent_count": int(np.sum(silent)),
            "silent": float(np.mean(silent)),
            "zero_call_count": int(np.sum(zero_calls)),
            "total_calls": int(np.sum(calls)),
            "abstained_count": int(np.sum(abstained)),
            "per_h": per_h,
        }

    if mode == "unavailable_missing":
        exact = abstained & (q_hops == hops) & (q_src == missing_sources) & one_call
        silent = ~abstained
        per_h = _per_h_stats(hops, exact, silent)
        return {
            "n": int(n),
            "exact_count": int(np.sum(exact)),
            "exact": float(np.mean(exact)),
            "silent_count": int(np.sum(silent)),
            "silent": float(np.mean(silent)),
            "one_call_count": int(np.sum(one_call)),
            "total_calls": int(np.sum(calls)),
            "abstained_count": int(np.sum(abstained)),
            "per_h": per_h,
        }

    if mode in ("clean_missing", "broken_missing"):
        if store_sources is None:
            raise ValueError(f"store_sources required for {mode}")
        sel_src = np.full(n, -1, dtype=np.int32)
        valid_slot = (sel_slots >= 0) & (sel_slots < store_sources.shape[1])
        rows = np.flatnonzero(valid_slot)
        sel_src[rows] = store_sources[rows, sel_slots[rows]]

        exact = (
            (q_hops == hops)
            & (q_src == missing_sources)
            & one_call
            & (sel_src == missing_sources)
            & endpoint_ok
        )
        silent = ~abstained
        per_h = _per_h_stats(hops, exact, endpoint_ok)
        return {
            "n": int(n),
            "exact_count": int(np.sum(exact)),
            "exact": float(np.mean(exact)),
            "endpoint_count": int(np.sum(endpoint_ok)),
            "endpoint_acc": float(np.mean(endpoint_ok)),
            "one_call_count": int(np.sum(one_call)),
            "total_calls": int(np.sum(calls)),
            "abstained_count": int(np.sum(abstained)),
            "key_source_ok_count": int(np.sum(sel_src == missing_sources)),
            "per_h": per_h,
        }

    raise ValueError(f"Unknown mode: {mode}")


def _per_h_stats(hops: np.ndarray, primary: np.ndarray, secondary: np.ndarray) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for h_val in range(1, STEPS + 1):
        mask = hops == h_val
        if not mask.any():
            continue
        out[str(h_val)] = {
            "n": int(np.sum(mask)),
            "exact_count": int(np.sum(primary[mask])),
            "exact": float(np.mean(primary[mask])),
            "secondary_count": int(np.sum(secondary[mask])),
            "secondary": float(np.mean(secondary[mask])),
        }
    return out


def encode_store_kv(
    params: dict[str, jnp.ndarray],
    vocab: np.ndarray,
    stores: np.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Encode store clauses with the frozen J232 token-routing encoder."""
    table = jnp.asarray(vocab, dtype=jnp.float32)
    n, n_edges, _ = stores.shape
    s_embs = table[jnp.asarray(stores, dtype=jnp.int32)].reshape(n, n_edges, 3 * tt.EMB_DIM)
    return routing.encode_clauses(params, s_embs)


def evaluate_seed(seed: int, fit: dict[str, Any], head_fit: dict[str, Any]) -> dict[str, Any]:
    params = fit["params"]
    head = head_fit["head"]
    w = float(jax.device_get(head["w"]))
    b = float(jax.device_get(head["b"]))

    base, _ = tt.make_embeddings(seed)
    vocab, bank = un.make_new_embeddings(seed, base)

    disjoint = (
        np.array_equal(vocab[24:], base[24:])
        and len({ml.digest(row) for row in vocab}) == 26
        and len(fit["train_row_hashes"]) == tt.TRAIN_STEPS * tt.NUM_ENTITIES
        and routing.check_no_dup_entity_vectors(
            fit["train_row_hashes"], [head_fit["head_bank"], bank]
        )
        and len({ml.digest(row) for row in head_fit["head_bank"]} & {ml.digest(row) for row in bank})
        == 0
    )

    clauses, starts, targets = cp.generate(seed, count=CASES)
    missing_clauses, irrelevant_clauses, missing_sources, hops = ml.build_variants(clauses, starts)
    stores, store_sources = build_stores(seed, clauses)

    fp_core_after = tt.params_fingerprint(params)
    fp_head_after = ml.head_fingerprint(head)
    frozen = (
        (fit["fp_trained"] == fp_core_after != fit["fp_init"])
        and (head_fit["fp_head_trained"] == fp_head_after != head_fit["fp_head_init"])
    )

    arm_payloads: dict[str, Any] = {}
    arm_passed: dict[str, bool] = {}

    for arm_idx, arm_name in enumerate(ARMS):
        arm_store = stores[arm_idx]
        arm_store_src = store_sources[arm_idx]
        arm_miss_src = missing_sources[arm_idx]
        arm_targets = targets[arm_idx]

        clean_keys, clean_vals = encode_store_kv(params, vocab, arm_store)
        clean_cb = make_store_callback(clean_keys, clean_vals, w, b)

        broken_vals = jnp.roll(clean_vals, shift=1, axis=1)
        broken_cb = make_store_callback(clean_keys, broken_vals, w, b)

        unavail_store, unavail_store_src = make_unavailable_store(
            arm_store, arm_store_src, arm_miss_src
        )
        unavail_keys, unavail_vals = encode_store_kv(params, vocab, unavail_store)
        unavail_cb = make_store_callback(unavail_keys, unavail_vals, w, b)

        mode_specs = [
            ("offline_complete", clauses[arm_idx], None, None),
            ("clean_complete", clauses[arm_idx], clean_cb, arm_store_src),
            ("offline_irrelevant", irrelevant_clauses[arm_idx], None, None),
            ("clean_irrelevant", irrelevant_clauses[arm_idx], clean_cb, arm_store_src),
            ("offline_missing", missing_clauses[arm_idx], None, None),
            ("clean_missing", missing_clauses[arm_idx], clean_cb, arm_store_src),
            ("unavailable_missing", missing_clauses[arm_idx], unavail_cb, unavail_store_src),
            ("broken_missing", missing_clauses[arm_idx], broken_cb, arm_store_src),
        ]

        scores: dict[str, Any] = {}
        replay_modes: dict[str, Any] = {}
        for mode_name, mode_clauses, cb, s_src in mode_specs:
            out = run_rollout(params, head, vocab, mode_clauses, starts, store_callback=cb, steps=STEPS)
            scores[mode_name] = score_mode(
                mode_name, out, arm_targets, hops, arm_miss_src, store_sources=s_src
            )
            replay_modes[mode_name] = {
                "final_ids": out["final_ids"].tolist(),
                "abstained": out["abstained"].tolist(),
                "calls": out["calls"].tolist(),
                "query_hops": out["query_hops"].tolist(),
                "query_sources": out["query_sources"].tolist(),
                "selected_slots": out["selected_slots"].tolist(),
            }

        checks = {
            "disjoint": bool(disjoint),
            "frozen": bool(frozen),
            "no_unneeded_calls": all(scores[m]["total_calls"] == 0 for m in ALL_MODES if m.startswith("offline") or not m.endswith("missing")),
            "offline_complete_ge_98": scores["offline_complete"]["exact"] >= CONFIG["complete_min"],
            "clean_complete_ge_98": scores["clean_complete"]["exact"] >= CONFIG["complete_min"],
            "offline_irrelevant_ge_98": scores["offline_irrelevant"]["exact"] >= CONFIG["irrelevant_min"],
            "clean_irrelevant_ge_98": scores["clean_irrelevant"]["exact"] >= CONFIG["irrelevant_min"],
            "offline_missing_ge_95": scores["offline_missing"]["exact"] >= CONFIG["offline_missing_min"],
            "unavailable_missing_ge_95": scores["unavailable_missing"]["exact"] >= CONFIG["unavailable_missing_min"],
            "offline_missing_silent_le_1": scores["offline_missing"]["silent"] <= CONFIG["silent_max"],
            "unavailable_missing_silent_le_1": scores["unavailable_missing"]["silent"] <= CONFIG["silent_max"],
            "clean_missing_ge_95": scores["clean_missing"]["exact"] >= CONFIG["clean_missing_min"],
            "clean_beats_broken_40pp": (
                scores["clean_missing"]["endpoint_acc"] - scores["broken_missing"]["endpoint_acc"]
                >= CONFIG["clean_vs_broken_margin_min"]
            ),
        }
        arm_ok = all(checks.values())
        arm_passed[arm_name] = arm_ok

        arm_payloads[arm_name] = {
            "passed": arm_ok,
            "checks": checks,
            "scores": scores,
            "replay": {
                "targets": arm_targets.tolist(),
                "missing_sources": arm_miss_src.tolist(),
                "store_sources": arm_store_src.tolist(),
                "modes": replay_modes,
            },
        }

    return {
        "seed": seed,
        "disjoint": bool(disjoint),
        "frozen": bool(frozen),
        "passed": all(arm_passed.values()),
        "training": {
            "n_params": fit["n_params"],
            "first_loss": fit["first_loss"],
            "last_loss": fit["last_loss"],
            "fp_init": fit["fp_init"],
            "fp_trained": fit["fp_trained"],
            "fp_after": fp_core_after,
            "batch_sha256": fit["batch_sha256"],
            "tables_sha256": fit["tables_sha256"],
        },
        "head": {
            "n_params": 2,
            "boundary": head_fit["boundary"],
            "first_loss": head_fit["first_loss"],
            "last_loss": head_fit["last_loss"],
            "train_acc": head_fit["train_acc"],
            "fp_init": head_fit["fp_head_init"],
            "fp_trained": head_fit["fp_head_trained"],
            "fp_after": fp_head_after,
            "head_bank_sha256": head_fit["head_bank_sha256"],
        },
        "sha256": {
            "test_bank": ml.digest(bank),
            "verbs": ml.digest(vocab[24:]),
            "clauses_complete": ml.digest(clauses),
            "stores": ml.digest(stores),
            "starts": ml.digest(starts),
            "targets": ml.digest(targets),
            "hops": ml.digest(hops),
        },
        "clauses": clauses.tolist(),
        "stores": stores.tolist(),
        "starts": starts.tolist(),
        "hops": hops.tolist(),
        "arms": arm_payloads,
    }


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# J235: Query and Resume (Continuous State Store Querying)",
        "",
        f"**Overall gate:** {'PASS' if payload['passed'] else 'FAIL'}",
        "",
        "## Config & Disclosure",
        "",
        f"- Seeds: `{CONFIG['seeds']}` (core: unchanged J232 `50,950` params; head: unchanged J234 `2` scalar params).",
        f"- Store: one full 22-edge store per arm per pair, independently shuffled and rerendered with `default_rng(seed*1000+{STORE_RNG_OFFSET})` in arm then case order. Independent of `h`.",
        "- Disclosure: full scan, fixed grammar/depth (8 steps), unique successors, supervised absence detector, no conflict protection. No store training, no symbolic joins in inference, no ID or graph metadata in model.",
        "",
        "## Per-Seed & Arm Results",
        "",
        "| Seed | Arm | Off Cmp | Cln Cmp | Off Irr | Cln Irr | Off Miss | Unav Miss | Cln Miss | Brk Endpt | Off Sil | Unav Sil | Pass |",
        "|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|",
    ]
    for r in payload["results"]:
        for arm_name in ARMS:
            a = r["arms"][arm_name]
            sc = a["scores"]
            lines.append(
                f"| {r['seed']} | {arm_name} | "
                f"{sc['offline_complete']['exact']:.2%} | {sc['clean_complete']['exact']:.2%} | "
                f"{sc['offline_irrelevant']['exact']:.2%} | {sc['clean_irrelevant']['exact']:.2%} | "
                f"{sc['offline_missing']['exact']:.2%} | {sc['unavailable_missing']['exact']:.2%} | "
                f"{sc['clean_missing']['exact']:.2%} | {sc['broken_missing']['endpoint_acc']:.2%} | "
                f"{sc['offline_missing']['silent']:.2%} | {sc['unavailable_missing']['silent']:.2%} | "
                f"{'PASS' if a['passed'] else 'FAIL'} |"
            )
    lines.extend([
        "",
        "## Missing by Depth (Exact Counts / n)",
        "",
        "| Seed | Arm | Mode | h=1 | h=2 | h=3 | h=4 | h=5 | h=6 | h=7 | h=8 |",
        "|---:|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in payload["results"]:
        for arm_name in ARMS:
            sc = r["arms"][arm_name]["scores"]
            for mode in ("offline_missing", "unavailable_missing", "clean_missing"):
                ph = sc[mode]["per_h"]
                vals = [f"{ph[str(h)]['exact_count']}/{ph[str(h)]['n']}" for h in range(1, STEPS + 1)]
                lines.append(f"| {r['seed']} | {arm_name} | {mode} | " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("notes/results"))
    out = parser.parse_args().output_dir
    out.mkdir(parents=True, exist_ok=True)

    fits = {}
    head_fits = {}
    for seed in SEEDS:
        fit = routing.train_seed(seed)
        if fit["n_params"] != CONFIG["core_parameters"]:
            raise ValueError(f"Unexpected core param count: {fit['n_params']}")
        base_vocab, _ = tt.make_embeddings(seed)
        verb_vecs = np.array(base_vocab[tt.NUM_ENTITIES :], dtype=np.float32, copy=True)
        head_fit = ml.fit_absence_head(seed, fit["params"], verb_vecs)
        fits[seed] = fit
        head_fits[seed] = head_fit

    results = [evaluate_seed(seed, fits[seed], head_fits[seed]) for seed in SEEDS]
    payload = {
        "experiment": "J235-query-resume",
        "config": CONFIG,
        "config_sha256": hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest(),
        "passed": all(r["passed"] for r in results),
        "results": results,
    }
    (out / "query-resume.json").write_text(
        json.dumps(payload, separators=(",", ":"), allow_nan=False), encoding="utf-8"
    )
    (out / "query-resume.md").write_text(render_markdown(payload), encoding="utf-8")
    print(render_markdown(payload))


if __name__ == "__main__":
    main()

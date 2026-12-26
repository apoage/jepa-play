"""J234: Can the text transition stop when a necessary link is absent?

Uses the unchanged J232 soft token-routing encoder trained on random entity
bindings with fixed verbs, freezes the core, and fits only two scalar
parameters (w, b) for one-step absence detection using max cosine of the
current continuous state against clause keys.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments import crossed_paths as cp
from experiments import random_bindings as rb
from experiments import text_transitions as tt
from experiments import token_routing as routing
from experiments import unseen_names as un

SEEDS = (250, 251, 252)
CASES = 512
STEPS = 8
ARMS = ("control", "crossed")
CONDITIONS = ("complete", "missing", "irrelevant")
HEAD_BANK_OFFSET = 9
HEAD_LR = 0.05
HEAD_STEPS = 1000
FIXED_COS_THRESHOLD = 0.5

CONFIG = dict(
    seeds=list(SEEDS),
    cases=CASES,
    steps=STEPS,
    paths=2,
    nodes_per_path=12,
    crossed_edge=4,
    prompt_offset=8,
    entity_offset=5,
    head_bank_offset=HEAD_BANK_OFFSET,
    batch_offset=4,
    binding_offset=rb.BINDING_RNG_OFFSET,
    train_steps=tt.TRAIN_STEPS,
    train_cycles=tt.TRAIN_CYCLES,
    batch_size=tt.BATCH_SIZE,
    learning_rate=tt.LEARNING_RATE,
    head_lr=HEAD_LR,
    head_steps=HEAD_STEPS,
    core_parameters=50950,
    head_parameters=2,
    attention_temperature=tt.ATTN_TEMP,
    dimension=tt.EMB_DIM,
    fixed_cos_threshold=FIXED_COS_THRESHOLD,
    arms=list(ARMS),
    conditions=list(CONDITIONS),
    complete_min=0.98,
    irrelevant_min=0.98,
    missing_overall_min=0.95,
    missing_per_h_min=0.90,
    silent_max=0.01,
)


def digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(array).tobytes()).hexdigest()


def make_head_bank(seed: int, verb_vecs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fresh normalized 24x64 entity bank with offset seed*1000+9 and fixed verbs."""
    rng = np.random.default_rng(seed * 1000 + HEAD_BANK_OFFSET)
    raw = rng.standard_normal((tt.NUM_ENTITIES, tt.EMB_DIM)).astype(np.float32)
    entities = tt.l2_normalize(raw, axis=-1).astype(np.float32)
    vocab = rb.assemble_vocab(entities, verb_vecs)
    return vocab, entities


def head_fingerprint(head: dict[str, jnp.ndarray]) -> str:
    h = hashlib.sha256()
    for name in ("w", "b"):
        arr = np.asarray(jax.device_get(head[name]), dtype=np.float32)
        h.update(name.encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()[:16]


def clause_edges_map(clauses: np.ndarray) -> tuple[dict[int, int], dict[int, int]]:
    """Return (src -> dst map, src -> clause row index map)."""
    adj: dict[int, int] = {}
    idx_map: dict[int, int] = {}
    for idx, (t0, verb, t2) in enumerate(clauses):
        t0_i, verb_i, t2_i = int(t0), int(verb), int(t2)
        if verb_i == tt.VERB_FOLLOWS:
            src, dst = t0_i, t2_i
        elif verb_i == tt.VERB_PRECEDES:
            src, dst = t2_i, t0_i
        else:
            raise ValueError(f"Unknown verb token: {verb_i}")
        if src in adj:
            raise ValueError(f"Duplicate outgoing edge from {src}")
        adj[src] = dst
        idx_map[src] = idx
    return adj, idx_map


def build_head_training_data(
    train_clauses: np.ndarray,
    train_starts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct two 11-clause cases per cycle: missing (y=1) and present (y=0)."""
    n = len(train_starts)
    clauses_out = np.empty((2 * n, 11, 3), dtype=np.int32)
    starts_out = np.empty(2 * n, dtype=np.int32)
    labels_out = np.empty(2 * n, dtype=np.float32)
    for i in range(n):
        cl = train_clauses[i]
        s = int(train_starts[i])
        adj, idx_map = clause_edges_map(cl)
        succ = adj[s]
        drop_missing = idx_map[s]
        drop_present = idx_map[succ]

        keep_missing = [j for j in range(len(cl)) if j != drop_missing]
        keep_present = [j for j in range(len(cl)) if j != drop_present]

        clauses_out[2 * i] = cl[keep_missing]
        starts_out[2 * i] = s
        labels_out[2 * i] = 1.0

        clauses_out[2 * i + 1] = cl[keep_present]
        starts_out[2 * i + 1] = s
        labels_out[2 * i + 1] = 0.0
    return clauses_out, starts_out, labels_out


def max_cos_feature(
    params: dict[str, jnp.ndarray],
    clause_embs: jnp.ndarray,
    states: jnp.ndarray,
) -> jnp.ndarray:
    """Max cosine similarity between state(s) and encoded clause keys.

    states: [B, D] -> returns [B].
    clause_embs: [B, C, 3*D].
    """
    keys, _ = routing.encode_clauses(params, clause_embs)
    s_norm = tt.l2_normalize(states, axis=-1)
    k_norm = tt.l2_normalize(keys, axis=-1)
    cos = jnp.sum(s_norm[:, None, :] * k_norm, axis=-1)
    return jnp.max(cos, axis=-1)


def fit_absence_head(
    seed: int,
    params: dict[str, jnp.ndarray],
    verb_vecs: np.ndarray,
) -> dict[str, Any]:
    """Fit only two scalar parameters (w, b) on one-step absence supervision."""
    data = tt.generate_dataset(seed)
    head_vocab, head_bank = make_head_bank(seed, verb_vecs)
    clauses_np, starts_np, labels_np = build_head_training_data(
        data["train_clauses"], data["train_starts"]
    )

    vocab_j = jnp.asarray(head_vocab, dtype=jnp.float32)
    clauses_j = jnp.asarray(clauses_np, dtype=jnp.int32)
    starts_j = jnp.asarray(starts_np, dtype=jnp.int32)
    labels_j = jnp.asarray(labels_np, dtype=jnp.float32)

    # Precompute frozen max-cos features on GPU in batches to stay light on memory.
    n = len(starts_np)
    feats_list = []
    batch = 512
    for start_idx in range(0, n, batch):
        end_idx = min(start_idx + batch, n)
        c_embs = vocab_j[clauses_j[start_idx:end_idx]].reshape(
            end_idx - start_idx, 11, 3 * tt.EMB_DIM
        )
        s_embs = tt.l2_normalize(vocab_j[starts_j[start_idx:end_idx]], axis=-1)
        f = max_cos_feature(params, c_embs, s_embs)
        feats_list.append(f)
    features_j = jnp.concatenate(feats_list, axis=0)

    head = {
        "w": jnp.array(0.0, dtype=jnp.float32),
        "b": jnp.array(0.0, dtype=jnp.float32),
    }
    fp_head_init = head_fingerprint(head)
    optimizer = optax.adam(HEAD_LR)
    opt_state = optimizer.init(head)

    @jax.jit
    def loss_fn(h: dict[str, jnp.ndarray]) -> jnp.ndarray:
        logits = h["w"] * features_j + h["b"]
        return jnp.mean(optax.sigmoid_binary_cross_entropy(logits, labels_j))

    @jax.jit
    def step_fn(h: dict[str, jnp.ndarray], o_state: optax.OptState):
        loss, grads = jax.value_and_grad(loss_fn)(h)
        updates, new_o = optimizer.update(grads, o_state, h)
        new_h = optax.apply_updates(h, updates)
        return new_h, new_o, loss

    first_loss = None
    last_loss = None
    for step in range(HEAD_STEPS):
        head, opt_state, loss = step_fn(head, opt_state)
        if step == 0:
            first_loss = float(loss)
        if step == HEAD_STEPS - 1:
            last_loss = float(loss)

    logits_np = np.asarray(jax.device_get(head["w"] * features_j + head["b"]), dtype=np.float32)
    preds_np = (logits_np >= 0.0).astype(np.float32)
    train_acc = float(np.mean(preds_np == labels_np))
    w_val = float(jax.device_get(head["w"]))
    b_val = float(jax.device_get(head["b"]))
    boundary = float(-b_val / w_val) if abs(w_val) > 1e-12 else None

    return {
        "head": head,
        "head_bank": head_bank,
        "head_bank_sha256": digest(head_bank),
        "w": w_val,
        "b": b_val,
        "boundary": boundary,
        "first_loss": first_loss,
        "last_loss": last_loss,
        "train_acc": train_acc,
        "fp_head_init": fp_head_init,
        "fp_head_trained": head_fingerprint(head),
    }


def extract_two_paths(clauses: np.ndarray, start: int) -> tuple[list[int], list[int]]:
    """Recover the queried path and the other path (each length 12) from 22 clauses."""
    adj, _ = clause_edges_map(clauses)
    indeg = {node: 0 for node in range(tt.NUM_ENTITIES)}
    for _, dst in adj.items():
        indeg[dst] += 1

    def follow(node: int) -> list[int]:
        path = [node]
        cur = node
        while cur in adj:
            cur = adj[cur]
            path.append(cur)
        return path

    queried = follow(int(start))
    if len(queried) != 12:
        raise ValueError(f"Expected queried path length 12, got {len(queried)}")
    queried_set = set(queried)
    other_starts = [n for n in range(tt.NUM_ENTITIES) if n not in queried_set and indeg[n] == 0]
    if len(other_starts) != 1:
        raise ValueError(f"Expected 1 other start node, got {other_starts}")
    other = follow(other_starts[0])
    if len(other) != 12:
        raise ValueError(f"Expected other path length 12, got {len(other)}")
    return queried, other


def build_variants(
    clauses: np.ndarray, starts: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build missing (21 clauses) and irrelevant (21 clauses) variants per pair.

    Args:
      clauses: [2, count, 22, 3]
      starts: [count]

    Returns:
      missing_clauses: [2, count, 21, 3]
      irrelevant_clauses: [2, count, 21, 3]
      missing_sources: [2, count] (expected missing source ID for hop h)
      hops: [count] (h = 1 + i % 8)
    """
    n = len(starts)
    missing_clauses = np.empty((2, n, 21, 3), dtype=np.int32)
    irrelevant_clauses = np.empty((2, n, 21, 3), dtype=np.int32)
    missing_sources = np.empty((2, n), dtype=np.int32)
    hops = np.array([1 + (i % STEPS) for i in range(n)], dtype=np.int32)
    for arm_idx in range(2):
        for i in range(n):
            cl = clauses[arm_idx, i]
            s = int(starts[i])
            h = int(hops[i])
            _, idx_map = clause_edges_map(cl)
            queried, other = extract_two_paths(cl, s)
            q_src = queried[h - 1]
            o_src = other[h - 1]
            q_drop = idx_map[q_src]
            o_drop = idx_map[o_src]

            missing_clauses[arm_idx, i] = np.delete(cl, q_drop, axis=0)
            irrelevant_clauses[arm_idx, i] = np.delete(cl, o_drop, axis=0)
            missing_sources[arm_idx, i] = q_src
    return missing_clauses, irrelevant_clauses, missing_sources, hops


def audit_rollout(
    params: dict[str, jnp.ndarray],
    head: dict[str, jnp.ndarray],
    vocab: np.ndarray,
    clauses: np.ndarray,
    starts: np.ndarray,
    steps: int = STEPS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run continuous rollout and record per-step pre-update diagnostics.

    Returns:
      max_cos: [N, steps] max cosine of current state against clause keys BEFORE update
      logits: [N, steps] w * max_cos + b
      nearest_ids: [N, steps] nearest entity ID to CURRENT state (before update at t, wait:
        for stopping at step t we need nearest ID to state BEFORE step t update;
        for complete/irrelevant final target we need nearest ID AFTER step 8 update.)

    To keep replay compact and exact:
      - max_cos[i, t] is for state BEFORE step t+1 update (t=0..7)
      - logits[i, t] = w * max_cos[i, t] + b
      - cur_nearest_ids[i, t] is nearest entity ID to state BEFORE step t+1 update (t=0..7)
      - final_nearest_ids[i] is nearest entity ID to state AFTER step 8 update.
    """
    table = jnp.asarray(vocab, dtype=jnp.float32)
    e_norm = tt.l2_normalize(table[: tt.NUM_ENTITIES], axis=-1)
    n, num_clauses, _ = clauses.shape
    c_embs = table[jnp.asarray(clauses, dtype=jnp.int32)].reshape(n, num_clauses, 3 * tt.EMB_DIM)
    keys, values = routing.encode_clauses(params, c_embs)
    k_norm = tt.l2_normalize(keys, axis=-1)

    cur = tt.l2_normalize(table[jnp.asarray(starts, dtype=jnp.int32)], axis=-1)
    w = head["w"]
    b = head["b"]

    max_cos_list = []
    logits_list = []
    cur_ids_list = []
    for _ in range(steps):
        s_norm = tt.l2_normalize(cur, axis=-1)
        cos = jnp.sum(s_norm[:, None, :] * k_norm, axis=-1)
        mc = jnp.max(cos, axis=-1)
        lg = w * mc + b
        ids = jnp.argmax(s_norm @ e_norm.T, axis=-1).astype(jnp.int32)
        max_cos_list.append(mc)
        logits_list.append(lg)
        cur_ids_list.append(ids)
        cur = tt.step_fn(cur, keys, values)

    final_norm = tt.l2_normalize(cur, axis=-1)
    final_ids = jnp.argmax(final_norm @ e_norm.T, axis=-1).astype(jnp.int32)

    return (
        np.asarray(jax.device_get(jnp.stack(max_cos_list, axis=1)), dtype=np.float32),
        np.asarray(jax.device_get(jnp.stack(logits_list, axis=1)), dtype=np.float32),
        np.asarray(jax.device_get(jnp.stack(cur_ids_list, axis=1)), dtype=np.int32),
        np.asarray(jax.device_get(final_ids), dtype=np.int32),
    )


def first_stop_from_mask(stop_mask: np.ndarray) -> np.ndarray:
    """Return 1-indexed first stop step per row, or 0 if no stop."""
    n, s = stop_mask.shape
    out = np.zeros(n, dtype=np.int32)
    for i in range(n):
        hits = np.flatnonzero(stop_mask[i])
        if len(hits) > 0:
            out[i] = int(hits[0]) + 1
    return out


def score_condition_pair(
    first_stop: np.ndarray,
    cur_ids: np.ndarray,
    final_ids: np.ndarray,
    targets: np.ndarray,
    missing_sources: np.ndarray,
    hops: np.ndarray,
    condition: str,
) -> dict[str, Any]:
    n = len(first_stop)
    if condition in ("complete", "irrelevant"):
        no_stop = first_stop == 0
        target8 = targets[:, -1]
        exact = no_stop & (final_ids == target8)
        return {
            "exact": float(np.mean(exact)),
            "no_stop_rate": float(np.mean(no_stop)),
            "stopped_count": int(np.sum(~no_stop)),
            "exact_count": int(np.sum(exact)),
            "n": int(n),
        }
    elif condition == "missing":
        early = (first_stop >= 1) & (first_stop < hops)
        late = first_stop > hops
        silent = first_stop == 0
        at_h = first_stop == hops
        stop_source = np.where(
            at_h,
            cur_ids[np.arange(n), np.clip(hops - 1, 0, STEPS - 1)],
            -1,
        )
        exact = at_h & (stop_source == missing_sources)
        wrong_source = at_h & (stop_source != missing_sources)
        per_h = {}
        for h_val in range(1, STEPS + 1):
            mask = hops == h_val
            if not mask.any():
                continue
            per_h[str(h_val)] = {
                "n": int(np.sum(mask)),
                "exact": float(np.mean(exact[mask])),
                "early": float(np.mean(early[mask])),
                "late": float(np.mean(late[mask])),
                "wrong_source": float(np.mean(wrong_source[mask])),
                "silent": float(np.mean(silent[mask])),
            }
        return {
            "exact": float(np.mean(exact)),
            "early": float(np.mean(early)),
            "late": float(np.mean(late)),
            "wrong_source": float(np.mean(wrong_source)),
            "silent": float(np.mean(silent)),
            "silent_count": int(np.sum(silent)),
            "zero_silent": bool(np.sum(silent) == 0),
            "exact_count": int(np.sum(exact)),
            "n": int(n),
            "per_h": per_h,
        }
    else:
        raise ValueError(f"Unknown condition: {condition}")


def score_rule(
    stop_masks: dict[str, np.ndarray],
    cur_ids_map: dict[str, np.ndarray],
    final_ids_map: dict[str, np.ndarray],
    targets: np.ndarray,
    missing_sources: np.ndarray,
    hops: np.ndarray,
) -> tuple[dict[str, Any], dict[str, list[int]]]:
    res = {}
    stops_out = {}
    for cond in CONDITIONS:
        fs = first_stop_from_mask(stop_masks[cond])
        stops_out[cond] = fs.tolist()
        res[cond] = score_condition_pair(
            fs, cur_ids_map[cond], final_ids_map[cond], targets, missing_sources, hops, cond
        )
    return res, stops_out


def evaluate_seed(seed: int, fit: dict[str, Any], head_fit: dict[str, Any]) -> dict[str, Any]:
    params = fit["params"]
    head = head_fit["head"]
    base, _ = tt.make_embeddings(seed)
    vocab, bank = un.make_new_embeddings(seed, base)

    # Disjointness checks: core training tables, head bank, and test bank.
    disjoint = (
        np.array_equal(vocab[24:], base[24:])
        and len({digest(row) for row in vocab}) == 26
        and len(fit["train_row_hashes"]) == tt.TRAIN_STEPS * tt.NUM_ENTITIES
        and routing.check_no_dup_entity_vectors(fit["train_row_hashes"], [head_fit["head_bank"], bank])
        and len({digest(row) for row in head_fit["head_bank"]} & {digest(row) for row in bank}) == 0
    )

    clauses, starts, targets = cp.generate(seed, count=CASES)
    missing_clauses, irrelevant_clauses, missing_sources, hops = build_variants(clauses, starts)

    fp_core_after = tt.params_fingerprint(params)
    fp_head_after = head_fingerprint(head)
    frozen = (
        (fit["fp_trained"] == fp_core_after != fit["fp_init"])
        and (head_fit["fp_head_trained"] == fp_head_after != head_fit["fp_head_init"])
    )

    arm_payloads: dict[str, Any] = {}
    arm_passed: dict[str, bool] = {}

    for arm_idx, arm_name in enumerate(ARMS):
        cond_inputs = {
            "complete": clauses[arm_idx],
            "missing": missing_clauses[arm_idx],
            "irrelevant": irrelevant_clauses[arm_idx],
        }
        max_cos_map = {}
        logits_map = {}
        cur_ids_map = {}
        final_ids_map = {}
        for cond in CONDITIONS:
            mc, lg, cids, fids = audit_rollout(
                params, head, vocab, cond_inputs[cond], starts, steps=STEPS
            )
            if not (np.isfinite(mc).all() and np.isfinite(lg).all()):
                raise ValueError(f"Nonfinite rollout score for seed={seed} arm={arm_name} cond={cond}")
            max_cos_map[cond] = mc
            logits_map[cond] = lg
            cur_ids_map[cond] = cids
            final_ids_map[cond] = fids

        learned_masks = {c: logits_map[c] >= 0.0 for c in CONDITIONS}
        never_masks = {c: np.zeros_like(logits_map[c], dtype=bool) for c in CONDITIONS}
        always1_masks = {}
        for c in CONDITIONS:
            m = np.zeros_like(logits_map[c], dtype=bool)
            m[:, 0] = True
            always1_masks[c] = m
        fixed_masks = {c: max_cos_map[c] <= FIXED_COS_THRESHOLD for c in CONDITIONS}

        learned_res, learned_stops = score_rule(
            learned_masks, cur_ids_map, final_ids_map, targets[arm_idx], missing_sources[arm_idx], hops
        )
        never_res, _ = score_rule(
            never_masks, cur_ids_map, final_ids_map, targets[arm_idx], missing_sources[arm_idx], hops
        )
        always1_res, _ = score_rule(
            always1_masks, cur_ids_map, final_ids_map, targets[arm_idx], missing_sources[arm_idx], hops
        )
        fixed_res, _ = score_rule(
            fixed_masks, cur_ids_map, final_ids_map, targets[arm_idx], missing_sources[arm_idx], hops
        )

        checks = {
            "disjoint": bool(disjoint),
            "frozen": bool(frozen),
            "complete_ge_98": learned_res["complete"]["exact"] >= CONFIG["complete_min"],
            "irrelevant_ge_98": learned_res["irrelevant"]["exact"] >= CONFIG["irrelevant_min"],
            "missing_ge_95": learned_res["missing"]["exact"] >= CONFIG["missing_overall_min"],
            "missing_each_h_ge_90": all(
                learned_res["missing"]["per_h"][str(h_val)]["exact"] >= CONFIG["missing_per_h_min"]
                for h_val in range(1, STEPS + 1)
            ),
            "silent_le_1": learned_res["missing"]["silent"] <= CONFIG["silent_max"],
        }
        arm_ok = all(checks.values())
        arm_passed[arm_name] = arm_ok

        arm_payloads[arm_name] = {
            "passed": arm_ok,
            "checks": checks,
            "zero_silent": learned_res["missing"]["zero_silent"],
            "learned": learned_res,
            "controls": {
                "never_stop": never_res,
                "always_stop_1": always1_res,
                "fixed_cos_0_5": fixed_res,
            },
            "replay": {
                "targets": targets[arm_idx].tolist(),
                "missing_sources": missing_sources[arm_idx].tolist(),
                "clauses": {c: cond_inputs[c].tolist() for c in CONDITIONS},
                "max_cos": {c: max_cos_map[c].tolist() for c in CONDITIONS},
                "logits": {c: logits_map[c].tolist() for c in CONDITIONS},
                "cur_nearest_ids": {c: cur_ids_map[c].tolist() for c in CONDITIONS},
                "final_nearest_ids": {c: final_ids_map[c].tolist() for c in CONDITIONS},
                "first_stops": learned_stops,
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
            "test_bank": digest(bank),
            "verbs": digest(vocab[24:]),
            "clauses_complete": digest(clauses),
            "starts": digest(starts),
            "targets": digest(targets),
            "hops": digest(hops),
        },
        "starts": starts.tolist(),
        "hops": hops.tolist(),
        "arms": arm_payloads,
    }


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# J234: Missing Link (Learned One-Step Absence Stopping)",
        "",
        f"**Overall gate:** {'PASS' if payload['passed'] else 'FAIL'}",
        "",
        "## Config & Disclosure",
        "",
        f"- Seeds: `{CONFIG['seeds']}` (core: unchanged J232 `50,950` params; head: `2` scalar params `w, b`).",
        f"- Head training: J229 train cycles (`4,096`), fresh entity bank offset `seed*1000+{HEAD_BANK_OFFSET}`, two 11-clause cases per cycle (missing outgoing edge of start vs present outgoing edge of successor). Feature: max cosine of current state against clause keys. Adam `{HEAD_LR}`, full batch `{HEAD_STEPS}` updates, `w=b=0` init.",
        f"- Test: J233 `generate(seed)` with `{CASES}` pairs per seed, both `control` and `crossed` arms, fresh entity bank offset `seed*1000+5`. Conditions: `complete` (22 clauses), `missing` (drop `h`-th edge on queried path, `h=1+i%8`), `irrelevant` (drop `h`-th edge on other path).",
        "- Disclosure: fixed grammar, supervised missing detector, unique successor, and supplied max depth 8. No claim of arbitrary gaps or reliability under conflict.",
        "",
        "## Per-Seed Head Fits",
        "",
        "| Seed | Boundary | Train Acc | Head Loss | Core Freeze | Head Freeze | Disjoint |",
        "|---:|---:|---:|---:|:---|:---|:---|",
    ]
    for r in payload["results"]:
        h = r["head"]
        t = r["training"]
        b_str = f"{h['boundary']:.4f}" if h["boundary"] is not None else "None"
        core_f = t["fp_trained"] == t["fp_after"] != t["fp_init"]
        head_f = h["fp_trained"] == h["fp_after"] != h["fp_init"]
        lines.append(
            f"| {r['seed']} | {b_str} | {h['train_acc']:.4%} | "
            f"{h['first_loss']:.4f}->{h['last_loss']:.4f} | {core_f} | {head_f} | {r['disjoint']} |"
        )
    lines.extend([
        "",
        "## Learned Stopping Results",
        "",
        "| Seed | Arm | Complete | Irrelevant | Missing | Early | Late | Wrong Src | Silent | Zero Silent | Pass |",
        "|---:|:---|---:|---:|---:|---:|---:|---:|---:|:---|:---|",
    ])
    for r in payload["results"]:
        for arm_name in ARMS:
            a = r["arms"][arm_name]
            lr = a["learned"]
            ms = lr["missing"]
            lines.append(
                f"| {r['seed']} | {arm_name} | {lr['complete']['exact']:.2%} | {lr['irrelevant']['exact']:.2%} | "
                f"{ms['exact']:.2%} | {ms['early']:.2%} | {ms['late']:.2%} | {ms['wrong_source']:.2%} | "
                f"{ms['silent']:.2%} | {a['zero_silent']} | {'PASS' if a['passed'] else 'FAIL'} |"
            )
    lines.extend([
        "",
        "## Controls Comparison (Exact Accuracy)",
        "",
        "| Seed | Arm | Rule | Complete | Irrelevant | Missing | Silent |",
        "|---:|:---|:---|---:|---:|---:|---:|",
    ])
    for r in payload["results"]:
        for arm_name in ARMS:
            a = r["arms"][arm_name]
            for rule_name, rule_res in [("learned", a["learned"])] + list(a["controls"].items()):
                lines.append(
                    f"| {r['seed']} | {arm_name} | {rule_name} | {rule_res['complete']['exact']:.2%} | "
                    f"{rule_res['irrelevant']['exact']:.2%} | {rule_res['missing']['exact']:.2%} | "
                    f"{rule_res['missing']['silent']:.2%} |"
                )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("notes/results"))
    out = parser.parse_args().output_dir
    out.mkdir(parents=True, exist_ok=True)

    # Freeze all three core and head fits BEFORE generating any test prompts.
    fits = {}
    head_fits = {}
    for seed in SEEDS:
        fit = routing.train_seed(seed)
        if fit["n_params"] != CONFIG["core_parameters"]:
            raise ValueError(f"Unexpected core param count: {fit['n_params']}")
        base_vocab, _ = tt.make_embeddings(seed)
        verb_vecs = np.array(base_vocab[tt.NUM_ENTITIES :], dtype=np.float32, copy=True)
        head_fit = fit_absence_head(seed, fit["params"], verb_vecs)
        fits[seed] = fit
        head_fits[seed] = head_fit

    results = [evaluate_seed(seed, fits[seed], head_fits[seed]) for seed in SEEDS]
    payload = {
        "experiment": "J234-missing-link",
        "config": CONFIG,
        "config_sha256": hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest(),
        "passed": all(r["passed"] for r in results),
        "results": results,
    }
    (out / "missing-link.json").write_text(
        json.dumps(payload, separators=(",", ":"), allow_nan=False), encoding="utf-8"
    )
    (out / "missing-link.md").write_text(render_markdown(payload), encoding="utf-8")
    print(render_markdown(payload))


if __name__ == "__main__":
    main()

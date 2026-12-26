"""J232: Soft token-routing encoder for unseen-name four-hop text transitions.

Tests whether a learned soft copy bias lets the continuous attention update
carry unfamiliar entity identity through four hops. The ONLY change vs J231 is
the clause encoder:
  Dense(192, 256) -> gelu -> Dense(256, 6)
reshaped to [..., C, 2, 3], with softmax across all three surface positions
independently for key and value. Each key/value vector is the weighted sum of
the three original 64D token vectors.

No masks, position rules, role labels, verb tests, auxiliary supervision,
identity skip elsewhere, or intermediate decoding.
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

from experiments import random_bindings as rb
from experiments import text_transitions as tt
from experiments import unseen_names as un

ARMS = rb.ARMS
NUM_SLOTS = 3
ROUTING_OUT = 2 * NUM_SLOTS  # 6 logits -> [key, value] x [pos0, pos1, pos2]
J231_BASELINE_PATH = Path("notes/results/random-bindings.json")
J231_GAIN_MIN = 0.40


def init_params(seed: int) -> dict[str, jnp.ndarray]:
    """Glorot uniform weights, zero bias for Dense(192,256)->gelu->Dense(256,6)."""
    key = jax.random.key(seed)
    k1, k2 = jax.random.split(key)
    in1, out1 = NUM_SLOTS * tt.EMB_DIM, tt.MLP_HIDDEN
    lim1 = jnp.sqrt(6.0 / (in1 + out1))
    w1 = jax.random.uniform(k1, (in1, out1), dtype=jnp.float32, minval=-lim1, maxval=lim1)
    b1 = jnp.zeros((out1,), dtype=jnp.float32)

    in2, out2 = tt.MLP_HIDDEN, ROUTING_OUT
    lim2 = jnp.sqrt(6.0 / (in2 + out2))
    w2 = jax.random.uniform(k2, (in2, out2), dtype=jnp.float32, minval=-lim2, maxval=lim2)
    b2 = jnp.zeros((out2,), dtype=jnp.float32)
    return {"w1": w1, "b1": b1, "w2": w2, "b2": b2}


def routing_weights(params: dict[str, jnp.ndarray], clause_embs: jnp.ndarray) -> jnp.ndarray:
    """Compute soft copy weights over all 3 surface positions.

    clause_embs: [..., C, 192] -> weights [..., C, 2, 3] (key/value, slot).
    """
    h = jax.nn.gelu(clause_embs @ params["w1"] + params["b1"])
    logits = h @ params["w2"] + params["b2"]
    logits = logits.reshape(*clause_embs.shape[:-1], 2, NUM_SLOTS)
    return jax.nn.softmax(logits, axis=-1)


def encode_clauses(
    params: dict[str, jnp.ndarray], clause_embs: jnp.ndarray
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """clause_embs: [..., C, 192] -> keys [..., C, 64], values [..., C, 64]."""
    w = routing_weights(params, clause_embs)  # [..., C, 2, 3]
    tokens = clause_embs.reshape(*clause_embs.shape[:-1], NUM_SLOTS, tt.EMB_DIM)  # [..., C, 3, 64]
    # Weighted sum over the 3 original 64D token vectors
    kv = jnp.einsum("...ms,...sd->...md", w, tokens)  # [..., C, 2, 64]
    return kv[..., 0, :], kv[..., 1, :]


def rollout_continuous(
    params: dict[str, jnp.ndarray],
    clause_embs: jnp.ndarray,
    start_emb: jnp.ndarray,
    steps: int = tt.NUM_STEPS,
) -> jnp.ndarray:
    """Return continuous latent states after each step: [B, steps, 64]."""
    keys, values = encode_clauses(params, clause_embs)
    states = []
    cur = tt.l2_normalize(start_emb, axis=-1)
    for _ in range(steps):
        cur = tt.step_fn(cur, keys, values)
        states.append(cur)
    return jnp.stack(states, axis=1)


def rollout_discrete(
    params: dict[str, jnp.ndarray],
    clause_embs: jnp.ndarray,
    start_emb: jnp.ndarray,
    entity_table: jnp.ndarray,
    steps: int = tt.NUM_STEPS,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Four discrete nearest-ID feedback steps (diagnostic only)."""
    keys, values = encode_clauses(params, clause_embs)
    e_norm = tt.l2_normalize(entity_table, axis=-1)
    cur = tt.l2_normalize(start_emb, axis=-1)
    pred_ids_list = []
    scores_list = []
    states_list = []
    for _ in range(steps):
        cur = tt.step_fn(cur, keys, values)
        s_norm = tt.l2_normalize(cur, axis=-1)
        scores = s_norm @ e_norm.T
        ids = jnp.argmax(scores, axis=-1).astype(jnp.int32)
        cur = e_norm[ids]
        pred_ids_list.append(ids)
        scores_list.append(scores)
        states_list.append(cur)
    return (
        jnp.stack(pred_ids_list, axis=1),
        jnp.stack(scores_list, axis=1),
        jnp.stack(states_list, axis=1),
    )


def eval_arm(
    params: dict[str, jnp.ndarray],
    vocab: np.ndarray,
    entity_table: np.ndarray,
    test_clauses_fwd: np.ndarray,
    test_clauses_rev: np.ndarray,
    test_starts: np.ndarray,
    fwd_targets: np.ndarray,
    rev_targets: np.ndarray,
    discrete: bool = False,
) -> dict[str, Any]:
    vocab_j = jnp.asarray(vocab, dtype=jnp.float32)
    entity_j = jnp.asarray(entity_table, dtype=jnp.float32)

    def _run(c_ids: np.ndarray, s_ids: np.ndarray):
        c_j = jnp.asarray(c_ids, dtype=jnp.int32)
        s_j = jnp.asarray(s_ids, dtype=jnp.int32)
        c_embs = vocab_j[c_j].reshape(c_j.shape[0], c_j.shape[1], NUM_SLOTS * tt.EMB_DIM)
        s_embs = tt.l2_normalize(entity_j[s_j], axis=-1)
        if discrete:
            pred_ids, scores, _ = rollout_discrete(params, c_embs, s_embs, entity_j, tt.NUM_STEPS)
        else:
            states = rollout_continuous(params, c_embs, s_embs, tt.NUM_STEPS)
            pred_ids, scores = un.score_states_full(states, entity_j)
        return (
            np.asarray(jax.device_get(pred_ids), dtype=np.int32),
            np.asarray(jax.device_get(scores), dtype=np.float32),
        )

    fwd_preds, fwd_scores = _run(test_clauses_fwd, test_starts)
    rev_preds, rev_scores = _run(test_clauses_rev, test_starts)
    metrics = tt.evaluate_predictions(fwd_preds, rev_preds, fwd_targets, rev_targets)
    return {
        "metrics": metrics,
        "fwd_preds": fwd_preds,
        "rev_preds": rev_preds,
        "fwd_scores": fwd_scores,
        "rev_scores": rev_scores,
    }


def summarize_position_weights_by_verb(
    params: dict[str, jnp.ndarray],
    vocab: np.ndarray,
    clauses: np.ndarray,
) -> dict[str, list[list[float]]]:
    """Mean learned [key, value] x [pos0, pos1, pos2] weights grouped by verb ID."""
    vocab_j = jnp.asarray(vocab, dtype=jnp.float32)
    c_j = jnp.asarray(clauses, dtype=jnp.int32)
    c_embs = vocab_j[c_j].reshape(c_j.shape[0], c_j.shape[1], NUM_SLOTS * tt.EMB_DIM)
    w = np.asarray(jax.device_get(routing_weights(params, c_embs)), dtype=np.float32)
    verbs = clauses[..., 1]
    out: dict[str, list[list[float]]] = {}
    for name, verb_id in (("follows", tt.VERB_FOLLOWS), ("precedes", tt.VERB_PRECEDES)):
        mask = verbs == verb_id
        mean_w = w[mask].mean(axis=0)  # [2, 3]
        out[name] = [[round(float(x), 6) for x in row] for row in mean_w]
    return out


def check_new_gate(
    metrics: dict[str, Any],
    j231_new_fwd_k4: float,
    split_checks: dict[str, bool],
    freeze_ok: bool,
    no_dup_rows: bool,
    no_dup_entity_vecs: bool,
) -> dict[str, Any]:
    checks = {
        "split_ok": all(split_checks.values()) and bool(no_dup_rows) and bool(no_dup_entity_vecs),
        "freeze_ok": bool(freeze_ok),
        "fwd_k1_ge_95": metrics["fwd_k1"] >= tt.ONE_HOP_MIN,
        "rev_k1_ge_95": metrics["rev_k1"] >= tt.ONE_HOP_MIN,
        "fwd_k4_ge_80": metrics["fwd_k4"] >= tt.K4_MIN,
        "rev_k4_ge_80": metrics["rev_k4"] >= tt.K4_MIN,
        "both_correct_ge_75": metrics["both_correct"] >= tt.BOTH_CORRECT_MIN,
        "fwd_k4_beats_single_update_40pp": (
            metrics["fwd_k4"] - metrics["control_single_update_same_target"] >= tt.CONTROL_MARGIN_MIN
        ),
        "fwd_k4_beats_verbs_flipped_40pp": (
            metrics["fwd_k4"] - metrics["control_verbs_flipped_same_target"] >= tt.CONTROL_MARGIN_MIN
        ),
        "fwd_k4_beats_j231_new_40pp": (metrics["fwd_k4"] - j231_new_fwd_k4 >= J231_GAIN_MIN),
    }
    return {"passed": all(checks.values()), "checks": checks}


def check_seed_all_gates(
    original_metrics: dict[str, Any],
    permuted_metrics: dict[str, Any],
    new_metrics: dict[str, Any],
    j231_new_fwd_k4: float,
    split_checks: dict[str, bool],
    freeze_ok: bool,
    no_dup_rows: bool,
    no_dup_entity_vecs: bool,
) -> dict[str, Any]:
    orig_gate = tt.check_seed_pass(original_metrics, split_checks, freeze_ok)
    perm_gate = tt.check_seed_pass(permuted_metrics, split_checks, freeze_ok)
    new_gate = check_new_gate(
        new_metrics, j231_new_fwd_k4, split_checks, freeze_ok, no_dup_rows, no_dup_entity_vecs
    )
    return {
        "passed": bool(orig_gate["passed"] and perm_gate["passed"] and new_gate["passed"]),
        "original": orig_gate,
        "permuted": perm_gate,
        "new": new_gate,
    }


def load_j231_baseline(path: Path = J231_BASELINE_PATH) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    by_seed = {int(r["seed"]): r for r in payload["results"]}
    return payload, by_seed


def verify_j231_match(
    j231_config: dict[str, Any],
    j231_seed: dict[str, Any],
    batch_sha256: str,
    tables_sha256: str,
    test_clauses: np.ndarray,
    test_starts: np.ndarray,
    fwd_targets: np.ndarray,
    rev_targets: np.ndarray,
) -> dict[str, bool]:
    return {
        "batch_sha256_match": j231_seed["hashes"]["batch_indices_sha256"] == batch_sha256,
        "tables_sha256_match": j231_seed["hashes"]["tables_sha256"] == tables_sha256,
        "test_clauses_match": np.array_equal(
            np.asarray(j231_seed["test_clauses"], dtype=np.int32), test_clauses
        ),
        "test_starts_match": np.array_equal(
            np.asarray(j231_seed["test_starts"], dtype=np.int32), test_starts
        ),
        "fwd_targets_match": np.array_equal(
            np.asarray(j231_seed["fwd_targets"], dtype=np.int32), fwd_targets
        ),
        "rev_targets_match": np.array_equal(
            np.asarray(j231_seed["rev_targets"], dtype=np.int32), rev_targets
        ),
        "config_match": (
            j231_config["num_entities"] == tt.NUM_ENTITIES
            and j231_config["cycle_len"] == tt.CYCLE_LEN
            and j231_config["emb_dim"] == tt.EMB_DIM
            and j231_config["mlp_hidden"] == tt.MLP_HIDDEN
            and j231_config["attn_temp"] == tt.ATTN_TEMP
            and j231_config["num_steps"] == tt.NUM_STEPS
            and j231_config["train_cycles"] == tt.TRAIN_CYCLES
            and j231_config["test_cycles"] == tt.TEST_CYCLES
            and j231_config["train_steps"] == tt.TRAIN_STEPS
            and j231_config["batch_size"] == tt.BATCH_SIZE
            and j231_config["learning_rate"] == tt.LEARNING_RATE
            and j231_config["binding_rng_offset"] == rb.BINDING_RNG_OFFSET
        ),
    }


def check_no_dup_entity_vectors(
    train_row_hashes: set[str],
    eval_tables: list[np.ndarray],
) -> bool:
    for table in eval_tables:
        for row in np.asarray(table, dtype=np.float32):
            if hashlib.sha256(row.tobytes()).hexdigest() in train_row_hashes:
                return False
    return True


def train_seed(seed: int) -> dict[str, Any]:
    data = tt.generate_dataset(seed)
    no_dup_rows = rb.check_train_eval_no_dup_rows(data["train_clauses"], data["test_clauses"])
    assert no_dup_rows, f"Duplicate clause row found between train and eval for seed {seed}"

    base_vocab, _ = tt.make_embeddings(seed)
    verb_vecs = np.array(base_vocab[tt.NUM_ENTITIES :], dtype=np.float32, copy=True)
    verb_vecs_j = jnp.asarray(verb_vecs, dtype=jnp.float32)

    train_clauses_j = jnp.asarray(data["train_clauses"], dtype=jnp.int32)
    train_starts_j = jnp.asarray(data["train_starts"], dtype=jnp.int32)
    train_targets_j = jnp.asarray(data["train_targets"], dtype=jnp.int32)

    params = init_params(seed)
    n_params = un.count_params(params)
    fp_init = tt.params_fingerprint(params)
    optimizer = optax.adam(tt.LEARNING_RATE)
    opt_state = optimizer.init(params)

    @jax.jit
    def loss_fn(
        p: dict[str, jnp.ndarray],
        entity_j: jnp.ndarray,
        c_ids: jnp.ndarray,
        s_ids: jnp.ndarray,
        t_ids: jnp.ndarray,
    ):
        vocab_j = jnp.concatenate([entity_j, verb_vecs_j], axis=0)
        c_embs = vocab_j[c_ids].reshape(c_ids.shape[0], c_ids.shape[1], NUM_SLOTS * tt.EMB_DIM)
        s_embs = entity_j[s_ids]
        t_embs = tt.l2_normalize(entity_j[t_ids], axis=-1)
        keys, values = encode_clauses(p, c_embs)
        pred = tt.step_fn(s_embs, keys, values)
        cos = jnp.sum(pred * t_embs, axis=-1)
        return jnp.mean(1.0 - cos)

    @jax.jit
    def train_step(
        p: dict[str, jnp.ndarray],
        o_state: optax.OptState,
        entity_j: jnp.ndarray,
        c_ids: jnp.ndarray,
        s_ids: jnp.ndarray,
        t_ids: jnp.ndarray,
    ):
        loss, grads = jax.value_and_grad(loss_fn)(p, entity_j, c_ids, s_ids, t_ids)
        updates, new_o_state = optimizer.update(grads, o_state, p)
        new_p = optax.apply_updates(p, updates)
        return new_p, new_o_state, loss

    batch_rng = np.random.default_rng(seed * 1000 + 4)
    binding_rng = np.random.default_rng(seed * 1000 + rb.BINDING_RNG_OFFSET)
    batch_hasher = hashlib.sha256()
    tables_hasher = hashlib.sha256()
    train_row_hashes: set[str] = set()

    first_loss = None
    last_loss = None
    for step in range(tt.TRAIN_STEPS):
        idx = batch_rng.integers(0, tt.TRAIN_CYCLES, size=tt.BATCH_SIZE)
        batch_hasher.update(np.asarray(idx, dtype=np.int64).tobytes())

        step_entities = rb.make_step_entity_table(binding_rng)
        tables_hasher.update(step_entities.tobytes())
        for row in step_entities:
            train_row_hashes.add(hashlib.sha256(row.tobytes()).hexdigest())

        params, opt_state, loss = train_step(
            params,
            opt_state,
            jnp.asarray(step_entities, dtype=jnp.float32),
            train_clauses_j[idx],
            train_starts_j[idx],
            train_targets_j[idx],
        )
        if step == 0:
            first_loss = float(loss)
        if step == tt.TRAIN_STEPS - 1:
            last_loss = float(loss)

    fp_trained = tt.params_fingerprint(params)

    return dict(
        params=params,
        data=data,
        no_dup_rows=no_dup_rows,
        n_params=n_params,
        fp_init=fp_init,
        fp_trained=fp_trained,
        first_loss=first_loss,
        last_loss=last_loss,
        batch_sha256=batch_hasher.hexdigest()[:16],
        tables_sha256=tables_hasher.hexdigest()[:16],
        train_row_hashes=train_row_hashes,
    )


def evaluate_seed(
    seed: int,
    j231_config: dict[str, Any],
    j231_seed: dict[str, Any],
    *,
    params: dict[str, jnp.ndarray],
    data: dict[str, Any],
    no_dup_rows: bool,
    n_params: int,
    fp_init: str,
    fp_trained: str,
    first_loss: float,
    last_loss: float,
    batch_sha256: str,
    tables_sha256: str,
    train_row_hashes: set[str],
) -> dict[str, Any]:
    orig_vocab, orig_entities = tt.make_embeddings(seed)
    perm_vocab, perm_entities, perm_indices = un.make_permuted_embeddings(seed, orig_vocab)
    new_vocab, new_entities = un.make_new_embeddings(seed, orig_vocab)
    overlap = un.embedding_overlap_stats(new_entities, orig_entities)
    no_dup_entity_vecs = check_no_dup_entity_vectors(
        train_row_hashes, [orig_entities, perm_entities, new_entities]
    )
    assert no_dup_entity_vecs, f"Train/eval duplicate entity vector found for seed {seed}"

    test_clauses_fwd = data["test_clauses"]
    test_clauses_rev = tt.reverse_verbs(test_clauses_fwd)
    test_starts = data["test_starts"]
    fwd_targets = data["test_fwd_targets"]
    rev_targets = data["test_rev_targets"]

    j231_match = verify_j231_match(
        j231_config,
        j231_seed,
        batch_sha256,
        tables_sha256,
        test_clauses_fwd,
        test_starts,
        fwd_targets,
        rev_targets,
    )
    assert all(j231_match.values()), f"J231 baseline mismatch for seed {seed}: {j231_match}"

    arm_results: dict[str, dict[str, Any]] = {}
    arm_results["original"] = eval_arm(
        params, orig_vocab, orig_entities, test_clauses_fwd, test_clauses_rev, test_starts, fwd_targets, rev_targets
    )
    arm_results["permuted"] = eval_arm(
        params, perm_vocab, perm_entities, test_clauses_fwd, test_clauses_rev, test_starts, fwd_targets, rev_targets
    )
    arm_results["new"] = eval_arm(
        params, new_vocab, new_entities, test_clauses_fwd, test_clauses_rev, test_starts, fwd_targets, rev_targets
    )
    arm_results["new_discrete"] = eval_arm(
        params,
        new_vocab,
        new_entities,
        test_clauses_fwd,
        test_clauses_rev,
        test_starts,
        fwd_targets,
        rev_targets,
        discrete=True,
    )

    step1_pos_weights_by_verb = {
        "original": summarize_position_weights_by_verb(params, orig_vocab, test_clauses_fwd),
        "permuted": summarize_position_weights_by_verb(params, perm_vocab, test_clauses_fwd),
        "new": summarize_position_weights_by_verb(params, new_vocab, test_clauses_fwd),
    }

    fp_after_eval = tt.params_fingerprint(params)
    freeze_ok = (fp_trained == fp_after_eval) and (fp_init != fp_trained)

    sym_fwd_ok = 0
    sym_rev_ok = 0
    for i in range(tt.TEST_CYCLES):
        if tt.symbolic_traverse(test_clauses_fwd[i], int(test_starts[i]), tt.NUM_STEPS) == [
            int(x) for x in fwd_targets[i]
        ]:
            sym_fwd_ok += 1
        if tt.symbolic_traverse(test_clauses_rev[i], int(test_starts[i]), tt.NUM_STEPS) == [
            int(x) for x in rev_targets[i]
        ]:
            sym_rev_ok += 1

    orig_m = arm_results["original"]["metrics"]
    j231_new_m = j231_seed["arms"]["new"]["metrics"]
    gates = check_seed_all_gates(
        orig_m,
        arm_results["permuted"]["metrics"],
        arm_results["new"]["metrics"],
        float(j231_new_m["fwd_k4"]),
        data["checks"],
        freeze_ok,
        no_dup_rows,
        no_dup_entity_vecs,
    )

    arms_out: dict[str, Any] = {}
    for arm_name in ARMS:
        ar = arm_results[arm_name]
        arms_out[arm_name] = {
            "metrics": ar["metrics"],
            "delta_vs_original": rb.delta_metrics(ar["metrics"], orig_m),
            "delta_vs_j231_new": rb.delta_metrics(ar["metrics"], j231_new_m),
            "fwd_preds": ar["fwd_preds"].tolist(),
            "rev_preds": ar["rev_preds"].tolist(),
            "fwd_scores": ar["fwd_scores"].tolist(),
            "rev_scores": ar["rev_scores"].tolist(),
        }

    return {
        "seed": seed,
        "param_count": n_params,
        "first_loss": first_loss,
        "final_loss": last_loss,
        "fp_init": fp_init,
        "fp_trained": fp_trained,
        "fp_after_eval": fp_after_eval,
        "freeze_ok": freeze_ok,
        "split_checks": data["checks"],
        "no_train_eval_dup_rows": no_dup_rows,
        "no_train_eval_dup_entity_vecs": no_dup_entity_vecs,
        "j231_match": j231_match,
        "j231_new_metrics": j231_new_m,
        "hashes": {
            "batch_indices_sha256": batch_sha256,
            "tables_sha256": tables_sha256,
        },
        "train_group_counts": data["group_counts"],
        "unique_test_cycles": data["unique_test_cycles"],
        "permuted_indices": perm_indices,
        "new_overlap": overlap,
        "symbolic_ceiling_fwd": sym_fwd_ok / tt.TEST_CYCLES,
        "symbolic_ceiling_rev": sym_rev_ok / tt.TEST_CYCLES,
        "step1_pos_weights_by_verb": step1_pos_weights_by_verb,
        "gate": gates,
        "test_clauses": test_clauses_fwd.tolist(),
        "test_starts": test_starts.tolist(),
        "fwd_targets": fwd_targets.tolist(),
        "rev_targets": rev_targets.tolist(),
        "arms": arms_out,
    }


def write_markdown(summary: dict[str, Any], path: Path) -> None:
    lines = [
        "# J232: Token Routing (Soft Copy Bias Over Three Surface Positions)",
        "",
        f"**Overall gate:** {'PASS' if summary['all_passed'] else 'FAIL'}",
        "",
        "## Config",
        "",
        f"- Seeds: `{summary['config']['seeds']}` (fitted count: `{summary['fitted_count']}`)",
        f"- Trainable parameters: `{summary['results'][0]['param_count']}` (smaller than J231's `82304`)",
        f"- Encoder (only change vs J231): shared `Dense(192,256)` -> `gelu` -> `Dense(256,6)`, reshaped to `[2,3]`, softmax over all 3 surface positions independently for key and value; weighted sum of the 3 original 64D token vectors (soft copy bias).",
        f"- Entities: `{summary['config']['num_entities']}` (2 sets of 12), cycle length `{summary['config']['cycle_len']}`, dim `{summary['config']['emb_dim']}`, attention temp `{summary['config']['attn_temp']}`",
        f"- Train: `{summary['config']['train_cycles']}` within-set cycles/seed; Test: `{summary['config']['test_cycles']}` alternating-set cycles/seed",
        f"- Training: Adam `{summary['config']['learning_rate']}`, `{summary['config']['train_steps']}` steps, batch `{summary['config']['batch_size']}`, one-hop `1 - cosine` loss",
        "- Disclosure: soft copy bias and smaller model explicitly noted. Fresh random vectors, fixed grammar, supplied segmentation/start/horizon. No claim of natural language or fresh worlds.",
        "",
        "## Per-Seed Results",
        "",
        "| Seed | Arm | Fwd k1 | Fwd k2 | Fwd k3 | Fwd k4 | Rev k1 | Rev k4 | Both | Single-Upd Ctrl | Flip-Verbs Ctrl | ΔFwd k4 vs J231 new | Gate |",
        "|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|",
    ]
    for r in summary["results"]:
        for arm_name in ARMS:
            a = r["arms"][arm_name]
            m = a["metrics"]
            d = a["delta_vs_j231_new"]
            fa = m["fwd_acc_per_step"]
            g_str = "diag" if arm_name == "new_discrete" else ("PASS" if r["gate"][arm_name]["passed"] else "FAIL")
            lines.append(
                f"| {r['seed']} | {arm_name} | {fa[0]:.3f} | {fa[1]:.3f} | {fa[2]:.3f} | {fa[3]:.3f} | "
                f"{m['rev_k1']:.3f} | {m['rev_k4']:.3f} | {m['both_correct']:.3f} | "
                f"{m['control_single_update_same_target']:.3f} | {m['control_verbs_flipped_same_target']:.3f} | "
                f"{d['fwd_k4']:+.3f} | {g_str} |"
            )
    lines.extend([
        "",
        "## Losses, Fingerprints & Hashes",
        "",
        "| Seed | Init Loss | Final Loss | fp_init | fp_trained | fp_after_eval | freeze_ok | batch_sha256 | tables_sha256 | no_dup_rows | no_dup_vecs |",
        "|---:|---:|---:|:---|:---|:---|:---|:---|:---|:---|:---|",
    ])
    for r in summary["results"]:
        h = r["hashes"]
        lines.append(
            f"| {r['seed']} | {r['first_loss']:.4f} | {r['final_loss']:.4f} | "
            f"`{r['fp_init']}` | `{r['fp_trained']}` | `{r['fp_after_eval']}` | `{r['freeze_ok']}` | "
            f"`{h['batch_indices_sha256']}` | `{h['tables_sha256']}` | `{r['no_train_eval_dup_rows']}` | `{r['no_train_eval_dup_entity_vecs']}` |"
        )
    lines.extend([
        "",
        "## Step-1 Learned Position Weights by Verb (new arm, post-inference audit)",
        "",
        "| Seed | Verb | Key [pos0, pos1, pos2] | Value [pos0, pos1, pos2] |",
        "|---:|:---|:---|:---|",
    ])
    for r in summary["results"]:
        pw = r["step1_pos_weights_by_verb"]["new"]
        for verb_name in ("follows", "precedes"):
            lines.append(
                f"| {r['seed']} | {verb_name} | {pw[verb_name][0]} | {pw[verb_name][1]} |"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="J232 token routing experiment")
    parser.add_argument("--output-dir", type=Path, default=Path("notes/results"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Freeze all three fits BEFORE reading prior archives
    frozen = {seed: train_seed(seed) for seed in tt.SEEDS}
    j231_payload, j231_by_seed = load_j231_baseline()
    j231_config = j231_payload["config"]

    results = [evaluate_seed(seed, j231_config, j231_by_seed[seed], **frozen[seed]) for seed in tt.SEEDS]
    all_passed = all(r["gate"]["passed"] for r in results)

    summary = {
        "experiment": "J232-token-routing",
        "fitted_count": len(results),
        "all_passed": all_passed,
        "code_hash": rb.sha256_file(Path(__file__)),
        "config": {
            "seeds": list(tt.SEEDS),
            "num_entities": tt.NUM_ENTITIES,
            "cycle_len": tt.CYCLE_LEN,
            "emb_dim": tt.EMB_DIM,
            "mlp_hidden": tt.MLP_HIDDEN,
            "routing_out": ROUTING_OUT,
            "num_slots": NUM_SLOTS,
            "attn_temp": tt.ATTN_TEMP,
            "num_steps": tt.NUM_STEPS,
            "train_cycles": tt.TRAIN_CYCLES,
            "test_cycles": tt.TEST_CYCLES,
            "train_steps": tt.TRAIN_STEPS,
            "batch_size": tt.BATCH_SIZE,
            "learning_rate": tt.LEARNING_RATE,
            "binding_rng_offset": rb.BINDING_RNG_OFFSET,
            "new_emb_rng_offset": 5,
            "perm_emb_rng_offset": 6,
            "arms": list(ARMS),
            "copy_bias": True,
            "thresholds": {
                "one_hop_min": tt.ONE_HOP_MIN,
                "k4_min": tt.K4_MIN,
                "both_correct_min": tt.BOTH_CORRECT_MIN,
                "control_margin_min": tt.CONTROL_MARGIN_MIN,
                "j231_gain_min": J231_GAIN_MIN,
            },
        },
        "results": results,
    }

    json_path = args.output_dir / "token-routing.json"
    md_path = args.output_dir / "token-routing.md"
    json_path.write_text(json.dumps(summary, separators=(",", ":")), encoding="utf-8")
    write_markdown(summary, md_path)

    print(f"J232 complete: fitted={len(results)} all_passed={all_passed}")
    for r in results:
        print(
            f"  seed={r['seed']} gate={'PASS' if r['gate']['passed'] else 'FAIL'} "
            f"params={r['param_count']} loss={r['first_loss']:.4f}->{r['final_loss']:.4f}"
        )
        for arm_name in ARMS:
            m = r["arms"][arm_name]["metrics"]
            d = r["arms"][arm_name]["delta_vs_j231_new"]
            print(
                f"    {arm_name:12s} fwd_k1={m['fwd_k1']:.3f} fwd_k4={m['fwd_k4']:.3f} "
                f"rev_k1={m['rev_k1']:.3f} rev_k4={m['rev_k4']:.3f} both={m['both_correct']:.3f} "
                f"d_j231_fwd4={d['fwd_k4']:+.3f}"
            )


if __name__ == "__main__":
    main()

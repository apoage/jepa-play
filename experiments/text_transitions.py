"""J229: Can a learned one-hop text update compose four times?

Trains a small shared MLP attention-update module on one-hop entity transitions
from shuffled synthetic clauses ("A follows B" / "B precedes A"), then evaluates
frozen 4-step continuous latent rollouts on unseen cross-set 12-cycles.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax

NUM_ENTITIES = 24
HALF_ENTITIES = 12
CYCLE_LEN = 12
VERB_FOLLOWS = 24
VERB_PRECEDES = 25
VOCAB_SIZE = 26
EMB_DIM = 64
MLP_HIDDEN = 256
ATTN_TEMP = 10.0
NUM_STEPS = 4

TRAIN_CYCLES = 4096
TEST_CYCLES = 512
SEEDS = (244, 245, 246)
TRAIN_STEPS = 3000
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
EPS = 1e-8

# Pass thresholds
ONE_HOP_MIN = 0.95
K4_MIN = 0.80
BOTH_CORRECT_MIN = 0.75
CONTROL_MARGIN_MIN = 0.40


def l2_normalize(x: np.ndarray | jnp.ndarray, axis: int = -1, eps: float = EPS):
    if isinstance(x, np.ndarray):
        norm = np.linalg.norm(x, axis=axis, keepdims=True)
        return x / np.maximum(norm, eps)
    norm = jnp.linalg.norm(x, axis=axis, keepdims=True)
    return x / jnp.maximum(norm, eps)


def make_embeddings(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (vocab_table [26, 64], entity_table [24, 64]) normalized float32."""
    rng = np.random.default_rng(seed * 1000 + 3)
    raw = rng.standard_normal((VOCAB_SIZE, EMB_DIM)).astype(np.float32)
    vocab = l2_normalize(raw, axis=-1).astype(np.float32)
    return vocab, vocab[:NUM_ENTITIES]


def canonical_cycle(cycle: np.ndarray) -> tuple[int, ...]:
    """Canonicalize a directed cycle up to rotation by placing min ID first."""
    idx = int(np.argmin(cycle))
    return tuple(int(x) for x in np.roll(cycle, -idx))


def cycle_edges(cycle: np.ndarray) -> list[tuple[int, int]]:
    """Return directed edges A->B in the cycle."""
    n = len(cycle)
    return [(int(cycle[i]), int(cycle[(i + 1) % n])) for i in range(n)]


def render_clauses(cycle: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Render directed edges of a cycle into shuffled [12, 3] token IDs."""
    edges = cycle_edges(cycle)
    clauses = np.empty((len(edges), 3), dtype=np.int32)
    flips = rng.integers(0, 2, size=len(edges))
    for i, (a, b) in enumerate(edges):
        if flips[i] == 0:
            clauses[i] = (a, VERB_FOLLOWS, b)
        else:
            clauses[i] = (b, VERB_PRECEDES, a)
    perm = rng.permutation(len(edges))
    return clauses[perm]


def reverse_verbs(clauses: np.ndarray) -> np.ndarray:
    """Flip VERB_FOLLOWS <-> VERB_PRECEDES in-place copy."""
    out = np.array(clauses, copy=True)
    v = out[..., 1]
    out[..., 1] = np.where(v == VERB_FOLLOWS, VERB_PRECEDES, VERB_FOLLOWS)
    return out


def symbolic_traverse(clauses: np.ndarray, start: int, steps: int) -> list[int]:
    """Symbolic traversal ceiling: follow A->B from start for `steps` hops."""
    adj: dict[int, int] = {}
    for t0, verb, t2 in clauses:
        t0_i, verb_i, t2_i = int(t0), int(verb), int(t2)
        if verb_i == VERB_FOLLOWS:
            adj[t0_i] = t2_i
        elif verb_i == VERB_PRECEDES:
            adj[t2_i] = t0_i
        else:
            raise ValueError(f"Unknown verb token: {verb_i}")
    cur = int(start)
    out = []
    for _ in range(steps):
        cur = adj[cur]
        out.append(cur)
    return out


def generate_dataset(seed: int) -> dict[str, Any]:
    """Generate balanced train (within-set) and test (alternating-set) cycles."""
    rng_train = np.random.default_rng(seed * 1000 + 1)
    rng_test = np.random.default_rng(seed * 1000 + 2)

    set0 = np.arange(0, HALF_ENTITIES, dtype=np.int32)
    set1 = np.arange(HALF_ENTITIES, NUM_ENTITIES, dtype=np.int32)

    train_clauses = np.empty((TRAIN_CYCLES, CYCLE_LEN, 3), dtype=np.int32)
    train_starts = np.empty(TRAIN_CYCLES, dtype=np.int32)
    train_targets = np.empty(TRAIN_CYCLES, dtype=np.int32)
    train_edges_directed: set[tuple[int, int]] = set()
    train_edges_undirected: set[tuple[int, int]] = set()
    train_tokens_seen: set[int] = set()

    group_order = np.array([0] * (TRAIN_CYCLES // 2) + [1] * (TRAIN_CYCLES // 2), dtype=np.int32)
    rng_train.shuffle(group_order)

    for i, grp in enumerate(group_order):
        pool = set0 if grp == 0 else set1
        cyc = rng_train.permutation(pool)
        cl = render_clauses(cyc, rng_train)
        s_pos = int(rng_train.integers(0, CYCLE_LEN))
        t_pos = (s_pos + 1) % CYCLE_LEN
        train_clauses[i] = cl
        train_starts[i] = int(cyc[s_pos])
        train_targets[i] = int(cyc[t_pos])
        for a, b in cycle_edges(cyc):
            train_edges_directed.add((a, b))
            train_edges_undirected.add((min(a, b), max(a, b)))
        train_tokens_seen.update(int(x) for x in cyc)

    test_clauses = np.empty((TEST_CYCLES, CYCLE_LEN, 3), dtype=np.int32)
    test_starts = np.empty(TEST_CYCLES, dtype=np.int32)
    test_fwd_targets = np.empty((TEST_CYCLES, NUM_STEPS), dtype=np.int32)
    test_rev_targets = np.empty((TEST_CYCLES, NUM_STEPS), dtype=np.int32)
    test_seen_canonical: set[tuple[int, ...]] = set()
    test_edges_directed: set[tuple[int, int]] = set()
    test_edges_undirected: set[tuple[int, int]] = set()

    for i in range(TEST_CYCLES):
        while True:
            p0 = rng_test.permutation(set0)
            p1 = rng_test.permutation(set1)
            cyc = np.empty(CYCLE_LEN, dtype=np.int32)
            # 6 distinct from set0, 6 distinct from set1 alternating
            if int(rng_test.integers(0, 2)) == 0:
                cyc[0::2] = p0[:6]
                cyc[1::2] = p1[:6]
            else:
                cyc[0::2] = p1[:6]
                cyc[1::2] = p0[:6]
            canon = canonical_cycle(cyc)
            if canon not in test_seen_canonical:
                test_seen_canonical.add(canon)
                break

        cl = render_clauses(cyc, rng_test)
        s_pos = int(rng_test.integers(0, CYCLE_LEN))
        test_clauses[i] = cl
        test_starts[i] = int(cyc[s_pos])
        for k in range(1, NUM_STEPS + 1):
            test_fwd_targets[i, k - 1] = int(cyc[(s_pos + k) % CYCLE_LEN])
            test_rev_targets[i, k - 1] = int(cyc[(s_pos - k) % CYCLE_LEN])
        for a, b in cycle_edges(cyc):
            test_edges_directed.add((a, b))
            test_edges_undirected.add((min(a, b), max(a, b)))

    # Verification checks
    directed_leak = len(train_edges_directed & test_edges_directed)
    undirected_leak = len(train_edges_undirected & test_edges_undirected)
    unique_test_cycles = len(test_seen_canonical)
    all_entities_trained = len(train_tokens_seen) == NUM_ENTITIES
    group_counts = [int(np.sum(group_order == 0)), int(np.sum(group_order == 1))]
    checks = {
        "no_directed_pair_leakage": directed_leak == 0,
        "no_undirected_pair_leakage": undirected_leak == 0,
        "no_repeated_test_cycles": unique_test_cycles == TEST_CYCLES,
        "all_entities_trained": all_entities_trained,
        "train_groups_balanced": group_counts[0] == group_counts[1] == TRAIN_CYCLES // 2,
    }
    if not all(checks.values()):
        raise AssertionError(f"Dataset checks failed: {checks}")

    return {
        "train_clauses": train_clauses,
        "train_starts": train_starts,
        "train_targets": train_targets,
        "test_clauses": test_clauses,
        "test_starts": test_starts,
        "test_fwd_targets": test_fwd_targets,
        "test_rev_targets": test_rev_targets,
        "checks": checks,
        "group_counts": group_counts,
        "unique_test_cycles": unique_test_cycles,
    }


def init_params(seed: int) -> dict[str, jnp.ndarray]:
    """Glorot uniform weights, zero bias for Dense(192,256)->gelu->Dense(256,128)."""
    key = jax.random.key(seed)
    k1, k2 = jax.random.split(key)
    in1, out1 = 3 * EMB_DIM, MLP_HIDDEN
    lim1 = jnp.sqrt(6.0 / (in1 + out1))
    w1 = jax.random.uniform(k1, (in1, out1), dtype=jnp.float32, minval=-lim1, maxval=lim1)
    b1 = jnp.zeros((out1,), dtype=jnp.float32)

    in2, out2 = MLP_HIDDEN, 2 * EMB_DIM
    lim2 = jnp.sqrt(6.0 / (in2 + out2))
    w2 = jax.random.uniform(k2, (in2, out2), dtype=jnp.float32, minval=-lim2, maxval=lim2)
    b2 = jnp.zeros((out2,), dtype=jnp.float32)
    return {"w1": w1, "b1": b1, "w2": w2, "b2": b2}


def params_fingerprint(params: dict[str, jnp.ndarray]) -> str:
    h = hashlib.sha256()
    for name in sorted(params.keys()):
        arr = np.asarray(jax.device_get(params[name]), dtype=np.float32)
        h.update(name.encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()[:16]


def encode_clauses(params: dict[str, jnp.ndarray], clause_embs: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """clause_embs: [..., C, 192] -> keys [..., C, 64], values [..., C, 64]."""
    h = jax.nn.gelu(clause_embs @ params["w1"] + params["b1"])
    out = h @ params["w2"] + params["b2"]
    return out[..., :EMB_DIM], out[..., EMB_DIM:]


def step_fn(state: jnp.ndarray, keys: jnp.ndarray, values: jnp.ndarray) -> jnp.ndarray:
    """Single continuous attention update.

    state: [B, 64], keys: [B, C, 64], values: [B, C, 64] -> next_state: [B, 64].
    """
    s_norm = l2_normalize(state, axis=-1)
    k_norm = l2_normalize(keys, axis=-1)
    cos = jnp.sum(s_norm[:, None, :] * k_norm, axis=-1)  # [B, C]
    weights = jax.nn.softmax(ATTN_TEMP * cos, axis=-1)  # [B, C]
    agg = jnp.sum(weights[:, :, None] * values, axis=1)  # [B, 64]
    return l2_normalize(agg, axis=-1)


def rollout_continuous(
    params: dict[str, jnp.ndarray],
    clause_embs: jnp.ndarray,
    start_emb: jnp.ndarray,
    steps: int = NUM_STEPS,
) -> jnp.ndarray:
    """Return continuous latent states after each step: [B, steps, 64]."""
    keys, values = encode_clauses(params, clause_embs)
    states = []
    cur = l2_normalize(start_emb, axis=-1)
    for _ in range(steps):
        cur = step_fn(cur, keys, values)
        states.append(cur)
    return jnp.stack(states, axis=1)


def read_nearest(states: jnp.ndarray | np.ndarray, entity_table: jnp.ndarray | np.ndarray):
    """Return (pred_ids [...,], top1_cos [...,]) with smallest ID tie-breaking."""
    if isinstance(states, np.ndarray):
        s = l2_normalize(states, axis=-1)
        e = l2_normalize(entity_table, axis=-1)
        scores = s @ e.T  # [..., 24]
        ids = np.argmax(scores, axis=-1).astype(np.int32)
        top_cos = np.take_along_axis(scores, ids[..., None], axis=-1)[..., 0].astype(np.float32)
        return ids, top_cos
    s = l2_normalize(states, axis=-1)
    e = l2_normalize(entity_table, axis=-1)
    scores = s @ e.T
    ids = jnp.argmax(scores, axis=-1).astype(jnp.int32)
    top_cos = jnp.take_along_axis(scores, ids[..., None], axis=-1)[..., 0].astype(jnp.float32)
    return ids, top_cos


def evaluate_predictions(
    fwd_preds: np.ndarray,
    rev_preds: np.ndarray,
    fwd_targets: np.ndarray,
    rev_targets: np.ndarray,
) -> dict[str, Any]:
    """Compute per-step accuracies, controls, and paired both-correct fraction."""
    fwd_acc = [float(np.mean(fwd_preds[:, k] == fwd_targets[:, k])) for k in range(NUM_STEPS)]
    rev_acc = [float(np.mean(rev_preds[:, k] == rev_targets[:, k])) for k in range(NUM_STEPS)]
    k4_target = fwd_targets[:, NUM_STEPS - 1]
    single_update_ctrl = float(np.mean(fwd_preds[:, 0] == k4_target))
    verbs_flipped_ctrl = float(np.mean(rev_preds[:, NUM_STEPS - 1] == k4_target))
    both_correct = float(
        np.mean((fwd_preds[:, NUM_STEPS - 1] == fwd_targets[:, NUM_STEPS - 1])
                & (rev_preds[:, NUM_STEPS - 1] == rev_targets[:, NUM_STEPS - 1]))
    )
    return {
        "fwd_acc_per_step": fwd_acc,
        "rev_acc_per_step": rev_acc,
        "fwd_k1": fwd_acc[0],
        "fwd_k4": fwd_acc[NUM_STEPS - 1],
        "rev_k1": rev_acc[0],
        "rev_k4": rev_acc[NUM_STEPS - 1],
        "both_correct": both_correct,
        "control_single_update_same_target": single_update_ctrl,
        "control_verbs_flipped_same_target": verbs_flipped_ctrl,
    }


def check_seed_pass(metrics: dict[str, Any], split_checks: dict[str, bool], freeze_ok: bool) -> dict[str, Any]:
    checks = {
        "split_ok": all(split_checks.values()),
        "freeze_ok": bool(freeze_ok),
        "one_hop_ge_95": metrics["fwd_k1"] >= ONE_HOP_MIN,
        "fwd_k4_ge_80": metrics["fwd_k4"] >= K4_MIN,
        "rev_k4_ge_80": metrics["rev_k4"] >= K4_MIN,
        "both_correct_ge_75": metrics["both_correct"] >= BOTH_CORRECT_MIN,
        "fwd_k4_beats_single_update_40pp": (
            metrics["fwd_k4"] - metrics["control_single_update_same_target"] >= CONTROL_MARGIN_MIN
        ),
        "fwd_k4_beats_verbs_flipped_40pp": (
            metrics["fwd_k4"] - metrics["control_verbs_flipped_same_target"] >= CONTROL_MARGIN_MIN
        ),
    }
    return {"passed": all(checks.values()), "checks": checks}


def run_seed(seed: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    data = generate_dataset(seed)
    vocab, entity_table = make_embeddings(seed)
    vocab_j = jnp.asarray(vocab, dtype=jnp.float32)
    entity_j = jnp.asarray(entity_table, dtype=jnp.float32)

    train_clauses_j = jnp.asarray(data["train_clauses"], dtype=jnp.int32)
    train_starts_j = jnp.asarray(data["train_starts"], dtype=jnp.int32)
    train_targets_j = jnp.asarray(data["train_targets"], dtype=jnp.int32)

    def embed_clauses(clause_ids: jnp.ndarray) -> jnp.ndarray:
        return vocab_j[clause_ids].reshape(clause_ids.shape[0], clause_ids.shape[1], 3 * EMB_DIM)

    params = init_params(seed)
    fp_init = params_fingerprint(params)
    optimizer = optax.adam(LEARNING_RATE)
    opt_state = optimizer.init(params)

    @jax.jit
    def loss_fn(p: dict[str, jnp.ndarray], c_ids: jnp.ndarray, s_ids: jnp.ndarray, t_ids: jnp.ndarray):
        c_embs = embed_clauses(c_ids)
        s_embs = entity_j[s_ids]
        t_embs = l2_normalize(entity_j[t_ids], axis=-1)
        keys, values = encode_clauses(p, c_embs)
        pred = step_fn(s_embs, keys, values)
        cos = jnp.sum(pred * t_embs, axis=-1)
        return jnp.mean(1.0 - cos)

    @jax.jit
    def train_step(
        p: dict[str, jnp.ndarray],
        o_state: optax.OptState,
        c_ids: jnp.ndarray,
        s_ids: jnp.ndarray,
        t_ids: jnp.ndarray,
    ):
        loss, grads = jax.value_and_grad(loss_fn)(p, c_ids, s_ids, t_ids)
        updates, new_o_state = optimizer.update(grads, o_state, p)
        new_p = optax.apply_updates(p, updates)
        return new_p, new_o_state, loss

    batch_rng = np.random.default_rng(seed * 1000 + 4)
    first_loss = None
    last_loss = None
    for step in range(TRAIN_STEPS):
        idx = batch_rng.integers(0, TRAIN_CYCLES, size=BATCH_SIZE)
        params, opt_state, loss = train_step(
            params, opt_state, train_clauses_j[idx], train_starts_j[idx], train_targets_j[idx]
        )
        if step == 0:
            first_loss = float(loss)
        if step == TRAIN_STEPS - 1:
            last_loss = float(loss)

    fp_trained = params_fingerprint(params)

    # Evaluate frozen model in both directions
    test_clauses_fwd = data["test_clauses"]
    test_clauses_rev = reverse_verbs(test_clauses_fwd)
    test_starts = data["test_starts"]

    @jax.jit
    def eval_batch(p, c_ids, s_ids):
        c_embs = embed_clauses(c_ids)
        s_embs = entity_j[s_ids]
        states = rollout_continuous(p, c_embs, s_embs, NUM_STEPS)
        return read_nearest(states, entity_j)

    fwd_preds_j, fwd_cos_j = eval_batch(
        params, jnp.asarray(test_clauses_fwd), jnp.asarray(test_starts)
    )
    rev_preds_j, rev_cos_j = eval_batch(
        params, jnp.asarray(test_clauses_rev), jnp.asarray(test_starts)
    )
    fp_after_eval = params_fingerprint(params)
    freeze_ok = (fp_trained == fp_after_eval) and (fp_init != fp_trained)

    fwd_preds = np.asarray(jax.device_get(fwd_preds_j), dtype=np.int32)
    fwd_cos = np.asarray(jax.device_get(fwd_cos_j), dtype=np.float32)
    rev_preds = np.asarray(jax.device_get(rev_preds_j), dtype=np.int32)
    rev_cos = np.asarray(jax.device_get(rev_cos_j), dtype=np.float32)

    # Symbolic ceiling check (disclosure only, never in learned inference)
    sym_fwd_ok = 0
    sym_rev_ok = 0
    for i in range(TEST_CYCLES):
        if symbolic_traverse(test_clauses_fwd[i], int(test_starts[i]), NUM_STEPS) == [
            int(x) for x in data["test_fwd_targets"][i]
        ]:
            sym_fwd_ok += 1
        if symbolic_traverse(test_clauses_rev[i], int(test_starts[i]), NUM_STEPS) == [
            int(x) for x in data["test_rev_targets"][i]
        ]:
            sym_rev_ok += 1

    metrics = evaluate_predictions(
        fwd_preds, rev_preds, data["test_fwd_targets"], data["test_rev_targets"]
    )
    gate = check_seed_pass(metrics, data["checks"], freeze_ok)
    elapsed = time.perf_counter() - t0

    return {
        "seed": seed,
        "elapsed_s": round(elapsed, 3),
        "first_loss": first_loss,
        "final_loss": last_loss,
        "fp_init": fp_init,
        "fp_trained": fp_trained,
        "fp_after_eval": fp_after_eval,
        "freeze_ok": freeze_ok,
        "split_checks": data["checks"],
        "train_group_counts": data["group_counts"],
        "unique_test_cycles": data["unique_test_cycles"],
        "symbolic_ceiling_fwd": sym_fwd_ok / TEST_CYCLES,
        "symbolic_ceiling_rev": sym_rev_ok / TEST_CYCLES,
        "metrics": metrics,
        "gate": gate,
        "replay": {
            "test_clauses": test_clauses_fwd.tolist(),
            "test_starts": test_starts.tolist(),
            "fwd_targets": data["test_fwd_targets"].tolist(),
            "rev_targets": data["test_rev_targets"].tolist(),
            "fwd_preds": fwd_preds.tolist(),
            "rev_preds": rev_preds.tolist(),
            "fwd_cos": np.round(fwd_cos, 6).tolist(),
            "rev_cos": np.round(rev_cos, 6).tolist(),
        },
    }


def write_markdown(summary: dict[str, Any], path: Path) -> None:
    lines = [
        "# J229: Text Transitions (Learned One-Hop Update Composed Four Times)",
        "",
        f"**Overall gate:** {'PASS' if summary['all_passed'] else 'FAIL'}",
        "",
        "## Config",
        "",
        f"- Seeds: `{summary['config']['seeds']}` (fitted count: `{summary['fitted_count']}`)",
        f"- Entities: `{summary['config']['num_entities']}` (2 sets of 12), cycle length `{summary['config']['cycle_len']}`",
        f"- Train: `{summary['config']['train_cycles']}` within-set cycles/seed; Test: `{summary['config']['test_cycles']}` alternating-set cycles/seed",
        f"- Model: shared MLP `Dense(192,256)` -> `gelu` -> `Dense(256,128)` split K/V (64D each), softmax temperature `{summary['config']['attn_temp']}`",
        f"- Training: Adam `{summary['config']['learning_rate']}`, `{summary['config']['train_steps']}` steps, batch `{summary['config']['batch_size']}`, one-hop `1 - cosine` loss only",
        "- Disclosure: symbolic cycle traversal ceiling is 1.000 by construction and is never used in learned inference. Known template, fixed 4-step budget, supplied start entity and clause boundaries. No claim of beating a parser, compute parity, autonomous depth, or natural language.",
        "",
        "## Per-Seed Results",
        "",
        "| Seed | Init Loss | Final Loss | Fwd k1 | Fwd k4 | Rev k4 | Both | Single-Upd Ctrl | Flip-Verbs Ctrl | Sym Ceil | Gate |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|",
    ]
    for r in summary["results"]:
        m = r["metrics"]
        lines.append(
            f"| {r['seed']} | {r['first_loss']:.4f} | {r['final_loss']:.4f} | "
            f"{m['fwd_k1']:.3f} | {m['fwd_k4']:.3f} | {m['rev_k4']:.3f} | "
            f"{m['both_correct']:.3f} | {m['control_single_update_same_target']:.3f} | "
            f"{m['control_verbs_flipped_same_target']:.3f} | "
            f"{r['symbolic_ceiling_fwd']:.3f}/{r['symbolic_ceiling_rev']:.3f} | "
            f"{'PASS' if r['gate']['passed'] else 'FAIL'} |"
        )
    lines.extend([
        "",
        "## Fingerprints & Checks",
        "",
        "| Seed | fp_init | fp_trained | fp_after_eval | freeze_ok | split_ok | elapsed_s |",
        "|---:|:---|:---|:---|:---|:---|---:|",
    ])
    for r in summary["results"]:
        lines.append(
            f"| {r['seed']} | `{r['fp_init']}` | `{r['fp_trained']}` | `{r['fp_after_eval']}` | "
            f"`{r['freeze_ok']}` | `{all(r['split_checks'].values())}` | {r['elapsed_s']:.3f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="J229 text transitions experiment")
    parser.add_argument("--output-dir", type=Path, default=Path("notes/results"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    results = [run_seed(seed) for seed in SEEDS]
    all_passed = all(r["gate"]["passed"] for r in results)

    summary = {
        "experiment": "J229-text-transitions",
        "fitted_count": len(results),
        "all_passed": all_passed,
        "config": {
            "seeds": list(SEEDS),
            "num_entities": NUM_ENTITIES,
            "cycle_len": CYCLE_LEN,
            "emb_dim": EMB_DIM,
            "mlp_hidden": MLP_HIDDEN,
            "attn_temp": ATTN_TEMP,
            "num_steps": NUM_STEPS,
            "train_cycles": TRAIN_CYCLES,
            "test_cycles": TEST_CYCLES,
            "train_steps": TRAIN_STEPS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "thresholds": {
                "one_hop_min": ONE_HOP_MIN,
                "k4_min": K4_MIN,
                "both_correct_min": BOTH_CORRECT_MIN,
                "control_margin_min": CONTROL_MARGIN_MIN,
            },
        },
        "results": results,
    }

    json_path = args.output_dir / "text-transitions.json"
    md_path = args.output_dir / "text-transitions.md"
    json_path.write_text(json.dumps(summary, separators=(",", ":")), encoding="utf-8")
    write_markdown(summary, md_path)

    print(f"J229 complete: fitted={len(results)} all_passed={all_passed}")
    for r in results:
        m = r["metrics"]
        print(
            f"  seed={r['seed']} gate={'PASS' if r['gate']['passed'] else 'FAIL'} "
            f"loss={r['first_loss']:.4f}->{r['final_loss']:.4f} "
            f"fwd_k1={m['fwd_k1']:.3f} fwd_k4={m['fwd_k4']:.3f} "
            f"rev_k4={m['rev_k4']:.3f} both={m['both_correct']:.3f} "
            f"ctrl_single={m['control_single_update_same_target']:.3f} "
            f"ctrl_flip={m['control_verbs_flipped_same_target']:.3f}"
        )


if __name__ == "__main__":
    main()

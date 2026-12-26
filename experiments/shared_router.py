"""J241. Shared token router for held-layout verb/position recombination."""

import argparse
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments import crossed_paths as cp
from experiments import held_layout as hl
from experiments import random_bindings as rb
from experiments import text_transitions as tt
from experiments import token_routing as routing
from experiments import unseen_names as un
from experiments import verb_position as vp

SEEDS = (266, 267, 268)
CASES = cp.CASES
STEPS = cp.STEPS
ARMS = cp.ARMS
LOGIT_SCALE = 8.0
NUM_SLOTS = 3
NUM_DIRS = 2
NUM_OPTIONS = NUM_SLOTS * NUM_DIRS
ROUTER_PARAMS = tt.EMB_DIM * NUM_DIRS  # 64 * 2 = 128

# Remaining two slots in surface order when slot i is treated as operator.
REMAINING_SLOTS = ((1, 2), (0, 2), (0, 1))

CONDITIONS = ("infix", "seen", "held", "held_flipped", "uniform", "oracle")

CONFIG = dict(
    seeds=list(SEEDS),
    cases=CASES,
    steps=STEPS,
    paths=2,
    nodes_per_path=12,
    crossed_edge=4,
    prompt_offset=8,
    entity_offset=5,
    batch_offset=4,
    binding_offset=rb.BINDING_RNG_OFFSET,
    layout_rng_offset=hl.LAYOUT_RNG_OFFSET,
    train_steps=tt.TRAIN_STEPS,
    train_cycles=tt.TRAIN_CYCLES,
    batch_size=tt.BATCH_SIZE,
    learning_rate=tt.LEARNING_RATE,
    parameters=ROUTER_PARAMS,
    logit_scale=LOGIT_SCALE,
    attention_temperature=tt.ATTN_TEMP,
    dimension=tt.EMB_DIM,
    training="J240 single update with per-clause infix/seen layout and shared linear router",
    feedback="continuous",
    arms=list(ARMS),
    conditions=list(CONDITIONS),
    perms={k: list(v) for k, v in vp.PERMS.items()},
    follows=tt.VERB_FOLLOWS,
    precedes=tt.VERB_PRECEDES,
    k1_min=0.95,
    k8_min=0.90,
    margin_min=0.40,
)


def init_params(seed: int):
    """Initialize shared linear map W of shape (64, 2), no bias, 128 float32 scalars."""
    w = jax.random.normal(jax.random.PRNGKey(seed), (tt.EMB_DIM, NUM_DIRS), dtype=jnp.float32) * 0.01
    return {"w": w}


def routing_weights(params, tokens):
    """Compute softmax probabilities over 6 (operator slot i, direction d) options.

    tokens: [..., 3, D]
    returns: [..., 6] ordered as (i=0,d=0), (i=0,d=1), (i=1,d=0), (i=1,d=1), (i=2,d=0), (i=2,d=1).
    """
    logits = LOGIT_SCALE * jnp.einsum("...sd,dk->...sk", tokens, params["w"])
    flat_logits = logits.reshape(*tokens.shape[:-2], NUM_OPTIONS)
    return jax.nn.softmax(flat_logits, axis=-1)


def candidate_pairs(tokens):
    """Build the 6 candidate (key, value) pairs from surface token embeddings [..., 3, D]."""
    keys = []
    values = []
    for i in range(NUM_SLOTS):
        a, b = REMAINING_SLOTS[i]
        xa = tokens[..., a, :]
        xb = tokens[..., b, :]
        # d = 0: surface order (a -> b)
        keys.append(xa)
        values.append(xb)
        # d = 1: reversed order (b -> a)
        keys.append(xb)
        values.append(xa)
    return jnp.stack(keys, axis=-2), jnp.stack(values, axis=-2)


def encode_clauses(params, clause_tokens):
    """Mix six candidate ordered (key, value) pairs using shared router probabilities."""
    weights = routing_weights(params, clause_tokens)
    cand_k, cand_v = candidate_pairs(clause_tokens)
    keys = jnp.einsum("...o,...od->...d", weights, cand_k)
    values = jnp.einsum("...o,...od->...d", weights, cand_v)
    return keys, values


def infer(params, vocab, clauses, starts):
    """Run 8 continuous transition updates and return cosine scores [N, 8, 24]."""
    table = jnp.asarray(vocab, dtype=jnp.float32)
    entities = tt.l2_normalize(table[: tt.NUM_ENTITIES], axis=-1)
    c_tokens = table[jnp.asarray(clauses, dtype=jnp.int32)]
    keys, values = encode_clauses(params, c_tokens)
    state = entities[jnp.asarray(starts, dtype=jnp.int32)]

    def step_body(cur, _):
        nxt = tt.step_fn(cur, keys, values)
        return nxt, nxt

    _, states = jax.lax.scan(step_body, state, None, length=STEPS)  # [8, N, D]
    scores = jnp.einsum("knd,ed->nke", states, entities)
    return np.asarray(jax.device_get(scores), dtype=np.float32)


def build_conditions(infix_clauses):
    """Reuse J240 condition builder and add 'uniform' (same held clauses, W=0 at inference)."""
    base = hl.build_conditions(infix_clauses)
    return {
        "infix": base["infix"],
        "seen": base["seen"],
        "held": base["held"],
        "held_flipped": base["held_flipped"],
        "uniform": np.array(base["held"], dtype=np.int32, copy=True),
        "oracle": base["oracle"],
    }


def correct_option_index(verb_slot: int, src_slot: int, dst_slot: int) -> int:
    """Return index in [0..5] for (operator=verb_slot, direction)."""
    a, b = REMAINING_SLOTS[verb_slot]
    if (src_slot, dst_slot) == (a, b):
        return verb_slot * NUM_DIRS + 0
    if (src_slot, dst_slot) == (b, a):
        return verb_slot * NUM_DIRS + 1
    raise ValueError(f"Invalid slots: op={verb_slot}, src={src_slot}, dst={dst_slot}")


def routing_summary(params, vocab, clauses, cond_name):
    """Scorer-only mean probability mass on correct (operator, direction) by verb/layout."""
    table = jnp.asarray(vocab, dtype=jnp.float32)
    flat = np.asarray(clauses, dtype=np.int32).reshape(-1, 22, NUM_SLOTS)
    tokens = table[jnp.asarray(flat, dtype=jnp.int32)]
    weights = np.asarray(jax.device_get(routing_weights(params, tokens)), dtype=np.float32)
    out = {}
    for name, verb_id in (("follows", tt.VERB_FOLLOWS), ("precedes", tt.VERB_PRECEDES)):
        layout, verb_slot, src_slot, dst_slot = hl.CONDITION_ROLES[cond_name][verb_id]
        opt_idx = correct_option_index(verb_slot, src_slot, dst_slot)
        mask = flat[..., verb_slot] == verb_id
        w_v = weights[mask]
        out[name] = dict(
            layout=layout,
            count=int(mask.sum()),
            verb_slot=verb_slot,
            src_slot=src_slot,
            dst_slot=dst_slot,
            correct_option=opt_idx,
            prob_on_correct=round(float(w_v[:, opt_idx].mean()), 6),
            mean_probs=np.round(w_v.mean(axis=0), 6).tolist(),
        )
    return out


def evaluate_gates(cond_metrics, pred_dict, split, frozen, train_cells_ok):
    prereq = dict(
        split=bool(split),
        frozen=bool(frozen),
        train_cells_ok=bool(train_cells_ok),
        infix_k1=cond_metrics["infix"]["paired_k1"] >= CONFIG["k1_min"],
        infix_k8=cond_metrics["infix"]["paired_k8"] >= CONFIG["k8_min"],
        seen_k1=cond_metrics["seen"]["paired_k1"] >= CONFIG["k1_min"],
        seen_k8=cond_metrics["seen"]["paired_k8"] >= CONFIG["k8_min"],
        oracle_exact=bool(np.array_equal(pred_dict["oracle"], pred_dict["infix"])),
    )
    m_held = cond_metrics["held"]
    m_flip = cond_metrics["held_flipped"]
    m_unif = cond_metrics["uniform"]
    margin_flip = m_held["paired_k8"] - m_flip["paired_k8"]
    margin_unif = m_held["paired_k8"] - m_unif["paired_k8"]
    transfer_checks = dict(
        paired_k1=m_held["paired_k1"] >= CONFIG["k1_min"],
        paired_k8=m_held["paired_k8"] >= CONFIG["k8_min"],
        beats_flipped_40pp=margin_flip >= CONFIG["margin_min"],
        beats_uniform_40pp=margin_unif >= CONFIG["margin_min"],
    )
    prereq_ok = all(prereq.values())
    transfer_ok = all(transfer_checks.values())
    return dict(
        prerequisites=prereq,
        prerequisites_passed=prereq_ok,
        transfer=dict(
            margin_vs_flipped=float(margin_flip),
            margin_vs_uniform=float(margin_unif),
            checks=transfer_checks,
            passed=transfer_ok,
        ),
        passed=prereq_ok and transfer_ok,
    )


def train_seed(seed: int):
    """Exact J240 training pipeline with shared linear router (128 params)."""
    data = tt.generate_dataset(seed)
    no_dup_rows = rb.check_train_eval_no_dup_rows(data["train_clauses"], data["test_clauses"])
    assert no_dup_rows, f"Duplicate clause row found between train and eval for seed {seed}"

    permuted_train, cell_counts, cells_ok, layout_mask_sha256 = hl.permute_train_clauses(
        data["train_clauses"], seed
    )
    assert cells_ok, f"Invalid training cell counts for seed {seed}: {cell_counts}"

    base_vocab, _ = tt.make_embeddings(seed)
    verb_vecs = np.array(base_vocab[tt.NUM_ENTITIES :], dtype=np.float32, copy=True)
    verb_vecs_j = jnp.asarray(verb_vecs, dtype=jnp.float32)

    train_clauses_j = jnp.asarray(permuted_train, dtype=jnp.int32)
    train_starts_j = jnp.asarray(data["train_starts"], dtype=jnp.int32)
    train_targets_j = jnp.asarray(data["train_targets"], dtype=jnp.int32)

    params = init_params(seed)
    n_params = un.count_params(params)
    fp_init = tt.params_fingerprint(params)
    optimizer = optax.adam(tt.LEARNING_RATE)
    opt_state = optimizer.init(params)

    @jax.jit
    def loss_fn(p, entity_j, c_ids, s_ids, t_ids):
        vocab_j = jnp.concatenate([entity_j, verb_vecs_j], axis=0)
        c_tokens = vocab_j[c_ids]
        s_embs = entity_j[s_ids]
        t_embs = tt.l2_normalize(entity_j[t_ids], axis=-1)
        keys, values = encode_clauses(p, c_tokens)
        pred = tt.step_fn(s_embs, keys, values)
        cos = jnp.sum(pred * t_embs, axis=-1)
        return jnp.mean(1.0 - cos)

    @jax.jit
    def train_step(p, o_state, entity_j, c_ids, s_ids, t_ids):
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
        no_dup_rows=no_dup_rows,
        n_params=n_params,
        fp_init=fp_init,
        fp_trained=fp_trained,
        first_loss=first_loss,
        last_loss=last_loss,
        batch_sha256=batch_hasher.hexdigest()[:16],
        tables_sha256=tables_hasher.hexdigest()[:16],
        train_row_hashes=train_row_hashes,
        train_cell_counts=cell_counts,
        train_cells_ok=cells_ok,
        train_layout_mask_sha256=layout_mask_sha256,
        train_clauses_sha256=hl.digest(permuted_train),
    )


def evaluate(seed, fit):
    params = fit["params"]
    zero_params = {"w": jnp.zeros((tt.EMB_DIM, NUM_DIRS), dtype=jnp.float32)}
    base, _ = tt.make_embeddings(seed)
    vocab, bank = un.make_new_embeddings(seed, base)
    split = (
        np.array_equal(vocab[24:], base[24:])
        and len({hl.digest(row) for row in vocab}) == 26
        and len(fit["train_row_hashes"]) == tt.TRAIN_STEPS * tt.NUM_ENTITIES
        and routing.check_no_dup_entity_vectors(fit["train_row_hashes"], [bank])
    )
    infix_clauses, starts, targets = cp.generate(seed, CASES)
    cond_clauses = build_conditions(infix_clauses)

    scores_dict = {}
    pred_dict = {}
    cond_metrics = {}
    routing_dict = {}
    for name in CONDITIONS:
        clauses = cond_clauses[name]
        active_params = zero_params if name == "uniform" else params
        scores = np.stack([infer(active_params, vocab, arm, starts) for arm in clauses])
        if not np.isfinite(scores).all():
            raise ValueError(f"Nonfinite cosine score in {name}")
        pred = scores.argmax(axis=-1)
        scores_dict[name] = scores
        pred_dict[name] = pred
        cond_metrics[name] = hl.condition_metrics(pred, targets)
        if name in hl.CONDITION_ROLES:
            routing_dict[name] = routing_summary(params, vocab, clauses, name)

    symbolic = np.array([
        [tt.symbolic_traverse(row, start, STEPS) for row, start in zip(arm, starts)]
        for arm in infix_clauses
    ])
    if not np.array_equal(symbolic, targets):
        raise ValueError("Symbolic traversal disagrees with generator")

    after = tt.params_fingerprint(params)
    frozen = fit["fp_trained"] == after != fit["fp_init"]
    gates = evaluate_gates(cond_metrics, pred_dict, split, frozen, fit["train_cells_ok"])

    return dict(
        seed=seed,
        gates=gates,
        passed=gates["passed"],
        training={k: fit[k] for k in (
            "n_params", "first_loss", "last_loss", "fp_init", "fp_trained",
            "batch_sha256", "tables_sha256", "train_cell_counts",
            "train_cells_ok", "train_layout_mask_sha256", "train_clauses_sha256",
        )},
        fp_after=after,
        sha256=dict(
            bank=hl.digest(bank),
            verbs=hl.digest(vocab[24:]),
            infix_clauses=hl.digest(infix_clauses),
            starts=hl.digest(starts),
            targets=hl.digest(targets),
            scores={k: hl.digest(v) for k, v in scores_dict.items()},
            predictions={k: hl.digest(v.astype(np.int32)) for k, v in pred_dict.items()},
        ),
        metrics=cond_metrics,
        routing=routing_dict,
        clauses=infix_clauses.tolist(),
        starts=starts.tolist(),
        targets=targets.tolist(),
        predictions={k: v.tolist() for k, v in pred_dict.items()},
    )


def report(payload):
    results = payload["results"]
    status = "PASS" if payload["passed"] else (
        "INCONCLUSIVE" if not all(r["gates"]["prerequisites_passed"] for r in results) else "FAIL"
    )
    lines = [
        "# J241. Shared token router for held-layout transfer",
        "",
        f"**Overall gate:** {status}",
        "",
        "Shared linear router trained 128 parameters per seed (`W` shape `(64, 2)`, no bias, "
        "logit scale `8.0`) on the exact J240 one-update 12-cycle task with random bindings "
        "and fixed verbs. Each of the three token embeddings receives two logits `8 * x_i @ W`, "
        "followed by a single softmax over 6 `(operator slot i, direction d)` options. "
        "Each option treats slot `i` as operator and mixes the remaining two slots in surface "
        "order (`d=0`) or reversed (`d=1`) into continuous key and value vectors. "
        "All three fits froze before test generation (512 paired paths, fresh banks, `W=0` uniform control on `held`).",
        "",
        "> **Disclosure:** Built-in structural bias assumes exactly one operator, two ordered "
        "arguments, and reversal symmetry. Only router parameters (128) are counted. "
        "Moved layout predicts verb during training (`prefix` => `FOLLOWS`, `suffix` => `PRECEDES`), "
        "and that association is reversed on `held` (`suffix` => `FOLLOWS`, `prefix` => `PRECEDES`). "
        "Fresh seeds (266-268); not a paired comparison with J240 (263-265). No claim of general language.",
        "",
        "## Training Layout Cell Counts",
        "",
        "| Seed | follows_infix | precedes_infix | follows_prefix | precedes_suffix | follows_suffix | precedes_prefix | Cells OK | Layout SHA256 |",
        "|---:|---:|---:|---:|---:|---:|---:|:---:|:---|",
    ]
    for row in results:
        t = row["training"]
        c = t["train_cell_counts"]
        lines.append(
            f"| {row['seed']} | {c['follows_infix']} | {c['precedes_infix']} | "
            f"{c['follows_prefix']} | {c['precedes_suffix']} | "
            f"{c['follows_suffix']} | {c['precedes_prefix']} | "
            f"{t['train_cells_ok']} | `{t['train_layout_mask_sha256'][:16]}` |"
        )
    lines += [
        "",
        "## Per-Seed Paired Accuracy (k1..k8)",
        "",
        "| Seed | Condition | " + " | ".join(f"k{k}" for k in range(1, 9)) + " |",
        "|---:|:---|" + "---:|" * 8,
    ]
    for row in results:
        for name in CONDITIONS:
            rates = row["metrics"][name]["by_step"]["paired"]
            lines.append(f"| {row['seed']} | {name} | " + " | ".join(f"{r:.2%}" for r in rates) + " |")
    lines += [
        "",
        "## Gates",
        "",
        "| Seed | Prereq | Infix k1/k8 | Seen k1/k8 | Oracle | Held k1/k8 | Flip k8 | Unif k8 | Δflip | Δunif | Transfer | Pass |",
        "|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]
    for row in results:
        g = row["gates"]
        pr = g["prerequisites"]
        m_in = row["metrics"]["infix"]
        m_se = row["metrics"]["seen"]
        m_he = row["metrics"]["held"]
        m_fl = row["metrics"]["held_flipped"]
        m_un = row["metrics"]["uniform"]
        tr = g["transfer"]
        lines.append(
            f"| {row['seed']} | {g['prerequisites_passed']} | "
            f"{m_in['paired_k1']:.2%}/{m_in['paired_k8']:.2%} | "
            f"{m_se['paired_k1']:.2%}/{m_se['paired_k8']:.2%} | "
            f"{pr['oracle_exact']} | "
            f"{m_he['paired_k1']:.2%}/{m_he['paired_k8']:.2%} | "
            f"{m_fl['paired_k8']:.2%} | {m_un['paired_k8']:.2%} | "
            f"{tr['margin_vs_flipped']:+.2%} | {tr['margin_vs_uniform']:+.2%} | "
            f"{tr['passed']} | {row['passed']} |"
        )
    lines += [
        "",
        "## Routing Diagnostic (mean probability mass on correct operator+direction; scorer only)",
        "",
        "| Seed | Condition | Verb | Layout | Opt | P(correct) | Mean probs [0..5] |",
        "|---:|:---|:---|:---|---:|---:|:---|",
    ]
    for row in results:
        for cond_name in hl.CONDITION_ROLES:
            for verb in ("follows", "precedes"):
                d = row["routing"][cond_name][verb]
                lines.append(
                    f"| {row['seed']} | {cond_name} | {verb} | {d['layout']} | "
                    f"{d['correct_option']} | {d['prob_on_correct']:.4f} | "
                    f"{[round(v, 4) for v in d['mean_probs']]} |"
                )
    lines += [
        "",
        "This diagnoses verb/position recombination with explicit operator+direction "
        "structural bias on synthetic text only. No claim of natural language or novel vocabulary.",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("notes/results"))
    out = parser.parse_args().output_dir
    fits = {}
    for seed in SEEDS:
        fit = train_seed(seed)
        if fit["n_params"] != CONFIG["parameters"]:
            raise ValueError(f"Unexpected parameter count: {fit['n_params']}")
        fits[seed] = fit
    results = [evaluate(seed, fits[seed]) for seed in SEEDS]
    payload = dict(
        experiment="J241-shared-router",
        config=CONFIG,
        config_sha256=hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest(),
        results=results,
        passed=all(row["passed"] for row in results),
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "shared-router.json").write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False))
    (out / "shared-router.md").write_text(report(payload))
    print(report(payload))


if __name__ == "__main__":
    main()

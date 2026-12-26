"""J240. Held-layout transfer: familiar verb in familiar position, unseen combination."""

import argparse
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments import crossed_paths as cp
from experiments import random_bindings as rb
from experiments import text_transitions as tt
from experiments import token_routing as routing
from experiments import unseen_names as un
from experiments import verb_position as vp

SEEDS = (263, 264, 265)
CASES = cp.CASES
STEPS = cp.STEPS
ARMS = cp.ARMS
LAYOUT_RNG_OFFSET = 23

CONDITIONS = ("infix", "seen", "held", "held_flipped", "oracle")

# For each condition, mapping from verb id -> (layout_name, verb_slot, src_slot, dst_slot)
CONDITION_ROLES = {
    "infix": {
        tt.VERB_FOLLOWS: ("infix", 1, 0, 2),
        tt.VERB_PRECEDES: ("infix", 1, 2, 0),
    },
    "seen": {
        tt.VERB_FOLLOWS: ("prefix", 0, 1, 2),
        tt.VERB_PRECEDES: ("suffix", 2, 1, 0),
    },
    "held": {
        tt.VERB_FOLLOWS: ("suffix", 2, 0, 1),
        tt.VERB_PRECEDES: ("prefix", 0, 2, 1),
    },
}

ALLOWED_CELLS = (
    "follows_infix",
    "precedes_infix",
    "follows_prefix",
    "precedes_suffix",
)
HELD_CELLS = (
    "follows_suffix",
    "precedes_prefix",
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
    batch_offset=4,
    binding_offset=rb.BINDING_RNG_OFFSET,
    layout_rng_offset=LAYOUT_RNG_OFFSET,
    train_steps=tt.TRAIN_STEPS,
    train_cycles=tt.TRAIN_CYCLES,
    batch_size=tt.BATCH_SIZE,
    learning_rate=tt.LEARNING_RATE,
    parameters=50950,
    attention_temperature=tt.ATTN_TEMP,
    dimension=tt.EMB_DIM,
    training="J232 single update with per-clause infix/seen layout",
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


def digest(array):
    return hashlib.sha256(np.asarray(array).tobytes()).hexdigest()


def permute_train_clauses(clauses, seed):
    """Permute training clauses once: keep infix if 0, else FOLLOWS->prefix, PRECEDES->suffix."""
    clauses = np.asarray(clauses, dtype=np.int32)
    rng = np.random.default_rng(seed * 1000 + LAYOUT_RNG_OFFSET)
    move = rng.integers(0, 2, size=clauses.shape[:2])
    out = np.empty_like(clauses)
    verbs = clauses[..., 1]

    # Mask per clause
    is_follows = verbs == tt.VERB_FOLLOWS
    is_precedes = verbs == tt.VERB_PRECEDES
    to_prefix = (move == 1) & is_follows
    to_suffix = (move == 1) & is_precedes
    keep_infix = move == 0

    out[keep_infix] = clauses[keep_infix]
    out[to_prefix] = clauses[to_prefix][:, list(vp.PERMS["prefix"])]
    out[to_suffix] = clauses[to_suffix][:, list(vp.PERMS["suffix"])]

    counts = count_clause_cells(out)
    cells_ok = (
        all(counts[k] > 0 for k in ALLOWED_CELLS)
        and all(counts[k] == 0 for k in HELD_CELLS)
    )
    return out, counts, cells_ok, digest(move.astype(np.int32))


def count_clause_cells(clauses):
    """Independently count (verb, layout) cells by scanning token slots."""
    c = np.asarray(clauses, dtype=np.int32).reshape(-1, 3)
    counts = {k: 0 for k in ALLOWED_CELLS + HELD_CELLS}
    for row in c:
        if row[1] == tt.VERB_FOLLOWS:
            counts["follows_infix"] += 1
        elif row[1] == tt.VERB_PRECEDES:
            counts["precedes_infix"] += 1
        elif row[0] == tt.VERB_FOLLOWS:
            counts["follows_prefix"] += 1
        elif row[0] == tt.VERB_PRECEDES:
            counts["precedes_prefix"] += 1
        elif row[2] == tt.VERB_FOLLOWS:
            counts["follows_suffix"] += 1
        elif row[2] == tt.VERB_PRECEDES:
            counts["precedes_suffix"] += 1
        else:
            raise ValueError(f"Clause has no verb token: {row.tolist()}")
    return counts


def _apply_verb_layout(infix_clauses, follows_perm, precedes_perm):
    clauses = np.asarray(infix_clauses, dtype=np.int32)
    out = np.empty_like(clauses)
    verbs = clauses[..., 1]
    is_follows = verbs == tt.VERB_FOLLOWS
    is_precedes = verbs == tt.VERB_PRECEDES
    if not bool((is_follows | is_precedes).all()):
        raise ValueError("Unexpected verb token id in infix clauses")
    out[is_follows] = clauses[is_follows][:, list(follows_perm)]
    out[is_precedes] = clauses[is_precedes][:, list(precedes_perm)]
    return out


def _flip_held_verbs(held_clauses):
    out = np.array(held_clauses, dtype=np.int32, copy=True)
    # In held: FOLLOWS is at slot 2 (suffix), PRECEDES is at slot 0 (prefix).
    for i in (0, 2):
        v = out[..., i]
        out[..., i] = np.where(
            v == tt.VERB_FOLLOWS,
            tt.VERB_PRECEDES,
            np.where(v == tt.VERB_PRECEDES, tt.VERB_FOLLOWS, v),
        )
    return out


def _restore_held_to_infix(held_clauses):
    out = np.empty_like(held_clauses, dtype=np.int32)
    is_follows_suffix = held_clauses[..., 2] == tt.VERB_FOLLOWS
    is_precedes_prefix = held_clauses[..., 0] == tt.VERB_PRECEDES
    if not bool((is_follows_suffix | is_precedes_prefix).all()):
        raise ValueError("Unexpected clause layout in held clauses")
    out[is_follows_suffix] = held_clauses[is_follows_suffix][:, list(vp.INVERSE_PERMS["suffix"])]
    out[is_precedes_prefix] = held_clauses[is_precedes_prefix][:, list(vp.INVERSE_PERMS["prefix"])]
    return out


def build_conditions(infix_clauses):
    """Build all 5 clause arrays from infix [2, N, 22, 3] without touching targets."""
    infix = np.array(infix_clauses, dtype=np.int32, copy=True)
    seen = _apply_verb_layout(infix, vp.PERMS["prefix"], vp.PERMS["suffix"])
    held = _apply_verb_layout(infix, vp.PERMS["suffix"], vp.PERMS["prefix"])
    held_flipped = _flip_held_verbs(held)
    oracle = _restore_held_to_infix(held)
    return {
        "infix": infix,
        "seen": seen,
        "held": held,
        "held_flipped": held_flipped,
        "oracle": oracle,
    }


def train_seed(seed: int):
    """Copy of J232 token_routing.train_seed with one-time clause permutation before sampling."""
    data = tt.generate_dataset(seed)
    no_dup_rows = rb.check_train_eval_no_dup_rows(data["train_clauses"], data["test_clauses"])
    assert no_dup_rows, f"Duplicate clause row found between train and eval for seed {seed}"

    permuted_train, cell_counts, cells_ok, layout_mask_sha256 = permute_train_clauses(
        data["train_clauses"], seed
    )
    assert cells_ok, f"Invalid training cell counts for seed {seed}: {cell_counts}"

    base_vocab, _ = tt.make_embeddings(seed)
    verb_vecs = np.array(base_vocab[tt.NUM_ENTITIES :], dtype=np.float32, copy=True)
    verb_vecs_j = jnp.asarray(verb_vecs, dtype=jnp.float32)

    train_clauses_j = jnp.asarray(permuted_train, dtype=jnp.int32)
    train_starts_j = jnp.asarray(data["train_starts"], dtype=jnp.int32)
    train_targets_j = jnp.asarray(data["train_targets"], dtype=jnp.int32)

    params = routing.init_params(seed)
    n_params = un.count_params(params)
    fp_init = tt.params_fingerprint(params)
    optimizer = optax.adam(tt.LEARNING_RATE)
    opt_state = optimizer.init(params)

    @jax.jit
    def loss_fn(p, entity_j, c_ids, s_ids, t_ids):
        vocab_j = jnp.concatenate([entity_j, verb_vecs_j], axis=0)
        c_embs = vocab_j[c_ids].reshape(c_ids.shape[0], c_ids.shape[1], routing.NUM_SLOTS * tt.EMB_DIM)
        s_embs = entity_j[s_ids]
        t_embs = tt.l2_normalize(entity_j[t_ids], axis=-1)
        keys, values = routing.encode_clauses(p, c_embs)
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
        train_clauses_sha256=digest(permuted_train),
    )


def routing_summary(params, vocab, clauses, cond_name):
    """Scorer-only mean key/value routing probability on true source/dest slots by verb."""
    table = jnp.asarray(vocab, dtype=jnp.float32)
    flat = np.asarray(clauses, dtype=np.int32).reshape(-1, 22, 3)
    inputs = table[jnp.asarray(flat, dtype=jnp.int32)].reshape(-1, 22, 3 * tt.EMB_DIM)
    weights = np.asarray(jax.device_get(routing.routing_weights(params, inputs)), dtype=np.float32)
    out = {}
    for name, verb_id in (("follows", tt.VERB_FOLLOWS), ("precedes", tt.VERB_PRECEDES)):
        layout, verb_slot, src_slot, dst_slot = CONDITION_ROLES[cond_name][verb_id]
        mask = flat[..., verb_slot] == verb_id
        w_v = weights[mask]
        out[name] = dict(
            layout=layout,
            count=int(mask.sum()),
            src_slot=src_slot,
            dst_slot=dst_slot,
            key_on_src=round(float(w_v[:, 0, src_slot].mean()), 6),
            val_on_dst=round(float(w_v[:, 1, dst_slot].mean()), 6),
            mean_key=np.round(w_v[:, 0, :].mean(axis=0), 6).tolist(),
            mean_val=np.round(w_v[:, 1, :].mean(axis=0), 6).tolist(),
        )
    return out


def condition_metrics(pred, targets):
    correct = pred == targets
    paired = correct.all(axis=0)
    by_step = {
        ARMS[0]: correct[0].mean(axis=0).tolist(),
        ARMS[1]: correct[1].mean(axis=0).tolist(),
        "paired": paired.mean(axis=0).tolist(),
    }
    return dict(
        by_step=by_step,
        paired_k1=float(by_step["paired"][0]),
        paired_k8=float(by_step["paired"][-1]),
    )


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
    margin = m_held["paired_k8"] - m_flip["paired_k8"]
    transfer_checks = dict(
        paired_k1=m_held["paired_k1"] >= CONFIG["k1_min"],
        paired_k8=m_held["paired_k8"] >= CONFIG["k8_min"],
        beats_flipped_40pp=margin >= CONFIG["margin_min"],
    )
    prereq_ok = all(prereq.values())
    transfer_ok = all(transfer_checks.values())
    return dict(
        prerequisites=prereq,
        prerequisites_passed=prereq_ok,
        transfer=dict(
            margin_vs_flipped=float(margin),
            checks=transfer_checks,
            passed=transfer_ok,
        ),
        passed=prereq_ok and transfer_ok,
    )


def evaluate(seed, fit):
    params = fit["params"]
    base, _ = tt.make_embeddings(seed)
    vocab, bank = un.make_new_embeddings(seed, base)
    split = (
        np.array_equal(vocab[24:], base[24:])
        and len({digest(row) for row in vocab}) == 26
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
        scores = np.stack([cp.infer(params, vocab, arm, starts) for arm in clauses])
        if not np.isfinite(scores).all():
            raise ValueError(f"Nonfinite cosine score in {name}")
        pred = scores.argmax(axis=-1)
        scores_dict[name] = scores
        pred_dict[name] = pred
        cond_metrics[name] = condition_metrics(pred, targets)
        if name in CONDITION_ROLES:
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
            bank=digest(bank),
            verbs=digest(vocab[24:]),
            infix_clauses=digest(infix_clauses),
            starts=digest(starts),
            targets=digest(targets),
            scores={k: digest(v) for k, v in scores_dict.items()},
            predictions={k: digest(v.astype(np.int32)) for k, v in pred_dict.items()},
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
        "# J240. Held-layout transfer for frozen J232 text routing",
        "",
        f"**Overall gate:** {status}",
        "",
        "J232 trained 50,950 parameters per seed on one update of a 12-cycle with "
        "random bindings and fixed verbs. Training clauses were permuted once before "
        "minibatch sampling: each clause stayed `infix` (50%) or moved `FOLLOWS` to "
        "`prefix` / `PRECEDES` to `suffix` (50%). All three fits froze before any test "
        "prompt generation. Each seed used 512 paired paths and a fresh bank of 24 entity "
        "codes, matching J233 exactly. No retraining or metadata.",
        "",
        "> **Disclosure:** Moved layout predicts verb during training (`prefix` => `FOLLOWS`, "
        "`suffix` => `PRECEDES`), and that association is reversed on `held` (`suffix` => `FOLLOWS`, "
        "`prefix` => `PRECEDES`). Synthetic grammar only; no claim of natural language.",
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
        "| Seed | Prereq | Infix k1/k8 | Seen k1/k8 | Oracle | Held k1/k8 | Held flip k8 | Δflip | Transfer | Pass |",
        "|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]
    for row in results:
        g = row["gates"]
        pr = g["prerequisites"]
        m_in = row["metrics"]["infix"]
        m_se = row["metrics"]["seen"]
        m_he = row["metrics"]["held"]
        m_fl = row["metrics"]["held_flipped"]
        tr = g["transfer"]
        lines.append(
            f"| {row['seed']} | {g['prerequisites_passed']} | "
            f"{m_in['paired_k1']:.2%}/{m_in['paired_k8']:.2%} | "
            f"{m_se['paired_k1']:.2%}/{m_se['paired_k8']:.2%} | "
            f"{pr['oracle_exact']} | "
            f"{m_he['paired_k1']:.2%}/{m_he['paired_k8']:.2%} | "
            f"{m_fl['paired_k8']:.2%} | {tr['margin_vs_flipped']:+.2%} | "
            f"{tr['passed']} | {row['passed']} |"
        )
    lines += [
        "",
        "## Routing Diagnostic (mean key on true source, value on true dest; scorer only)",
        "",
        "| Seed | Condition | Verb | Layout | Key on src | Val on dst | Mean key [p0,p1,p2] | Mean val [p0,p1,p2] |",
        "|---:|:---|:---|:---|---:|---:|:---|:---|",
    ]
    for row in results:
        for cond_name in CONDITION_ROLES:
            for verb in ("follows", "precedes"):
                d = row["routing"][cond_name][verb]
                lines.append(
                    f"| {row['seed']} | {cond_name} | {verb} | {d['layout']} | "
                    f"{d['key_on_src']:.4f} | {d['val_on_dst']:.4f} | "
                    f"{[round(v, 4) for v in d['mean_key']]} | {[round(v, 4) for v in d['mean_val']]} |"
                )
    lines += [
        "",
        "This diagnoses verb/position recombination on synthetic text only. No claim of "
        "natural language or novel vocabulary.",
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
            raise ValueError("Unexpected parameter count")
        fits[seed] = fit
    results = [evaluate(seed, fits[seed]) for seed in SEEDS]
    payload = dict(
        experiment="J240-held-layout",
        config=CONFIG,
        config_sha256=hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest(),
        results=results,
        passed=all(row["passed"] for row in results),
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "held-layout.json").write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False))
    (out / "held-layout.md").write_text(report(payload))
    print(report(payload))


if __name__ == "__main__":
    main()

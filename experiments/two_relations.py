"""J243. Two relations: one-step learning to select between competing successors."""

import argparse
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments import random_bindings as rb
from experiments import shared_router as sr
from experiments import text_transitions as tt
from experiments import token_routing as routing
from experiments import unseen_names as un

SEEDS = (269, 270, 271)
NUM_GRAPHS_TRAIN = 4096
NUM_GRAPHS_TEST = 512
NUM_NODES = 12
NUM_RELATIONS = 2
NUM_DIRS = 2
NUM_SLOTS = 3
NUM_VERBS = NUM_RELATIONS * NUM_DIRS  # 4
NUM_CLAUSES = NUM_NODES * NUM_RELATIONS  # 24
NUM_OPTIONS = NUM_SLOTS * NUM_RELATIONS * NUM_DIRS  # 12
ROUTER_PARAMS = tt.EMB_DIM * NUM_VERBS  # 64 * 4 = 256
STEPS = 8
ARMS = ("orig", "flip_first")
CONDITIONS = ("seen", "held", "zero_bonus", "flip_actions")

TRAIN_RNG_OFFSET = 31
TEST_RNG_OFFSET = 32
VERB_RNG_OFFSET = 33
BANK_RNG_OFFSET = 34
REL_BONUS_TEMP = tt.ATTN_TEMP  # 10.0

ALLOWED_CELLS = tuple(
    f"r{r}_d{d}_{layout}"
    for r in range(NUM_RELATIONS)
    for d, layout in ((0, "infix"), (0, "prefix"), (1, "infix"), (1, "suffix"))
)
HELD_CELLS = tuple(
    f"r{r}_d{d}_{layout}"
    for r in range(NUM_RELATIONS)
    for d, layout in ((0, "suffix"), (1, "prefix"))
)

CONFIG = dict(
    seeds=list(SEEDS),
    train_graphs=NUM_GRAPHS_TRAIN,
    test_graphs=NUM_GRAPHS_TEST,
    nodes_per_graph=NUM_NODES,
    clauses_per_graph=NUM_CLAUSES,
    relations=NUM_RELATIONS,
    dirs=NUM_DIRS,
    verbs=NUM_VERBS,
    steps=STEPS,
    train_rng_offset=TRAIN_RNG_OFFSET,
    test_rng_offset=TEST_RNG_OFFSET,
    verb_rng_offset=VERB_RNG_OFFSET,
    bank_rng_offset=BANK_RNG_OFFSET,
    batch_offset=4,
    binding_offset=rb.BINDING_RNG_OFFSET,
    train_steps=tt.TRAIN_STEPS,
    batch_size=tt.BATCH_SIZE,
    learning_rate=tt.LEARNING_RATE,
    parameters=ROUTER_PARAMS,
    logit_scale=sr.LOGIT_SCALE,
    attention_temperature=tt.ATTN_TEMP,
    relation_bonus_temperature=REL_BONUS_TEMP,
    dimension=tt.EMB_DIM,
    feedback="continuous",
    arms=list(ARMS),
    conditions=list(CONDITIONS),
    k1_min=0.95,
    k8_min=0.90,
    margin_min=0.40,
)


def digest(arr) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def make_verb_vectors(seed: int) -> np.ndarray:
    """Return 4 fixed L2-normalized 64D verb vectors [4, 64] float32."""
    rng = np.random.default_rng(seed * 1000 + VERB_RNG_OFFSET)
    raw = rng.standard_normal((NUM_VERBS, tt.EMB_DIM)).astype(np.float32)
    return tt.l2_normalize(raw, axis=-1).astype(np.float32)


def make_fresh_bank(seed: int) -> np.ndarray:
    """Return fresh L2-normalized [24, 64] entity bank float32."""
    rng = np.random.default_rng(seed * 1000 + BANK_RNG_OFFSET)
    raw = rng.standard_normal((tt.NUM_ENTITIES, tt.EMB_DIM)).astype(np.float32)
    return tt.l2_normalize(raw, axis=-1).astype(np.float32)


def _sample_two_cycles(rng: np.random.Generator, nodes: np.ndarray):
    """Sample two Hamiltonian cycles on nodes with distinct successors at every source."""
    c0 = rng.permutation(nodes)
    succ0 = {int(c0[i]): int(c0[(i + 1) % NUM_NODES]) for i in range(NUM_NODES)}
    while True:
        c1 = rng.permutation(nodes)
        succ1 = {int(c1[i]): int(c1[(i + 1) % NUM_NODES]) for i in range(NUM_NODES)}
        if all(succ0[int(u)] != succ1[int(u)] for u in nodes):
            return c0, c1, succ0, succ1


def _build_clauses(rng: np.random.Generator, nodes: np.ndarray, succ0: dict, succ1: dict):
    """Build shuffled 24 clauses in infix, seen, and held layouts."""
    edges = []
    for r, succ in ((0, succ0), (1, succ1)):
        for u in nodes:
            u_i = int(u)
            v_i = succ[u_i]
            d = int(rng.integers(0, 2))
            verb = tt.NUM_ENTITIES + 2 * r + d
            if d == 0:
                infix = (u_i, verb, v_i)
                moved = (verb, u_i, v_i)  # prefix for d=0
                held = (u_i, v_i, verb)   # suffix for d=0
            else:
                infix = (v_i, verb, u_i)
                moved = (v_i, u_i, verb)  # suffix for d=1
                held = (verb, v_i, u_i)   # prefix for d=1
            use_moved = int(rng.integers(0, 2)) == 1
            seen = moved if use_moved else infix
            edges.append((infix, seen, held))

    order = rng.permutation(NUM_CLAUSES)
    seen_arr = np.array([edges[i][1] for i in order], dtype=np.int32)
    held_arr = np.array([edges[i][2] for i in order], dtype=np.int32)
    return seen_arr, held_arr


def _count_cells(clauses: np.ndarray) -> dict[str, int]:
    """Count (relation, direction, layout) cells in clauses [..., 24, 3]."""
    counts = {k: 0 for k in ALLOWED_CELLS + HELD_CELLS}
    flat = np.asarray(clauses, dtype=np.int32).reshape(-1, 3)
    for row in flat:
        if row[0] >= tt.NUM_ENTITIES:
            layout, verb = "prefix", int(row[0])
        elif row[1] >= tt.NUM_ENTITIES:
            layout, verb = "infix", int(row[1])
        else:
            layout, verb = "suffix", int(row[2])
        v_off = verb - tt.NUM_ENTITIES
        r, d = v_off // 2, v_off % 2
        counts[f"r{r}_d{d}_{layout}"] += 1
    return counts


def _cells_ok(counts: dict[str, int]) -> bool:
    return all(counts[k] > 0 for k in ALLOWED_CELLS) and all(counts[k] == 0 for k in HELD_CELLS)


def generate_train(seed: int):
    rng = np.random.default_rng(seed * 1000 + TRAIN_RNG_OFFSET)
    clauses = np.empty((NUM_GRAPHS_TRAIN, NUM_CLAUSES, 3), dtype=np.int32)
    starts = np.empty(NUM_GRAPHS_TRAIN, dtype=np.int32)
    actions = np.empty(NUM_GRAPHS_TRAIN, dtype=np.int32)
    targets = np.empty(NUM_GRAPHS_TRAIN, dtype=np.int32)
    half0 = np.arange(0, tt.HALF_ENTITIES, dtype=np.int32)
    half1 = np.arange(tt.HALF_ENTITIES, tt.NUM_ENTITIES, dtype=np.int32)

    for i in range(NUM_GRAPHS_TRAIN):
        nodes = half0 if int(rng.integers(0, 2)) == 0 else half1
        _, _, succ0, succ1 = _sample_two_cycles(rng, nodes)
        seen_arr, _ = _build_clauses(rng, nodes, succ0, succ1)
        s = int(nodes[int(rng.integers(0, NUM_NODES))])
        a = int(rng.integers(0, NUM_RELATIONS))
        t = succ0[s] if a == 0 else succ1[s]
        clauses[i] = seen_arr
        starts[i] = s
        actions[i] = a
        targets[i] = t

    counts = _count_cells(clauses)
    return dict(
        clauses=clauses,
        starts=starts,
        actions=actions,
        targets=targets,
        cell_counts=counts,
        cells_ok=_cells_ok(counts),
    )


def generate_test(seed: int):
    rng = np.random.default_rng(seed * 1000 + TEST_RNG_OFFSET)
    seen_clauses = np.empty((NUM_GRAPHS_TEST, NUM_CLAUSES, 3), dtype=np.int32)
    held_clauses = np.empty((NUM_GRAPHS_TEST, NUM_CLAUSES, 3), dtype=np.int32)
    starts = np.empty(NUM_GRAPHS_TEST, dtype=np.int32)
    actions = np.empty((2, NUM_GRAPHS_TEST, STEPS), dtype=np.int32)
    targets = np.empty((2, NUM_GRAPHS_TEST, STEPS), dtype=np.int32)

    half0 = np.arange(0, tt.HALF_ENTITIES, dtype=np.int32)
    half1 = np.arange(tt.HALF_ENTITIES, tt.NUM_ENTITIES, dtype=np.int32)

    for i in range(NUM_GRAPHS_TEST):
        p0 = rng.permutation(half0)[:6]
        p1 = rng.permutation(half1)[:6]
        nodes = rng.permutation(np.concatenate([p0, p1]))
        _, _, succ0, succ1 = _sample_two_cycles(rng, nodes)
        seen_arr, held_arr = _build_clauses(rng, nodes, succ0, succ1)
        s = int(nodes[int(rng.integers(0, NUM_NODES))])
        a0 = rng.integers(0, NUM_RELATIONS, size=STEPS).astype(np.int32)
        a1 = a0.copy()
        a1[0] = 1 - a1[0]

        seen_clauses[i] = seen_arr
        held_clauses[i] = held_arr
        starts[i] = s
        actions[0, i] = a0
        actions[1, i] = a1

        for arm, seq in ((0, a0), (1, a1)):
            cur = s
            for k in range(STEPS):
                cur = succ0[cur] if int(seq[k]) == 0 else succ1[cur]
                targets[arm, i, k] = cur

    return dict(
        seen_clauses=seen_clauses,
        held_clauses=held_clauses,
        starts=starts,
        actions=actions,
        targets=targets,
    )


def init_params(seed: int):
    """Initialize shared linear map W of shape (64, 4), no bias, 256 float32 scalars."""
    w = jax.random.normal(jax.random.PRNGKey(seed), (tt.EMB_DIM, NUM_VERBS), dtype=jnp.float32) * 0.01
    return {"w": w}


def routing_probs(params, tokens):
    """Return joint softmax probabilities [..., 3, 2, 2] over (slot, relation, direction)."""
    logits = sr.LOGIT_SCALE * jnp.einsum("...sd,dk->...sk", tokens, params["w"])
    flat = logits.reshape(*tokens.shape[:-2], NUM_OPTIONS)
    return jax.nn.softmax(flat, axis=-1).reshape(*tokens.shape[:-2], NUM_SLOTS, NUM_RELATIONS, NUM_DIRS)


def encode_clauses(params, clause_tokens):
    """Compute mixed (keys, values) [..., D] and relation probabilities [..., 2]."""
    probs = routing_probs(params, clause_tokens)  # [..., 3, 2, 2]
    # Sum over relation r to mix candidate (key, value) pairs exactly as in J241.
    dir_weights = jnp.sum(probs, axis=-2).reshape(*clause_tokens.shape[:-2], NUM_SLOTS * NUM_DIRS)
    cand_k, cand_v = sr.candidate_pairs(clause_tokens)
    keys = jnp.einsum("...o,...od->...d", dir_weights, cand_k)
    values = jnp.einsum("...o,...od->...d", dir_weights, cand_v)
    # Sum over slot and direction d for two relation probabilities per clause.
    rel_probs = jnp.sum(probs, axis=(-3, -1))  # [..., 2]
    return keys, values, rel_probs


def step_fn(state, keys, values, rel_probs, action_bit, rel_temp: float = REL_BONUS_TEMP):
    """Single continuous attention update with optional supplied-action bonus."""
    s_norm = tt.l2_normalize(state, axis=-1)
    k_norm = tt.l2_normalize(keys, axis=-1)
    cos = jnp.sum(s_norm[:, None, :] * k_norm, axis=-1)  # [B, C]
    idx = jnp.arange(rel_probs.shape[0])
    chosen_rel = rel_probs[idx, :, action_bit]  # [B, C]
    logits = tt.ATTN_TEMP * cos + rel_temp * chosen_rel
    weights = jax.nn.softmax(logits, axis=-1)
    agg = jnp.sum(weights[:, :, None] * values, axis=1)
    return tt.l2_normalize(agg, axis=-1)


def infer(params, vocab, clauses, starts, action_seqs, rel_temp: float = REL_BONUS_TEMP):
    """Run 8 continuous transition updates. Returns cosine scores [N, 8, 24]."""
    table = jnp.asarray(vocab, dtype=jnp.float32)
    entities = tt.l2_normalize(table[: tt.NUM_ENTITIES], axis=-1)
    c_tokens = table[jnp.asarray(clauses, dtype=jnp.int32)]
    keys, values, rel_probs = encode_clauses(params, c_tokens)
    state = entities[jnp.asarray(starts, dtype=jnp.int32)]
    actions_j = jnp.asarray(action_seqs, dtype=jnp.int32).T  # [8, N]

    def body(cur, act):
        nxt = step_fn(cur, keys, values, rel_probs, act, rel_temp=rel_temp)
        return nxt, nxt

    _, states = jax.lax.scan(body, state, actions_j)  # [8, N, D]
    scores = jnp.einsum("knd,ed->nke", states, entities)
    return np.asarray(jax.device_get(scores), dtype=np.float32)


def condition_metrics(pred: np.ndarray, targets: np.ndarray) -> dict:
    ok = pred == targets  # [2, N, 8]
    arm0 = ok[0].mean(axis=0).tolist()
    arm1 = ok[1].mean(axis=0).tolist()
    paired = (ok[0] & ok[1]).mean(axis=0).tolist()
    return dict(
        by_step=dict(orig=arm0, flip_first=arm1, paired=paired),
        paired_k1=float(paired[0]),
        paired_k8=float(paired[-1]),
    )


def evaluate_gates(cond_metrics: dict, split: bool, frozen: bool, train_cells_ok: bool, targets_differ: bool) -> dict:
    prereq = dict(
        split=bool(split),
        frozen=bool(frozen),
        train_cells_ok=bool(train_cells_ok),
        targets_differ=bool(targets_differ),
    )
    m_seen = cond_metrics["seen"]
    m_held = cond_metrics["held"]
    m_zero = cond_metrics["zero_bonus"]
    m_flip = cond_metrics["flip_actions"]
    margin_zero = m_held["paired_k8"] - m_zero["paired_k8"]
    margin_flip = m_held["paired_k8"] - m_flip["paired_k8"]
    checks = dict(
        seen_k1=m_seen["paired_k1"] >= CONFIG["k1_min"],
        seen_k8=m_seen["paired_k8"] >= CONFIG["k8_min"],
        held_k1=m_held["paired_k1"] >= CONFIG["k1_min"],
        held_k8=m_held["paired_k8"] >= CONFIG["k8_min"],
        beats_zero_bonus_40pp=margin_zero >= CONFIG["margin_min"],
        beats_flip_actions_40pp=margin_flip >= CONFIG["margin_min"],
    )
    prereq_ok = all(prereq.values())
    transfer_ok = all(checks.values())
    return dict(
        prerequisites=prereq,
        prerequisites_passed=prereq_ok,
        transfer=dict(
            margin_vs_zero_bonus=float(margin_zero),
            margin_vs_flip_actions=float(margin_flip),
            checks=checks,
            passed=transfer_ok,
        ),
        passed=prereq_ok and transfer_ok,
    )


def train_seed(seed: int):
    train = generate_train(seed)
    assert train["cells_ok"], f"Invalid training cell counts for seed {seed}: {train['cell_counts']}"

    verb_vecs = make_verb_vectors(seed)
    verb_vecs_j = jnp.asarray(verb_vecs, dtype=jnp.float32)

    train_clauses_j = jnp.asarray(train["clauses"], dtype=jnp.int32)
    train_starts_j = jnp.asarray(train["starts"], dtype=jnp.int32)
    train_actions_j = jnp.asarray(train["actions"], dtype=jnp.int32)
    train_targets_j = jnp.asarray(train["targets"], dtype=jnp.int32)

    params = init_params(seed)
    n_params = un.count_params(params)
    fp_init = tt.params_fingerprint(params)
    optimizer = optax.adam(tt.LEARNING_RATE)
    opt_state = optimizer.init(params)

    @jax.jit
    def loss_fn(p, entity_j, c_ids, s_ids, a_ids, t_ids):
        vocab_j = jnp.concatenate([entity_j, verb_vecs_j], axis=0)
        c_tokens = vocab_j[c_ids]
        s_embs = entity_j[s_ids]
        t_embs = tt.l2_normalize(entity_j[t_ids], axis=-1)
        keys, values, rel_probs = encode_clauses(p, c_tokens)
        pred = step_fn(s_embs, keys, values, rel_probs, a_ids, rel_temp=REL_BONUS_TEMP)
        cos = jnp.sum(pred * t_embs, axis=-1)
        return jnp.mean(1.0 - cos)

    @jax.jit
    def train_step(p, o_state, entity_j, c_ids, s_ids, a_ids, t_ids):
        loss, grads = jax.value_and_grad(loss_fn)(p, entity_j, c_ids, s_ids, a_ids, t_ids)
        updates, new_o_state = optimizer.update(grads, o_state, p)
        return optax.apply_updates(p, updates), new_o_state, loss

    batch_rng = np.random.default_rng(seed * 1000 + 4)
    binding_rng = np.random.default_rng(seed * 1000 + rb.BINDING_RNG_OFFSET)
    batch_hasher = hashlib.sha256()
    tables_hasher = hashlib.sha256()
    train_row_hashes: set[str] = set()

    first_loss = None
    last_loss = None
    for step in range(tt.TRAIN_STEPS):
        idx = batch_rng.integers(0, NUM_GRAPHS_TRAIN, size=tt.BATCH_SIZE)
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
            train_actions_j[idx],
            train_targets_j[idx],
        )
        if step == 0:
            first_loss = float(loss)
        if step == tt.TRAIN_STEPS - 1:
            last_loss = float(loss)

    fp_trained = tt.params_fingerprint(params)

    return dict(
        params=params,
        verb_vecs=verb_vecs,
        n_params=n_params,
        fp_init=fp_init,
        fp_trained=fp_trained,
        first_loss=first_loss,
        last_loss=last_loss,
        batch_sha256=batch_hasher.hexdigest()[:16],
        tables_sha256=tables_hasher.hexdigest()[:16],
        train_row_hashes=train_row_hashes,
        train_cell_counts=train["cell_counts"],
        train_cells_ok=train["cells_ok"],
        train_clauses_sha256=digest(train["clauses"]),
    )


def evaluate(seed: int, fit: dict):
    params = fit["params"]
    bank = make_fresh_bank(seed)
    verb_vecs = fit["verb_vecs"]
    vocab = np.concatenate([bank, verb_vecs], axis=0).astype(np.float32)
    split = (
        len({digest(row) for row in vocab}) == tt.NUM_ENTITIES + NUM_VERBS
        and len(fit["train_row_hashes"]) == tt.TRAIN_STEPS * tt.NUM_ENTITIES
        and routing.check_no_dup_entity_vectors(fit["train_row_hashes"], [bank])
    )

    test = generate_test(seed)
    targets = test["targets"]
    targets_differ = bool(np.all(targets[0] != targets[1]))

    cond_specs = {
        "seen": (test["seen_clauses"], test["actions"], REL_BONUS_TEMP),
        "held": (test["held_clauses"], test["actions"], REL_BONUS_TEMP),
        "zero_bonus": (test["held_clauses"], test["actions"], 0.0),
        "flip_actions": (test["held_clauses"], 1 - test["actions"], REL_BONUS_TEMP),
    }

    pred_dict = {}
    score_hashes = {}
    cond_metrics = {}
    transition_calls = 0
    for name in CONDITIONS:
        clauses, acts, rel_temp = cond_specs[name]
        scores = np.stack([
            infer(params, vocab, clauses, test["starts"], acts[arm], rel_temp=rel_temp)
            for arm in range(2)
        ])
        transition_calls += 2 * NUM_GRAPHS_TEST * STEPS
        if not np.isfinite(scores).all():
            raise ValueError(f"Nonfinite cosine score in {name}")
        pred = scores.argmax(axis=-1).astype(np.int32)
        pred_dict[name] = pred
        score_hashes[name] = digest(scores)
        cond_metrics[name] = condition_metrics(pred, targets)

    after = tt.params_fingerprint(params)
    frozen = fit["fp_trained"] == after != fit["fp_init"]
    gates = evaluate_gates(cond_metrics, split, frozen, fit["train_cells_ok"], targets_differ)

    return dict(
        seed=seed,
        gates=gates,
        passed=gates["passed"],
        transition_calls=transition_calls,
        training={k: fit[k] for k in (
            "n_params", "first_loss", "last_loss", "fp_init", "fp_trained",
            "batch_sha256", "tables_sha256", "train_cell_counts",
            "train_cells_ok", "train_clauses_sha256",
        )},
        fp_after=after,
        sha256=dict(
            bank=digest(bank),
            verbs=digest(verb_vecs),
            seen_clauses=digest(test["seen_clauses"]),
            held_clauses=digest(test["held_clauses"]),
            starts=digest(test["starts"]),
            actions=digest(test["actions"]),
            targets=digest(targets),
            scores=score_hashes,
            predictions={k: digest(v) for k, v in pred_dict.items()},
        ),
        metrics=cond_metrics,
        seen_clauses=test["seen_clauses"].tolist(),
        held_clauses=test["held_clauses"].tolist(),
        starts=test["starts"].tolist(),
        actions=test["actions"].tolist(),
        targets=targets.tolist(),
        predictions={k: v.tolist() for k, v in pred_dict.items()},
    )


def report(payload: dict) -> str:
    results = payload["results"]
    status = "PASS" if payload["passed"] else (
        "INCONCLUSIVE" if not all(r["gates"]["prerequisites_passed"] for r in results) else "FAIL"
    )
    lines = [
        "# J243. Two relations with supplied action conditioning",
        "",
        f"**Overall gate:** {status}",
        "",
        "Single shared linear router `W[64, 4]` (256 float32 scalars, no bias, logit scale `8.0`) "
        "produces a joint softmax over 12 `(slot, relation, direction)` choices per clause. "
        "Summing over `r` mixes candidate keys/values exactly as in J241; summing over `slot` and `d` "
        "produces two relation probabilities per clause. Attention logits are "
        "`10*cos(state, key) + 10*prob(requested action)`. All three fits froze before test generation.",
        "",
        "> **Disclosure:** Fixed synthetic grammar (24 clauses, 12 nodes, two Hamiltonian cycles), "
        "supplied action bit channel and 8-step horizon. No claim of relation discovery, "
        "autonomous planning, or general language.",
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
        "| Seed | Prereq | Seen k1/k8 | Held k1/k8 | Zero k8 | Flip k8 | Δzero | Δflip | Calls | Pass |",
        "|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---:|:---:|",
    ]
    for row in results:
        g = row["gates"]
        ms = row["metrics"]["seen"]
        mh = row["metrics"]["held"]
        mz = row["metrics"]["zero_bonus"]
        mf = row["metrics"]["flip_actions"]
        tr = g["transfer"]
        lines.append(
            f"| {row['seed']} | {g['prerequisites_passed']} | "
            f"{ms['paired_k1']:.2%}/{ms['paired_k8']:.2%} | "
            f"{mh['paired_k1']:.2%}/{mh['paired_k8']:.2%} | "
            f"{mz['paired_k8']:.2%} | {mf['paired_k8']:.2%} | "
            f"{tr['margin_vs_zero_bonus']:+.2%} | {tr['margin_vs_flip_actions']:+.2%} | "
            f"{row['transition_calls']} | {row['passed']} |"
        )
    lines.append("")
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
        experiment="J243-two-relations",
        config=CONFIG,
        config_sha256=hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest(),
        results=results,
        passed=all(row["passed"] for row in results),
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "two-relations.json").write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False))
    (out / "two-relations.md").write_text(report(payload))
    print(report(payload))


if __name__ == "__main__":
    main()

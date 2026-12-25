"""J45: learn directed message passing to compose frozen J08 atomic text reads beyond training length.

Replaces J44's supplied BFS reachability routine with a tiny shared-weight graph network
trained solely on the 6 abstract directed path patterns of length 1 and 2 (padded to 5 nodes).
Evaluates on all 480 test_longer cards (240 each of L=3, 4) across J08 InfoNCE seeds 0, 1, 2.

Synthetic module test, not end-to-end JEPA. No claim of JEPA superiority.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import chain_reader as j44
from jepa_play import core
from jepa_play.cards.ladder import WORDINGS_2

SEEDS = j44.SEEDS
ARM = j44.ARM
LENGTHS = j44.LENGTHS
CLASSES = j44.CLASSES
CLASS_TO_ID = j44.CLASS_TO_ID

CHANNELS = 16
MAX_NODES = 5
INIT_STD = 0.25
INIT_SEED_OFFSET = 13000
TRAIN_STEPS = 500
LEARNING_RATE = 0.01

PASS_MIN_CORRECT = 192
PASS_MIN_MARGIN = 24
PASS_MIN_PER_CLASS = 60

J44_RESULT_JSON = ROOT / "notes" / "results" / "chain-reader.json"
RESULT_JSON = ROOT / "notes" / "results" / "chain-messages.json"
RESULT_MD = ROOT / "notes" / "results" / "chain-messages.md"


def make_training_patterns():
    """All 6 abstract directed path patterns of length 1 & 2, padded to MAX_NODES=5.

    Endpoints: X=0, Y=L (1 for length 1, 2 for length 2).
    Target: 0 (left) if all forward, 1 (right) if all backward, 2 (cannot tell) otherwise.
    Returns dict with numpy arrays: A [6, 5, 5], x [6], y [6], steps [6], targets [6], names.
    """
    specs = [
        ("L1_fwd", 1, [(0, 1)], CLASS_TO_ID["left"]),
        ("L1_bwd", 1, [(1, 0)], CLASS_TO_ID["right"]),
        ("L2_fwd_fwd", 2, [(0, 1), (1, 2)], CLASS_TO_ID["left"]),
        ("L2_bwd_bwd", 2, [(1, 0), (2, 1)], CLASS_TO_ID["right"]),
        ("L2_fwd_bwd", 2, [(0, 1), (2, 1)], CLASS_TO_ID["cannot tell"]),
        ("L2_bwd_fwd", 2, [(1, 0), (1, 2)], CLASS_TO_ID["cannot tell"]),
    ]
    n = len(specs)
    adj = np.zeros((n, MAX_NODES, MAX_NODES), dtype=np.float32)
    xs = np.zeros((n,), dtype=np.int32)
    ys = np.zeros((n,), dtype=np.int32)
    steps = np.zeros((n,), dtype=np.int32)
    targets = np.zeros((n,), dtype=np.int32)
    names = []
    for i, (name, L, edges, target) in enumerate(specs):
        for u, v in edges:
            adj[i, u, v] = 1.0
        xs[i] = 0
        ys[i] = L
        steps[i] = L
        targets[i] = target
        names.append(name)
    return {"A": adj, "x": xs, "y": ys, "steps": steps, "targets": targets, "names": names}


def init_params(seed):
    """Initialize Wf, Wr, V with three split jax.random.key(seed+13000) normal keys std 0.25, b zeros."""
    import jax
    import jax.numpy as jnp

    k_wf, k_wr, k_v = jax.random.split(jax.random.key(seed + INIT_SEED_OFFSET), 3)
    return {
        "Wf": jax.random.normal(k_wf, (CHANNELS, CHANNELS), dtype=jnp.float32) * INIT_STD,
        "Wr": jax.random.normal(k_wr, (CHANNELS, CHANNELS), dtype=jnp.float32) * INIT_STD,
        "V": jax.random.normal(k_v, (CHANNELS, len(CLASSES)), dtype=jnp.float32) * INIT_STD,
        "b": jnp.zeros((len(CLASSES),), dtype=jnp.float32),
    }


def count_params(params):
    return int(sum(int(np.prod(v.shape)) for v in params.values()))


def endpoint_state(params, A, x_idx, y_idx, num_steps):
    """Run message passing for exactly num_steps on one graph [N, N] and return H[y_idx].

    H0 is zeros except H0[x_idx, 0] = 1.0.
    Hnext = tanh((A.T @ H) @ Wf + (A @ H) @ Wr).
    """
    import jax
    import jax.numpy as jnp

    N = A.shape[0]
    H0 = jnp.zeros((N, CHANNELS), dtype=jnp.float32).at[x_idx, 0].set(1.0)
    Wf, Wr = params["Wf"], params["Wr"]

    def body(_, H):
        return jnp.tanh((A.T @ H) @ Wf + (A @ H) @ Wr)

    H = jax.lax.fori_loop(0, num_steps, body, H0)
    return H[y_idx]


def forward_one(params, A, x_idx, y_idx, num_steps):
    """Run message passing for exactly num_steps on one graph [N, N].

    H0 is zeros except H0[x_idx, 0] = 1.0.
    Hnext = tanh((A.T @ H) @ Wf + (A @ H) @ Wr).
    Returns logits [3] = H[y_idx] @ V + b.
    """
    h_y = endpoint_state(params, A, x_idx, y_idx, num_steps)
    return h_y @ params["V"] + params["b"]


def predict_from_logits(logits):
    """Argmax per row, returning -1 for any exact tie for maximum logit."""
    import jax.numpy as jnp

    logits = jnp.asarray(logits, dtype=jnp.float32)
    best = jnp.max(logits, axis=-1, keepdims=True)
    n_best = jnp.sum(logits == best, axis=-1)
    arg = jnp.argmax(logits, axis=-1)
    return np.asarray(jnp.where(n_best == 1, arg, -1), dtype=np.int32)


def train_message_net(seed):
    """Train one message-passing network per seed on the 6 abstract patterns via jitted scan."""
    import jax
    import jax.numpy as jnp
    import optax

    patterns = make_training_patterns()
    A_batch = jnp.asarray(patterns["A"])
    x_batch = jnp.asarray(patterns["x"])
    y_batch = jnp.asarray(patterns["y"])
    steps_batch = jnp.asarray(patterns["steps"])
    targets_batch = jnp.asarray(patterns["targets"])

    params = init_params(seed)
    opt = optax.adam(LEARNING_RATE)
    opt_state = opt.init(params)

    steps_cpu = [int(s) for s in patterns["steps"]]

    def batch_logits(p):
        rows = [
            forward_one(p, A_batch[i], x_batch[i], y_batch[i], steps_cpu[i])
            for i in range(len(steps_cpu))
        ]
        return jnp.stack(rows, axis=0)

    def loss_fn(p):
        logits = batch_logits(p)
        return jnp.mean(optax.softmax_cross_entropy_with_integer_labels(logits, targets_batch))

    @jax.jit
    def run_training(p0, state0):
        def step(carry, _):
            p, st = carry
            loss, grads = jax.value_and_grad(loss_fn)(p)
            updates, st = opt.update(grads, st, p)
            p = optax.apply_updates(p, updates)
            return (p, st), loss

        (p_final, _), losses = jax.lax.scan(step, (p0, state0), None, length=TRAIN_STEPS)
        return p_final, losses

    params_final, losses = run_training(params, opt_state)
    final_logits = batch_logits(params_final)
    train_preds = predict_from_logits(final_logits)
    train_correct = int((train_preds == patterns["targets"]).sum())
    return params_final, {
        "train_correct": train_correct,
        "train_total": int(len(patterns["targets"])),
        "train_loss_start": float(losses[0]),
        "train_loss_end": float(losses[-1]),
        "train_patterns": [
            {
                "name": patterns["names"][i],
                "steps": int(patterns["steps"][i]),
                "truth": int(patterns["targets"][i]),
                "pred": int(train_preds[i]),
                "correct": bool(train_preds[i] == patterns["targets"][i]),
            }
            for i in range(len(patterns["names"]))
        ],
    }


def build_adjacency_matrix(edges, x_name, y_name, max_nodes=MAX_NODES):
    """Build [max_nodes, max_nodes] adjacency from surface-name directed edges (i left of j).

    Returns (A, x_idx, y_idx). No semantics or canonical ordering.
    """
    node_to_idx = {}
    for name in (x_name, y_name):
        if name not in node_to_idx:
            node_to_idx[name] = len(node_to_idx)
    for u, v in edges:
        if u not in node_to_idx:
            node_to_idx[u] = len(node_to_idx)
        if v not in node_to_idx:
            node_to_idx[v] = len(node_to_idx)
    if len(node_to_idx) > max_nodes:
        raise ValueError(f"Graph has {len(node_to_idx)} nodes, exceeds MAX_NODES={max_nodes}")
    A = np.zeros((max_nodes, max_nodes), dtype=np.float32)
    for u, v in edges:
        A[node_to_idx[u], node_to_idx[v]] = 1.0
    return A, node_to_idx[x_name], node_to_idx[y_name]


def compute_metrics(records, edge_counts, gate_thresholds=None):
    """Compute counts, accuracies, per-class counts, paired gains/losses, and pass gate."""
    if gate_thresholds is None:
        gate_thresholds = (PASS_MIN_CORRECT, PASS_MIN_MARGIN, PASS_MIN_PER_CLASS)
    min_correct, min_margin, min_per_class = gate_thresholds
    methods = ("primary", "two_step", "transposed", "direct", "bfs")
    n = len(records)
    truth = np.array([r["truth"] for r in records], dtype=np.int32)
    summary = {"n": n, "methods": {}, "paired_primary_minus": {}, "edges": edge_counts}
    correct_by_method = {}
    for m in methods:
        pred = np.array([r[m] for r in records], dtype=np.int32)
        ok = pred == truth
        correct_by_method[m] = ok
        per_class = {}
        for cid, cname in enumerate(CLASSES):
            mask = truth == cid
            per_class[cname] = {
                "correct": int(ok[mask].sum()),
                "total": int(mask.sum()),
                "acc": float(ok[mask].mean()) if mask.any() else 0.0,
            }
        summary["methods"][m] = {
            "correct": int(ok.sum()),
            "total": n,
            "acc": float(ok.mean()) if n else 0.0,
            "ties": int((pred == -1).sum()),
            "per_class": per_class,
        }
    p_ok = correct_by_method["primary"]
    for ctrl in ("two_step", "transposed", "direct", "bfs"):
        c_ok = correct_by_method[ctrl]
        summary["paired_primary_minus"][ctrl] = {
            "net": int(p_ok.sum() - c_ok.sum()),
            "wins": int((p_ok & ~c_ok).sum()),
            "losses": int((~p_ok & c_ok).sum()),
        }
    gate_primary = int(p_ok.sum()) >= min_correct
    gate_margins = {
        ctrl: summary["paired_primary_minus"][ctrl]["net"] >= min_margin
        for ctrl in ("two_step", "transposed")
    }
    gate_classes = {
        cname: summary["methods"]["primary"]["per_class"][cname]["correct"] >= min_per_class
        for cname in CLASSES
    }
    summary["gate"] = {
        "primary_ge_192": gate_primary,
        "margins_ge_24": gate_margins,
        "classes_ge_60": gate_classes,
        "passed_without_leakage": gate_primary and all(gate_margins.values()) and all(gate_classes.values()),
    }
    return summary


def load_j44_reference(path=J44_RESULT_JSON):
    """Load saved J44 JSON for post-prediction direct/BFS cross-check by card ID."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def evaluate_seed(seed, data_root, checkpoint_root, j44_ref=None, *, trainer=None):
    import equinox as eqx
    import jax
    import jax.numpy as jnp

    t0 = time.perf_counter()

    # 1. Train tiny message-passing network BEFORE test inference.
    train_fn = train_message_net if trainer is None else trainer
    net_params, train_info = train_fn(seed)
    n_params = count_params(net_params)

    # 2. Load frozen J08 InfoNCE checkpoint and data (same local files as J44).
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

    variants = j44.generate_variants(cards, seed)
    leaked_recipes = j44.check_recipe_leakage(cards, variants)

    # 3. Recompute real atomic edge predictions (candidate restriction [a, b]).
    atomic_question = WORDINGS_2[1][1].format(on="on the left")
    atomic_texts = []
    edge_names = []
    edge_gold = []
    edge_card_pos = []
    edge_lengths = []
    for vi, v in enumerate(variants):
        for ci, clause in enumerate(v["clauses"]):
            a, b = j44.extract_surface_names(clause)
            atomic_texts.append(f"{clause}. {atomic_question}")
            edge_names.append((a, b))
            edge_gold.append(v["gold_edges"][ci])
            edge_card_pos.append(vi)
            edge_lengths.append(v["edges"])

    atomic_num, atomic_unk, atomic_trunc = j44.encode_and_check(atomic_texts, vocabulary)
    atomic_pred_vec = j44.run_frozen_core(frozen_params, config, atomic_num)
    pair_idx = np.array([[answer_index[a], answer_index[b]] for a, b in edge_names], dtype=np.int32)
    pair_cand_vec = centered_vectors[pair_idx]
    edge_win = j44.rank_candidates_jax(atomic_pred_vec, pair_cand_vec)

    edges_by_card = [[] for _ in variants]
    edge_stats = {L: {"correct": 0, "total": 0, "ties": 0} for L in LENGTHS}
    for ei, vi in enumerate(edge_card_pos):
        a, b = edge_names[ei]
        g_left, g_right = edge_gold[ei]
        L = edge_lengths[ei]
        edge_stats[L]["total"] += 1
        pw = int(edge_win[ei])
        if pw == -1:
            edge_stats[L]["ties"] += 1
        else:
            directed = (a, b) if pw == 0 else (b, a)
            edges_by_card[vi].append(directed)
            if directed == (g_left, g_right):
                edge_stats[L]["correct"] += 1

    # 4. Build adjacency matrices and run learned message passing (primary, 2-step, transposed).
    A_list = []
    x_list = []
    y_list = []
    L_list = []
    for vi, v in enumerate(variants):
        x_name, y_name = j44.parse_surface_question(v["question"])
        A, xi, yi = build_adjacency_matrix(edges_by_card[vi], x_name, y_name, max_nodes=MAX_NODES)
        A_list.append(A)
        x_list.append(xi)
        y_list.append(yi)
        L_list.append(v["edges"])

    A_arr = jnp.asarray(np.stack(A_list, axis=0))
    AT_arr = jnp.swapaxes(A_arr, -1, -2)
    x_arr = jnp.asarray(np.array(x_list, dtype=np.int32))
    y_arr = jnp.asarray(np.array(y_list, dtype=np.int32))
    L_arr = jnp.asarray(np.array(L_list, dtype=np.int32))
    two_arr = jnp.full_like(L_arr, 2)

    run_batch = jax.jit(
        lambda a, x, y, s: jax.vmap(lambda ai, xi, yi, si: forward_one(net_params, ai, xi, yi, si))(
            a, x, y, s
        )
    )
    primary_preds = predict_from_logits(run_batch(A_arr, x_arr, y_arr, L_arr))
    two_step_preds = predict_from_logits(run_batch(A_arr, x_arr, y_arr, two_arr))
    transposed_preds = predict_from_logits(run_batch(AT_arr, x_arr, y_arr, L_arr))

    # 5. Run J44 BFS separately as ceiling, and cross-check saved J44 JSON after prediction only.
    j44_seed_records = {}
    if j44_ref is not None:
        seed_entries = j44_ref["seeds"]
        if isinstance(seed_entries, list):
            entry = next((e for e in seed_entries if int(e["seed"]) == seed), None)
        else:
            entry = seed_entries.get(str(seed))
        if entry is not None:
            for rec in entry.get("cards", entry.get("records", [])):
                j44_seed_records[int(rec["card_idx"])] = rec

    if set(j44_seed_records) != {v["card_idx"] for v in variants}:
        raise ValueError(f"J44 card IDs unavailable or mismatched for seed {seed}")
    records_by_len = {L: [] for L in LENGTHS}
    bfs_matches_j44 = True
    bfs_mismatches = 0
    for vi, v in enumerate(variants):
        x_name, y_name = j44.parse_surface_question(v["question"])
        L = v["edges"]
        cid = int(v["card_idx"])
        bfs_pred = CLASS_TO_ID[j44.decide_from_edges(edges_by_card[vi], x_name, y_name)]
        direct_pred = int(j44_seed_records[cid]["direct"])
        if bfs_pred != int(j44_seed_records[cid]["primary"]):
            bfs_matches_j44 = False
            bfs_mismatches += 1
        rec = {
            "card_idx": cid,
            "edges": L,
            "truth": CLASS_TO_ID[v["gold_answer"]],
            "primary": int(primary_preds[vi]),
            "two_step": int(two_step_preds[vi]),
            "transposed": int(transposed_preds[vi]),
            "direct": direct_pred,
            "bfs": bfs_pred,
        }
        records_by_len[L].append(rec)

    leakage = {
        "held_out_full_recipes_in_train": leaked_recipes,
        "unknown_tokens_atomic": atomic_unk,
        "truncated_atomic": atomic_trunc,
        "bfs_matches_j44": bfs_matches_j44,
        "bfs_mismatches": bfs_mismatches,
        "passed": (
            leaked_recipes == 0
            and atomic_unk == 0
            and atomic_trunc == 0
            and bfs_matches_j44
        ),
    }

    by_length = {}
    for L in LENGTHS:
        m = compute_metrics(records_by_len[L], edge_stats[L])
        m["gate"]["passed"] = m["gate"]["passed_without_leakage"] and leakage["passed"]
        by_length[str(L)] = m

    elapsed = time.perf_counter() - t0
    return {
        "seed": seed,
        "elapsed_seconds": round(elapsed, 3),
        "n_params": n_params,
        "train": train_info,
        "leakage": leakage,
        "by_length": by_length,
        "records": records_by_len[3] + records_by_len[4],
    }


def render_markdown(payload):
    lines = [
        "# J45: Chain Messages (Learned Directed Message Passing Over Frozen J08 Reads)",
        "",
        "## Summary",
        "",
        f"- Overall gate: **{'PASS' if payload['overall_passed'] else 'FAIL'}**",
        f"- Arm: `{payload['config']['arm']}`, K=`4`, length=`72`, seeds=`{payload['config']['seeds']}`",
        f"- Network: {payload['config']['channels']} channels, padded to {payload['config']['max_nodes']} nodes, "
        f"`{payload['n_params']}` parameters (`Wf`, `Wr`, `V`, `b`). "
        "No bias in message update, no self-loop, no node IDs, no residual.",
        f"- Training: full batch of all 6 abstract directed path patterns (length 1 & 2), "
        f"`optax.adam({payload['config']['learning_rate']})`, {payload['config']['train_steps']} updates via `jax.lax.scan`, "
        f"init `jax.random.key(seed + {payload['config']['init_seed_offset']})` normal std `{payload['config']['init_std']}`.",
        "- Disclosure: fixed graph structure (paths padded to 5 nodes), supplied endpoints `(X, Y)` and horizon `L`, "
        "untrained longer paths (`L=3, 4`), candidate restriction on atomic reads (`[a, b]`), "
        "workload uses frozen J08 atomic reads (5,040 single-clause inputs across 3 seeds), "
        "atomic facts may have been seen in training, J44 BFS is reported as a ceiling, "
        "message passing can propagate at most one hop per step, and no JEPA superiority claim is made.",
        "",
        "## Training & Leakage Checks",
        "",
        "| Seed | Params | Train ok | Loss start | Loss end | Full recipes in train | Unknown | Truncated | BFS matches J44 | Leakage pass |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in payload["config"]["seeds"]:
        sr = payload["seeds"][str(s)]
        lk = sr["leakage"]
        tr = sr["train"]
        lines.append(
            f"| {s} | {sr['n_params']} | {tr['train_correct']}/{tr['train_total']} "
            f"| {tr['train_loss_start']:.4f} | {tr['train_loss_end']:.4f} "
            f"| {lk['held_out_full_recipes_in_train']} | {lk['unknown_tokens_atomic']} | {lk['truncated_atomic']} "
            f"| {lk['bfs_matches_j44']} | {lk['passed']} |"
        )

    lines.extend([
        "",
        "## Whole-Chain Accuracy (out of 240)",
        "",
        "| Seed | L | Primary | 2-step | Transposed | Direct (J44) | BFS (J44) | P-2step | P-Transp | L/R/CT (Primary) | Gate |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for s in payload["config"]["seeds"]:
        sr = payload["seeds"][str(s)]
        for L in LENGTHS:
            m = sr["by_length"][str(L)]
            ms = m["methods"]
            pd = m["paired_primary_minus"]
            pc = ms["primary"]["per_class"]
            gate = "PASS" if m["gate"]["passed"] else "FAIL"
            lines.append(
                f"| {s} | {L} "
                f"| {ms['primary']['correct']}/240 ({ms['primary']['acc']:.3f}) "
                f"| {ms['two_step']['correct']}/240 ({ms['two_step']['acc']:.3f}) "
                f"| {ms['transposed']['correct']}/240 ({ms['transposed']['acc']:.3f}) "
                f"| {ms['direct']['correct']}/240 ({ms['direct']['acc']:.3f}) "
                f"| {ms['bfs']['correct']}/240 ({ms['bfs']['acc']:.3f}) "
                f"| {pd['two_step']['net']:+d} | {pd['transposed']['net']:+d} "
                f"| {pc['left']['correct']}/{pc['right']['correct']}/{pc['cannot tell']['correct']} | {gate} |"
            )

    lines.extend([
        "",
        "## Predicted Edge Orientation Accuracy",
        "",
        "| Seed | L | Edge correct | Ties |",
        "| --- | --- | --- | --- |",
    ])
    for s in payload["config"]["seeds"]:
        sr = payload["seeds"][str(s)]
        for L in LENGTHS:
            es = sr["by_length"][str(L)]["edges"]
            acc = es["correct"] / es["total"] if es["total"] else 0.0
            lines.append(f"| {s} | {L} | {es['correct']}/{es['total']} ({acc:.3f}) | {es['ties']} |")

    lines.extend([
        "",
        "## Runtime & Reproduce",
        "",
        f"- Total elapsed seconds: `{payload['elapsed_seconds']}`",
        "- Reproduce:",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.chain_messages",
        "OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_chain_messages.py",
        "```",
        "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / ".data")
    parser.add_argument("--checkpoint-root", type=Path, default=ROOT / ".checkpoints")
    parser.add_argument("--j44-json", type=Path, default=J44_RESULT_JSON)
    parser.add_argument("--out-json", type=Path, default=RESULT_JSON)
    parser.add_argument("--out-md", type=Path, default=RESULT_MD)
    args = parser.parse_args()

    t_all = time.perf_counter()
    j44_ref = load_j44_reference(args.j44_json)
    seeds_out = {}
    overall_passed = True
    n_params = None
    for seed in SEEDS:
        sr = evaluate_seed(seed, args.data_root, args.checkpoint_root, j44_ref=j44_ref)
        seeds_out[str(seed)] = sr
        n_params = sr["n_params"]
        for L in LENGTHS:
            if not sr["by_length"][str(L)]["gate"]["passed"]:
                overall_passed = False

    payload = {
        "experiment": "J45-chain-messages",
        "config": {
            "arm": ARM,
            "seeds": list(SEEDS),
            "lengths": list(LENGTHS),
            "classes": list(CLASSES),
            "channels": CHANNELS,
            "max_nodes": MAX_NODES,
            "init_std": INIT_STD,
            "init_seed_offset": INIT_SEED_OFFSET,
            "train_steps": TRAIN_STEPS,
            "learning_rate": LEARNING_RATE,
            "gate": {
                "min_correct": PASS_MIN_CORRECT,
                "min_margin": PASS_MIN_MARGIN,
                "min_per_class": PASS_MIN_PER_CLASS,
            },
        },
        "n_params": n_params,
        "elapsed_seconds": round(time.perf_counter() - t_all, 3),
        "overall_passed": overall_passed,
        "seeds": seeds_out,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(render_markdown(payload), encoding="utf-8")
    print(f"J45 overall_passed={overall_passed} elapsed={payload['elapsed_seconds']}s -> {args.out_json}")


if __name__ == "__main__":
    main()

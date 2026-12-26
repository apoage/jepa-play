"""J249. Learned first-action feasibility via recurrent message passing."""

import argparse
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments import converging_paths as cp
from experiments import goal_rollout as gr
from experiments import text_transitions as tt
from experiments import token_routing as routing
from experiments import two_relations as tr

SEEDS = (284, 285, 286)
HEAD_KEY_OFFSET = 24000
HEAD_BANK_RNG_OFFSET = 37
HEAD_GOAL_RNG_OFFSET = 38
HEAD_BATCH_RNG_OFFSET = 39
HEAD_HIDDEN = 16
HEAD_PARAMS = 2 * HEAD_HIDDEN + HEAD_HIDDEN + HEAD_HIDDEN * 1 + 1  # 65
HEAD_STEPS = 1500
HEAD_BATCH_SIZE = 64
HEAD_LR = 0.01
TRAIN_HORIZONS = (1, 2, 3)
TEST_HORIZON = 4
THRESHOLD = 0.5
BCE_CLIP = 1e-6
MIN_COUNT = 100
EXACT_SET_MIN = 0.95
REACH_VALID_MIN = 0.95
FORCED_ACC_MIN = 0.95
UNREACH_ACC_MAX = 0.01
MARGIN_MIN = 0.20
VARIANTS = ("original", "merged")
CONTROLS = ("untrained", "h1_only")

CONFIG = dict(
    seeds=list(SEEDS),
    base_experiment="J243-two-relations",
    train_graphs=tr.NUM_GRAPHS_TRAIN,
    test_graphs=tr.NUM_GRAPHS_TEST,
    nodes_per_graph=tr.NUM_NODES,
    clauses_per_graph=tr.NUM_CLAUSES,
    relations=tr.NUM_RELATIONS,
    router_parameters=tr.ROUTER_PARAMS,
    head_parameters=HEAD_PARAMS,
    head_hidden=HEAD_HIDDEN,
    head_key_offset=HEAD_KEY_OFFSET,
    head_bank_rng_offset=HEAD_BANK_RNG_OFFSET,
    head_goal_rng_offset=HEAD_GOAL_RNG_OFFSET,
    head_batch_rng_offset=HEAD_BATCH_RNG_OFFSET,
    head_steps=HEAD_STEPS,
    head_batch_size=HEAD_BATCH_SIZE,
    head_lr=HEAD_LR,
    train_horizons=list(TRAIN_HORIZONS),
    test_horizon=TEST_HORIZON,
    threshold=THRESHOLD,
    bce_clip=BCE_CLIP,
    tie_break="action_0",
    abstain_code=-1,
    layout="held_only",
    variants=list(VARIANTS),
    controls=list(CONTROLS),
    min_unreachable_count=MIN_COUNT,
    min_forced_per_side_count=MIN_COUNT,
    exact_set_min=EXACT_SET_MIN,
    reachable_chosen_valid_min=REACH_VALID_MIN,
    forced_acc_min=FORCED_ACC_MIN,
    unreachable_accepted_max=UNREACH_ACC_MAX,
    margin_min=MARGIN_MIN,
    pooling="max",
    exact_horizon_supplied=True,
    external_memory=False,
    teacher=False,
)


def digest(arr) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def count_params(params: dict) -> int:
    return int(sum(int(np.prod(x.shape)) for x in jax.tree_util.tree_leaves(params)))


def params_fingerprint(params: dict) -> str:
    return tt.params_fingerprint(params)


def make_head_bank(seed: int) -> np.ndarray:
    """Independent normalized random 24-entity bank for head training."""
    rng = np.random.default_rng(seed * 1000 + HEAD_BANK_RNG_OFFSET)
    raw = rng.standard_normal((tt.NUM_ENTITIES, tt.EMB_DIM)).astype(np.float32)
    return tt.l2_normalize(raw, axis=-1).astype(np.float32)


def sample_train_goals(clauses: np.ndarray, seed: int) -> np.ndarray:
    """Sample one goal uniformly inside each graph's 12 sorted node IDs."""
    rng = np.random.default_rng(seed * 1000 + HEAD_GOAL_RNG_OFFSET)
    ranks = rng.integers(0, tr.NUM_NODES, size=clauses.shape[0])
    goals = np.empty(clauses.shape[0], dtype=np.int32)
    for i in range(clauses.shape[0]):
        nodes = gr.graph_nodes_from_clauses(clauses[i])
        goals[i] = nodes[int(ranks[i])]
    return goals


def init_head_params(seed: int) -> dict:
    """Dense 2 -> 16 tanh -> 1 with bias, float32 Glorot uniform, zero biases."""
    k1, k2 = jax.random.split(jax.random.PRNGKey(seed + HEAD_KEY_OFFSET), 2)
    glorot = jax.nn.initializers.glorot_uniform(dtype=jnp.float32)
    return dict(
        w1=glorot(k1, (2, HEAD_HIDDEN), jnp.float32),
        b1=jnp.zeros((HEAD_HIDDEN,), dtype=jnp.float32),
        w2=glorot(k2, (HEAD_HIDDEN, 1), jnp.float32),
        b2=jnp.zeros((1,), dtype=jnp.float32),
    )


def message_g(params: dict, cos_val, prob):
    """Shared scalar message g(c, p) = sigmoid(MLP([c, p]))."""
    x = jnp.stack([cos_val, prob], axis=-1)
    h = jnp.tanh(jnp.matmul(x, params["w1"]) + params["b1"])
    logits = jnp.matmul(h, params["w2"]) + params["b2"]
    return jax.nn.sigmoid(logits[..., 0])


def forward_features(params: dict, cos_vk, cos_sk, cos_vg, rel_probs, horizon: int):
    """Run exact-horizon message passing on precomputed cosine features.

    cos_vk: [..., C, C] where entry (i, j) is cos(V_i, K_j)
    cos_sk: [..., C] where entry i is cos(start, K_i)
    cos_vg: [..., C] where entry i is cos(V_i, goal)
    rel_probs: [..., C, 2]
    Returns q: [..., 2].
    """
    p = message_g(params, cos_vg, jnp.ones_like(cos_vg))
    for _ in range(horizon - 1):
        # p_i = max_j g(cos(V_i, K_j), p_j)
        p_j = jnp.broadcast_to(p[..., None, :], cos_vk.shape)
        msgs = message_g(params, cos_vk, p_j)
        p = jnp.max(msgs, axis=-1)
    start_msg = message_g(params, cos_sk, p)  # [..., C]
    q = jnp.max(rel_probs * start_msg[..., None], axis=-2)  # [..., 2]
    return q


def encode_graph_features(router_params: dict, vocab: np.ndarray, clauses: np.ndarray):
    """Encode clauses with frozen J243 router and return normalized K, V, R, and cos(V, K)."""
    table = jnp.asarray(vocab, dtype=jnp.float32)
    c_tokens = table[jnp.asarray(clauses, dtype=jnp.int32)]
    keys, values, rel_probs = tr.encode_clauses(router_params, c_tokens)
    k_norm = tt.l2_normalize(keys, axis=-1)
    v_norm = tt.l2_normalize(values, axis=-1)
    cos_vk = jnp.einsum("...id,...jd->...ij", v_norm, k_norm)
    return k_norm, v_norm, rel_probs, cos_vk


def symbolic_feasibility_for_horizon(clauses: np.ndarray, starts: np.ndarray, goals: np.ndarray, horizon: int) -> np.ndarray:
    """Exact symbolic first-action feasibility [N, 2] bool for a given horizon."""
    n = len(starts)
    num_plans = 1 << horizon
    plans = [[(p >> (horizon - 1 - k)) & 1 for k in range(horizon)] for p in range(num_plans)]
    out = np.zeros((n, 2), dtype=bool)
    for i in range(n):
        succ = gr.parse_graph_tokens(clauses[i])
        s = int(starts[i])
        g = int(goals[i])
        for p in plans:
            cur = s
            for bit in p:
                cur = succ[bit][cur]
            if cur == g:
                out[i, p[0]] = True
                if out[i, 0] and out[i, 1]:
                    break
    return out


def predict_from_q(q: np.ndarray, threshold: float = THRESHOLD):
    """Predict feasible set q >= threshold and action choice (-1 abstain, tie -> 0)."""
    pred_set = q >= threshold
    empty = ~np.any(pred_set, axis=-1)
    raw_choice = np.argmax(q, axis=-1).astype(np.int32)  # ties -> 0
    choice = np.where(empty, -1, raw_choice).astype(np.int32)
    return pred_set, choice


def compute_metrics(q: np.ndarray, goals: np.ndarray, sym_end: np.ndarray) -> dict:
    """Score q [N, 12, 2] against symbolic 4-step endpoints [N, 16]."""
    n_graphs, n_goals = goals.shape
    reaches = sym_end[:, None, :] == goals[:, :, None]  # [N, 12, 16]
    reach_0 = np.any(reaches[:, :, :8], axis=-1)
    reach_1 = np.any(reaches[:, :, 8:], axis=-1)
    true_set = np.stack([reach_0, reach_1], axis=-1)  # [N, 12, 2]

    reachable = reach_0 | reach_1
    unreachable = ~reachable
    forced_0 = reach_0 & (~reach_1)
    forced_1 = reach_1 & (~reach_0)
    both = reach_0 & reach_1

    pred_set, choice = predict_from_q(q, threshold=THRESHOLD)
    accepted = choice != -1
    exact_set_ok = np.all(pred_set == true_set, axis=-1)

    chosen_valid = np.where(
        choice == 0,
        reach_0,
        np.where(choice == 1, reach_1, False),
    )

    n_total = int(n_graphs * n_goals)
    n_reach = int(np.sum(reachable))
    n_unreach = int(np.sum(unreachable))
    n_f0 = int(np.sum(forced_0))
    n_f1 = int(np.sum(forced_1))
    n_both = int(np.sum(both))

    n_exact = int(np.sum(exact_set_ok))
    n_reach_valid = int(np.sum(reachable & accepted & chosen_valid))
    n_false_abst = int(np.sum(reachable & (~accepted)))
    n_wrong = int(np.sum(reachable & accepted & (~chosen_valid)))
    n_unreach_acc = int(np.sum(unreachable & accepted))
    n_f0_ok = int(np.sum(forced_0 & (choice == 0)))
    n_f1_ok = int(np.sum(forced_1 & (choice == 1)))

    return dict(
        denominators=dict(
            total_queries=n_total,
            reachable=n_reach,
            unreachable=n_unreach,
            forced_0=n_f0,
            forced_1=n_f1,
            both=n_both,
        ),
        exact_set_correct=n_exact,
        exact_set_acc=float(n_exact / n_total) if n_total > 0 else 0.0,
        reachable_chosen_valid=n_reach_valid,
        reachable_chosen_valid_rate=float(n_reach_valid / n_reach) if n_reach > 0 else 0.0,
        false_abstention=n_false_abst,
        false_abstention_rate=float(n_false_abst / n_reach) if n_reach > 0 else 0.0,
        wrong_actions=n_wrong,
        wrong_actions_rate=float(n_wrong / n_reach) if n_reach > 0 else 0.0,
        unreachable_accepted=n_unreach_acc,
        unreachable_accepted_rate=float(n_unreach_acc / n_unreach) if n_unreach > 0 else 0.0,
        forced_0_correct=n_f0_ok,
        forced_0_acc=float(n_f0_ok / n_f0) if n_f0 > 0 else 0.0,
        forced_1_correct=n_f1_ok,
        forced_1_acc=float(n_f1_ok / n_f1) if n_f1 > 0 else 0.0,
    )


def evaluate_gates(
    variant_metrics: dict,
    ctrl_metrics: dict,
    split: bool,
    frozen_router: bool,
    frozen_head: bool,
    train_cells_ok: bool,
    valid_paired: bool,
) -> dict:
    prereq = dict(
        split=bool(split),
        frozen_router=bool(frozen_router),
        frozen_head=bool(frozen_head),
        train_cells_ok=bool(train_cells_ok),
        valid_paired_intervention=bool(valid_paired),
    )
    by_variant = {}
    for v in VARIANTS:
        m = variant_metrics[v]
        d = m["denominators"]
        enough = dict(
            unreachable=d["unreachable"] >= MIN_COUNT,
            forced_0=d["forced_0"] >= MIN_COUNT,
            forced_1=d["forced_1"] >= MIN_COUNT,
        )
        checks = dict(
            exact_set_acc=m["exact_set_acc"] >= EXACT_SET_MIN,
            reachable_chosen_valid=m["reachable_chosen_valid_rate"] >= REACH_VALID_MIN,
            forced_0_acc=m["forced_0_acc"] >= FORCED_ACC_MIN,
            forced_1_acc=m["forced_1_acc"] >= FORCED_ACC_MIN,
            unreachable_accepted=m["unreachable_accepted_rate"] <= UNREACH_ACC_MAX,
        )
        margins = {}
        for c in CONTROLS:
            margin = m["exact_set_acc"] - ctrl_metrics[v][c]["exact_set_acc"]
            margins[c] = float(margin)
            checks[f"beats_{c}_20pp"] = margin >= MARGIN_MIN
        prereq_v = all(prereq.values()) and all(enough.values())
        by_variant[v] = dict(
            enough_counts=enough,
            checks=checks,
            margins=margins,
            prerequisites_passed=prereq_v,
            passed=prereq_v and all(checks.values()),
        )
    prereq_ok = all(by_variant[v]["prerequisites_passed"] for v in VARIANTS)
    passed = all(by_variant[v]["passed"] for v in VARIANTS)
    return dict(
        prerequisites=prereq,
        by_variant=by_variant,
        prerequisites_passed=prereq_ok,
        passed=passed,
    )


def train_head(seed: int, router_fit: dict, init_seed=None, flip_similarity: bool = False, align_inputs: bool = False, initial_params=None) -> dict:
    """Train the 65-parameter recurrent message head on frozen J243 features (h=1,2,3)."""
    if initial_params is not None and (init_seed is not None or flip_similarity or align_inputs):
        raise ValueError("initial_params is mutually exclusive with init_seed, flip_similarity, and align_inputs")
    if flip_similarity and align_inputs:
        raise ValueError("Cannot set both flip_similarity and align_inputs")
    train = tr.generate_train(seed)
    clauses = train["clauses"]
    starts = train["starts"]
    goals = sample_train_goals(clauses, seed)

    # Symbolic reachability labels for h=1,2,3 (training only)
    labels_list = [
        symbolic_feasibility_for_horizon(clauses, starts, goals, h)
        for h in TRAIN_HORIZONS
    ]
    labels = np.stack(labels_list, axis=1).astype(np.float32)  # [4096, 3, 2]

    head_bank = make_head_bank(seed)
    verb_vecs = router_fit["verb_vecs"]
    vocab = np.concatenate([head_bank, verb_vecs], axis=0).astype(np.float32)

    # Precompute frozen router features
    k_norm, v_norm, rel_probs, cos_vk = encode_graph_features(router_fit["params"], vocab, clauses)
    entities = tt.l2_normalize(jnp.asarray(head_bank, dtype=jnp.float32), axis=-1)
    s_embs = entities[jnp.asarray(starts, dtype=jnp.int32)]  # [N, D]
    g_embs = entities[jnp.asarray(goals, dtype=jnp.int32)]   # [N, D]
    cos_sk = jnp.einsum("nd,ncd->nc", s_embs, k_norm)
    cos_vg = jnp.einsum("ncd,nd->nc", v_norm, g_embs)
    labels_j = jnp.asarray(labels, dtype=jnp.float32)

    if initial_params is not None:
        head_init = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=jnp.float32), initial_params)
    else:
        head_init = init_head_params(seed if init_seed is None else init_seed)
        if flip_similarity:
            head_init = dict(head_init, w1=head_init["w1"].at[0, :].set(-head_init["w1"][0, :]))
        if align_inputs:
            signs = jnp.where(head_init["w2"][:, 0] >= 0.0, jnp.float32(1.0), jnp.float32(-1.0))
            head_init = dict(head_init, w1=(jnp.abs(head_init["w1"]) * signs[None, :]).astype(jnp.float32))
    head_params = head_init
    n_head_params = count_params(head_params)
    fp_init = params_fingerprint(head_params)

    optimizer = optax.adam(HEAD_LR)
    opt_state = optimizer.init(head_params)

    @jax.jit
    def loss_fn(hp, cvk, csk, cvg, rp, y):
        losses = []
        for idx, h in enumerate(TRAIN_HORIZONS):
            q = forward_features(hp, cvk, csk, cvg, rp, h)
            qc = jnp.clip(q, BCE_CLIP, 1.0 - BCE_CLIP)
            yt = y[:, idx, :]
            bce = -(yt * jnp.log(qc) + (1.0 - yt) * jnp.log(1.0 - qc))
            losses.append(jnp.mean(bce))
        return jnp.mean(jnp.stack(losses))

    @jax.jit
    def train_step(hp, o_state, cvk, csk, cvg, rp, y):
        loss, grads = jax.value_and_grad(loss_fn)(hp, cvk, csk, cvg, rp, y)
        updates, new_o_state = optimizer.update(grads, o_state, hp)
        return optax.apply_updates(hp, updates), new_o_state, loss

    batch_rng = np.random.default_rng(seed * 1000 + HEAD_BATCH_RNG_OFFSET)
    batch_hasher = hashlib.sha256()
    first_loss = None
    last_loss = None
    for step in range(HEAD_STEPS):
        idx = batch_rng.integers(0, tr.NUM_GRAPHS_TRAIN, size=HEAD_BATCH_SIZE)
        batch_hasher.update(np.asarray(idx, dtype=np.int64).tobytes())
        head_params, opt_state, loss = train_step(
            head_params,
            opt_state,
            cos_vk[idx],
            cos_sk[idx],
            cos_vg[idx],
            rel_probs[idx],
            labels_j[idx],
        )
        if step == 0:
            first_loss = float(loss)
        if step == HEAD_STEPS - 1:
            last_loss = float(loss)

    fp_trained = params_fingerprint(head_params)
    return dict(
        params=head_params,
        init_params=head_init,
        head_bank=head_bank,
        n_params=n_head_params,
        fp_init=fp_init,
        fp_trained=fp_trained,
        first_loss=first_loss,
        last_loss=last_loss,
        batch_sha256=batch_hasher.hexdigest()[:16],
        bank_sha256=digest(head_bank),
        train_clauses_sha256=digest(clauses),
        train_goals_sha256=digest(goals),
        train_labels_sha256=digest(labels),
        train_label_counts={
            f"h{h}": dict(
                reachable=int(np.sum(labels[:, i, 0] + labels[:, i, 1] > 0)),
                a0_feasible=int(np.sum(labels[:, i, 0])),
                a1_feasible=int(np.sum(labels[:, i, 1])),
            )
            for i, h in enumerate(TRAIN_HORIZONS)
        },
    )


def infer_all_goals(router_params: dict, head_params: dict, vocab: np.ndarray, clauses: np.ndarray, starts: np.ndarray, goals: np.ndarray, horizon: int) -> np.ndarray:
    """Predict q [N, 12, 2] for each start and all 12 goals independently."""
    k_norm, v_norm, rel_probs, cos_vk = encode_graph_features(router_params, vocab, clauses)
    entities = tt.l2_normalize(jnp.asarray(vocab[: tt.NUM_ENTITIES], dtype=jnp.float32), axis=-1)
    s_embs = entities[jnp.asarray(starts, dtype=jnp.int32)]  # [N, D]
    g_embs = entities[jnp.asarray(goals, dtype=jnp.int32)]   # [N, 12, D]

    cos_sk = jnp.einsum("nd,ncd->nc", s_embs, k_norm)  # [N, C]
    cos_vg = jnp.einsum("ncd,ngd->ngc", v_norm, g_embs)  # [N, 12, C]

    n_goals = goals.shape[1]
    cos_vk_g = jnp.broadcast_to(cos_vk[:, None, :, :], (clauses.shape[0], n_goals, tr.NUM_CLAUSES, tr.NUM_CLAUSES))
    cos_sk_g = jnp.broadcast_to(cos_sk[:, None, :], (clauses.shape[0], n_goals, tr.NUM_CLAUSES))
    rp_g = jnp.broadcast_to(rel_probs[:, None, :, :], (clauses.shape[0], n_goals, tr.NUM_CLAUSES, tr.NUM_RELATIONS))

    q = forward_features(head_params, cos_vk_g, cos_sk_g, cos_vg, rp_g, horizon)
    return np.asarray(jax.device_get(q), dtype=np.float32)


def evaluate(seed: int, router_fit: dict, head_fit: dict) -> dict:
    r_params = router_fit["params"]
    h_params = head_fit["params"]
    h_init = head_fit["init_params"]
    test_bank = tr.make_fresh_bank(seed)
    verb_vecs = router_fit["verb_vecs"]
    vocab = np.concatenate([test_bank, verb_vecs], axis=0).astype(np.float32)

    head_bank = head_fit["head_bank"]
    head_row_hashes = {digest(row) for row in head_bank}
    test_row_hashes = {digest(row) for row in test_bank}
    split = (
        len({digest(row) for row in vocab}) == tt.NUM_ENTITIES + tr.NUM_VERBS
        and len(router_fit["train_row_hashes"]) == tt.TRAIN_STEPS * tt.NUM_ENTITIES
        and len(head_row_hashes) == tt.NUM_ENTITIES
        and len(test_row_hashes) == tt.NUM_ENTITIES
        and routing.check_no_dup_entity_vectors(router_fit["train_row_hashes"], [head_bank, test_bank])
        and head_row_hashes.isdisjoint(test_row_hashes)
    )

    test = tr.generate_test(seed)
    orig_clauses = test["held_clauses"]
    starts = test["starts"]
    # Ignore test["actions"] and test["targets"].
    goals = np.stack([gr.graph_nodes_from_clauses(c) for c in orig_clauses], axis=0)  # [N, 12]
    merged_clauses = cp.build_merged_clauses(orig_clauses, seed)
    valid_paired = cp.verify_paired_intervention(orig_clauses, merged_clauses)

    variant_data = {}
    variant_metrics = {}
    ctrl_metrics = {}
    sha_variants = {}

    for v, clauses in (("original", orig_clauses), ("merged", merged_clauses)):
        q_main = infer_all_goals(r_params, h_params, vocab, clauses, starts, goals, horizon=TEST_HORIZON)
        q_untr = infer_all_goals(r_params, h_init, vocab, clauses, starts, goals, horizon=TEST_HORIZON)
        q_h1 = infer_all_goals(r_params, h_params, vocab, clauses, starts, goals, horizon=1)
        for name, arr in (("main", q_main), ("untrained", q_untr), ("h1_only", q_h1)):
            if not np.isfinite(arr).all():
                raise ValueError(f"Nonfinite q scores in {v}/{name} for seed {seed}")

        sym_end = gr.symbolic_endpoints(clauses, starts)
        variant_metrics[v] = compute_metrics(q_main, goals, sym_end)
        ctrl_metrics[v] = dict(
            untrained=compute_metrics(q_untr, goals, sym_end),
            h1_only=compute_metrics(q_h1, goals, sym_end),
        )
        _, choice_main = predict_from_q(q_main, threshold=THRESHOLD)
        _, choice_untr = predict_from_q(q_untr, threshold=THRESHOLD)
        _, choice_h1 = predict_from_q(q_h1, threshold=THRESHOLD)

        variant_data[v] = dict(
            q=q_main.tolist(),
            choices=choice_main.tolist(),
            controls=dict(
                untrained=dict(q=q_untr.tolist(), choices=choice_untr.tolist()),
                h1_only=dict(q=q_h1.tolist(), choices=choice_h1.tolist()),
            ),
        )
        sha_variants[v] = dict(
            q=digest(q_main),
            choices=digest(choice_main),
            controls=dict(
                untrained_q=digest(q_untr),
                untrained_choices=digest(choice_untr),
                h1_only_q=digest(q_h1),
                h1_only_choices=digest(choice_h1),
            ),
        )

    router_after = tt.params_fingerprint(r_params)
    head_after = params_fingerprint(h_params)
    frozen_router = router_fit["fp_trained"] == router_after != router_fit["fp_init"]
    frozen_head = head_fit["fp_trained"] == head_after != head_fit["fp_init"]
    gates = evaluate_gates(
        variant_metrics,
        ctrl_metrics,
        split,
        frozen_router,
        frozen_head,
        router_fit["train_cells_ok"],
        valid_paired,
    )

    return dict(
        seed=seed,
        gates=gates,
        passed=gates["passed"],
        router_training={k: router_fit[k] for k in (
            "n_params", "first_loss", "last_loss", "fp_init", "fp_trained",
            "batch_sha256", "tables_sha256", "train_cell_counts",
            "train_cells_ok", "train_clauses_sha256",
        )},
        router_fp_after=router_after,
        head_training={k: head_fit[k] for k in (
            "n_params", "first_loss", "last_loss", "fp_init", "fp_trained",
            "batch_sha256", "bank_sha256", "train_clauses_sha256",
            "train_goals_sha256", "train_labels_sha256", "train_label_counts",
        )},
        head_fp_after=head_after,
        sha256=dict(
            test_bank=digest(test_bank),
            verbs=digest(verb_vecs),
            original_clauses=digest(orig_clauses),
            merged_clauses=digest(merged_clauses),
            starts=digest(starts),
            goals=digest(goals),
            variants=sha_variants,
        ),
        metrics=variant_metrics,
        controls=ctrl_metrics,
        original_clauses=orig_clauses.tolist(),
        merged_clauses=merged_clauses.tolist(),
        starts=starts.tolist(),
        goals=goals.tolist(),
        variants=variant_data,
    )


def report(payload: dict) -> str:
    results = payload["results"]
    status = "PASS" if payload["passed"] else (
        "INCONCLUSIVE" if not all(r["gates"]["prerequisites_passed"] for r in results) else "FAIL"
    )
    lines = [
        "# J249. Learned first-action feasibility without enumerating plans",
        "",
        f"**Overall gate:** {status}",
        "",
        "Frozen J243 router (256 parameters) + separately trained 65-parameter shared scalar message "
        "head `g(c, p) = sigmoid(MLP([c, p]))` (`2 -> 16 tanh -> 1`, Glorot uniform, zero bias). "
        "Trained only on exact horizon `h in {1, 2, 3}` on original training graphs with an independent "
        "entity bank; tested at `h = 4` on held-out layout original and merged (converging-path) graphs.",
        "",
        "> **Disclosure:** Fixed max pooling, supplied exact horizon `h`, and pairwise `O(C^2)` message "
        "cost per step (`24 x 24`). No claim of full plans, discovery, speed, or general language.",
        "",
        "## Per-Seed Results",
        "",
        "| Seed | Variant | Reach | Unreach | F0 | F1 | ExactSet | ReachValid | FalseAbst | Wrong | UnreachAcc | F0 Acc | F1 Acc | Untrained | h=1 | Pass |",
        "|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in results:
        for v in VARIANTS:
            m = r["metrics"][v]
            d = m["denominators"]
            c_u = r["controls"][v]["untrained"]["exact_set_acc"]
            c_h = r["controls"][v]["h1_only"]["exact_set_acc"]
            vp = r["gates"]["by_variant"][v]["passed"]
            lines.append(
                f"| {r['seed']} | {v} | {d['reachable']} | {d['unreachable']} | {d['forced_0']} | "
                f"{d['forced_1']} | {m['exact_set_acc']:.2%} | {m['reachable_chosen_valid_rate']:.2%} | "
                f"{m['false_abstention_rate']:.2%} | {m['wrong_actions_rate']:.2%} | "
                f"{m['unreachable_accepted_rate']:.2%} | {m['forced_0_acc']:.2%} | "
                f"{m['forced_1_acc']:.2%} | {c_u:.2%} | {c_h:.2%} | {vp} |"
            )
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("notes/results"))
    out = parser.parse_args().output_dir

    router_fits = {}
    head_fits = {}
    for seed in SEEDS:
        r_fit = tr.train_seed(seed)
        if r_fit["n_params"] != CONFIG["router_parameters"]:
            raise ValueError(f"Unexpected router parameter count: {r_fit['n_params']}")
        router_fits[seed] = r_fit

        h_fit = train_head(seed, r_fit)
        if h_fit["n_params"] != CONFIG["head_parameters"]:
            raise ValueError(f"Unexpected head parameter count: {h_fit['n_params']}")
        head_fits[seed] = h_fit

    # All three router and head fits are frozen before any test graph is generated.
    results = [evaluate(seed, router_fits[seed], head_fits[seed]) for seed in SEEDS]
    payload = dict(
        experiment="J249-action-values",
        config=CONFIG,
        config_sha256=hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest(),
        results=results,
        passed=all(row["passed"] for row in results),
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "action-values.json").write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False))
    (out / "action-values.md").write_text(report(payload))
    print(report(payload))


if __name__ == "__main__":
    main()

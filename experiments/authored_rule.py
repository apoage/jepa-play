"""J254. Can the frozen J249 recurrence carry a written conjunction?

Gate A development replay on J249 seed 284 only.
Separates representational feasibility from learning using a deterministic,
no-argument authored message head (65 slots, 7 nonzero) plugged into the
unchanged `av.message_g` and `av.forward_features` recurrence.
"""

import argparse
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments import action_values as av
from experiments import converging_paths as cp
from experiments import goal_rollout as gr
from experiments import text_transitions as tt
from experiments import token_routing as routing
from experiments import two_relations as tr

SEED = 284
HORIZON = 4
VARIANTS = ("original", "merged")
CONTROLS = ("untrained", "h1_only")
NONZERO_SLOTS = 7
DEFAULT_J249_PATH = Path("notes/results/action-values.json")

CONFIG = dict(
    experiment="J254-authored-rule",
    seed=SEED,
    base_experiment="J249-action-values",
    router_parameters=tr.ROUTER_PARAMS,
    head_parameters=av.HEAD_PARAMS,
    head_hidden=av.HEAD_HIDDEN,
    head_nonzero_slots=NONZERO_SLOTS,
    head_key_offset=av.HEAD_KEY_OFFSET,
    test_graphs=tr.NUM_GRAPHS_TEST,
    nodes_per_graph=tr.NUM_NODES,
    clauses_per_graph=tr.NUM_CLAUSES,
    relations=tr.NUM_RELATIONS,
    horizon=HORIZON,
    threshold=av.THRESHOLD,
    tie_break="action_0",
    abstain_code=-1,
    layout="held_only",
    variants=list(VARIANTS),
    controls=list(CONTROLS),
    min_unreachable_count=av.MIN_COUNT,
    min_forced_per_side_count=av.MIN_COUNT,
    exact_set_min=av.EXACT_SET_MIN,
    reachable_chosen_valid_min=av.REACH_VALID_MIN,
    forced_acc_min=av.FORCED_ACC_MIN,
    unreachable_accepted_max=av.UNREACH_ACC_MAX,
    margin_min=av.MARGIN_MIN,
    pooling="max",
    exact_horizon_supplied=True,
    external_memory=False,
    teacher=False,
    head_fitting=False,
    development_reuse=True,
    authored_values=dict(
        w1_00=12.0,
        w1_11=12.0,
        b1_01=-6.0,
        w2_01_0=8.0,
        b2_0=-8.0,
    ),
)


def build_authored_head() -> dict:
    """Deterministic no-arg builder for the written conjunction message head.

    Exact av.message_g architecture: 2 -> 16 tanh -> 1 sigmoid, float32.
    All entries are zero except:
      w1[0, 0] = 12.0, w1[1, 1] = 12.0
      b1[0:2]  = -6.0
      w2[0:2, 0] = 8.0
      b2[0]    = -8.0
    """
    w1 = jnp.zeros((2, av.HEAD_HIDDEN), dtype=jnp.float32)
    w1 = w1.at[0, 0].set(12.0).at[1, 1].set(12.0)
    b1 = jnp.zeros((av.HEAD_HIDDEN,), dtype=jnp.float32)
    b1 = b1.at[0:2].set(-6.0)
    w2 = jnp.zeros((av.HEAD_HIDDEN, 1), dtype=jnp.float32)
    w2 = w2.at[0:2, 0].set(8.0)
    b2 = jnp.zeros((1,), dtype=jnp.float32)
    b2 = b2.at[0].set(-8.0)
    return dict(w1=w1, b1=b1, w2=w2, b2=b2)


def count_nonzero_params(params: dict) -> int:
    return int(sum(int(np.sum(np.asarray(x) != 0.0)) for x in jax.tree_util.tree_leaves(params)))


def hard_message_g(cos_val, prob):
    """Hard conjunction reference replacing only g(c, p)."""
    return ((cos_val >= av.THRESHOLD) & (prob >= av.THRESHOLD)).astype(jnp.float32)


def forward_features_hard(cos_vk, cos_sk, cos_vg, rel_probs, horizon: int):
    """Same recurrence, features, max pooling, and output as av.forward_features."""
    p = hard_message_g(cos_vg, jnp.ones_like(cos_vg))
    for _ in range(horizon - 1):
        p_j = jnp.broadcast_to(p[..., None, :], cos_vk.shape)
        msgs = hard_message_g(cos_vk, p_j)
        p = jnp.max(msgs, axis=-1)
    start_msg = hard_message_g(cos_sk, p)
    return jnp.max(rel_probs * start_msg[..., None], axis=-2)


def infer_all_goals_hard(
    router_params: dict,
    vocab: np.ndarray,
    clauses: np.ndarray,
    starts: np.ndarray,
    goals: np.ndarray,
    horizon: int,
) -> np.ndarray:
    """Predict q [N, 12, 2] using the hard conjunction reference."""
    k_norm, v_norm, rel_probs, cos_vk = av.encode_graph_features(router_params, vocab, clauses)
    entities = tt.l2_normalize(jnp.asarray(vocab[: tt.NUM_ENTITIES], dtype=jnp.float32), axis=-1)
    s_embs = entities[jnp.asarray(starts, dtype=jnp.int32)]
    g_embs = entities[jnp.asarray(goals, dtype=jnp.int32)]

    cos_sk = jnp.einsum("nd,ncd->nc", s_embs, k_norm)
    cos_vg = jnp.einsum("ncd,ngd->ngc", v_norm, g_embs)

    n_goals = goals.shape[1]
    cos_vk_g = jnp.broadcast_to(
        cos_vk[:, None, :, :],
        (clauses.shape[0], n_goals, tr.NUM_CLAUSES, tr.NUM_CLAUSES),
    )
    cos_sk_g = jnp.broadcast_to(cos_sk[:, None, :], (clauses.shape[0], n_goals, tr.NUM_CLAUSES))
    rp_g = jnp.broadcast_to(
        rel_probs[:, None, :, :],
        (clauses.shape[0], n_goals, tr.NUM_CLAUSES, tr.NUM_RELATIONS),
    )

    q = forward_features_hard(cos_vk_g, cos_sk_g, cos_vg, rp_g, horizon)
    return np.asarray(jax.device_get(q), dtype=np.float32)


def count_ties(q: np.ndarray, threshold: float = av.THRESHOLD) -> int:
    """Count accepted queries where q[..., 0] == q[..., 1]."""
    pred_set, choice = av.predict_from_q(q, threshold=threshold)
    accepted = choice != -1
    return int(np.sum(accepted & (q[..., 0] == q[..., 1])))


def compare_predictions(q_a: np.ndarray, q_b: np.ndarray, threshold: float = av.THRESHOLD) -> dict:
    """Count set and choice disagreements between two q arrays."""
    set_a, choice_a = av.predict_from_q(q_a, threshold=threshold)
    set_b, choice_b = av.predict_from_q(q_b, threshold=threshold)
    set_disagree = int(np.sum(np.any(set_a != set_b, axis=-1)))
    choice_disagree = int(np.sum(choice_a != choice_b))
    max_abs_diff = float(np.max(np.abs(q_a - q_b)))
    return dict(
        set_disagreements=set_disagree,
        choice_disagreements=choice_disagree,
        max_abs_q_diff=max_abs_diff,
        a_ties=count_ties(q_a, threshold=threshold),
        b_ties=count_ties(q_b, threshold=threshold),
    )


def evaluate_authored_gates(
    variant_metrics: dict,
    ctrl_metrics: dict,
    split: bool,
    frozen_router: bool,
    frozen_head: bool,
    train_cells_ok: bool,
    valid_paired: bool,
) -> dict:
    """J249 gate evaluation with separate authored-head prerequisites."""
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
            unreachable=d["unreachable"] >= av.MIN_COUNT,
            forced_0=d["forced_0"] >= av.MIN_COUNT,
            forced_1=d["forced_1"] >= av.MIN_COUNT,
        )
        checks = dict(
            exact_set_acc=m["exact_set_acc"] >= av.EXACT_SET_MIN,
            reachable_chosen_valid=m["reachable_chosen_valid_rate"] >= av.REACH_VALID_MIN,
            forced_0_acc=m["forced_0_acc"] >= av.FORCED_ACC_MIN,
            forced_1_acc=m["forced_1_acc"] >= av.FORCED_ACC_MIN,
            unreachable_accepted=m["unreachable_accepted_rate"] <= av.UNREACH_ACC_MAX,
        )
        margins = {}
        for c in CONTROLS:
            margin = m["exact_set_acc"] - ctrl_metrics[v][c]["exact_set_acc"]
            margins[c] = float(margin)
            checks[f"beats_{c}_20pp"] = margin >= av.MARGIN_MIN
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


def check_saved_j249_inputs(
    j249_path: Path,
    orig_clauses: np.ndarray,
    merged_clauses: np.ndarray,
    starts: np.ndarray,
    goals: np.ndarray,
    test_bank: np.ndarray,
    verb_vecs: np.ndarray,
) -> dict:
    """Verify recreated J249 seed 284 inputs match saved J249 hashes and arrays."""
    payload = json.loads(j249_path.read_text())
    row = next((r for r in payload["results"] if int(r["seed"]) == SEED), None)
    if row is None:
        return dict(found=False, matched=False)
    s = row["sha256"]
    checks = dict(
        test_bank=av.digest(test_bank) == s["test_bank"],
        verbs=av.digest(verb_vecs) == s["verbs"],
        original_clauses=av.digest(orig_clauses) == s["original_clauses"],
        merged_clauses=av.digest(merged_clauses) == s["merged_clauses"],
        starts=av.digest(starts) == s["starts"],
        goals=av.digest(goals) == s["goals"],
        original_clauses_eq=bool(np.array_equal(orig_clauses, np.asarray(row["original_clauses"], dtype=np.int32))),
        merged_clauses_eq=bool(np.array_equal(merged_clauses, np.asarray(row["merged_clauses"], dtype=np.int32))),
        starts_eq=bool(np.array_equal(starts, np.asarray(row["starts"], dtype=np.int32))),
        goals_eq=bool(np.array_equal(goals, np.asarray(row["goals"], dtype=np.int32))),
    )
    return dict(found=True, checks=checks, matched=all(checks.values()))


def run_experiment(j249_path: Path = DEFAULT_J249_PATH) -> dict:
    # 1. Build, hash, and freeze authored head BEFORE any training or world generation.
    authored_head = build_authored_head()
    n_head_params = av.count_params(authored_head)
    n_nonzero = count_nonzero_params(authored_head)
    if n_head_params != av.HEAD_PARAMS:
        raise ValueError(f"Expected {av.HEAD_PARAMS} head params, got {n_head_params}")
    if n_nonzero != NONZERO_SLOTS:
        raise ValueError(f"Expected {NONZERO_SLOTS} nonzero head params, got {n_nonzero}")
    head_fp_before = av.params_fingerprint(authored_head)

    # 2. One unchanged router training run on seed 284, frozen before dev graphs.
    router_fit = tr.train_seed(SEED)
    if router_fit["n_params"] != tr.ROUTER_PARAMS:
        raise ValueError(f"Unexpected router parameter count: {router_fit['n_params']}")
    r_params = router_fit["params"]
    verb_vecs = router_fit["verb_vecs"]

    # 3. Random untrained control head (no fitting).
    untrained_head = av.init_head_params(SEED)
    untrained_fp_before = av.params_fingerprint(untrained_head)

    # 4. Recreate J249 dev graphs (seed 284, held layout original + merged).
    test_bank = tr.make_fresh_bank(SEED)
    vocab = np.concatenate([test_bank, verb_vecs], axis=0).astype(np.float32)
    test_row_hashes = {av.digest(row) for row in test_bank}
    split = (
        len({av.digest(row) for row in vocab}) == tt.NUM_ENTITIES + tr.NUM_VERBS
        and len(router_fit["train_row_hashes"]) == tt.TRAIN_STEPS * tt.NUM_ENTITIES
        and len(test_row_hashes) == tt.NUM_ENTITIES
        and routing.check_no_dup_entity_vectors(router_fit["train_row_hashes"], [test_bank])
    )

    test = tr.generate_test(SEED)
    orig_clauses = test["held_clauses"]
    starts = test["starts"]
    goals = np.stack([gr.graph_nodes_from_clauses(c) for c in orig_clauses], axis=0)
    merged_clauses = cp.build_merged_clauses(orig_clauses, SEED)
    valid_paired = cp.verify_paired_intervention(orig_clauses, merged_clauses)

    # 5. Predict ALL variants, hard reference, and controls BEFORE scoring or checking saved inputs.
    raw_q = {}
    for v, clauses in (("original", orig_clauses), ("merged", merged_clauses)):
        q_auth = av.infer_all_goals(r_params, authored_head, vocab, clauses, starts, goals, horizon=HORIZON)
        q_hard = infer_all_goals_hard(r_params, vocab, clauses, starts, goals, horizon=HORIZON)
        q_untr = av.infer_all_goals(r_params, untrained_head, vocab, clauses, starts, goals, horizon=HORIZON)
        q_h1 = av.infer_all_goals(r_params, authored_head, vocab, clauses, starts, goals, horizon=1)
        for name, arr in (("authored", q_auth), ("hard_ref", q_hard), ("untrained", q_untr), ("h1_only", q_h1)):
            if not np.isfinite(arr).all():
                raise ValueError(f"Nonfinite q scores in {v}/{name}")
        raw_q[v] = dict(authored=q_auth, hard_ref=q_hard, untrained=q_untr, h1_only=q_h1)

    # 6. Score after all predictions via symbolic execution of 16 plans.
    variant_metrics = {}
    hard_metrics = {}
    ctrl_metrics = {}
    hard_vs_authored = {}
    variant_data = {}
    sha_variants = {}

    for v, clauses in (("original", orig_clauses), ("merged", merged_clauses)):
        sym_end = gr.symbolic_endpoints(clauses, starts)
        q_auth = raw_q[v]["authored"]
        q_hard = raw_q[v]["hard_ref"]
        q_untr = raw_q[v]["untrained"]
        q_h1 = raw_q[v]["h1_only"]

        variant_metrics[v] = av.compute_metrics(q_auth, goals, sym_end)
        hard_metrics[v] = av.compute_metrics(q_hard, goals, sym_end)
        ctrl_metrics[v] = dict(
            untrained=av.compute_metrics(q_untr, goals, sym_end),
            h1_only=av.compute_metrics(q_h1, goals, sym_end),
        )
        hard_vs_authored[v] = compare_predictions(q_auth, q_hard, threshold=av.THRESHOLD)

        _, c_auth = av.predict_from_q(q_auth, threshold=av.THRESHOLD)
        _, c_hard = av.predict_from_q(q_hard, threshold=av.THRESHOLD)
        _, c_untr = av.predict_from_q(q_untr, threshold=av.THRESHOLD)
        _, c_h1 = av.predict_from_q(q_h1, threshold=av.THRESHOLD)

        variant_data[v] = dict(
            authored=dict(q=q_auth.tolist(), choices=c_auth.tolist()),
            hard_ref=dict(q=q_hard.tolist(), choices=c_hard.tolist()),
            controls=dict(
                untrained=dict(q=q_untr.tolist(), choices=c_untr.tolist()),
                h1_only=dict(q=q_h1.tolist(), choices=c_h1.tolist()),
            ),
        )
        sha_variants[v] = dict(
            authored_q=av.digest(q_auth),
            authored_choices=av.digest(c_auth),
            hard_ref_q=av.digest(q_hard),
            hard_ref_choices=av.digest(c_hard),
            untrained_q=av.digest(q_untr),
            untrained_choices=av.digest(c_untr),
            h1_only_q=av.digest(q_h1),
            h1_only_choices=av.digest(c_h1),
        )

    # 7. Check saved J249 inputs AFTER decisions.
    j249_check = check_saved_j249_inputs(
        j249_path, orig_clauses, merged_clauses, starts, goals, test_bank, verb_vecs
    )

    # 8. Freeze and gate checks.
    router_fp_after = tt.params_fingerprint(r_params)
    head_fp_after = av.params_fingerprint(authored_head)
    untrained_fp_after = av.params_fingerprint(untrained_head)
    frozen_router = router_fit["fp_trained"] == router_fp_after != router_fit["fp_init"]
    frozen_head = head_fp_before == head_fp_after

    gates = evaluate_authored_gates(
        variant_metrics,
        ctrl_metrics,
        split=split,
        frozen_router=frozen_router,
        frozen_head=frozen_head,
        train_cells_ok=router_fit["train_cells_ok"],
        valid_paired=valid_paired,
    )

    return dict(
        experiment="J254-authored-rule",
        config=CONFIG,
        config_sha256=hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest(),
        seed=SEED,
        gates=gates,
        passed=gates["passed"],
        j249_input_check=j249_check,
        router_training={k: router_fit[k] for k in (
            "n_params", "first_loss", "last_loss", "fp_init", "fp_trained",
            "batch_sha256", "tables_sha256", "train_cell_counts",
            "train_cells_ok", "train_clauses_sha256",
        )},
        router_fp_after=router_fp_after,
        authored_head=dict(
            n_params=n_head_params,
            n_nonzero=n_nonzero,
            fp_before=head_fp_before,
            fp_after=head_fp_after,
        ),
        untrained_head=dict(
            n_params=av.count_params(untrained_head),
            fp_before=untrained_fp_before,
            fp_after=untrained_fp_after,
        ),
        sha256=dict(
            test_bank=av.digest(test_bank),
            verbs=av.digest(verb_vecs),
            original_clauses=av.digest(orig_clauses),
            merged_clauses=av.digest(merged_clauses),
            starts=av.digest(starts),
            goals=av.digest(goals),
            variants=sha_variants,
        ),
        metrics=variant_metrics,
        hard_reference_metrics=hard_metrics,
        hard_vs_authored=hard_vs_authored,
        controls=ctrl_metrics,
        original_clauses=orig_clauses.tolist(),
        merged_clauses=merged_clauses.tolist(),
        starts=starts.tolist(),
        goals=goals.tolist(),
        variants=variant_data,
    )


def report(payload: dict) -> str:
    gates = payload["gates"]
    status = "PASS" if payload["passed"] else (
        "INCONCLUSIVE" if not gates["prerequisites_passed"] else "FAIL"
    )
    lines = [
        "# J254. Authored conjunction rule on frozen J249 recurrence",
        "",
        f"**Overall gate:** {status}",
        "",
        f"Development replay on J249 seed {payload['seed']} only (held-out layout `original` and `merged`, "
        "512 graphs each, all 12 goals each, `h = 4`). Uses one unchanged `tr.train_seed(284)` router "
        "(256 parameters) and a deterministic, no-argument authored message head "
        f"(`2 -> 16 tanh -> 1 sigmoid`, {payload['authored_head']['n_params']} slots, "
        f"{payload['authored_head']['n_nonzero']} nonzero) with no head fitting.",
        "",
        "> **Disclosure:** Supplied recurrence (`av.forward_features`), exact horizon `h`, max pooling, "
        "and threshold `0.5`. The authored head has 65 parameter slots with only 7 nonzero values. "
        "This tests representational feasibility on a reused development seed only: **no learning claim, "
        "no autonomous planning claim, and no fresh-seed evaluation.**",
        "",
        "## Authored Rule Results",
        "",
        "| Variant | Reach | Unreach | F0 | F1 | ExactSet | ReachValid | FalseAbst | Wrong | UnreachAcc | F0 Acc | F1 Acc | Untrained | h=1 | Pass |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for v in VARIANTS:
        m = payload["metrics"][v]
        d = m["denominators"]
        c_u = payload["controls"][v]["untrained"]["exact_set_acc"]
        c_h = payload["controls"][v]["h1_only"]["exact_set_acc"]
        vp = gates["by_variant"][v]["passed"]
        lines.append(
            f"| {v} | {d['reachable']} | {d['unreachable']} | {d['forced_0']} | {d['forced_1']} | "
            f"{m['exact_set_acc']:.2%} | {m['reachable_chosen_valid_rate']:.2%} | "
            f"{m['false_abstention_rate']:.2%} | {m['wrong_actions_rate']:.2%} | "
            f"{m['unreachable_accepted_rate']:.2%} | {m['forced_0_acc']:.2%} | "
            f"{m['forced_1_acc']:.2%} | {c_u:.2%} | {c_h:.2%} | {vp} |"
        )
    lines.extend([
        "",
        "## Hard Conjunction Reference & Disagreements",
        "",
        "| Variant | Hard ExactSet | Hard ReachValid | Hard UnreachAcc | Set Disagree | Choice Disagree | Max absolute q difference | Auth Ties | Hard Ties |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for v in VARIANTS:
        hm = payload["hard_reference_metrics"][v]
        cmp = payload["hard_vs_authored"][v]
        lines.append(
            f"| {v} | {hm['exact_set_acc']:.2%} | {hm['reachable_chosen_valid_rate']:.2%} | "
            f"{hm['unreachable_accepted_rate']:.2%} | {cmp['set_disagreements']} | "
            f"{cmp['choice_disagreements']} | {cmp['max_abs_q_diff']:.6f} | "
            f"{cmp['a_ties']} | {cmp['b_ties']} |"
        )
    lines.extend([
        "",
        f"**Saved J249 input match:** {payload['j249_input_check']['matched']}",
        f"**Split check:** {gates['prerequisites']['split']}",
        f"**Frozen router:** {gates['prerequisites']['frozen_router']}",
        f"**Frozen authored head:** {gates['prerequisites']['frozen_head']}",
        "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("notes/results"))
    parser.add_argument("--j249-path", type=Path, default=DEFAULT_J249_PATH)
    args = parser.parse_args()

    payload = run_experiment(j249_path=args.j249_path)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "authored-rule.json").write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False))
    (out / "authored-rule.md").write_text(report(payload))
    print(report(payload))


if __name__ == "__main__":
    main()

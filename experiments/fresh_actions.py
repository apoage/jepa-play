"""J256. Gate A transfer and training of written first-action rule on fresh worlds."""

import argparse
import base64
import hashlib
import json
from pathlib import Path

import jax
import numpy as np

from experiments import action_values as av
from experiments import authored_rule as ar
from experiments import converging_paths as cp
from experiments import goal_rollout as gr
from experiments import text_transitions as tt
from experiments import token_routing as routing
from experiments import two_relations as tr

SEEDS = (298, 299, 300)
HORIZON = av.TEST_HORIZON
VARIANTS = av.VARIANTS
ARMS = ("authored", "hard_ref", "plain_trained", "authored_trained")
CONTROLS = ("untrained", "h1_only")

CONFIG = dict(
    experiment="J256-fresh-actions",
    seeds=list(SEEDS),
    base_experiment="J249-action-values",
    authored_experiment="J254-authored-rule",
    router_parameters=tr.ROUTER_PARAMS,
    head_parameters=av.HEAD_PARAMS,
    head_hidden=av.HEAD_HIDDEN,
    head_nonzero_slots=ar.NONZERO_SLOTS,
    head_key_offset=av.HEAD_KEY_OFFSET,
    head_bank_rng_offset=av.HEAD_BANK_RNG_OFFSET,
    head_goal_rng_offset=av.HEAD_GOAL_RNG_OFFSET,
    head_batch_rng_offset=av.HEAD_BATCH_RNG_OFFSET,
    head_steps=av.HEAD_STEPS,
    head_batch_size=av.HEAD_BATCH_SIZE,
    head_lr=av.HEAD_LR,
    train_horizons=list(av.TRAIN_HORIZONS),
    test_horizon=HORIZON,
    test_graphs=tr.NUM_GRAPHS_TEST,
    nodes_per_graph=tr.NUM_NODES,
    clauses_per_graph=tr.NUM_CLAUSES,
    relations=tr.NUM_RELATIONS,
    threshold=av.THRESHOLD,
    tie_break="action_0",
    abstain_code=-1,
    layout="held_only",
    variants=list(VARIANTS),
    arms=list(ARMS),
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
)


def encode_f32_b64(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr, dtype=np.float32).tobytes()).decode("ascii")


def decode_f32_b64(text: str, shape: tuple) -> np.ndarray:
    return np.frombuffer(base64.b64decode(text), dtype=np.float32).reshape(shape).copy()


def _summarize_head_fit(fit: dict) -> dict:
    return {
        k: fit[k]
        for k in (
            "n_params",
            "first_loss",
            "last_loss",
            "fp_init",
            "fp_trained",
            "batch_sha256",
            "bank_sha256",
            "train_clauses_sha256",
            "train_goals_sha256",
            "train_labels_sha256",
            "train_label_counts",
        )
    }


def _shared_input_hashes_match(plain_fit: dict, auth_fit: dict) -> dict:
    keys = (
        "batch_sha256",
        "bank_sha256",
        "train_clauses_sha256",
        "train_goals_sha256",
        "train_labels_sha256",
    )
    checks = {k: plain_fit[k] == auth_fit[k] for k in keys}
    return dict(checks=checks, matched=all(checks.values()))


def evaluate_arm_gates(
    variant_metrics: dict,
    ctrl_metrics: dict,
    split: bool,
    frozen_router: bool,
    frozen_arm: bool,
    train_cells_ok: bool,
    valid_paired: bool,
    shared_train_inputs: bool,
) -> dict:
    prereq = dict(
        split=bool(split),
        frozen_router=bool(frozen_router),
        frozen_arm=bool(frozen_arm),
        train_cells_ok=bool(train_cells_ok),
        valid_paired_intervention=bool(valid_paired),
        shared_train_inputs=bool(shared_train_inputs),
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


def evaluate_seed(
    seed: int,
    router_fit: dict,
    authored_head: dict,
    authored_fp_before: str,
    plain_fit: dict,
    auth_fit: dict,
) -> dict:
    r_params = router_fit["params"]
    verb_vecs = router_fit["verb_vecs"]
    plain_params = plain_fit["params"]
    auth_trained_params = auth_fit["params"]
    untrained_head = av.init_head_params(seed)
    untrained_fp_before = av.params_fingerprint(untrained_head)

    shared_check = _shared_input_hashes_match(plain_fit, auth_fit)

    # Fresh held-out test bank and graphs.
    test_bank = tr.make_fresh_bank(seed)
    vocab = np.concatenate([test_bank, verb_vecs], axis=0).astype(np.float32)

    head_bank = plain_fit["head_bank"]
    head_row_hashes = {av.digest(row) for row in head_bank}
    test_row_hashes = {av.digest(row) for row in test_bank}
    split = (
        len({av.digest(row) for row in vocab}) == tt.NUM_ENTITIES + tr.NUM_VERBS
        and len(router_fit["train_row_hashes"]) == tt.TRAIN_STEPS * tt.NUM_ENTITIES
        and len(head_row_hashes) == tt.NUM_ENTITIES
        and len(test_row_hashes) == tt.NUM_ENTITIES
        and routing.check_no_dup_entity_vectors(router_fit["train_row_hashes"], [head_bank, test_bank])
        and head_row_hashes.isdisjoint(test_row_hashes)
    )

    test = tr.generate_test(seed)
    orig_clauses = test["held_clauses"]
    starts = test["starts"]
    goals = np.stack([gr.graph_nodes_from_clauses(c) for c in orig_clauses], axis=0)
    merged_clauses = cp.build_merged_clauses(orig_clauses, seed)
    valid_paired = cp.verify_paired_intervention(orig_clauses, merged_clauses)

    # 1. Commit ALL predictions before symbolic scoring.
    raw_q = {}
    raw_h1 = {}
    for v, clauses in (("original", orig_clauses), ("merged", merged_clauses)):
        q_untr = av.infer_all_goals(r_params, untrained_head, vocab, clauses, starts, goals, horizon=HORIZON)
        if not np.isfinite(q_untr).all():
            raise ValueError(f"Nonfinite q scores in seed {seed}/{v}/untrained")

        raw_q[v] = {
            "authored": av.infer_all_goals(r_params, authored_head, vocab, clauses, starts, goals, horizon=HORIZON),
            "hard_ref": ar.infer_all_goals_hard(r_params, vocab, clauses, starts, goals, horizon=HORIZON),
            "plain_trained": av.infer_all_goals(r_params, plain_params, vocab, clauses, starts, goals, horizon=HORIZON),
            "authored_trained": av.infer_all_goals(r_params, auth_trained_params, vocab, clauses, starts, goals, horizon=HORIZON),
            "untrained": q_untr,
        }
        raw_h1[v] = {
            "authored": av.infer_all_goals(r_params, authored_head, vocab, clauses, starts, goals, horizon=1),
            "hard_ref": ar.infer_all_goals_hard(r_params, vocab, clauses, starts, goals, horizon=1),
            "plain_trained": av.infer_all_goals(r_params, plain_params, vocab, clauses, starts, goals, horizon=1),
            "authored_trained": av.infer_all_goals(r_params, auth_trained_params, vocab, clauses, starts, goals, horizon=1),
        }
        for arm in ARMS:
            if not np.isfinite(raw_q[v][arm]).all():
                raise ValueError(f"Nonfinite q scores in seed {seed}/{v}/{arm}")
            if not np.isfinite(raw_h1[v][arm]).all():
                raise ValueError(f"Nonfinite q scores in seed {seed}/{v}/{arm}_h1")

    # 2. Score after all predictions via symbolic execution of 16 plans.
    metrics = {arm: {} for arm in ARMS}
    controls = {arm: {} for arm in ARMS}
    vs_hard = {arm: {} for arm in ARMS}
    paired_after_training = {}
    variant_data = {}
    sha_variants = {}

    for v, clauses in (("original", orig_clauses), ("merged", merged_clauses)):
        sym_end = gr.symbolic_endpoints(clauses, starts)
        q_untr = raw_q[v]["untrained"]
        _, c_untr = av.predict_from_q(q_untr, threshold=av.THRESHOLD)
        m_untr = av.compute_metrics(q_untr, goals, sym_end)

        v_arms = {}
        v_sha = dict(
            untrained_q_sha256=av.digest(q_untr),
            untrained_choices_sha256=av.digest(c_untr),
        )
        for arm in ARMS:
            q_a = raw_q[v][arm]
            q_h1 = raw_h1[v][arm]
            _, c_a = av.predict_from_q(q_a, threshold=av.THRESHOLD)
            _, c_h1 = av.predict_from_q(q_h1, threshold=av.THRESHOLD)

            metrics[arm][v] = av.compute_metrics(q_a, goals, sym_end)
            controls[arm][v] = dict(
                untrained=m_untr,
                h1_only=av.compute_metrics(q_h1, goals, sym_end),
            )
            vs_hard[arm][v] = ar.compare_predictions(q_a, raw_q[v]["hard_ref"], threshold=av.THRESHOLD)

            v_arms[arm] = dict(
                q_b64=encode_f32_b64(q_a),
                choices=c_a.tolist(),
                h1_q_b64=encode_f32_b64(q_h1),
                h1_choices=c_h1.tolist(),
            )
            v_sha[arm] = dict(
                q_sha256=av.digest(q_a),
                choices_sha256=av.digest(c_a),
                h1_q_sha256=av.digest(q_h1),
                h1_choices_sha256=av.digest(c_h1),
            )

        paired_after_training[v] = ar.compare_predictions(
            raw_q[v]["authored"], raw_q[v]["authored_trained"], threshold=av.THRESHOLD
        )
        variant_data[v] = dict(
            untrained_q_b64=encode_f32_b64(q_untr),
            untrained_choices=c_untr.tolist(),
            arms=v_arms,
        )
        sha_variants[v] = v_sha

    # 3. Freeze & gate checks per arm.
    router_fp_after = tt.params_fingerprint(r_params)
    authored_fp_after = av.params_fingerprint(authored_head)
    plain_fp_after = av.params_fingerprint(plain_params)
    auth_trained_fp_after = av.params_fingerprint(auth_trained_params)
    untrained_fp_after = av.params_fingerprint(untrained_head)

    frozen_router = router_fit["fp_trained"] == router_fp_after != router_fit["fp_init"]
    frozen_flags = dict(
        authored=authored_fp_before == authored_fp_after,
        hard_ref=True,
        plain_trained=plain_fit["fp_trained"] == plain_fp_after != plain_fit["fp_init"],
        authored_trained=auth_fit["fp_trained"] == auth_trained_fp_after != auth_fit["fp_init"],
    )

    gates = {
        arm: evaluate_arm_gates(
            metrics[arm],
            controls[arm],
            split=split,
            frozen_router=frozen_router,
            frozen_arm=frozen_flags[arm],
            train_cells_ok=router_fit["train_cells_ok"],
            valid_paired=valid_paired,
            shared_train_inputs=shared_check["matched"],
        )
        for arm in ARMS
    }

    return dict(
        seed=seed,
        gates=gates,
        passed={arm: gates[arm]["passed"] for arm in ARMS},
        shared_train_inputs=shared_check,
        router_training={
            k: router_fit[k]
            for k in (
                "n_params",
                "first_loss",
                "last_loss",
                "fp_init",
                "fp_trained",
                "batch_sha256",
                "tables_sha256",
                "train_cell_counts",
                "train_cells_ok",
                "train_clauses_sha256",
            )
        },
        router_fp_after=router_fp_after,
        authored_head=dict(
            n_params=av.count_params(authored_head),
            n_nonzero=ar.count_nonzero_params(authored_head),
            fp_before=authored_fp_before,
            fp_after=authored_fp_after,
        ),
        untrained_head=dict(
            n_params=av.count_params(untrained_head),
            fp_before=untrained_fp_before,
            fp_after=untrained_fp_after,
        ),
        plain_head_training=_summarize_head_fit(plain_fit),
        plain_head_fp_after=plain_fp_after,
        authored_head_training=_summarize_head_fit(auth_fit),
        authored_head_fp_after=auth_trained_fp_after,
        sha256=dict(
            test_bank=av.digest(test_bank),
            verbs=av.digest(verb_vecs),
            original_clauses=av.digest(orig_clauses),
            merged_clauses=av.digest(merged_clauses),
            starts=av.digest(starts),
            goals=av.digest(goals),
            variants=sha_variants,
        ),
        metrics=metrics,
        controls=controls,
        vs_hard=vs_hard,
        paired_after_training=paired_after_training,
        original_clauses=orig_clauses.tolist(),
        merged_clauses=merged_clauses.tolist(),
        starts=starts.tolist(),
        goals=goals.tolist(),
        variants=variant_data,
    )


def run_experiment() -> dict:
    # 1. Build, hash, and freeze authored head BEFORE any worlds or training.
    authored_head = ar.build_authored_head()
    n_head_params = av.count_params(authored_head)
    n_nonzero = ar.count_nonzero_params(authored_head)
    if n_head_params != av.HEAD_PARAMS:
        raise ValueError(f"Expected {av.HEAD_PARAMS} head params, got {n_head_params}")
    if n_nonzero != ar.NONZERO_SLOTS:
        raise ValueError(f"Expected {ar.NONZERO_SLOTS} nonzero head params, got {n_nonzero}")
    authored_fp_before = av.params_fingerprint(authored_head)

    # 2. Fit router and both heads for ALL seeds BEFORE generating any test graphs.
    router_fits = {}
    plain_fits = {}
    auth_fits = {}
    for seed in SEEDS:
        r_fit = tr.train_seed(seed)
        if r_fit["n_params"] != tr.ROUTER_PARAMS:
            raise ValueError(f"Unexpected router parameter count: {r_fit['n_params']}")
        router_fits[seed] = r_fit

        p_fit = av.train_head(seed, r_fit)
        if p_fit["n_params"] != av.HEAD_PARAMS:
            raise ValueError(f"Unexpected plain head parameter count: {p_fit['n_params']}")
        plain_fits[seed] = p_fit

        a_fit = av.train_head(seed, r_fit, initial_params=authored_head)
        if a_fit["n_params"] != av.HEAD_PARAMS:
            raise ValueError(f"Unexpected authored-trained head parameter count: {a_fit['n_params']}")
        auth_fits[seed] = a_fit

    # 3. Evaluate all seeds after all fits are frozen.
    results = [
        evaluate_seed(
            seed,
            router_fits[seed],
            authored_head,
            authored_fp_before,
            plain_fits[seed],
            auth_fits[seed],
        )
        for seed in SEEDS
    ]
    arm_passed = {arm: all(r["passed"][arm] for r in results) for arm in ARMS}
    return dict(
        experiment="J256-fresh-actions",
        config=CONFIG,
        config_sha256=hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest(),
        authored_head_fp_before=authored_fp_before,
        results=results,
        arm_passed=arm_passed,
        passed=arm_passed["authored"],
    )


def report(payload: dict) -> str:
    ap = payload["arm_passed"]
    primary = "PASS" if ap["authored"] else "FAIL"
    lines = [
        "# J256. Gate A transfer and training of written first-action rule on fresh worlds",
        "",
        f"**Primary verdict (authored transfer):** {primary}",
        f"**Arm verdicts:** authored={ap['authored']}, hard_ref={ap['hard_ref']}, "
        f"plain_trained={ap['plain_trained']}, authored_trained={ap['authored_trained']}",
        "",
        "Fresh paired seeds 298, 299, 300 (held-out `original` and `merged` graphs, 512 each, "
        "all 12 goals, `h = 4`). One unchanged `tr.train_seed(seed)` router per seed, frozen before "
        "fitting plain and authored-start `av.train_head` with shared inputs/batches. "
        "All fits frozen before any test generation.",
        "",
        "> **Disclosure:** `tr.train_seed` learns routing; scalar supervision is ordinary BCE, not JEPA. "
        "Exact depth, max pooling, action interface, and recurrence are supplied. No autonomous planning claim. "
        "Hard conjunction is simpler.",
        "",
        "## Per-Seed, Per-Variant Results",
        "",
        "| Seed | Variant | Arm | ExactSet | ReachValid | UnreachAcc | F0 Acc | F1 Acc | Untrained | h=1 | Pass |",
        "|---:|:---|:---|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in payload["results"]:
        for v in VARIANTS:
            for arm in ARMS:
                m = r["metrics"][arm][v]
                c_u = r["controls"][arm][v]["untrained"]["exact_set_acc"]
                c_h = r["controls"][arm][v]["h1_only"]["exact_set_acc"]
                vp = r["gates"][arm]["by_variant"][v]["passed"]
                lines.append(
                    f"| {r['seed']} | {v} | {arm} | {m['exact_set_acc']:.2%} | "
                    f"{m['reachable_chosen_valid_rate']:.2%} | {m['unreachable_accepted_rate']:.2%} | "
                    f"{m['forced_0_acc']:.2%} | {m['forced_1_acc']:.2%} | {c_u:.2%} | {c_h:.2%} | {vp} |"
                )
    lines.extend([
        "",
        "## Disagreements vs Hard Reference & Paired Training Changes",
        "",
        "| Seed | Variant | Arm vs Hard (Set/Choice) | Authored -> Authored-Trained (Set/Choice) | Shared Inputs |",
        "|---:|:---|:---|:---|:---:|",
    ])
    for r in payload["results"]:
        for v in VARIANTS:
            vh_a = r["vs_hard"]["authored"][v]
            vh_p = r["vs_hard"]["plain_trained"][v]
            vh_at = r["vs_hard"]["authored_trained"][v]
            pt = r["paired_after_training"][v]
            lines.append(
                f"| {r['seed']} | {v} | "
                f"auth={vh_a['set_disagreements']}/{vh_a['choice_disagreements']}, "
                f"plain={vh_p['set_disagreements']}/{vh_p['choice_disagreements']}, "
                f"auth_tr={vh_at['set_disagreements']}/{vh_at['choice_disagreements']} | "
                f"{pt['set_disagreements']}/{pt['choice_disagreements']} | "
                f"{r['shared_train_inputs']['matched']} |"
            )
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("notes/results"))
    args = parser.parse_args()

    payload = run_experiment()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "fresh-actions.json").write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False))
    (out / "fresh-actions.md").write_text(report(payload))
    print(report(payload))


if __name__ == "__main__":
    main()

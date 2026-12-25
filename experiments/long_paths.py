"""J47: fresh checkpoints and exhaustive longer direction patterns (L=5, 8).

Independently tests the frozen J46 stability-regularized message-passing recipe at 5 and 8 hops
with new message initializations and held-out J08 InfoNCE checkpoints (seeds 3, 4).
Reuses experiments/{chain_reader,chain_messages,stable_messages}.py unchanged.

Synthetic module test, not end-to-end JEPA. No claim of general reasoning, autonomous discovery
of logic, or JEPA superiority.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import chain_messages as j45
from experiments import chain_reader as j44
from experiments import stable_messages as j46
from jepa_play import core
from jepa_play.cards.ladder import OPPOSITE, WORDINGS_2, WORDINGS_3
from jepa_play.cards.shapes import OBJECTS

SEEDS = (3, 4)
ARM = j44.ARM
LENGTHS = (5, 8)
CLASSES = j44.CLASSES
CLASS_TO_ID = j44.CLASS_TO_ID

RNG_SEED_OFFSET = 14000

PASS_MIN_CLASS_ACC = 0.90
PASS_MIN_CONTROL_MARGIN = 0.20
STRONG_MIN_J45_MARGIN = 0.05

RESULT_JSON = ROOT / "notes" / "results" / "long-paths.json"
RESULT_MD = ROOT / "notes" / "results" / "long-paths.md"


def mask_to_truth(mask, length):
    """Truth class ID from bit mask only.

    Bit i from LSB == 0 implies node i left of i+1.
    All 0 -> left (0), all 1 -> right (1), mixed -> cannot tell (2).
    """
    full_mask = (1 << length) - 1
    if mask == 0:
        return CLASS_TO_ID["left"]
    if mask == full_mask:
        return CLASS_TO_ID["right"]
    return CLASS_TO_ID["cannot tell"]


def enumerate_masks_balanced(length):
    """Return list of bit masks in mask order: each uniform mask 2**L-2 times, each mixed once."""
    n_masks = 1 << length
    full_mask = n_masks - 1
    repeats = n_masks - 2
    masks = []
    for mask in range(n_masks):
        count = repeats if mask in (0, full_mask) else 1
        masks.extend([mask] * count)
    return masks


def generate_instances(seed, length):
    """Generate class-balanced exhaustive direction-pattern instances for (seed, length).

    Uses default_rng(seed + 14000 + length) in mask order.
    """
    rng = np.random.default_rng(seed + RNG_SEED_OFFSET + length)
    _, _, ask_where = WORDINGS_3[0]
    masks = enumerate_masks_balanced(length)
    instances = []
    for idx, mask in enumerate(masks):
        names = [str(x) for x in rng.permutation(OBJECTS)[: length + 1]]
        perm = rng.permutation(length)
        clauses = []
        gold_edges = []
        for i in perm:
            i = int(i)
            bit = (mask >> i) & 1
            if bit == 0:
                a, side, b = names[i], "left", names[i + 1]
                gold_edges.append((names[i], names[i + 1]))
            else:
                a, side, b = names[i], "right", names[i + 1]
                gold_edges.append((names[i + 1], names[i]))
            if rng.random() < 0.5:
                sa, sside, sb = a, side, b
            else:
                sa, sside, sb = b, OPPOSITE[side], a
            clauses.append(j44.format_clause(sa, sside, sb))
        question = ask_where.format(x=names[0], y=names[length])
        instances.append({
            "idx": idx,
            "mask": int(mask),
            "edges": int(length),
            "clauses": clauses,
            "question": question,
            "gold_edges": gold_edges,
            "truth": mask_to_truth(mask, length),
            "distinct_names": len(set(names)) == length + 1,
            "canonical_recipe": tuple(
                (names[i], "left" if ((mask >> i) & 1) == 0 else "right", names[i + 1])
                for i in range(length)
            ),
        })
    return instances


def check_instances_integrity(instances, length):
    """Verify distinct names, all masks present, and exact class-balanced counts."""
    n_masks = 1 << length
    expected_per_class = n_masks - 2
    masks_seen = {inst["mask"] for inst in instances}
    all_distinct = all(inst["distinct_names"] for inst in instances)
    class_counts = {cname: 0 for cname in CLASSES}
    for inst in instances:
        class_counts[CLASSES[inst["truth"]]] += 1
    counts_ok = all(class_counts[cname] == expected_per_class for cname in CLASSES)
    return {
        "distinct_names_ok": all_distinct,
        "all_masks_present": masks_seen == set(range(n_masks)),
        "distinct_masks": len(masks_seen),
        "expected_masks": n_masks,
        "class_counts": class_counts,
        "expected_per_class": expected_per_class,
        "balanced_counts_ok": counts_ok,
    }


def compute_metrics(records, edge_stats, leakage_passed):
    """Compute counts, accuracies, per-class metrics, paired comparisons, and gates."""
    methods = ("primary", "j45_primary", "two_step", "transposed", "bfs", "stable_gold")
    n = len(records)
    truth = np.array([r["truth"] for r in records], dtype=np.int32)
    summary = {"n": n, "methods": {}, "paired_primary_minus": {}, "edges": edge_stats}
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
    p_acc = float(p_ok.mean()) if n else 0.0
    for ctrl in ("j45_primary", "two_step", "transposed", "bfs", "stable_gold"):
        c_ok = correct_by_method[ctrl]
        c_acc = float(c_ok.mean()) if n else 0.0
        summary["paired_primary_minus"][ctrl] = {
            "net": int(p_ok.sum() - c_ok.sum()),
            "diff_acc": round(p_acc - c_acc, 6),
            "wins": int((p_ok & ~c_ok).sum()),
            "losses": int((~p_ok & c_ok).sum()),
        }
    gate_classes = {
        cname: summary["methods"]["primary"]["per_class"][cname]["acc"] >= PASS_MIN_CLASS_ACC
        for cname in CLASSES
    }
    gate_margins = {
        ctrl: summary["paired_primary_minus"][ctrl]["diff_acc"] >= PASS_MIN_CONTROL_MARGIN
        for ctrl in ("two_step", "transposed")
    }
    strong_over_j45 = summary["paired_primary_minus"]["j45_primary"]["diff_acc"] >= STRONG_MIN_J45_MARGIN
    summary["gate"] = {
        "classes_ge_90pct": gate_classes,
        "margins_ge_20pp": gate_margins,
        "leakage_passed": bool(leakage_passed),
        "passed": all(gate_classes.values()) and all(gate_margins.values()) and bool(leakage_passed),
        "strong_gain_over_j45_ge_5pp": bool(strong_over_j45),
    }
    return summary


def evaluate_seed(seed, data_root, checkpoint_root):
    import equinox as eqx
    import jax
    import jax.numpy as jnp

    t0 = time.perf_counter()

    # 1. Train both networks sequentially before any test inference.
    stable_params, stable_train = j46.train_stable_message_net(seed)
    j45_params, j45_train = j45.train_message_net(seed)
    n_params = j45.count_params(stable_params)
    j45_n_params = j45.count_params(j45_params)

    # 2. Load frozen J08 InfoNCE checkpoint and data (held-out seeds 3, 4).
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

    wording_info = j44.check_wording_in_training(cards)
    train_recipes = {c["recipe"] for c in cards if c["split"] == "train"}
    train_fact_lengths = {len(r[0]) for r in train_recipes if r and isinstance(r[0], tuple)}

    # 3. Generate instances for all lengths and collect unique atomic clauses for batch inference.
    instances_by_len = {}
    integrity_by_len = {}
    unique_clauses = []
    clause_to_id = {}
    for L in LENGTHS:
        insts = generate_instances(seed, L)
        instances_by_len[L] = insts
        integrity_by_len[str(L)] = check_instances_integrity(insts, L)
        for inst in insts:
            for cl in inst["clauses"]:
                if cl not in clause_to_id:
                    clause_to_id[cl] = len(unique_clauses)
                    unique_clauses.append(cl)

    atomic_question = WORDINGS_2[1][1].format(on="on the left")
    atomic_texts = [f"{cl}. {atomic_question}" for cl in unique_clauses]
    atomic_names = [j44.extract_surface_names(cl) for cl in unique_clauses]
    atomic_num, atomic_unk, atomic_trunc = j44.encode_and_check(atomic_texts, vocabulary)
    atomic_pred_vec = j44.run_frozen_core(frozen_params, config, atomic_num)
    pair_idx = np.array([[answer_index[a], answer_index[b]] for a, b in atomic_names], dtype=np.int32)
    pair_cand_vec = centered_vectors[pair_idx]
    clause_win = j44.rank_candidates_jax(atomic_pred_vec, pair_cand_vec)

    # Full-length match check against J08 train.
    full_length_in_train = sum(1 for L in LENGTHS if L in train_fact_lengths)

    # Check leakage before finalizing gates.
    all_integrity_ok = all(
        integrity_by_len[str(L)]["distinct_names_ok"]
        and integrity_by_len[str(L)]["all_masks_present"]
        and integrity_by_len[str(L)]["balanced_counts_ok"]
        for L in LENGTHS
    )
    leakage = {
        "W2_1_in_train": wording_info["W2_1_in_train"],
        "full_length_matches_in_train": full_length_in_train,
        "unknown_tokens_atomic": atomic_unk,
        "truncated_atomic": atomic_trunc,
        "unique_clauses_evaluated": len(unique_clauses),
        "integrity_by_length": integrity_by_len,
        "passed": (
            full_length_in_train == 0
            and atomic_unk == 0
            and atomic_trunc == 0
            and all_integrity_ok
        ),
    }

    by_length = {}
    compact_records = {}
    for L in LENGTHS:
        insts = instances_by_len[L]
        max_nodes = L + 1
        pred_edges_by_inst = []
        edge_correct = 0
        edge_total = 0
        edge_ties = 0
        A_pred_list = []
        A_gold_list = []
        x_list = []
        y_list = []
        for inst in insts:
            edges_pred = []
            for cl, g_edge in zip(inst["clauses"], inst["gold_edges"]):
                cid = clause_to_id[cl]
                a, b = atomic_names[cid]
                pw = int(clause_win[cid])
                edge_total += 1
                if pw == -1:
                    edge_ties += 1
                else:
                    directed = (a, b) if pw == 0 else (b, a)
                    edges_pred.append(directed)
                    if directed == g_edge:
                        edge_correct += 1
            pred_edges_by_inst.append(edges_pred)
            x_name, y_name = j44.parse_surface_question(inst["question"])
            A_p, xi, yi = j45.build_adjacency_matrix(edges_pred, x_name, y_name, max_nodes=max_nodes)
            A_g, xg, yg = j45.build_adjacency_matrix(inst["gold_edges"], x_name, y_name, max_nodes=max_nodes)
            A_pred_list.append(A_p)
            A_gold_list.append(A_g)
            x_list.append(xi)
            y_list.append(yi)

        A_arr = jnp.asarray(np.stack(A_pred_list, axis=0))
        AT_arr = jnp.swapaxes(A_arr, -1, -2)
        A_gold_arr = jnp.asarray(np.stack(A_gold_list, axis=0))
        x_arr = jnp.asarray(np.array(x_list, dtype=np.int32))
        y_arr = jnp.asarray(np.array(y_list, dtype=np.int32))
        L_arr = jnp.full((len(insts),), L, dtype=np.int32)
        two_arr = jnp.full((len(insts),), 2, dtype=np.int32)

        def make_runner(p):
            return jax.jit(
                lambda a, x, y, s: jax.vmap(lambda ai, xi, yi, si: j45.forward_one(p, ai, xi, yi, si))(
                    a, x, y, s
                )
            )

        run_stable = make_runner(stable_params)
        run_j45 = make_runner(j45_params)

        primary_preds = j45.predict_from_logits(run_stable(A_arr, x_arr, y_arr, L_arr))
        j45_preds = j45.predict_from_logits(run_j45(A_arr, x_arr, y_arr, L_arr))
        two_step_preds = j45.predict_from_logits(run_stable(A_arr, x_arr, y_arr, two_arr))
        transposed_preds = j45.predict_from_logits(run_stable(AT_arr, x_arr, y_arr, L_arr))
        # Post-prediction diagnostic only: stable net on gold edges to isolate composition errors.
        gold_preds = j45.predict_from_logits(run_stable(A_gold_arr, x_arr, y_arr, L_arr))

        records = []
        for i, inst in enumerate(insts):
            x_name, y_name = j44.parse_surface_question(inst["question"])
            bfs_pred = CLASS_TO_ID[j44.decide_from_edges(pred_edges_by_inst[i], x_name, y_name)]
            records.append({
                "idx": inst["idx"],
                "mask": inst["mask"],
                "truth": inst["truth"],
                "primary": int(primary_preds[i]),
                "j45_primary": int(j45_preds[i]),
                "two_step": int(two_step_preds[i]),
                "transposed": int(transposed_preds[i]),
                "bfs": bfs_pred,
                "stable_gold": int(gold_preds[i]),
            })

        edge_stats = {
            "correct": edge_correct,
            "total": edge_total,
            "acc": float(edge_correct / edge_total) if edge_total else 0.0,
            "ties": edge_ties,
        }
        by_length[str(L)] = compute_metrics(records, edge_stats, leakage["passed"])
        compact_records[str(L)] = records

    elapsed = time.perf_counter() - t0
    return {
        "seed": seed,
        "elapsed_seconds": round(elapsed, 3),
        "n_params": n_params,
        "j45_n_params": j45_n_params,
        "train_stable": stable_train,
        "train_j45": j45_train,
        "leakage": leakage,
        "by_length": by_length,
        "records": compact_records,
    }


def render_markdown(payload):
    lines = [
        "# J47: Long Paths (Fresh Checkpoints & Exhaustive L=5, 8 Direction Patterns)",
        "",
        "## Summary",
        "",
        f"- Primary gate (each seed & length: >=90% each class, >=20pp over 2-step & transposed, leakage pass): **{'PASS' if payload['overall_passed'] else 'FAIL'}**",
        f"- Strong claim (>=5pp overall over paired unregularized J45 each cell): **{'PASS' if payload['strong_gain_over_j45_all'] else 'FAIL'}**",
        f"- Arm: `{payload['config']['arm']}`, K=`4`, length=`72`, held-out seeds=`{payload['config']['seeds']}`, lengths=`{payload['config']['lengths']}`",
        f"- Networks: `j46.train_stable_message_net(seed)` and `j45.train_message_net(seed)` trained sequentially once per seed before test (`{payload['n_params']}` params each, 6 patterns only).",
        "- Balanced masks: each uniform mask repeated `2**L - 2` times (30 for L=5, 254 for L=8) and each mixed mask once (90 total for L=5, 762 for L=8). Distinct direction patterns are 32 (L=5) and 256 (L=8); repetitions are not independent logical examples.",
        "- Disclosure: fixed graph structure (paths of `L+1` nodes), supplied endpoints `(X, Y)` and horizon `L`, class weighting by repetition, supplied stability inductive bias (`R`), and candidate restriction `[a, b]` on frozen J08 atomic reads. No claim of general reasoning.",
        "",
        "## Training & Leakage Checks",
        "",
        "| Seed | Params | Stable ok | J45 ok | W2[1] trained | Full-len in train | Unk | Trunc | Unique clauses | Leakage |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in payload["config"]["seeds"]:
        sr = payload["seeds"][str(s)]
        lk = sr["leakage"]
        ts = sr["train_stable"]
        tj = sr["train_j45"]
        lines.append(
            f"| {s} | {sr['n_params']} | {ts['train_correct']}/{ts['train_total']} | {tj['train_correct']}/{tj['train_total']} "
            f"| {lk['W2_1_in_train']} | {lk['full_length_matches_in_train']} "
            f"| {lk['unknown_tokens_atomic']} | {lk['truncated_atomic']} | {lk['unique_clauses_evaluated']} | {lk['passed']} |"
        )

    lines.extend([
        "",
        "## Whole-Path Accuracy",
        "",
        "| Seed | L | Total | Distinct masks | Stable (Primary) | J45 (Unreg) | 2-step | Transposed | BFS | Stable (Gold) | P-J45 | Gate | Strong >=5pp |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for s in payload["config"]["seeds"]:
        sr = payload["seeds"][str(s)]
        for L in LENGTHS:
            m = sr["by_length"][str(L)]
            ms = m["methods"]
            dj = m["paired_primary_minus"]["j45_primary"]
            dm = sr["leakage"]["integrity_by_length"][str(L)]["distinct_masks"]
            gate = "PASS" if m["gate"]["passed"] else "FAIL"
            strong = "PASS" if m["gate"]["strong_gain_over_j45_ge_5pp"] else "FAIL"
            lines.append(
                f"| {s} | {L} | {m['n']} | {dm} "
                f"| {ms['primary']['correct']}/{m['n']} ({ms['primary']['acc']:.3f}) "
                f"| {ms['j45_primary']['correct']}/{m['n']} ({ms['j45_primary']['acc']:.3f}) "
                f"| {ms['two_step']['correct']}/{m['n']} ({ms['two_step']['acc']:.3f}) "
                f"| {ms['transposed']['correct']}/{m['n']} ({ms['transposed']['acc']:.3f}) "
                f"| {ms['bfs']['correct']}/{m['n']} ({ms['bfs']['acc']:.3f}) "
                f"| {ms['stable_gold']['correct']}/{m['n']} ({ms['stable_gold']['acc']:.3f}) "
                f"| {dj['net']:+d} ({dj['diff_acc']:+.3f}) | {gate} | {strong} |"
            )

    lines.extend([
        "",
        "## Per-Class Accuracy (Stable Primary) & Edge Accuracy",
        "",
        "| Seed | L | Left | Right | Cannot tell | Edge acc | Edge ties |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ])
    for s in payload["config"]["seeds"]:
        sr = payload["seeds"][str(s)]
        for L in LENGTHS:
            m = sr["by_length"][str(L)]
            pc = m["methods"]["primary"]["per_class"]
            es = m["edges"]
            lines.append(
                f"| {s} | {L} "
                f"| {pc['left']['correct']}/{pc['left']['total']} ({pc['left']['acc']:.3f}) "
                f"| {pc['right']['correct']}/{pc['right']['total']} ({pc['right']['acc']:.3f}) "
                f"| {pc['cannot tell']['correct']}/{pc['cannot tell']['total']} ({pc['cannot tell']['acc']:.3f}) "
                f"| {es['correct']}/{es['total']} ({es['acc']:.3f}) | {es['ties']} |"
            )

    lines.extend([
        "",
        "## Costs & Limitations",
        "",
        f"- Total elapsed seconds: `{payload['elapsed_seconds']}`",
        "- Identical clause strings are deduplicated before running the frozen J08 InfoNCE core.",
        "- Limitations: fixed path topology, supplied horizon `L` and endpoints `(X, Y)`, class-balanced repetition of uniform masks, supplied stability regularizer `R`, candidate-restricted atomic reads. No claim of general reasoning.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.long_paths --data-root .data --checkpoint-root .checkpoints",
        "OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_long_paths.py",
        "```",
        "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / ".data")
    parser.add_argument("--checkpoint-root", type=Path, default=ROOT / ".checkpoints")
    parser.add_argument("--out-json", type=Path, default=RESULT_JSON)
    parser.add_argument("--out-md", type=Path, default=RESULT_MD)
    args = parser.parse_args()

    t_all = time.perf_counter()
    seeds_out = {}
    overall_passed = True
    strong_all = True
    n_params = None
    for seed in SEEDS:
        sr = evaluate_seed(seed, args.data_root, args.checkpoint_root)
        seeds_out[str(seed)] = sr
        n_params = sr["n_params"]
        for L in LENGTHS:
            g = sr["by_length"][str(L)]["gate"]
            if not g["passed"]:
                overall_passed = False
            if not g["strong_gain_over_j45_ge_5pp"]:
                strong_all = False

    payload = {
        "experiment": "J47-long-paths",
        "config": {
            "arm": ARM,
            "seeds": list(SEEDS),
            "lengths": list(LENGTHS),
            "classes": list(CLASSES),
            "rng_seed_offset": RNG_SEED_OFFSET,
            "thresholds": {
                "min_class_acc": PASS_MIN_CLASS_ACC,
                "min_control_margin": PASS_MIN_CONTROL_MARGIN,
                "strong_min_j45_margin": STRONG_MIN_J45_MARGIN,
            },
        },
        "n_params": n_params,
        "elapsed_seconds": round(time.perf_counter() - t_all, 3),
        "overall_passed": overall_passed,
        "strong_gain_over_j45_all": strong_all,
        "seeds": seeds_out,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(render_markdown(payload), encoding="utf-8")
    print(
        f"J47 overall_passed={overall_passed} strong_gain_over_j45_all={strong_all} "
        f"elapsed={payload['elapsed_seconds']}s -> {args.out_json}"
    )


if __name__ == "__main__":
    main()

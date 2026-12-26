"""J230: Does J229 learn a transition for unfamiliar names?

Trains the exact J229 one-hop MLP attention-update model on familiar vocabulary
only, freezes its parameters, and evaluates the same frozen params and test
clauses/starts across three arms:
  1. familiar: original J229 vocabulary and entity table
  2. new: fresh independent 24x64 normal float32 row-normalized entity vectors
          from default_rng(seed * 1000 + 5), keeping original verb vectors
  3. permuted: familiar entity vectors permuted within each group of 12 via
               two successive permutations from default_rng(seed * 1000 + 6)
Plus an extra diagnostic on the new arm:
  4. new_discrete: four discrete nearest-ID feedback steps
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments import text_transitions as tt

ARMS = ("familiar", "permuted", "new", "new_discrete")


def count_params(params: dict[str, jnp.ndarray]) -> int:
    return int(sum(int(np.asarray(v).size) for v in params.values()))


def make_new_embeddings(seed: int, base_vocab: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Replace 24 entity vectors with fresh row-normalized vectors; keep 2 verbs."""
    rng = np.random.default_rng(seed * 1000 + 5)
    raw = rng.standard_normal((tt.NUM_ENTITIES, tt.EMB_DIM)).astype(np.float32)
    new_entities = tt.l2_normalize(raw, axis=-1).astype(np.float32)
    vocab = np.array(base_vocab, dtype=np.float32, copy=True)
    vocab[:tt.NUM_ENTITIES] = new_entities
    return vocab, vocab[:tt.NUM_ENTITIES]


def make_permuted_embeddings(seed: int, base_vocab: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Permute familiar entity vectors within each group of 12; keep 2 verbs."""
    rng = np.random.default_rng(seed * 1000 + 6)
    perm0 = rng.permutation(tt.HALF_ENTITIES)
    perm1 = rng.permutation(tt.HALF_ENTITIES) + tt.HALF_ENTITIES
    perm = np.concatenate([perm0, perm1]).astype(np.int32)
    vocab = np.array(base_vocab, dtype=np.float32, copy=True)
    vocab[:tt.NUM_ENTITIES] = base_vocab[perm]
    return vocab, vocab[:tt.NUM_ENTITIES], perm.tolist()


def embedding_overlap_stats(new_entities: np.ndarray, train_entities: np.ndarray) -> dict[str, Any]:
    """Compute overlap stats between new and familiar entity vectors."""
    ne = tt.l2_normalize(new_entities.astype(np.float32), axis=-1)
    te = tt.l2_normalize(train_entities.astype(np.float32), axis=-1)
    cross = ne @ te.T
    within = ne @ ne.T
    np.fill_diagonal(within, -np.inf)
    max_cross_cos = float(np.max(cross))
    max_cross_abs_cos = float(np.max(np.abs(cross)))
    max_within_cos = float(np.max(within))
    has_dup_within = bool(np.any(within >= 1.0 - 1e-6))
    has_dup_cross = bool(np.any(cross >= 1.0 - 1e-6))
    assert not has_dup_within, f"Duplicate vectors within new embeddings (max cos={max_within_cos})"
    assert not has_dup_cross, f"New embedding duplicates a familiar vector (max cos={max_cross_cos})"
    return {
        "max_cosine_vs_train": max_cross_cos,
        "max_abs_cosine_vs_train": max_cross_abs_cos,
        "max_cosine_within_new": max_within_cos,
        "no_duplicates": True,
    }


def rollout_discrete(
    params: dict[str, jnp.ndarray],
    clause_embs: jnp.ndarray,
    start_emb: jnp.ndarray,
    entity_table: jnp.ndarray,
    steps: int = tt.NUM_STEPS,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Four discrete nearest-ID feedback steps.

    Returns (pred_ids [B, steps], scores [B, steps, 24], states [B, steps, 64]).
    """
    keys, values = tt.encode_clauses(params, clause_embs)
    e_norm = tt.l2_normalize(entity_table, axis=-1)
    cur = tt.l2_normalize(start_emb, axis=-1)
    pred_ids_list = []
    scores_list = []
    states_list = []
    for _ in range(steps):
        cur = tt.step_fn(cur, keys, values)
        s_norm = tt.l2_normalize(cur, axis=-1)
        scores = s_norm @ e_norm.T  # [B, 24]
        ids = jnp.argmax(scores, axis=-1).astype(jnp.int32)  # smallest ID ties
        cur = e_norm[ids]
        pred_ids_list.append(ids)
        scores_list.append(scores)
        states_list.append(cur)
    return (
        jnp.stack(pred_ids_list, axis=1),
        jnp.stack(scores_list, axis=1),
        jnp.stack(states_list, axis=1),
    )


def score_states_full(states: jnp.ndarray, entity_table: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return (pred_ids [B, steps], scores [B, steps, 24]) with smallest ID ties."""
    s_norm = tt.l2_normalize(states, axis=-1)
    e_norm = tt.l2_normalize(entity_table, axis=-1)
    scores = s_norm @ e_norm.T
    ids = jnp.argmax(scores, axis=-1).astype(jnp.int32)
    return ids, scores


def delta_vs_familiar(metrics: dict[str, Any], familiar_metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "fwd_k1": metrics["fwd_k1"] - familiar_metrics["fwd_k1"],
        "fwd_k4": metrics["fwd_k4"] - familiar_metrics["fwd_k4"],
        "rev_k1": metrics["rev_k1"] - familiar_metrics["rev_k1"],
        "rev_k4": metrics["rev_k4"] - familiar_metrics["rev_k4"],
        "both_correct": metrics["both_correct"] - familiar_metrics["both_correct"],
    }


def check_unseen_gate(metrics: dict[str, Any], split_checks: dict[str, bool], freeze_ok: bool) -> dict[str, Any]:
    """Strict gate for the new continuous arm (both directions one-hop >= 95%)."""
    checks = {
        "split_ok": all(split_checks.values()),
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
    }
    return {"passed": all(checks.values()), "checks": checks}


def check_seed_all_gates(
    familiar_metrics: dict[str, Any],
    permuted_metrics: dict[str, Any],
    new_metrics: dict[str, Any],
    split_checks: dict[str, bool],
    freeze_ok: bool,
) -> dict[str, Any]:
    fam_gate = tt.check_seed_pass(familiar_metrics, split_checks, freeze_ok)
    perm_gate = tt.check_seed_pass(permuted_metrics, split_checks, freeze_ok)
    new_gate = check_unseen_gate(new_metrics, split_checks, freeze_ok)
    return {
        "passed": bool(fam_gate["passed"] and perm_gate["passed"] and new_gate["passed"]),
        "familiar": fam_gate,
        "permuted": perm_gate,
        "new": new_gate,
    }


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
        c_embs = vocab_j[c_j].reshape(c_j.shape[0], c_j.shape[1], 3 * tt.EMB_DIM)
        s_embs = tt.l2_normalize(entity_j[s_j], axis=-1)
        if discrete:
            pred_ids, scores, _ = rollout_discrete(params, c_embs, s_embs, entity_j, tt.NUM_STEPS)
        else:
            states = tt.rollout_continuous(params, c_embs, s_embs, tt.NUM_STEPS)
            pred_ids, scores = score_states_full(states, entity_j)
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


def run_seed(seed: int) -> dict[str, Any]:
    data = tt.generate_dataset(seed)
    fam_vocab, fam_entities = tt.make_embeddings(seed)
    vocab_j = jnp.asarray(fam_vocab, dtype=jnp.float32)
    entity_j = jnp.asarray(fam_entities, dtype=jnp.float32)

    train_clauses_j = jnp.asarray(data["train_clauses"], dtype=jnp.int32)
    train_starts_j = jnp.asarray(data["train_starts"], dtype=jnp.int32)
    train_targets_j = jnp.asarray(data["train_targets"], dtype=jnp.int32)

    def embed_clauses(clause_ids: jnp.ndarray) -> jnp.ndarray:
        return vocab_j[clause_ids].reshape(clause_ids.shape[0], clause_ids.shape[1], 3 * tt.EMB_DIM)

    params = tt.init_params(seed)
    n_params = count_params(params)
    fp_init = tt.params_fingerprint(params)
    optimizer = optax.adam(tt.LEARNING_RATE)
    opt_state = optimizer.init(params)

    @jax.jit
    def loss_fn(p: dict[str, jnp.ndarray], c_ids: jnp.ndarray, s_ids: jnp.ndarray, t_ids: jnp.ndarray):
        c_embs = embed_clauses(c_ids)
        s_embs = entity_j[s_ids]
        t_embs = tt.l2_normalize(entity_j[t_ids], axis=-1)
        keys, values = tt.encode_clauses(p, c_embs)
        pred = tt.step_fn(s_embs, keys, values)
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
    for step in range(tt.TRAIN_STEPS):
        idx = batch_rng.integers(0, tt.TRAIN_CYCLES, size=tt.BATCH_SIZE)
        params, opt_state, loss = train_step(
            params, opt_state, train_clauses_j[idx], train_starts_j[idx], train_targets_j[idx]
        )
        if step == 0:
            first_loss = float(loss)
        if step == tt.TRAIN_STEPS - 1:
            last_loss = float(loss)

    # Freeze fingerprint BEFORE constructing new/permuted names
    fp_trained = tt.params_fingerprint(params)

    new_vocab, new_entities = make_new_embeddings(seed, fam_vocab)
    perm_vocab, perm_entities, perm_indices = make_permuted_embeddings(seed, fam_vocab)
    overlap = embedding_overlap_stats(new_entities, fam_entities)

    test_clauses_fwd = data["test_clauses"]
    test_clauses_rev = tt.reverse_verbs(test_clauses_fwd)
    test_starts = data["test_starts"]
    fwd_targets = data["test_fwd_targets"]
    rev_targets = data["test_rev_targets"]

    arm_results: dict[str, dict[str, Any]] = {}
    arm_results["familiar"] = eval_arm(
        params, fam_vocab, fam_entities, test_clauses_fwd, test_clauses_rev, test_starts, fwd_targets, rev_targets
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

    fp_after_eval = tt.params_fingerprint(params)
    freeze_ok = (fp_trained == fp_after_eval) and (fp_init != fp_trained)

    # Symbolic ceiling audit (never used in learned inference)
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

    fam_m = arm_results["familiar"]["metrics"]
    gates = check_seed_all_gates(
        fam_m,
        arm_results["permuted"]["metrics"],
        arm_results["new"]["metrics"],
        data["checks"],
        freeze_ok,
    )

    arms_out: dict[str, Any] = {}
    for arm_name in ARMS:
        ar = arm_results[arm_name]
        arms_out[arm_name] = {
            "metrics": ar["metrics"],
            "delta_vs_familiar": delta_vs_familiar(ar["metrics"], fam_m),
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
        "train_group_counts": data["group_counts"],
        "unique_test_cycles": data["unique_test_cycles"],
        "permuted_indices": perm_indices,
        "new_overlap": overlap,
        "symbolic_ceiling_fwd": sym_fwd_ok / tt.TEST_CYCLES,
        "symbolic_ceiling_rev": sym_rev_ok / tt.TEST_CYCLES,
        "gate": gates,
        "test_clauses": test_clauses_fwd.tolist(),
        "test_starts": test_starts.tolist(),
        "fwd_targets": fwd_targets.tolist(),
        "rev_targets": rev_targets.tolist(),
        "arms": arms_out,
    }


def write_markdown(summary: dict[str, Any], path: Path) -> None:
    lines = [
        "# J230: Unseen Names (Entity Code Dependence of Four-Hop Text Transitions)",
        "",
        f"**Overall gate:** {'PASS' if summary['all_passed'] else 'FAIL'}",
        "",
        "## Config",
        "",
        f"- Seeds: `{summary['config']['seeds']}` (fitted count: `{summary['fitted_count']}`)",
        f"- Trainable parameters: `{summary['results'][0]['param_count']}`",
        f"- Entities: `{summary['config']['num_entities']}` (2 sets of 12), cycle length `{summary['config']['cycle_len']}`, dim `{summary['config']['emb_dim']}`",
        f"- Train: `{summary['config']['train_cycles']}` within-set cycles/seed; Test: `{summary['config']['test_cycles']}` alternating-set cycles/seed",
        f"- Training: Adam `{summary['config']['learning_rate']}`, `{summary['config']['train_steps']}` steps, batch `{summary['config']['batch_size']}`, one-hop `1 - cosine` loss",
        "- Arms: `familiar` (J229), `permuted` (within-group 12+12 perm from `seed*1000+6`), `new` (fresh row-normalized 24x64 from `seed*1000+5`), `new_discrete` (diagnostic: 4 discrete nearest-ID feedback steps on `new`).",
        "- Limits: fixed grammar, supplied clause segmentation and start entity, fixed 4-step horizon. Fresh random vectors test code-invariance, not natural language understanding.",
        "",
        "## Per-Seed Results",
        "",
        "| Seed | Arm | Fwd k1 | Fwd k2 | Fwd k3 | Fwd k4 | Rev k1 | Rev k4 | Both | Single-Upd Ctrl | Flip-Verbs Ctrl | ΔFwd k4 | ΔBoth | Gate |",
        "|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|",
    ]
    for r in summary["results"]:
        for arm_name in ARMS:
            a = r["arms"][arm_name]
            m = a["metrics"]
            d = a["delta_vs_familiar"]
            fa = m["fwd_acc_per_step"]
            if arm_name == "new_discrete":
                g_str = "diag"
            else:
                g_str = "PASS" if r["gate"][arm_name]["passed"] else "FAIL"
            lines.append(
                f"| {r['seed']} | {arm_name} | {fa[0]:.3f} | {fa[1]:.3f} | {fa[2]:.3f} | {fa[3]:.3f} | "
                f"{m['rev_k1']:.3f} | {m['rev_k4']:.3f} | {m['both_correct']:.3f} | "
                f"{m['control_single_update_same_target']:.3f} | {m['control_verbs_flipped_same_target']:.3f} | "
                f"{d['fwd_k4']:+.3f} | {d['both_correct']:+.3f} | {g_str} |"
            )
    lines.extend([
        "",
        "## Losses, Fingerprints & Overlap",
        "",
        "| Seed | Init Loss | Final Loss | fp_init | fp_trained | fp_after_eval | freeze_ok | max_cos_vs_train | max_abs_cos_vs_train | max_within_new | sym_ceil |",
        "|---:|---:|---:|:---|:---|:---|:---|---:|---:|---:|---:|",
    ])
    for r in summary["results"]:
        ov = r["new_overlap"]
        lines.append(
            f"| {r['seed']} | {r['first_loss']:.4f} | {r['final_loss']:.4f} | "
            f"`{r['fp_init']}` | `{r['fp_trained']}` | `{r['fp_after_eval']}` | `{r['freeze_ok']}` | "
            f"{ov['max_cosine_vs_train']:.4f} | {ov['max_abs_cosine_vs_train']:.4f} | "
            f"{ov['max_cosine_within_new']:.4f} | {r['symbolic_ceiling_fwd']:.3f}/{r['symbolic_ceiling_rev']:.3f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="J230 unseen names experiment")
    parser.add_argument("--output-dir", type=Path, default=Path("notes/results"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    results = [run_seed(seed) for seed in tt.SEEDS]
    all_passed = all(r["gate"]["passed"] for r in results)

    summary = {
        "experiment": "J230-unseen-names",
        "fitted_count": len(results),
        "all_passed": all_passed,
        "config": {
            "seeds": list(tt.SEEDS),
            "num_entities": tt.NUM_ENTITIES,
            "cycle_len": tt.CYCLE_LEN,
            "emb_dim": tt.EMB_DIM,
            "mlp_hidden": tt.MLP_HIDDEN,
            "attn_temp": tt.ATTN_TEMP,
            "num_steps": tt.NUM_STEPS,
            "train_cycles": tt.TRAIN_CYCLES,
            "test_cycles": tt.TEST_CYCLES,
            "train_steps": tt.TRAIN_STEPS,
            "batch_size": tt.BATCH_SIZE,
            "learning_rate": tt.LEARNING_RATE,
            "new_emb_rng_offset": 5,
            "perm_emb_rng_offset": 6,
            "arms": list(ARMS),
            "thresholds": {
                "one_hop_min": tt.ONE_HOP_MIN,
                "k4_min": tt.K4_MIN,
                "both_correct_min": tt.BOTH_CORRECT_MIN,
                "control_margin_min": tt.CONTROL_MARGIN_MIN,
            },
        },
        "results": results,
    }

    json_path = args.output_dir / "unseen-names.json"
    md_path = args.output_dir / "unseen-names.md"
    json_path.write_text(json.dumps(summary, separators=(",", ":")), encoding="utf-8")
    write_markdown(summary, md_path)

    print(f"J230 complete: fitted={len(results)} all_passed={all_passed}")
    for r in results:
        print(
            f"  seed={r['seed']} gate={'PASS' if r['gate']['passed'] else 'FAIL'} "
            f"params={r['param_count']} loss={r['first_loss']:.4f}->{r['final_loss']:.4f}"
        )
        for arm_name in ARMS:
            m = r["arms"][arm_name]["metrics"]
            print(
                f"    {arm_name:12s} fwd_k1={m['fwd_k1']:.3f} fwd_k4={m['fwd_k4']:.3f} "
                f"rev_k1={m['rev_k1']:.3f} rev_k4={m['rev_k4']:.3f} both={m['both_correct']:.3f}"
            )


if __name__ == "__main__":
    main()

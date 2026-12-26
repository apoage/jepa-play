"""J231: Does varying the entity vocabulary teach reusable one-step transitions?

Trains the exact J229/J230 one-hop MLP attention-update model with identical
architecture, initialization, data splits, verb vectors, minibatch indices, and
optimization schedule. The ONLY change is that at each training step, all 24
entity vectors are replaced with one new independent L2-normalized 24x64 table
from default_rng(seed * 1000 + 7), shared across the batch and used consistently
in clauses, start, and target. Verb vectors stay fixed throughout.

After training and freezing, evaluates on:
  1. original: J229/J230 familiar entity table (now unseen)
  2. permuted: J230 within-group permuted entity table (now unseen)
  3. new: J230 fresh entity table (seed * 1000 + 5)
  4. new_discrete: diagnostic 4-step discrete nearest-ID feedback on new
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments import text_transitions as tt
from experiments import unseen_names as un

ARMS = ("original", "permuted", "new", "new_discrete")
BINDING_RNG_OFFSET = 7
J230_BASELINE_PATH = Path("notes/results/unseen-names.json")
J230_GAIN_MIN = 0.40


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def hash_clause_rows(clauses: np.ndarray) -> set[str]:
    """Return SHA-256 hex digests for each [12, 3] clause row."""
    out: set[str] = set()
    for row in np.asarray(clauses, dtype=np.int32):
        out.add(hashlib.sha256(row.tobytes()).hexdigest())
    return out


def make_step_entity_table(rng: np.random.Generator) -> np.ndarray:
    """Draw one independent L2-normalized 24x64 float32 entity table."""
    raw = rng.standard_normal((tt.NUM_ENTITIES, tt.EMB_DIM)).astype(np.float32)
    return tt.l2_normalize(raw, axis=-1).astype(np.float32)


def assemble_vocab(entity_table: np.ndarray, verb_vecs: np.ndarray) -> np.ndarray:
    """Combine [24, 64] entities with fixed [2, 64] verbs into [26, 64]."""
    vocab = np.empty((tt.VOCAB_SIZE, tt.EMB_DIM), dtype=np.float32)
    vocab[: tt.NUM_ENTITIES] = entity_table
    vocab[tt.NUM_ENTITIES :] = verb_vecs
    return vocab


def check_train_eval_no_dup_rows(train_clauses: np.ndarray, test_clauses: np.ndarray) -> bool:
    return len(hash_clause_rows(train_clauses) & hash_clause_rows(test_clauses)) == 0


def delta_metrics(metrics: dict[str, Any], ref_metrics: dict[str, Any]) -> dict[str, float]:
    return {
        "fwd_k1": metrics["fwd_k1"] - ref_metrics["fwd_k1"],
        "fwd_k4": metrics["fwd_k4"] - ref_metrics["fwd_k4"],
        "rev_k1": metrics["rev_k1"] - ref_metrics["rev_k1"],
        "rev_k4": metrics["rev_k4"] - ref_metrics["rev_k4"],
        "both_correct": metrics["both_correct"] - ref_metrics["both_correct"],
    }


def check_new_gate(
    metrics: dict[str, Any],
    j230_new_fwd_k4: float,
    split_checks: dict[str, bool],
    freeze_ok: bool,
    no_dup_rows: bool,
) -> dict[str, Any]:
    """Strict gate for J231 new continuous arm."""
    checks = {
        "split_ok": all(split_checks.values()) and bool(no_dup_rows),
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
        "fwd_k4_beats_j230_new_40pp": (metrics["fwd_k4"] - j230_new_fwd_k4 >= J230_GAIN_MIN),
    }
    return {"passed": all(checks.values()), "checks": checks}


def check_seed_all_gates(
    original_metrics: dict[str, Any],
    permuted_metrics: dict[str, Any],
    new_metrics: dict[str, Any],
    j230_new_fwd_k4: float,
    split_checks: dict[str, bool],
    freeze_ok: bool,
    no_dup_rows: bool,
) -> dict[str, Any]:
    orig_gate = tt.check_seed_pass(original_metrics, split_checks, freeze_ok)
    perm_gate = tt.check_seed_pass(permuted_metrics, split_checks, freeze_ok)
    new_gate = check_new_gate(new_metrics, j230_new_fwd_k4, split_checks, freeze_ok, no_dup_rows)
    return {
        "passed": bool(orig_gate["passed"] and perm_gate["passed"] and new_gate["passed"]),
        "original": orig_gate,
        "permuted": perm_gate,
        "new": new_gate,
    }


def load_j230_baseline(path: Path = J230_BASELINE_PATH) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    by_seed = {int(r["seed"]): r for r in payload["results"]}
    return payload, by_seed


def verify_j230_match(
    seed: int,
    j230_config: dict[str, Any],
    j230_seed: dict[str, Any],
    fp_init: str,
    test_clauses: np.ndarray,
    test_starts: np.ndarray,
    fwd_targets: np.ndarray,
    rev_targets: np.ndarray,
) -> dict[str, bool]:
    return {
        "fp_init_match": j230_seed["fp_init"] == fp_init,
        "test_clauses_match": np.array_equal(
            np.asarray(j230_seed["test_clauses"], dtype=np.int32), test_clauses
        ),
        "test_starts_match": np.array_equal(
            np.asarray(j230_seed["test_starts"], dtype=np.int32), test_starts
        ),
        "fwd_targets_match": np.array_equal(
            np.asarray(j230_seed["fwd_targets"], dtype=np.int32), fwd_targets
        ),
        "rev_targets_match": np.array_equal(
            np.asarray(j230_seed["rev_targets"], dtype=np.int32), rev_targets
        ),
        "config_match": (
            j230_config["num_entities"] == tt.NUM_ENTITIES
            and j230_config["cycle_len"] == tt.CYCLE_LEN
            and j230_config["emb_dim"] == tt.EMB_DIM
            and j230_config["mlp_hidden"] == tt.MLP_HIDDEN
            and j230_config["attn_temp"] == tt.ATTN_TEMP
            and j230_config["num_steps"] == tt.NUM_STEPS
            and j230_config["train_cycles"] == tt.TRAIN_CYCLES
            and j230_config["test_cycles"] == tt.TEST_CYCLES
            and j230_config["train_steps"] == tt.TRAIN_STEPS
            and j230_config["batch_size"] == tt.BATCH_SIZE
            and j230_config["learning_rate"] == tt.LEARNING_RATE
        ),
    }


def train_seed(seed: int) -> dict[str, Any]:
    data = tt.generate_dataset(seed)
    no_dup_rows = check_train_eval_no_dup_rows(data["train_clauses"], data["test_clauses"])
    assert no_dup_rows, f"Duplicate clause row found between train and eval for seed {seed}"

    # Extract fixed verb vectors only; original entity vectors are NOT passed into training.
    base_vocab, _ = tt.make_embeddings(seed)
    verb_vecs = np.array(base_vocab[tt.NUM_ENTITIES :], dtype=np.float32, copy=True)
    verb_vecs_j = jnp.asarray(verb_vecs, dtype=jnp.float32)

    train_clauses_j = jnp.asarray(data["train_clauses"], dtype=jnp.int32)
    train_starts_j = jnp.asarray(data["train_starts"], dtype=jnp.int32)
    train_targets_j = jnp.asarray(data["train_targets"], dtype=jnp.int32)

    params = tt.init_params(seed)
    n_params = un.count_params(params)
    fp_init = tt.params_fingerprint(params)
    optimizer = optax.adam(tt.LEARNING_RATE)
    opt_state = optimizer.init(params)

    @jax.jit
    def loss_fn(
        p: dict[str, jnp.ndarray],
        entity_j: jnp.ndarray,
        c_ids: jnp.ndarray,
        s_ids: jnp.ndarray,
        t_ids: jnp.ndarray,
    ):
        vocab_j = jnp.concatenate([entity_j, verb_vecs_j], axis=0)
        c_embs = vocab_j[c_ids].reshape(c_ids.shape[0], c_ids.shape[1], 3 * tt.EMB_DIM)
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
        entity_j: jnp.ndarray,
        c_ids: jnp.ndarray,
        s_ids: jnp.ndarray,
        t_ids: jnp.ndarray,
    ):
        loss, grads = jax.value_and_grad(loss_fn)(p, entity_j, c_ids, s_ids, t_ids)
        updates, new_o_state = optimizer.update(grads, o_state, p)
        new_p = optax.apply_updates(p, updates)
        return new_p, new_o_state, loss

    batch_rng = np.random.default_rng(seed * 1000 + 4)
    binding_rng = np.random.default_rng(seed * 1000 + BINDING_RNG_OFFSET)
    batch_hasher = hashlib.sha256()
    tables_hasher = hashlib.sha256()

    first_loss = None
    last_loss = None
    for step in range(tt.TRAIN_STEPS):
        idx = batch_rng.integers(0, tt.TRAIN_CYCLES, size=tt.BATCH_SIZE)
        batch_hasher.update(np.asarray(idx, dtype=np.int64).tobytes())

        step_entities = make_step_entity_table(binding_rng)
        tables_hasher.update(step_entities.tobytes())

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

    # Freeze fingerprint BEFORE constructing evaluation arms
    fp_trained = tt.params_fingerprint(params)

    return dict(params=params, data=data, no_dup_rows=no_dup_rows, n_params=n_params,
                fp_init=fp_init, fp_trained=fp_trained, first_loss=first_loss,
                last_loss=last_loss, batch_hasher=batch_hasher, tables_hasher=tables_hasher)


def evaluate_seed(seed, j230_config, j230_seed, *, params, data, no_dup_rows, n_params,
                  fp_init, fp_trained, first_loss, last_loss, batch_hasher, tables_hasher):
    # Construct evaluation arms (original is J230's familiar, now unseen)
    orig_vocab, orig_entities = tt.make_embeddings(seed)
    perm_vocab, perm_entities, perm_indices = un.make_permuted_embeddings(seed, orig_vocab)
    new_vocab, new_entities = un.make_new_embeddings(seed, orig_vocab)
    overlap = un.embedding_overlap_stats(new_entities, orig_entities)

    test_clauses_fwd = data["test_clauses"]
    test_clauses_rev = tt.reverse_verbs(test_clauses_fwd)
    test_starts = data["test_starts"]
    fwd_targets = data["test_fwd_targets"]
    rev_targets = data["test_rev_targets"]

    j230_match = verify_j230_match(
        seed, j230_config, j230_seed, fp_init, test_clauses_fwd, test_starts, fwd_targets, rev_targets
    )
    assert all(j230_match.values()), f"J230 baseline mismatch for seed {seed}: {j230_match}"

    arm_results: dict[str, dict[str, Any]] = {}
    arm_results["original"] = un.eval_arm(
        params, orig_vocab, orig_entities, test_clauses_fwd, test_clauses_rev, test_starts, fwd_targets, rev_targets
    )
    arm_results["permuted"] = un.eval_arm(
        params, perm_vocab, perm_entities, test_clauses_fwd, test_clauses_rev, test_starts, fwd_targets, rev_targets
    )
    arm_results["new"] = un.eval_arm(
        params, new_vocab, new_entities, test_clauses_fwd, test_clauses_rev, test_starts, fwd_targets, rev_targets
    )
    arm_results["new_discrete"] = un.eval_arm(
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

    orig_m = arm_results["original"]["metrics"]
    j230_new_m = j230_seed["arms"]["new"]["metrics"]
    gates = check_seed_all_gates(
        orig_m,
        arm_results["permuted"]["metrics"],
        arm_results["new"]["metrics"],
        float(j230_new_m["fwd_k4"]),
        data["checks"],
        freeze_ok,
        no_dup_rows,
    )

    arms_out: dict[str, Any] = {}
    for arm_name in ARMS:
        ar = arm_results[arm_name]
        arms_out[arm_name] = {
            "metrics": ar["metrics"],
            "delta_vs_original": delta_metrics(ar["metrics"], orig_m),
            "delta_vs_j230_new": delta_metrics(ar["metrics"], j230_new_m),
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
        "no_train_eval_dup_rows": no_dup_rows,
        "j230_match": j230_match,
        "j230_new_metrics": j230_new_m,
        "hashes": {
            "batch_indices_sha256": batch_hasher.hexdigest()[:16],
            "tables_sha256": tables_hasher.hexdigest()[:16],
        },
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
        "# J231: Random Bindings (Varying Entity Vocabulary During Training)",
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
        f"- Only change vs J230: each training step replaces all 24 entity vectors with one fresh L2-normalized `24x64` table from `default_rng(seed*1000+{BINDING_RNG_OFFSET})`, shared across the batch and consistent across clauses, start, and target. Verbs stay fixed.",
        "- Arms: `original` (J230 `familiar`, now unseen), `permuted` (within-group 12+12 perm), `new` (fresh from `seed*1000+5`), `new_discrete` (diagnostic: 4 discrete nearest-ID feedback steps on `new`).",
        "- Disclosure: retrospective on reused splits and grammar, fixed verbs, supplied clause segmentation and start entity, fixed 4-step horizon.",
        "",
        "## Per-Seed Results",
        "",
        "| Seed | Arm | Fwd k1 | Fwd k2 | Fwd k3 | Fwd k4 | Rev k1 | Rev k4 | Both | Single-Upd Ctrl | Flip-Verbs Ctrl | ΔFwd k4 vs J230 new | Gate |",
        "|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|",
    ]
    for r in summary["results"]:
        for arm_name in ARMS:
            a = r["arms"][arm_name]
            m = a["metrics"]
            d = a["delta_vs_j230_new"]
            fa = m["fwd_acc_per_step"]
            if arm_name == "new_discrete":
                g_str = "diag"
            else:
                g_str = "PASS" if r["gate"][arm_name]["passed"] else "FAIL"
            lines.append(
                f"| {r['seed']} | {arm_name} | {fa[0]:.3f} | {fa[1]:.3f} | {fa[2]:.3f} | {fa[3]:.3f} | "
                f"{m['rev_k1']:.3f} | {m['rev_k4']:.3f} | {m['both_correct']:.3f} | "
                f"{m['control_single_update_same_target']:.3f} | {m['control_verbs_flipped_same_target']:.3f} | "
                f"{d['fwd_k4']:+.3f} | {g_str} |"
            )
    lines.extend([
        "",
        "## Losses, Fingerprints & Hashes",
        "",
        "| Seed | Init Loss | Final Loss | fp_init | fp_trained | fp_after_eval | freeze_ok | batch_sha256 | tables_sha256 | no_dup_rows |",
        "|---:|---:|---:|:---|:---|:---|:---|:---|:---|:---|",
    ])
    for r in summary["results"]:
        h = r["hashes"]
        lines.append(
            f"| {r['seed']} | {r['first_loss']:.4f} | {r['final_loss']:.4f} | "
            f"`{r['fp_init']}` | `{r['fp_trained']}` | `{r['fp_after_eval']}` | `{r['freeze_ok']}` | "
            f"`{h['batch_indices_sha256']}` | `{h['tables_sha256']}` | `{r['no_train_eval_dup_rows']}` |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="J231 random bindings experiment")
    parser.add_argument("--output-dir", type=Path, default=Path("notes/results"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    frozen = {seed: train_seed(seed) for seed in tt.SEEDS}
    j230_payload, j230_by_seed = load_j230_baseline()
    j230_config = j230_payload["config"]

    results = [evaluate_seed(seed, j230_config, j230_by_seed[seed], **frozen[seed]) for seed in tt.SEEDS]
    all_passed = all(r["gate"]["passed"] for r in results)

    summary = {
        "experiment": "J231-random-bindings",
        "fitted_count": len(results),
        "all_passed": all_passed,
        "code_hash": sha256_file(Path(__file__)),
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
            "binding_rng_offset": BINDING_RNG_OFFSET,
            "new_emb_rng_offset": 5,
            "perm_emb_rng_offset": 6,
            "arms": list(ARMS),
            "thresholds": {
                "one_hop_min": tt.ONE_HOP_MIN,
                "k4_min": tt.K4_MIN,
                "both_correct_min": tt.BOTH_CORRECT_MIN,
                "control_margin_min": tt.CONTROL_MARGIN_MIN,
                "j230_gain_min": J230_GAIN_MIN,
            },
        },
        "results": results,
    }

    json_path = args.output_dir / "random-bindings.json"
    md_path = args.output_dir / "random-bindings.md"
    json_path.write_text(json.dumps(summary, separators=(",", ":")), encoding="utf-8")
    write_markdown(summary, md_path)

    print(f"J231 complete: fitted={len(results)} all_passed={all_passed}")
    for r in results:
        print(
            f"  seed={r['seed']} gate={'PASS' if r['gate']['passed'] else 'FAIL'} "
            f"params={r['param_count']} loss={r['first_loss']:.4f}->{r['final_loss']:.4f}"
        )
        for arm_name in ARMS:
            m = r["arms"][arm_name]["metrics"]
            d = r["arms"][arm_name]["delta_vs_j230_new"]
            print(
                f"    {arm_name:12s} fwd_k1={m['fwd_k1']:.3f} fwd_k4={m['fwd_k4']:.3f} "
                f"rev_k1={m['rev_k1']:.3f} rev_k4={m['rev_k4']:.3f} both={m['both_correct']:.3f} "
                f"d_j230_fwd4={d['fwd_k4']:+.3f}"
            )


if __name__ == "__main__":
    main()

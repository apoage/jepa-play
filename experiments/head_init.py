"""J250. Isolate the source of J249 collapse via 3x3 world x head-init cross."""

import argparse
import base64
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments import action_values as av
from experiments import text_transitions as tt
from experiments import two_relations as tr

WORLD_SEEDS = av.SEEDS
INIT_SEEDS = av.SEEDS
HORIZONS = av.TRAIN_HORIZONS
G_PROBE_POINTS = ((0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0))

LEARNED_EXACT_MIN = 0.95
LEARNED_REACH_VALID_MIN = 0.95
COLLAPSED_EMPTY_MIN = 0.99
COLLAPSED_POS_RECALL_MAX = 0.01

CONFIG = dict(
    experiment="J250-head-init",
    base_experiment="J249-action-values",
    world_seeds=list(WORLD_SEEDS),
    init_seeds=list(INIT_SEEDS),
    horizons=list(HORIZONS),
    train_graphs=tr.NUM_GRAPHS_TRAIN,
    router_parameters=tr.ROUTER_PARAMS,
    head_parameters=av.HEAD_PARAMS,
    head_key_offset=av.HEAD_KEY_OFFSET,
    head_steps=av.HEAD_STEPS,
    head_batch_size=av.HEAD_BATCH_SIZE,
    head_lr=av.HEAD_LR,
    threshold=av.THRESHOLD,
    tie_break="action_0",
    abstain_code=-1,
    g_probe_points=[list(pt) for pt in G_PROBE_POINTS],
    learned_exact_set_min=LEARNED_EXACT_MIN,
    learned_reachable_valid_min=LEARNED_REACH_VALID_MIN,
    collapsed_empty_rate_min=COLLAPSED_EMPTY_MIN,
    collapsed_pos_bit_recall_max=COLLAPSED_POS_RECALL_MAX,
    external_memory=False,
    teacher=False,
    test_generation=False,
)


def encode_f32_b64(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr, dtype=np.float32).tobytes()).decode("ascii")


def decode_f32_b64(s: str, shape: tuple) -> np.ndarray:
    raw = base64.b64decode(s.encode("ascii"))
    return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()


def probe_g(params: dict) -> dict:
    cos_vals = jnp.array([pt[0] for pt in G_PROBE_POINTS], dtype=jnp.float32)
    probs = jnp.array([pt[1] for pt in G_PROBE_POINTS], dtype=jnp.float32)
    vals = np.asarray(jax.device_get(av.message_g(params, cos_vals, probs)), dtype=np.float32)
    return {
        f"g({int(c)},{int(p)})": float(v)
        for (c, p), v in zip(G_PROBE_POINTS, vals)
    }


def score_horizon(q: np.ndarray, true_set: np.ndarray) -> dict:
    """Score q [N, 2] against true_set [N, 2] bool for a single horizon."""
    n_total = int(q.shape[0])
    pred_set, choice = av.predict_from_q(q, threshold=av.THRESHOLD)
    empty = choice == -1
    accepted = ~empty

    reachable = np.any(true_set, axis=-1)
    unreachable = ~reachable
    chosen_valid = np.where(
        choice == 0,
        true_set[:, 0],
        np.where(choice == 1, true_set[:, 1], False),
    )

    n_reach = int(np.sum(reachable))
    n_unreach = int(np.sum(unreachable))
    n_pos_bits = int(np.sum(true_set))
    n_pos_tp = int(np.sum(pred_set & true_set))
    n_exact = int(np.sum(np.all(pred_set == true_set, axis=-1)))
    n_reach_valid = int(np.sum(reachable & accepted & chosen_valid))
    n_unreach_spec = int(np.sum(unreachable & empty))
    n_empty = int(np.sum(empty))

    return dict(
        denominators=dict(
            total_queries=n_total,
            reachable=n_reach,
            unreachable=n_unreach,
            positive_bits=n_pos_bits,
        ),
        exact_set_correct=n_exact,
        exact_set_acc=float(n_exact / n_total) if n_total > 0 else 0.0,
        reachable_chosen_valid=n_reach_valid,
        reachable_chosen_valid_rate=float(n_reach_valid / n_reach) if n_reach > 0 else 0.0,
        positive_bit_tp=n_pos_tp,
        positive_bit_recall=float(n_pos_tp / n_pos_bits) if n_pos_bits > 0 else 0.0,
        unreachable_specific=n_unreach_spec,
        unreachable_specificity=float(n_unreach_spec / n_unreach) if n_unreach > 0 else 0.0,
        empty_count=n_empty,
        empty_rate=float(n_empty / n_total) if n_total > 0 else 0.0,
    )


def score_all_horizons(q_all: np.ndarray, labels: np.ndarray) -> dict:
    """Score q_all [N, 3, 2] against labels [N, 3, 2] bool/float."""
    true_all = np.asarray(labels, dtype=bool)
    by_h = {}
    pooled_total = 0
    pooled_empty = 0
    pooled_pos_bits = 0
    pooled_pos_tp = 0
    for idx, h in enumerate(HORIZONS):
        m = score_horizon(q_all[:, idx, :], true_all[:, idx, :])
        by_h[f"h{h}"] = m
        pooled_total += m["denominators"]["total_queries"]
        pooled_empty += m["empty_count"]
        pooled_pos_bits += m["denominators"]["positive_bits"]
        pooled_pos_tp += m["positive_bit_tp"]
    pooled = dict(
        total_queries=pooled_total,
        empty_count=pooled_empty,
        empty_rate=float(pooled_empty / pooled_total) if pooled_total > 0 else 0.0,
        positive_bits=pooled_pos_bits,
        positive_bit_tp=pooled_pos_tp,
        positive_bit_recall=float(pooled_pos_tp / pooled_pos_bits) if pooled_pos_bits > 0 else 0.0,
    )
    return dict(by_horizon=by_h, pooled=pooled)


def classify_run(metrics: dict) -> str:
    by_h = metrics["by_horizon"]
    pooled = metrics["pooled"]
    is_learned = all(
        by_h[f"h{h}"]["exact_set_acc"] >= LEARNED_EXACT_MIN
        and by_h[f"h{h}"]["reachable_chosen_valid_rate"] >= LEARNED_REACH_VALID_MIN
        for h in HORIZONS
    )
    if is_learned:
        return "learned"
    is_collapsed = (
        pooled["empty_rate"] >= COLLAPSED_EMPTY_MIN
        and pooled["positive_bit_recall"] <= COLLAPSED_POS_RECALL_MAX
    )
    if is_collapsed:
        return "collapsed"
    return "mixed"


def evaluate_gates(runs: list[dict]) -> dict:
    by_pair = {(r["world_seed"], r["init_seed"]): r for r in runs}
    diag = {
        "284_284_collapsed": by_pair[(284, 284)]["classification"] == "collapsed",
        "285_285_collapsed": by_pair[(285, 285)]["classification"] == "collapsed",
        "286_286_learned": by_pair[(286, 286)]["classification"] == "learned",
    }
    diagonal_ok = all(diag.values())

    world_checks = {}
    for w in WORLD_SEEDS:
        world_checks[str(w)] = {
            "init_284_collapsed": by_pair[(w, 284)]["classification"] == "collapsed",
            "init_285_collapsed": by_pair[(w, 285)]["classification"] == "collapsed",
            "init_286_learned": by_pair[(w, 286)]["classification"] == "learned",
        }
    all_worlds_ok = all(all(v.values()) for v in world_checks.values())

    if not diagonal_ok:
        status = "INCONCLUSIVE"
    elif all_worlds_ok:
        status = "PASS"
    else:
        status = "FAIL"

    return dict(
        diagonal_controls=diag,
        diagonal_ok=diagonal_ok,
        world_checks=world_checks,
        all_worlds_ok=all_worlds_ok,
        status=status,
        passed=(status == "PASS"),
    )


def infer_train_goals(
    router_params: dict,
    head_params: dict,
    vocab: np.ndarray,
    clauses: np.ndarray,
    starts: np.ndarray,
    goals: np.ndarray,
) -> np.ndarray:
    """Predict q [N, 3, 2] on the original sampled train goals at exact horizons 1, 2, 3."""
    k_norm, v_norm, rel_probs, cos_vk = av.encode_graph_features(router_params, vocab, clauses)
    entities = tt.l2_normalize(jnp.asarray(vocab[: tt.NUM_ENTITIES], dtype=jnp.float32), axis=-1)
    s_embs = entities[jnp.asarray(starts, dtype=jnp.int32)]
    g_embs = entities[jnp.asarray(goals, dtype=jnp.int32)]
    cos_sk = jnp.einsum("nd,ncd->nc", s_embs, k_norm)
    cos_vg = jnp.einsum("ncd,nd->nc", v_norm, g_embs)
    qs = [
        np.asarray(
            jax.device_get(av.forward_features(head_params, cos_vk, cos_sk, cos_vg, rel_probs, h)),
            dtype=np.float32,
        )
        for h in HORIZONS
    ]
    return np.stack(qs, axis=1)


def report(payload: dict) -> str:
    status = payload["gates"]["status"]
    lines = [
        "# J250. Isolate source of J249 collapse (3x3 world x head-init cross)",
        "",
        f"**Overall gate:** {status}",
        "",
        "Training diagnosis only (4096 original training graphs per world, original sampled train "
        "goals, exact horizons `h in {1, 2, 3}`). One J243 router fit and frozen per world; all 9 "
        "head fits frozen before diagnostic scoring. No test generation, teacher, or store.",
        "",
        "| World | Init | Class | h1 Exact | h1 RV | h2 Exact | h2 RV | h3 Exact | h3 RV | Pool Empty | Pool PosRec | Last Loss |",
        "|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in payload["runs"]:
        bh = r["metrics"]["by_horizon"]
        pl = r["metrics"]["pooled"]
        lines.append(
            f"| {r['world_seed']} | {r['init_seed']} | {r['classification']} | "
            f"{bh['h1']['exact_set_acc']:.2%} | {bh['h1']['reachable_chosen_valid_rate']:.2%} | "
            f"{bh['h2']['exact_set_acc']:.2%} | {bh['h2']['reachable_chosen_valid_rate']:.2%} | "
            f"{bh['h3']['exact_set_acc']:.2%} | {bh['h3']['reachable_chosen_valid_rate']:.2%} | "
            f"{pl['empty_rate']:.2%} | {pl['positive_bit_recall']:.2%} | {r['last_loss']:.5f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("notes/results"))
    out = parser.parse_args().output_dir

    router_fits = {}
    head_fits = {}
    world_info = {}

    for w in WORLD_SEEDS:
        r_fit = tr.train_seed(w)
        if r_fit["n_params"] != CONFIG["router_parameters"]:
            raise ValueError(f"Unexpected router parameter count for world {w}: {r_fit['n_params']}")
        router_fits[w] = r_fit

        train = tr.generate_train(w)
        clauses = train["clauses"]
        starts = train["starts"]
        goals = av.sample_train_goals(clauses, w)
        labels = np.stack(
            [av.symbolic_feasibility_for_horizon(clauses, starts, goals, h) for h in HORIZONS],
            axis=1,
        ).astype(bool)
        head_bank = av.make_head_bank(w)
        vocab = np.concatenate([head_bank, r_fit["verb_vecs"]], axis=0).astype(np.float32)

        world_info[w] = dict(
            clauses=clauses,
            starts=starts,
            goals=goals,
            labels=labels,
            head_bank=head_bank,
            vocab=vocab,
            router_fp_before=r_fit["fp_trained"],
            train_clauses_sha256=av.digest(clauses),
            train_starts_sha256=av.digest(starts),
            train_goals_sha256=av.digest(goals),
            train_labels_sha256=av.digest(labels.astype(np.float32)),
            bank_sha256=av.digest(head_bank),
        )

        # Sequential head fits for all 3 init seeds on the frozen router.
        for init_s in INIT_SEEDS:
            h_fit = av.train_head(w, r_fit, init_seed=init_s)
            if h_fit["n_params"] != CONFIG["head_parameters"]:
                raise ValueError(f"Unexpected head parameter count for ({w},{init_s}): {h_fit['n_params']}")
            # Verify fixed world hashes match across init seeds.
            wi = world_info[w]
            if h_fit["bank_sha256"] != wi["bank_sha256"]:
                raise ValueError(f"Bank hash mismatch for ({w},{init_s})")
            if h_fit["train_clauses_sha256"] != wi["train_clauses_sha256"]:
                raise ValueError(f"Clauses hash mismatch for ({w},{init_s})")
            if h_fit["train_goals_sha256"] != wi["train_goals_sha256"]:
                raise ValueError(f"Goals hash mismatch for ({w},{init_s})")
            if h_fit["train_labels_sha256"] != wi["train_labels_sha256"]:
                raise ValueError(f"Labels hash mismatch for ({w},{init_s})")
            head_fits[(w, init_s)] = h_fit

    # Verify batch hashes match within each world across all 3 init seeds.
    for w in WORLD_SEEDS:
        b_hashes = {head_fits[(w, s)]["batch_sha256"] for s in INIT_SEEDS}
        if len(b_hashes) != 1:
            raise ValueError(f"Batch hash mismatch across init seeds for world {w}: {b_hashes}")

    # All 9 head fits and 3 router fits are now frozen before diagnostic scoring.
    runs = []
    worlds_out = {}
    for w in WORLD_SEEDS:
        r_fit = router_fits[w]
        wi = world_info[w]
        r_fp_after = tt.params_fingerprint(r_fit["params"])
        if r_fp_after != wi["router_fp_before"]:
            raise ValueError(f"Router mutated for world {w}")
        worlds_out[str(w)] = dict(
            router_n_params=r_fit["n_params"],
            router_fp_init=r_fit["fp_init"],
            router_fp_trained=r_fit["fp_trained"],
            router_fp_after=r_fp_after,
            router_first_loss=r_fit["first_loss"],
            router_last_loss=r_fit["last_loss"],
            router_batch_sha256=r_fit["batch_sha256"],
            router_tables_sha256=r_fit["tables_sha256"],
            router_train_cells_ok=r_fit["train_cells_ok"],
            train_clauses_sha256=wi["train_clauses_sha256"],
            train_starts_sha256=wi["train_starts_sha256"],
            train_goals_sha256=wi["train_goals_sha256"],
            train_labels_sha256=wi["train_labels_sha256"],
            bank_sha256=wi["bank_sha256"],
            batch_sha256=head_fits[(w, INIT_SEEDS[0])]["batch_sha256"],
        )

        for init_s in INIT_SEEDS:
            h_fit = head_fits[(w, init_s)]
            q_all = infer_train_goals(
                r_fit["params"],
                h_fit["params"],
                wi["vocab"],
                wi["clauses"],
                wi["starts"],
                wi["goals"],
            )
            if not np.isfinite(q_all).all():
                raise ValueError(f"Nonfinite q scores for ({w},{init_s})")
            h_fp_after = av.params_fingerprint(h_fit["params"])
            if h_fp_after != h_fit["fp_trained"]:
                raise ValueError(f"Head mutated for ({w},{init_s})")

            metrics = score_all_horizons(q_all, wi["labels"])
            cls = classify_run(metrics)
            runs.append(
                dict(
                    world_seed=w,
                    init_seed=init_s,
                    head_n_params=h_fit["n_params"],
                    head_fp_init=h_fit["fp_init"],
                    head_fp_trained=h_fit["fp_trained"],
                    head_fp_after=h_fp_after,
                    first_loss=h_fit["first_loss"],
                    last_loss=h_fit["last_loss"],
                    batch_sha256=h_fit["batch_sha256"],
                    bank_sha256=h_fit["bank_sha256"],
                    train_clauses_sha256=h_fit["train_clauses_sha256"],
                    train_goals_sha256=h_fit["train_goals_sha256"],
                    train_labels_sha256=h_fit["train_labels_sha256"],
                    g_before=probe_g(h_fit["init_params"]),
                    g_after=probe_g(h_fit["params"]),
                    q_sha256=av.digest(q_all),
                    q_shape=list(q_all.shape),
                    q_f32_b64=encode_f32_b64(q_all),
                    metrics=metrics,
                    classification=cls,
                )
            )

    gates = evaluate_gates(runs)
    payload = dict(
        experiment="J250-head-init",
        config=CONFIG,
        config_sha256=hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest(),
        worlds=worlds_out,
        runs=runs,
        gates=gates,
        passed=gates["passed"],
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "head-init.json").write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False))
    (out / "head-init.md").write_text(report(payload))
    print(report(payload))


if __name__ == "__main__":
    main()

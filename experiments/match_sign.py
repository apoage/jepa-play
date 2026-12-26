"""J251. Paired match-sign intervention on fresh worlds (seeds 287-290)."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments import action_values as av
from experiments import head_init as hi
from experiments import text_transitions as tt
from experiments import two_relations as tr

SEEDS = (287, 288, 289, 290)
ARMS = (False, True)  # False = original init, True = reflected similarity row w1[0, :]
HORIZONS = hi.HORIZONS
MIN_NEGATIVE_COLLAPSED = 3

CONFIG = dict(
    experiment="J251-match-sign",
    base_experiment="J250-head-init",
    seeds=list(SEEDS),
    arms=["original", "flipped"],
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
    g_probe_points=[list(pt) for pt in hi.G_PROBE_POINTS],
    learned_exact_set_min=hi.LEARNED_EXACT_MIN,
    learned_reachable_valid_min=hi.LEARNED_REACH_VALID_MIN,
    collapsed_empty_rate_min=hi.COLLAPSED_EMPTY_MIN,
    collapsed_pos_bit_recall_max=hi.COLLAPSED_POS_RECALL_MAX,
    min_negative_collapsed=MIN_NEGATIVE_COLLAPSED,
    external_memory=False,
    teacher=False,
    test_generation=False,
)


def classify_polarity(g_before: dict) -> str:
    g11 = g_before["g(1,1)"]
    g01 = g_before["g(0,1)"]
    if g11 > g01:
        return "positive"
    if g11 < g01:
        return "negative"
    return "tie"


def evaluate_gates(runs: list[dict]) -> dict:
    by_seed: dict[int, list[dict]] = {s: [] for s in SEEDS}
    for r in runs:
        by_seed[r["world_seed"]].append(r)

    pair_controls = {}
    positive_learned_count = 0
    negative_collapsed_count = 0
    all_pairs_valid = True

    for s in SEEDS:
        pair = by_seed[s]
        pos = [r for r in pair if r["polarity"] == "positive"]
        neg = [r for r in pair if r["polarity"] == "negative"]
        valid = len(pair) == 2 and len(pos) == 1 and len(neg) == 1
        if not valid:
            all_pairs_valid = False
        pos_learned = valid and pos[0]["classification"] == "learned"
        neg_collapsed = valid and neg[0]["classification"] == "collapsed"
        if pos_learned:
            positive_learned_count += 1
        if neg_collapsed:
            negative_collapsed_count += 1
        pair_controls[str(s)] = dict(
            valid_pair=valid,
            n_positive=len(pos),
            n_negative=len(neg),
            positive_flip=pos[0]["flip_similarity"] if len(pos) == 1 else None,
            negative_flip=neg[0]["flip_similarity"] if len(neg) == 1 else None,
            positive_learned=pos_learned,
            negative_collapsed=neg_collapsed,
        )

    all_positives_learned = all_pairs_valid and positive_learned_count == len(SEEDS)
    at_least_3_negatives_collapsed = all_pairs_valid and negative_collapsed_count >= MIN_NEGATIVE_COLLAPSED

    if not all_pairs_valid:
        status = "INCONCLUSIVE"
    elif all_positives_learned and at_least_3_negatives_collapsed:
        status = "PASS"
    else:
        status = "FAIL"

    return dict(
        pair_controls=pair_controls,
        valid_panel=all_pairs_valid,
        positive_learned_count=positive_learned_count,
        negative_collapsed_count=negative_collapsed_count,
        all_positives_learned=all_positives_learned,
        at_least_3_negatives_collapsed=at_least_3_negatives_collapsed,
        status=status,
        passed=(status == "PASS"),
    )


def summarize_pairs(runs: list[dict]) -> list[dict]:
    by_seed: dict[int, dict[bool, dict]] = {}
    for r in runs:
        by_seed.setdefault(r["world_seed"], {})[bool(r["flip_similarity"])] = r
    out = []
    for s in SEEDS:
        orig = by_seed[s][False]
        flip = by_seed[s][True]
        out.append(
            dict(
                seed=s,
                plain_polarity=orig["polarity"],
                plain_classification=orig["classification"],
                flipped_polarity=flip["polarity"],
                flipped_classification=flip["classification"],
                plain_delta=float(orig["g_before"]["g(1,1)"] - orig["g_before"]["g(0,1)"]),
                flipped_delta=float(flip["g_before"]["g(1,1)"] - flip["g_before"]["g(0,1)"]),
            )
        )
    return out


def report(payload: dict) -> str:
    gates = payload["gates"]
    lines = [
        "# J251. Paired match-sign intervention on fresh worlds",
        "",
        f"**Overall gate:** {gates['status']}",
        "",
        "Training diagnosis only (4096 original training graphs per world, original sampled train "
        "goals, exact horizons `h in {1, 2, 3}`). Fresh paired seeds `287, 288, 289, 290` "
        "(`world = init`). For each seed, one J243 router is fit and frozen; both original and "
        "reflected-similarity (`w1[0, :]` negated) heads are fit sequentially and frozen before "
        "scoring. No constraints during training, no test generation, teacher, or store.",
        "",
        "| Seed | Arm | Polarity | g(1,1)-g(0,1) | Class | h1 Exact | h1 RV | h2 Exact | h2 RV | h3 Exact | h3 RV | Pool Empty | Pool PosRec | Last Loss |",
        "|---:|:---:|:---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in payload["runs"]:
        arm = "flipped" if r["flip_similarity"] else "original"
        delta = r["g_before"]["g(1,1)"] - r["g_before"]["g(0,1)"]
        bh = r["metrics"]["by_horizon"]
        pl = r["metrics"]["pooled"]
        lines.append(
            f"| {r['world_seed']} | {arm} | {r['polarity']} | {delta:+.5f} | {r['classification']} | "
            f"{bh['h1']['exact_set_acc']:.2%} | {bh['h1']['reachable_chosen_valid_rate']:.2%} | "
            f"{bh['h2']['exact_set_acc']:.2%} | {bh['h2']['reachable_chosen_valid_rate']:.2%} | "
            f"{bh['h3']['exact_set_acc']:.2%} | {bh['h3']['reachable_chosen_valid_rate']:.2%} | "
            f"{pl['empty_rate']:.2%} | {pl['positive_bit_recall']:.2%} | {r['last_loss']:.5f} |"
        )
    lines.extend([
        "",
        "## Gate Summary",
        "",
        f"- Valid panel (one positive and one negative arm per pair): `{gates['valid_panel']}`",
        f"- Positives learned: `{gates['positive_learned_count']}/{len(SEEDS)}` (need all 4)",
        f"- Negatives collapsed: `{gates['negative_collapsed_count']}/{len(SEEDS)}` (need >= {MIN_NEGATIVE_COLLAPSED})",
        "",
        "## Plain Init Outcomes",
        "",
    ])
    for p in payload["pairs"]:
        lines.append(
            f"- Seed {p['seed']}: plain={p['plain_polarity']} -> {p['plain_classification']} "
            f"(delta={p['plain_delta']:+.5f}); flipped={p['flipped_polarity']} -> "
            f"{p['flipped_classification']} (delta={p['flipped_delta']:+.5f})"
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

    for seed in SEEDS:
        r_fit = tr.train_seed(seed)
        if r_fit["n_params"] != CONFIG["router_parameters"]:
            raise ValueError(f"Unexpected router parameter count for seed {seed}: {r_fit['n_params']}")
        router_fits[seed] = r_fit

        train = tr.generate_train(seed)
        clauses = train["clauses"]
        starts = train["starts"]
        goals = av.sample_train_goals(clauses, seed)
        labels = np.stack(
            [av.symbolic_feasibility_for_horizon(clauses, starts, goals, h) for h in HORIZONS],
            axis=1,
        ).astype(bool)
        head_bank = av.make_head_bank(seed)
        vocab = np.concatenate([head_bank, r_fit["verb_vecs"]], axis=0).astype(np.float32)

        world_info[seed] = dict(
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

        wi = world_info[seed]
        for flip in ARMS:
            h_fit = av.train_head(seed, r_fit, init_seed=seed, flip_similarity=flip)
            if h_fit["n_params"] != CONFIG["head_parameters"]:
                raise ValueError(f"Unexpected head parameter count for ({seed}, flip={flip}): {h_fit['n_params']}")
            if h_fit["bank_sha256"] != wi["bank_sha256"]:
                raise ValueError(f"Bank hash mismatch for ({seed}, flip={flip})")
            if h_fit["train_clauses_sha256"] != wi["train_clauses_sha256"]:
                raise ValueError(f"Clauses hash mismatch for ({seed}, flip={flip})")
            if h_fit["train_goals_sha256"] != wi["train_goals_sha256"]:
                raise ValueError(f"Goals hash mismatch for ({seed}, flip={flip})")
            if h_fit["train_labels_sha256"] != wi["train_labels_sha256"]:
                raise ValueError(f"Labels hash mismatch for ({seed}, flip={flip})")
            head_fits[(seed, flip)] = h_fit

    # Verify batch hashes match within each pair.
    for seed in SEEDS:
        b_hashes = {head_fits[(seed, flip)]["batch_sha256"] for flip in ARMS}
        if len(b_hashes) != 1:
            raise ValueError(f"Batch hash mismatch across pair for seed {seed}: {b_hashes}")

    # All 8 head fits and 4 router fits are now frozen before diagnostic scoring.
    runs = []
    worlds_out = {}
    for seed in SEEDS:
        r_fit = router_fits[seed]
        wi = world_info[seed]
        r_fp_after = tt.params_fingerprint(r_fit["params"])
        if r_fp_after != wi["router_fp_before"]:
            raise ValueError(f"Router mutated for seed {seed}")
        worlds_out[str(seed)] = dict(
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
            batch_sha256=head_fits[(seed, False)]["batch_sha256"],
        )

        for flip in ARMS:
            h_fit = head_fits[(seed, flip)]
            q_all = hi.infer_train_goals(
                r_fit["params"],
                h_fit["params"],
                wi["vocab"],
                wi["clauses"],
                wi["starts"],
                wi["goals"],
            )
            if not np.isfinite(q_all).all():
                raise ValueError(f"Nonfinite q scores for ({seed}, flip={flip})")
            h_fp_after = av.params_fingerprint(h_fit["params"])
            if h_fp_after != h_fit["fp_trained"]:
                raise ValueError(f"Head mutated for ({seed}, flip={flip})")

            g_before = hi.probe_g(h_fit["init_params"])
            g_after = hi.probe_g(h_fit["params"])
            polarity = classify_polarity(g_before)
            metrics = hi.score_all_horizons(q_all, wi["labels"])
            cls = hi.classify_run(metrics)
            runs.append(
                dict(
                    world_seed=seed,
                    init_seed=seed,
                    flip_similarity=bool(flip),
                    polarity=polarity,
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
                    g_before=g_before,
                    g_after=g_after,
                    q_sha256=av.digest(q_all),
                    q_shape=list(q_all.shape),
                    q_f32_b64=hi.encode_f32_b64(q_all),
                    metrics=metrics,
                    classification=cls,
                )
            )

    pairs = summarize_pairs(runs)
    gates = evaluate_gates(runs)
    payload = dict(
        experiment="J251-match-sign",
        config=CONFIG,
        config_sha256=hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest(),
        worlds=worlds_out,
        runs=runs,
        pairs=pairs,
        gates=gates,
        passed=gates["passed"],
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "match-sign.json").write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False))
    (out / "match-sign.md").write_text(report(payload))
    print(report(payload))


if __name__ == "__main__":
    main()

"""J252. Paired aligned-inputs intervention on fresh worlds (seeds 291-294)."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments import action_values as av
from experiments import head_init as hi
from experiments import text_transitions as tt
from experiments import two_relations as tr

SEEDS = (291, 292, 293, 294)
ARMS = (False, True)  # False = original init, True = aligned inputs w1
HORIZONS = hi.HORIZONS
MIN_DESCRIPTIVE_WINS = 2

CONFIG = dict(
    experiment="J252-aligned-inputs",
    base_experiment="J251-match-sign",
    seeds=list(SEEDS),
    arms=["original", "aligned"],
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
    min_descriptive_wins=MIN_DESCRIPTIVE_WINS,
    architectural_prior="aligned_w1_init_both_rows_match_w2_sign",
    external_memory=False,
    teacher=False,
    test_generation=False,
)


def is_strictly_monotone_both(g_before: dict) -> bool:
    """True iff g is strictly increasing in both arguments on all four corner edges."""
    g00 = g_before["g(0,0)"]
    g01 = g_before["g(0,1)"]
    g10 = g_before["g(1,0)"]
    g11 = g_before["g(1,1)"]
    return (g10 > g00) and (g11 > g01) and (g01 > g00) and (g11 > g10)


def check_frozen_controls(worlds: dict, runs: list[dict]) -> bool:
    for s in SEEDS:
        w = worlds[str(s)]
        if not (w["router_fp_trained"] == w["router_fp_after"] != w["router_fp_init"]):
            return False
        pair = [r for r in runs if r["world_seed"] == s]
        if len(pair) != 2:
            return False
        orig = [r for r in pair if not r["align_inputs"]]
        aligned = [r for r in pair if r["align_inputs"]]
        if len(orig) != 1 or len(aligned) != 1:
            return False
        o, a = orig[0], aligned[0]
        for field in ("batch_sha256", "bank_sha256", "train_clauses_sha256",
                      "train_goals_sha256", "train_labels_sha256"):
            if not (o[field] == a[field] == w[field]):
                return False
        for r in (o, a):
            if not (r["head_fp_trained"] == r["head_fp_after"] != r["head_fp_init"]):
                return False
    return True


def evaluate_gates(runs: list[dict], frozen_controls_ok: bool = True) -> dict:
    by_seed: dict[int, list[dict]] = {s: [] for s in SEEDS}
    for r in runs:
        by_seed[r["world_seed"]].append(r)

    pair_controls = {}
    aligned_learned_count = 0
    original_learned_count = 0
    wins = 0
    losses = 0
    ties_learned = 0
    ties_unlearned = 0
    all_pairs_valid = True
    all_aligned_monotone = True

    for s in SEEDS:
        pair = by_seed[s]
        orig = [r for r in pair if not r["align_inputs"]]
        aligned = [r for r in pair if r["align_inputs"]]
        valid_pair = len(pair) == 2 and len(orig) == 1 and len(aligned) == 1
        if not valid_pair:
            all_pairs_valid = False
            pair_controls[str(s)] = dict(
                valid_pair=False,
                aligned_monotone=False,
                original_learned=False,
                aligned_learned=False,
                pair_outcome="invalid",
            )
            continue

        o, a = orig[0], aligned[0]
        aligned_mono = is_strictly_monotone_both(a["g_before"])
        if not aligned_mono:
            all_aligned_monotone = False
        o_learned = o["classification"] == "learned"
        a_learned = a["classification"] == "learned"
        if o_learned:
            original_learned_count += 1
        if a_learned:
            aligned_learned_count += 1

        if a_learned and not o_learned:
            wins += 1
            outcome = "win"
        elif o_learned and not a_learned:
            losses += 1
            outcome = "loss"
        elif a_learned and o_learned:
            ties_learned += 1
            outcome = "tie_learned"
        else:
            ties_unlearned += 1
            outcome = "tie_unlearned"

        pair_controls[str(s)] = dict(
            valid_pair=True,
            aligned_monotone=aligned_mono,
            original_monotone=is_strictly_monotone_both(o["g_before"]),
            original_learned=o_learned,
            aligned_learned=a_learned,
            pair_outcome=outcome,
        )

    valid_panel = bool(frozen_controls_ok and all_pairs_valid and all_aligned_monotone)
    all_aligned_learned = valid_panel and aligned_learned_count == len(SEEDS)
    descriptive_improvement = valid_panel and wins >= MIN_DESCRIPTIVE_WINS and losses == 0

    if not valid_panel:
        status = "INCONCLUSIVE"
    elif all_aligned_learned:
        status = "PASS"
    else:
        status = "FAIL"

    return dict(
        pair_controls=pair_controls,
        frozen_controls_ok=bool(frozen_controls_ok),
        all_pairs_valid=all_pairs_valid,
        all_aligned_monotone=all_aligned_monotone,
        valid_panel=valid_panel,
        original_learned_count=original_learned_count,
        aligned_learned_count=aligned_learned_count,
        all_aligned_learned=all_aligned_learned,
        wins=wins,
        losses=losses,
        ties_learned=ties_learned,
        ties_unlearned=ties_unlearned,
        descriptive_improvement=descriptive_improvement,
        status=status,
        passed=(status == "PASS"),
    )


def summarize_pairs(runs: list[dict]) -> list[dict]:
    by_seed: dict[int, dict[bool, dict]] = {}
    for r in runs:
        by_seed.setdefault(r["world_seed"], {})[bool(r["align_inputs"])] = r
    out = []
    for s in SEEDS:
        orig = by_seed[s][False]
        aligned = by_seed[s][True]
        out.append(
            dict(
                seed=s,
                original_monotone=is_strictly_monotone_both(orig["g_before"]),
                original_classification=orig["classification"],
                aligned_monotone=is_strictly_monotone_both(aligned["g_before"]),
                aligned_classification=aligned["classification"],
                original_delta_c=float(orig["g_before"]["g(1,1)"] - orig["g_before"]["g(0,1)"]),
                original_delta_p=float(orig["g_before"]["g(1,1)"] - orig["g_before"]["g(1,0)"]),
                aligned_delta_c=float(aligned["g_before"]["g(1,1)"] - aligned["g_before"]["g(0,1)"]),
                aligned_delta_p=float(aligned["g_before"]["g(1,1)"] - aligned["g_before"]["g(1,0)"]),
            )
        )
    return out


def report(payload: dict) -> str:
    gates = payload["gates"]
    lines = [
        "# J252. Paired aligned-inputs intervention on fresh worlds",
        "",
        f"**Overall gate (robustness):** {gates['status']}",
        f"**Descriptive improvement (>=2 wins, 0 losses):** {gates['descriptive_improvement']}",
        "",
        "Training diagnosis only (4096 original training graphs per world, original sampled train "
        "goals, exact horizons `h in {1, 2, 3}`). Fresh paired seeds `291, 292, 293, 294` "
        "(`world = init`). For each seed, one J243 router is fit and frozen; both original and "
        "aligned-inputs (`w1` rows replaced with `abs(w1) * where(w2[:, 0] >= 0, 1, -1)`) heads "
        "are fit sequentially in one GPU lease and frozen before scoring. This is an architectural "
        "initialization prior only (no ongoing constraint during training). No test generation, "
        "teacher, or store. Both runs are judged separately with no generalization or population claims.",
        "",
        "| Seed | Arm | Mono | g(0,0) | g(0,1) | g(1,0) | g(1,1) | Class | h1 Exact | h1 RV | h2 Exact | h2 RV | h3 Exact | h3 RV | Pool Empty | Pool PosRec | Last Loss |",
        "|---:|:---:|:---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in payload["runs"]:
        arm = "aligned" if r["align_inputs"] else "original"
        mono = "yes" if is_strictly_monotone_both(r["g_before"]) else "no"
        gb = r["g_before"]
        bh = r["metrics"]["by_horizon"]
        pl = r["metrics"]["pooled"]
        lines.append(
            f"| {r['world_seed']} | {arm} | {mono} | "
            f"{gb['g(0,0)']:.4f} | {gb['g(0,1)']:.4f} | {gb['g(1,0)']:.4f} | {gb['g(1,1)']:.4f} | "
            f"{r['classification']} | "
            f"{bh['h1']['exact_set_acc']:.2%} | {bh['h1']['reachable_chosen_valid_rate']:.2%} | "
            f"{bh['h2']['exact_set_acc']:.2%} | {bh['h2']['reachable_chosen_valid_rate']:.2%} | "
            f"{bh['h3']['exact_set_acc']:.2%} | {bh['h3']['reachable_chosen_valid_rate']:.2%} | "
            f"{pl['empty_rate']:.2%} | {pl['positive_bit_recall']:.2%} | {r['last_loss']:.5f} |"
        )
    lines.extend([
        "",
        "## Gate Summary",
        "",
        f"- Frozen controls valid: `{gates['frozen_controls_ok']}`",
        f"- All aligned arms strictly monotone in both arguments (all 4 corner edges): `{gates['all_aligned_monotone']}`",
        f"- Valid panel: `{gates['valid_panel']}`",
        f"- Aligned learned: `{gates['aligned_learned_count']}/{len(SEEDS)}` (need all 4 for PASS)",
        f"- Original learned: `{gates['original_learned_count']}/{len(SEEDS)}`",
        f"- Paired wins / losses / ties (learned, unlearned): `{gates['wins']} / {gates['losses']} / ({gates['ties_learned']}, {gates['ties_unlearned']})`",
        f"- Descriptive improvement (>= {MIN_DESCRIPTIVE_WINS} wins, 0 losses): `{gates['descriptive_improvement']}`",
        "",
        "## Pair Summary",
        "",
    ])
    for p in payload["pairs"]:
        lines.append(
            f"- Seed {p['seed']}: original={p['original_classification']} "
            f"(mono={p['original_monotone']}, dc={p['original_delta_c']:+.4f}, dp={p['original_delta_p']:+.4f}); "
            f"aligned={p['aligned_classification']} "
            f"(mono={p['aligned_monotone']}, dc={p['aligned_delta_c']:+.4f}, dp={p['aligned_delta_p']:+.4f})"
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
        for align in ARMS:
            h_fit = av.train_head(seed, r_fit, init_seed=seed, align_inputs=align)
            if h_fit["n_params"] != CONFIG["head_parameters"]:
                raise ValueError(f"Unexpected head parameter count for ({seed}, align={align}): {h_fit['n_params']}")
            if h_fit["bank_sha256"] != wi["bank_sha256"]:
                raise ValueError(f"Bank hash mismatch for ({seed}, align={align})")
            if h_fit["train_clauses_sha256"] != wi["train_clauses_sha256"]:
                raise ValueError(f"Clauses hash mismatch for ({seed}, align={align})")
            if h_fit["train_goals_sha256"] != wi["train_goals_sha256"]:
                raise ValueError(f"Goals hash mismatch for ({seed}, align={align})")
            if h_fit["train_labels_sha256"] != wi["train_labels_sha256"]:
                raise ValueError(f"Labels hash mismatch for ({seed}, align={align})")
            head_fits[(seed, align)] = h_fit

    for seed in SEEDS:
        b_hashes = {head_fits[(seed, align)]["batch_sha256"] for align in ARMS}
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

        for align in ARMS:
            h_fit = head_fits[(seed, align)]
            q_all = hi.infer_train_goals(
                r_fit["params"],
                h_fit["params"],
                wi["vocab"],
                wi["clauses"],
                wi["starts"],
                wi["goals"],
            )
            if not np.isfinite(q_all).all():
                raise ValueError(f"Nonfinite q scores for ({seed}, align={align})")
            h_fp_after = av.params_fingerprint(h_fit["params"])
            if h_fp_after != h_fit["fp_trained"]:
                raise ValueError(f"Head mutated for ({seed}, align={align})")

            g_before = hi.probe_g(h_fit["init_params"])
            g_after = hi.probe_g(h_fit["params"])
            metrics = hi.score_all_horizons(q_all, wi["labels"])
            cls = hi.classify_run(metrics)
            runs.append(
                dict(
                    world_seed=seed,
                    init_seed=seed,
                    align_inputs=bool(align),
                    monotone_before=is_strictly_monotone_both(g_before),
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
    frozen_controls_ok = check_frozen_controls(worlds_out, runs)
    gates = evaluate_gates(runs, frozen_controls_ok=frozen_controls_ok)
    payload = dict(
        experiment="J252-aligned-inputs",
        config=CONFIG,
        config_sha256=hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest(),
        worlds=worlds_out,
        runs=runs,
        pairs=pairs,
        gates=gates,
        passed=gates["passed"],
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "aligned-inputs.json").write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False))
    (out / "aligned-inputs.md").write_text(report(payload))
    print(report(payload))


if __name__ == "__main__":
    main()

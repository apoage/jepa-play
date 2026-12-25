"""Positive-support cutoff for single-claim capital verification.

Rung 4 round 2 (seed 27, diagnostic only, reused evaluation set):
For each of the 40 training pairs, fit the exact J20 unit direction on the
other 39 pairs (excluding both positive and negative of the left-out pair)
and score the left-out positive. The new cutoff is:

    max(original_midpoint, second_smallest(loo_pos_scores))

allowing 2/40 at or below on untied calibration. This heuristic has NO
coverage guarantee. Each test claim is scored with the unchanged FULL
direction fit on all 40 training pairs. No paired test ranking and no test
examples as calibration inputs.
"""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp

from experiments import multitoken, relation_cue
from experiments import single_claim as sc
from experiments.capital_axis import fit_direction, score_dot
from experiments.name_context import sha256_file
from experiments.piece_length import shared_subwords
from experiments.relations import ROOT
from jepa_play import navigator as nav
from tools.ro02_harvest import cues
from tools.ro02_probe.probe import PAIRS
from tools.ro02_probe.rows import DEMONYMS

SEED = 27
ARMS = ("primary", "association", "midpoint_primary", "plain", "abstain")
OUT_JSON = ROOT / "notes/results/positive-support.json"
OUT_MD = ROOT / "notes/results/positive-support.md"


def leave_one_pair_out_scores(pos_vecs, neg_vecs):
    """Score each training positive using J20 direction fit on the other 39 pairs."""
    pos_arr = jnp.asarray(pos_vecs, dtype=jnp.float32)
    neg_arr = jnp.asarray(neg_vecs, dtype=jnp.float32)
    n = pos_arr.shape[0]
    if n < 3:
        raise ValueError(f"need at least 3 training pairs for leave-one-pair-out, got {n}")
    if neg_arr.shape != pos_arr.shape:
        raise ValueError(f"shape mismatch: pos={pos_arr.shape} neg={neg_arr.shape}")
    scores = []
    for i in range(n):
        idx = jnp.array([j for j in range(n) if j != i], dtype=jnp.int32)
        direction = fit_direction(pos_arr[idx], neg_arr[idx])
        scores.append(float(score_dot(pos_arr[i], direction)))
    return scores


def positive_support_threshold(midpoint, loo_pos_scores):
    """max(midpoint, second smallest of LOO positive scores)."""
    if len(loo_pos_scores) < 2:
        raise ValueError("need at least 2 LOO positive scores")
    second_smallest = sorted(loo_pos_scores)[1]
    return float(max(midpoint, second_smallest)), float(second_smallest)


def fit_positive_support_probe(prompt_vecs, training, cue):
    """Fit full J20 direction and positive-support threshold from training pairs only."""
    full = sc.fit_probe(prompt_vecs, training, cue)
    train_pairs = [g for g in training if g[3] != "-"]
    pos_vecs = jnp.stack(
        [jnp.asarray(prompt_vecs[cues.prompt(g[0], g[1], cue)], dtype=jnp.float32) for g in train_pairs]
    )
    neg_vecs = jnp.stack(
        [jnp.asarray(prompt_vecs[cues.prompt(g[0], g[3], cue)], dtype=jnp.float32) for g in train_pairs]
    )
    loo_scores = leave_one_pair_out_scores(pos_vecs, neg_vecs)
    threshold, second_smallest = positive_support_threshold(full["threshold"], loo_scores)
    out = dict(full)
    out.update(
        midpoint=full["threshold"],
        loo_pos_scores=loo_scores,
        second_smallest=second_smallest,
        threshold=threshold,
    )
    return out


def evaluate(prompt_vecs, atlas_facts, eval_groups, training_groups, nav_training):
    """Run primary, association (positive-support), midpoint_primary (J26 ref), plain, abstain."""
    clean_facts, corrupt_facts, supported, unsupported = sc.build_stores(atlas_facts, eval_groups)
    supported_set = set(supported)
    group_by_country = {g[0]: g for g in eval_groups}

    primary_probe = fit_positive_support_probe(prompt_vecs, training_groups, "capital")
    assoc_probe = fit_positive_support_probe(prompt_vecs, training_groups, "association")
    midpoint_probe = sc.fit_probe(prompt_vecs, training_groups, "capital")
    probes = {
        "primary": primary_probe,
        "association": assoc_probe,
        "midpoint_primary": midpoint_probe,
    }

    model = nav.fit(nav_training, seed=sc.NAV_SEED)
    for direction, (src, dst) in sc.DIR_SPEC.items():
        plan = model.plan(src, dst, depth=sc.NAV_DEPTH)
        expected_plan = (0,) if direction == "forward" else (1,)
        if plan != expected_plan:
            raise ValueError(f"unexpected nav plan for {direction}: {plan}")

    stores = {"clean": clean_facts, "corrupted": corrupt_facts}
    trace_rows = []
    for arm in ARMS:
        probe = probes.get(arm)
        vm_arm = "primary" if arm == "midpoint_primary" else arm
        for store_name, facts in stores.items():
            mem = sc.VerifiedMemory(
                facts,
                arm=vm_arm,
                prompt_vecs=prompt_vecs if probe else None,
                direction=probe["direction"] if probe else None,
                threshold=probe["threshold"] if probe else None,
                cue=probe["cue"] if probe else None,
            )
            for country, city, _ in facts:
                is_supported = country in supported_set
                _, true_cap, _, rival = group_by_country[country]
                for direction, (src, dst) in sc.DIR_SPEC.items():
                    query_entity = country if direction == "forward" else city
                    answer = model.query(mem, query_entity, src, dst, depth=sc.NAV_DEPTH)
                    accepted = answer is not None
                    if not is_supported:
                        expected_accept = False
                        correct = not accepted
                    elif store_name == "clean":
                        expected_accept = True
                        expected_answer = true_cap if direction == "forward" else country
                        correct = accepted and nav.key(answer) == nav.key(expected_answer)
                    else:
                        expected_accept = False
                        correct = not accepted
                    trace_rows.append(
                        dict(
                            arm=arm,
                            store=store_name,
                            direction=direction,
                            population="supported" if is_supported else "unsupported",
                            country=country,
                            city=city,
                            query=query_entity,
                            answer=answer,
                            accepted=accepted,
                            expected_accept=expected_accept,
                            correct=correct,
                            score=mem.last_score,
                            rival=rival if is_supported else None,
                        )
                    )

    summary = {}
    for arm in ARMS:
        summary[arm] = {}
        for store_name in stores:
            summary[arm][store_name] = {}
            for direction in sc.DIRECTIONS:
                summary[arm][store_name][direction] = {}
                for pop in ("supported", "unsupported"):
                    sub = [
                        r
                        for r in trace_rows
                        if r["arm"] == arm
                        and r["store"] == store_name
                        and r["direction"] == direction
                        and r["population"] == pop
                    ]
                    summary[arm][store_name][direction][pop] = sc.summarize_rows(sub)

    clean_loss_vs_baseline = {
        direction: (
            summary["midpoint_primary"]["clean"][direction]["supported"]["correct"]
            - summary["primary"]["clean"][direction]["supported"]["correct"]
        )
        for direction in sc.DIRECTIONS
    }

    checks = dict(
        primary_clean_forward_ge_39=summary["primary"]["clean"]["forward"]["supported"]["correct"] >= 39,
        primary_clean_reverse_ge_39=summary["primary"]["clean"]["reverse"]["supported"]["correct"] >= 39,
        primary_corrupt_forward_0_rivals=summary["primary"]["corrupted"]["forward"]["supported"]["accepted"] == 0,
        primary_corrupt_reverse_0_rivals=summary["primary"]["corrupted"]["reverse"]["supported"]["accepted"] == 0,
        primary_clean_forward_0_unsupported=summary["primary"]["clean"]["forward"]["unsupported"]["accepted"] == 0,
        primary_clean_reverse_0_unsupported=summary["primary"]["clean"]["reverse"]["unsupported"]["accepted"] == 0,
        primary_corrupt_forward_0_unsupported=summary["primary"]["corrupted"]["forward"]["unsupported"]["accepted"] == 0,
        primary_corrupt_reverse_0_unsupported=summary["primary"]["corrupted"]["reverse"]["unsupported"]["accepted"] == 0,
        baseline_clean_forward_46=summary["midpoint_primary"]["clean"]["forward"]["supported"]["accepted"] == 46,
        baseline_clean_reverse_46=summary["midpoint_primary"]["clean"]["reverse"]["supported"]["accepted"] == 46,
        baseline_corrupt_forward_1_rival=summary["midpoint_primary"]["corrupted"]["forward"]["supported"]["accepted"] == 1,
        baseline_corrupt_reverse_1_rival=summary["midpoint_primary"]["corrupted"]["reverse"]["supported"]["accepted"] == 1,
        plain_corrupt_forward_46_rivals=summary["plain"]["corrupted"]["forward"]["supported"]["accepted"] == 46,
        plain_corrupt_reverse_46_rivals=summary["plain"]["corrupted"]["reverse"]["supported"]["accepted"] == 46,
    )

    probe_meta = {}
    for name, p in probes.items():
        meta = dict(
            cue=p["cue"],
            threshold=p["threshold"],
            mean_pos=p["mean_pos"],
            mean_neg=p["mean_neg"],
            n_train=p["n_train"],
            train_pos_scores=p["train_pos_scores"],
            train_neg_scores=p["train_neg_scores"],
        )
        if "loo_pos_scores" in p:
            meta["midpoint"] = p["midpoint"]
            meta["second_smallest_loo"] = p["second_smallest"]
            meta["loo_pos_scores"] = p["loo_pos_scores"]
        probe_meta[name] = meta

    return dict(
        probes=probe_meta,
        populations=dict(supported=len(supported), unsupported=len(unsupported), atlas=len(atlas_facts)),
        clean_loss_vs_baseline=clean_loss_vs_baseline,
        summary=summary,
        gates=dict(passed=all(checks.values()), checks=checks),
        trace=trace_rows,
    )


def format_compact_json(report):
    """Compact JSON with one line per claim in trace and no weights."""
    header = {k: v for k, v in report.items() if k != "trace"}
    lines = ["{"]
    items = list(header.items())
    for k, v in items:
        lines.append(f'  {json.dumps(k)}: {json.dumps(v, ensure_ascii=False)},')
    lines.append('  "trace": [')
    trace = report["trace"]
    for i, row in enumerate(trace):
        comma = "," if i + 1 < len(trace) else ""
        lines.append(f"    {json.dumps(row, ensure_ascii=False)}{comma}")
    lines.append("  ]")
    lines.append("}")
    return "\n".join(lines) + "\n"


def format_markdown(report):
    lines = [
        "# Positive-support cutoff for single-claim capital verification",
        "",
        "Rung 4 round 2 (diagnostic only, **reused evaluation set**). For each of the",
        "40 training pairs, fit the exact J20 unit direction on the other 39 pairs",
        "(excluding both positive and negative of the left-out pair) and score the",
        "left-out positive. Cutoff = `max(original_midpoint, second_smallest(loo_pos_scores))`,",
        "allowing 2/40 at or below on untied calibration. **This heuristic has NO coverage guarantee.**",
        "Test claims are scored with the unchanged FULL direction fit on all 40 training pairs.",
        "",
        f"Seed: `{report['seed']}`, nav seed: `{report['nav_seed']}`,",
        f"nav depth: `{report['nav_depth']}`, nav threshold: `{report['nav_threshold']}`,",
        f"deterministic, no tuning, no paired test ranking. Device: `{report['device']}`.",
        f"Prompt export SHA256: `{report['export_file_sha256']}`.",
        f"Train/eval full entity names disjoint ({report['train_unique_names']} vs {report['eval_unique_names']}).",
        f"Shared canonical subwords: **{report['shared_subwords']}**.",
        "",
        "No teacher runs during evaluation. Pair-specific Glimmer prompt vectors were",
        "already incurred offline per candidate in J20 (`.data/relation-cue/pairs.npz`).",
        "Directions repeat the same 46 decisions; do not treat 92 as independent samples.",
        "The nine unsupported links are true facts without exported prompt vectors;",
        "for them, correct means following the refusal policy.",
        "",
        "## Thresholds (training pairs only, strictly `>` accepts)",
        "",
        "| Arm | Cue | Midpoint | 2nd smallest LOO | Cutoff |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for arm in ("primary", "association", "midpoint_primary"):
        p = report["probes"][arm]
        mid = p.get("midpoint", p["threshold"])
        loo2 = f"{p['second_smallest_loo']:.6f}" if "second_smallest_loo" in p else "-"
        lines.append(f"| {arm} | {p['cue']} | {mid:.6f} | {loo2} | {p['threshold']:.6f} |")

    lines += [
        "",
        "## Clean losses relative to baseline (`midpoint_primary`)",
        "",
        f"- Forward: **{report['clean_loss_vs_baseline']['forward']}** / 46",
        f"- Reverse: **{report['clean_loss_vs_baseline']['reverse']}** / 46",
        "",
        "## Results (46 supported, 9 unsupported scored separately)",
        "",
        "| Arm | Store | Dir | Pop | Accepted / Total | Correct | Wrong accept | False refusal | Coverage |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ARMS:
        for store_name in ("clean", "corrupted"):
            for direction in sc.DIRECTIONS:
                for pop in ("supported", "unsupported"):
                    s = report["summary"][arm][store_name][direction][pop]
                    lines.append(
                        f"| {arm} | {store_name} | {direction} | {pop} | "
                        f"{s['accepted']}/{s['total']} | {s['correct']} | "
                        f"{s['wrong_accept']} | {s['false_refusal']} | {s['coverage']:.3f} |"
                    )

    verdict = "PASSED" if report["gates"]["passed"] else "FAILED"
    lines += ["", f"## Verdict: **{verdict}**", ""]
    for k, v in report["gates"]["checks"].items():
        lines.append(f"- `{k}`: {v}")

    lines += [
        "",
        "## Reproduction",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.positive_support --data-root .data",
        "OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_positive_support.py",
        "```",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / ".data")
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    pairs_path = data_root / "relation-cue" / "pairs.npz"

    pieces, _, training, groups = multitoken.data(data_root)
    train_names = sorted({w for g in training for w in g if w != "-"})
    eval_names = sorted({w for g in groups for w in g if w != "-"})
    assert len(training) == 40, f"expected 40 training groups, got {len(training)}"
    assert len(groups) == 55, f"expected 55 eval groups, got {len(groups)}"
    assert not (set(train_names) & set(eval_names)), "overlapping full entity names"

    expected_prompts = cues.manifest(training, groups)
    prompt_vecs = relation_cue.load_prompts_npz(pairs_path, expected_prompts)
    atlas_facts = json.loads(sc.ATLAS_PATH.read_text())
    nav_training = [[*pair.split(), adj] for pair, adj in zip(PAIRS, DEMONYMS, strict=True)]

    result = evaluate(prompt_vecs, atlas_facts, groups, training, nav_training)
    report = dict(
        seed=SEED,
        nav_seed=sc.NAV_SEED,
        nav_depth=sc.NAV_DEPTH,
        nav_threshold=sc.NAV_THRESHOLD,
        goal_rule="shortest predicted path to requested role within 0.1, max depth 2",
        deterministic=True,
        coverage_guarantee=False,
        reused_eval_set=True,
        train_unique_names=len(train_names),
        eval_unique_names=len(eval_names),
        shared_subwords=shared_subwords(pieces, training, groups),
        n_prompts=len(expected_prompts),
        export_file_sha256=sha256_file(pairs_path),
        device=jax.devices()[0].device_kind,
        **result,
    )

    OUT_JSON.write_text(format_compact_json(report))
    OUT_MD.write_text(format_markdown(report))

    print(f"device={report['device']} n_prompts={report['n_prompts']} passed={report['gates']['passed']}")
    for arm in ("primary", "association", "midpoint_primary"):
        p = report["probes"][arm]
        loo2 = p.get("second_smallest_loo")
        extra = f" loo2={loo2:.6f}" if loo2 is not None else ""
        print(f"probe {arm}: threshold={p['threshold']:.6f}{extra}")
    print("clean_loss_vs_baseline:", report["clean_loss_vs_baseline"])
    for arm in ARMS:
        for store_name in ("clean", "corrupted"):
            for direction in sc.DIRECTIONS:
                sup = report["summary"][arm][store_name][direction]["supported"]
                uns = report["summary"][arm][store_name][direction]["unsupported"]
                print(
                    f"{arm:16s} {store_name:9s} {direction:7s} "
                    f"sup={sup['accepted']}/{sup['total']}(ok={sup['correct']},err={sup['wrong_accept']}) "
                    f"uns={uns['accepted']}/{uns['total']}"
                )
    print("gates:", report["gates"]["checks"])


if __name__ == "__main__":
    main()

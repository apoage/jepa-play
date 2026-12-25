"""Neutral-anchors probe: test anonymous axis pooling using association prompts alone.

R3 round 3 (J73-neutral-anchors). J72 neutral axis total is already known (1568/1840).
This probe tests the association-prompt anonymous axis against an unseen single
association-direction baseline using ONLY association cue vectors (no capital cue
vectors are passed to the learner or scoring).

Fit an unoriented association axis once from differences of unit vectors on the 40
anonymous training pairs (reusing J71 seed 71 unordered construction and J72 helpers).
For each of the 40 training countries independently:
- primary (neutral_axis): orient the unoriented association axis using only that
  country's labeled association anchor (zero projection => zero vector => ties).
- single_anchor (neutral_single): unit difference of that country's labeled
  association anchor pair alone.

Score all 46 disjoint J20 eval pairs per anchor (40 x 46 = 1840 anchor-eval
observations per arm; strict ties fail).

Predeclared PASS gates (no tuning):
- primary picks match J72 anchor-sweep neutral picks identically
- primary total - single_anchor total >= 80 / 1840
- primary improves strictly over single_anchor on >= 24 / 40 anchors
"""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments import anchor_sweep, anonymous_axis, multitoken
from experiments.capital_axis import rank_pair
from experiments.name_context import sha256_file
from experiments.piece_length import shared_subwords
from experiments.relation_cue import load_prompts_npz
from experiments.relations import ROOT
from tools.ro02_harvest import cues

SEED = anonymous_axis.SEED
CONTROLS = ("single_anchor",)
ARMS = ("primary",) + CONTROLS
J72_RESULTS_PATH = ROOT / "notes/results/anchor-sweep.json"


def evaluate(prompt_vecs, lengths, training, eval_groups, seed=SEED, j72_neutral_picks=None):
    train_pairs = [g for g in training if g[3] != "-"]
    eval_pairs = [g for g in eval_groups if g[3] != "-"]

    unordered = anonymous_axis.build_unordered_pairs(train_pairs, seed=seed)

    # Fit unoriented association axis ONCE on the 40 anonymous training pairs.
    # Association cue ONLY: no capital cue prompts are accessed here.
    tr_asc_left = jnp.stack(
        [jnp.asarray(prompt_vecs[cues.prompt(c, l, "association")], dtype=jnp.float32) for c, l, r, _ in unordered]
    )
    tr_asc_right = jnp.stack(
        [jnp.asarray(prompt_vecs[cues.prompt(c, r, "association")], dtype=jnp.float32) for c, l, r, _ in unordered]
    )
    raw_asc_dir, asc_top_eval = anchor_sweep.fit_unoriented_axis(tr_asc_left, tr_asc_right)

    train_lookup = {(g[0], frozenset((g[1], g[3]))) for g in train_pairs}

    eval_meta = []
    eval_asc_c0 = []
    eval_asc_c1 = []
    cap_idx_list = []
    exact_hits = 0

    for g in eval_pairs:
        country, capital, _, other = g
        cands = sorted([capital, other])
        cap_idx = cands.index(capital)
        in_lookup = (country, frozenset(cands)) in train_lookup
        if in_lookup:
            exact_hits += 1
        len_cap = lengths[capital]
        len_oth = lengths[other]
        eval_meta.append(
            dict(
                country=country,
                capital=capital,
                other=other,
                candidates=cands,
                capital_idx=cap_idx,
                exact_lookup_hit=in_lookup,
                equal_token_count=(len_cap == len_oth),
            )
        )
        c0, c1 = cands
        eval_asc_c0.append(jnp.asarray(prompt_vecs[cues.prompt(country, c0, "association")], dtype=jnp.float32))
        eval_asc_c1.append(jnp.asarray(prompt_vecs[cues.prompt(country, c1, "association")], dtype=jnp.float32))
        cap_idx_list.append(cap_idx)

    v_asc_c0 = jnp.stack(eval_asc_c0)
    v_asc_c1 = jnp.stack(eval_asc_c1)

    sorted_train = sorted(train_pairs, key=lambda g: g[0])

    margins = {arm: [] for arm in ARMS}
    picks = {arm: [] for arm in ARMS}
    anchor_summaries = []

    n_anchors = len(sorted_train)
    n_eval = len(eval_pairs)
    total_obs = n_anchors * n_eval

    correct_matrix = {arm: np.zeros((n_anchors, n_eval), dtype=bool) for arm in ARMS}

    for a_idx, g in enumerate(sorted_train):
        anc_country, anc_cap, _, anc_oth = g
        anc_asc_pos = jnp.asarray(prompt_vecs[cues.prompt(anc_country, anc_cap, "association")], dtype=jnp.float32)
        anc_asc_neg = jnp.asarray(prompt_vecs[cues.prompt(anc_country, anc_oth, "association")], dtype=jnp.float32)

        d_primary, asc_flipped, asc_zero, asc_anc_margin = anchor_sweep.orient_axis(
            raw_asc_dir, anc_asc_pos, anc_asc_neg
        )
        d_single = anchor_sweep.single_anchor_direction(anc_asc_pos, anc_asc_neg)

        arm_vecs = {
            "primary": (v_asc_c0, v_asc_c1, d_primary),
            "single_anchor": (v_asc_c0, v_asc_c1, d_single),
        }

        anc_totals = {}
        for arm in ARMS:
            vc0, vc1, d_vec = arm_vecs[arm]
            s0_arr = np.asarray(vc0 @ d_vec)
            s1_arr = np.asarray(vc1 @ d_vec)
            row_margins = []
            row_picks = []
            for e_idx in range(n_eval):
                s0 = float(s0_arr[e_idx])
                s1 = float(s1_arr[e_idx])
                idx = rank_pair(s0, s1)
                cap_idx = cap_idx_list[e_idx]
                margin = (s0 - s1) if cap_idx == 0 else (s1 - s0)
                row_picks.append(idx)
                row_margins.append(round(margin, 6))
                correct_matrix[arm][a_idx, e_idx] = (idx == cap_idx)
            picks[arm].append(row_picks)
            margins[arm].append(row_margins)
            anc_totals[arm] = int(correct_matrix[arm][a_idx].sum())

        anchor_summaries.append(
            dict(
                country=anc_country,
                capital=anc_cap,
                other=anc_oth,
                neutral_flipped=asc_flipped,
                neutral_zero_projection=asc_zero,
                neutral_anchor_margin=asc_anc_margin,
                totals=anc_totals,
            )
        )

    totals = {arm: int(correct_matrix[arm].sum()) for arm in ARMS}
    per_anchor_stats = {}
    for arm in ARMS:
        counts = correct_matrix[arm].sum(axis=1)
        per_anchor_stats[arm] = dict(
            min=int(counts.min()),
            median=float(np.median(counts)),
            max=int(counts.max()),
        )

    prim_m = correct_matrix["primary"]
    ctrl_m = correct_matrix["single_anchor"]
    prim_counts = prim_m.sum(axis=1)
    ctrl_counts = ctrl_m.sum(axis=1)
    gains = int((prim_m & ~ctrl_m).sum())
    losses = int((ctrl_m & ~prim_m).sum())
    paired_vs = dict(
        single_anchor=dict(gains=gains, losses=losses, net=gains - losses)
    )
    anchor_comparisons = dict(
        single_anchor=dict(
            improving=int((prim_counts > ctrl_counts).sum()),
            tied=int((prim_counts == ctrl_counts).sum()),
            regressing=int((prim_counts < ctrl_counts).sum()),
        )
    )

    sign_consistency = dict(
        neutral=dict(
            kept=sum(not a["neutral_flipped"] and not a["neutral_zero_projection"] for a in anchor_summaries),
            flipped=sum(a["neutral_flipped"] for a in anchor_summaries),
            zero_projection=sum(a["neutral_zero_projection"] for a in anchor_summaries),
        )
    )

    matches_j72 = (picks["primary"] == j72_neutral_picks) if j72_neutral_picks is not None else False
    checks = dict(
        matches_j72_neutral_picks=bool(matches_j72),
        beats_single_by_80=paired_vs["single_anchor"]["net"] >= 80,
        improves_on_at_least_24_anchors=anchor_comparisons["single_anchor"]["improving"] >= 24,
    )

    return dict(
        n_anchors=n_anchors,
        n_eval_pairs=n_eval,
        total_observations=total_obs,
        unoriented_axis=dict(neutral_top_eigenvalue=asc_top_eval),
        exact_lookup=dict(hits=exact_hits, total=n_eval),
        totals=totals,
        per_anchor_stats=per_anchor_stats,
        paired_primary_vs=paired_vs,
        anchor_comparisons=anchor_comparisons,
        sign_consistency=sign_consistency,
        gates=dict(passed=all(checks.values()), checks=checks),
        anchors=anchor_summaries,
        eval_pairs=eval_meta,
        schema=dict(
            picks="dict[arm] -> list[anchor_idx][eval_idx] in {0, 1, -1} (0=candidates[0], 1=candidates[1], -1=tie)",
            margins="dict[arm] -> list[anchor_idx][eval_idx] = score(capital) - score(other), rounded to 6 decimals",
        ),
        picks=picks,
        margins=margins,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=ROOT / ".data")
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    pairs_path = data_root / "relation-cue" / "pairs.npz"

    pieces, _, training, groups = multitoken.data(data_root)
    lengths = {w: len(seqs[0]) for w, seqs in pieces.items()}
    train_names = sorted({w for g in training for w in g if w != "-"})
    eval_names = sorted({w for g in groups for w in g if w != "-"})

    assert len(training) == 40, f"expected 40 training groups, got {len(training)}"
    assert len(groups) == 55, f"expected 55 eval groups, got {len(groups)}"
    assert not (set(train_names) & set(eval_names)), "overlapping full entity names"

    train_pairs = [g for g in training if g[3] != "-"]
    eval_pairs = [g for g in groups if g[3] != "-"]
    assert len(train_pairs) == 40, f"expected 40 training pairs, got {len(train_pairs)}"
    assert len(eval_pairs) == 46, f"expected 46 eval pairs, got {len(eval_pairs)}"

    expected_prompts = cues.manifest(training, groups)
    all_prompt_vecs = load_prompts_npz(pairs_path, expected_prompts)

    # Filter strictly to association prompts so no capital cue vectors reach evaluate().
    assoc_prompts = {
        cues.prompt(g[0], c, "association"): all_prompt_vecs[cues.prompt(g[0], c, "association")]
        for g in train_pairs + eval_pairs
        for c in (g[1], g[3])
    }

    j72 = json.loads(J72_RESULTS_PATH.read_text())
    j72_sha = j72["export_file_sha256"]
    actual_sha = sha256_file(pairs_path)
    assert actual_sha == j72_sha, f"cache sha256 mismatch: {actual_sha} != {j72_sha}"
    j72_neutral_picks = j72["picks"]["neutral"]

    result = evaluate(
        assoc_prompts,
        lengths,
        training,
        groups,
        seed=SEED,
        j72_neutral_picks=j72_neutral_picks,
    )

    report = dict(
        seed=SEED,
        goal_rule="none",
        deterministic=True,
        planning=False,
        cue="association_only",
        train_unique_names=len(train_names),
        eval_unique_names=len(eval_names),
        disjoint_full_names=not (set(train_names) & set(eval_names)),
        shared_subwords=shared_subwords(pieces, training, groups),
        n_prompts=len(assoc_prompts),
        n_manifest_prompts=len(expected_prompts),
        export_file_sha256=actual_sha,
        device=jax.devices()[0].device_kind,
        **result,
    )

    out_path = ROOT / "notes/results/neutral-anchors.json"
    out_path.write_text(json.dumps(report, separators=(",", ":"), ensure_ascii=False) + "\n")
    size_bytes = out_path.stat().st_size

    print(
        f"device={report['device']} n_prompts={report['n_prompts']} "
        f"passed={report['gates']['passed']} json_bytes={size_bytes}"
    )
    print("sha256:", report["export_file_sha256"])
    print("unoriented_axis:", report["unoriented_axis"])
    print("exact_lookup:", report["exact_lookup"])
    print("totals:", report["totals"])
    print("per_anchor_stats:", report["per_anchor_stats"])
    print("paired_primary_vs:", json.dumps(report["paired_primary_vs"]))
    print("anchor_comparisons:", json.dumps(report["anchor_comparisons"]))
    print("sign_consistency:", json.dumps(report["sign_consistency"]))
    print("gates:", report["gates"]["checks"])


if __name__ == "__main__":
    main()

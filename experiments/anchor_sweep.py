"""Anchor-sweep probe: evaluate uniform choice of one training anchor with no selection.

R3 round 2 (J72-anchor-sweep). J71 single anchor (Australia) saturated at 46/46.
Fit unoriented capital and neutral axes once on the 40 anonymous training pairs
(reusing J71 seed 71 unordered construction and eigh fit). Then for each of the
40 training countries independently, orient each axis using only that country's
labeled anchor in the corresponding cue (zero projection => zero vector => ties),
and build the single-anchor capital direction using that labeled example alone.

Score all 46 disjoint J20 eval pairs per anchor (40 x 46 = 1840 anchor-eval
observations per arm; strict ties fail):
- primary: capital question scored with oriented primary (capital) axis.
- single_anchor: capital question scored with that anchor's own direction.
- wrong_country: wrong-country capital question (cyclic shift) scored with
  oriented primary axis.
- neutral: association question scored with neutral axis under its own
  orientation from that anchor.

Predeclared PASS gates (no tuning):
- primary total >= 1680 / 1840
- primary total - single_anchor total >= 40
- primary total - neutral total >= 120
- primary total - wrong_country total >= 120
"""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments import anonymous_axis, multitoken
from experiments.capital_axis import rank_pair, score_dot
from experiments.name_context import sha256_file
from experiments.piece_length import shared_subwords
from experiments.relation_cue import load_prompts_npz
from experiments.relations import ROOT
from tools.ro02_harvest import cues

SEED = anonymous_axis.SEED
CONTROLS = ("single_anchor", "neutral", "wrong_country")
ARMS = ("primary",) + CONTROLS


def fit_unoriented_axis(left_vecs, right_vecs):
    """Fit an unoriented unit axis from unordered pair differences via eigh(X @ X.T)."""
    x = jnp.asarray(left_vecs, dtype=jnp.float32) - jnp.asarray(right_vecs, dtype=jnp.float32)
    gram = x @ x.T
    evals, evecs = jnp.linalg.eigh(gram)
    top_eval = float(evals[-1])
    top_evec = evecs[:, -1]
    raw_dir = x.T @ top_evec
    norm = jnp.maximum(jnp.linalg.norm(raw_dir), 1e-12)
    return raw_dir / norm, top_eval


def orient_axis(raw_dir, anchor_pos, anchor_neg):
    """Orient an unoriented axis using a single labeled anchor.

    Zero projection returns a zero direction so all eval scores tie (strict ties fail).
    """
    raw_dir = jnp.asarray(raw_dir, dtype=jnp.float32)
    anchor_diff = jnp.asarray(anchor_pos, dtype=jnp.float32) - jnp.asarray(anchor_neg, dtype=jnp.float32)
    anchor_dot = float(jnp.dot(anchor_diff, raw_dir))
    if anchor_dot == 0.0:
        return jnp.zeros_like(raw_dir), False, True, 0.0
    flipped = anchor_dot < 0.0
    direction = -raw_dir if flipped else raw_dir
    margin = -anchor_dot if flipped else anchor_dot
    return direction, flipped, False, float(margin)


def single_anchor_direction(anchor_pos, anchor_neg):
    """Unit difference direction from a single labeled pair (zero if identical)."""
    diff = jnp.asarray(anchor_pos, dtype=jnp.float32) - jnp.asarray(anchor_neg, dtype=jnp.float32)
    norm = float(jnp.linalg.norm(diff))
    if norm == 0.0:
        return jnp.zeros_like(diff)
    return diff / norm


def evaluate(prompt_vecs, lengths, training, eval_groups, seed=SEED):
    train_pairs = [g for g in training if g[3] != "-"]
    eval_pairs = [g for g in eval_groups if g[3] != "-"]

    unordered = anonymous_axis.build_unordered_pairs(train_pairs, seed=seed)

    # Fit unoriented capital and neutral axes ONCE on the 40 anonymous training pairs.
    tr_cap_left = jnp.stack([jnp.asarray(prompt_vecs[cues.prompt(c, l, "capital")], dtype=jnp.float32) for c, l, r, _ in unordered])
    tr_cap_right = jnp.stack([jnp.asarray(prompt_vecs[cues.prompt(c, r, "capital")], dtype=jnp.float32) for c, l, r, _ in unordered])
    raw_cap_dir, cap_top_eval = fit_unoriented_axis(tr_cap_left, tr_cap_right)

    tr_asc_left = jnp.stack([jnp.asarray(prompt_vecs[cues.prompt(c, l, "association")], dtype=jnp.float32) for c, l, r, _ in unordered])
    tr_asc_right = jnp.stack([jnp.asarray(prompt_vecs[cues.prompt(c, r, "association")], dtype=jnp.float32) for c, l, r, _ in unordered])
    raw_asc_dir, asc_top_eval = fit_unoriented_axis(tr_asc_left, tr_asc_right)

    train_lookup = {(g[0], frozenset((g[1], g[3]))) for g in train_pairs}
    wrong_eval = cues.wrong_countries(eval_groups)

    eval_meta = []
    eval_cap_c0 = []
    eval_cap_c1 = []
    eval_asc_c0 = []
    eval_asc_c1 = []
    eval_wrg_c0 = []
    eval_wrg_c1 = []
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
                wrong_country_name=wrong_eval[country],
                candidates=cands,
                capital_idx=cap_idx,
                exact_lookup_hit=in_lookup,
                equal_token_count=(len_cap == len_oth),
            )
        )
        c0, c1 = cands
        eval_cap_c0.append(jnp.asarray(prompt_vecs[cues.prompt(country, c0, "capital")], dtype=jnp.float32))
        eval_cap_c1.append(jnp.asarray(prompt_vecs[cues.prompt(country, c1, "capital")], dtype=jnp.float32))
        eval_asc_c0.append(jnp.asarray(prompt_vecs[cues.prompt(country, c0, "association")], dtype=jnp.float32))
        eval_asc_c1.append(jnp.asarray(prompt_vecs[cues.prompt(country, c1, "association")], dtype=jnp.float32))
        eval_wrg_c0.append(jnp.asarray(prompt_vecs[cues.prompt(wrong_eval[country], c0, "capital")], dtype=jnp.float32))
        eval_wrg_c1.append(jnp.asarray(prompt_vecs[cues.prompt(wrong_eval[country], c1, "capital")], dtype=jnp.float32))
        cap_idx_list.append(cap_idx)

    v_cap_c0 = jnp.stack(eval_cap_c0)
    v_cap_c1 = jnp.stack(eval_cap_c1)
    v_asc_c0 = jnp.stack(eval_asc_c0)
    v_asc_c1 = jnp.stack(eval_asc_c1)
    v_wrg_c0 = jnp.stack(eval_wrg_c0)
    v_wrg_c1 = jnp.stack(eval_wrg_c1)

    # Sort anchors deterministically by country name for reproducibility.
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
        anc_cap_pos = jnp.asarray(prompt_vecs[cues.prompt(anc_country, anc_cap, "capital")], dtype=jnp.float32)
        anc_cap_neg = jnp.asarray(prompt_vecs[cues.prompt(anc_country, anc_oth, "capital")], dtype=jnp.float32)
        anc_asc_pos = jnp.asarray(prompt_vecs[cues.prompt(anc_country, anc_cap, "association")], dtype=jnp.float32)
        anc_asc_neg = jnp.asarray(prompt_vecs[cues.prompt(anc_country, anc_oth, "association")], dtype=jnp.float32)

        d_primary, cap_flipped, cap_zero, cap_anc_margin = orient_axis(raw_cap_dir, anc_cap_pos, anc_cap_neg)
        d_neutral, asc_flipped, asc_zero, asc_anc_margin = orient_axis(raw_asc_dir, anc_asc_pos, anc_asc_neg)
        d_single = single_anchor_direction(anc_cap_pos, anc_cap_neg)

        arm_vecs = {
            "primary": (v_cap_c0, v_cap_c1, d_primary),
            "single_anchor": (v_cap_c0, v_cap_c1, d_single),
            "neutral": (v_asc_c0, v_asc_c1, d_neutral),
            "wrong_country": (v_wrg_c0, v_wrg_c1, d_primary),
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
                capital_flipped=cap_flipped,
                capital_zero_projection=cap_zero,
                capital_anchor_margin=cap_anc_margin,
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

    paired_vs = {}
    anchor_comparisons = {}
    prim_m = correct_matrix["primary"]
    prim_counts = prim_m.sum(axis=1)
    for ctrl in CONTROLS:
        ctrl_m = correct_matrix[ctrl]
        ctrl_counts = ctrl_m.sum(axis=1)
        gains = int((prim_m & ~ctrl_m).sum())
        losses = int((ctrl_m & ~prim_m).sum())
        paired_vs[ctrl] = dict(gains=gains, losses=losses, net=gains - losses)
        anchor_comparisons[ctrl] = dict(
            improving=int((prim_counts > ctrl_counts).sum()),
            tied=int((prim_counts == ctrl_counts).sum()),
            regressing=int((prim_counts < ctrl_counts).sum()),
        )

    sign_consistency = dict(
        capital=dict(
            kept=sum(not a["capital_flipped"] and not a["capital_zero_projection"] for a in anchor_summaries),
            flipped=sum(a["capital_flipped"] for a in anchor_summaries),
            zero_projection=sum(a["capital_zero_projection"] for a in anchor_summaries),
        ),
        neutral=dict(
            kept=sum(not a["neutral_flipped"] and not a["neutral_zero_projection"] for a in anchor_summaries),
            flipped=sum(a["neutral_flipped"] for a in anchor_summaries),
            zero_projection=sum(a["neutral_zero_projection"] for a in anchor_summaries),
        ),
    )

    checks = dict(
        primary_at_least_1680=totals["primary"] >= 1680,
        beats_single_anchor_by_40=paired_vs["single_anchor"]["net"] >= 40,
        beats_neutral_by_120=paired_vs["neutral"]["net"] >= 120,
        beats_wrong_country_by_120=paired_vs["wrong_country"]["net"] >= 120,
    )

    return dict(
        n_anchors=n_anchors,
        n_eval_pairs=n_eval,
        total_observations=total_obs,
        unoriented_axes=dict(
            capital_top_eigenvalue=cap_top_eval,
            neutral_top_eigenvalue=asc_top_eval,
        ),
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
    prompt_vecs = load_prompts_npz(pairs_path, expected_prompts)

    result = evaluate(prompt_vecs, lengths, training, groups, seed=SEED)

    report = dict(
        seed=SEED,
        goal_rule="none",
        deterministic=True,
        planning=False,
        train_unique_names=len(train_names),
        eval_unique_names=len(eval_names),
        disjoint_full_names=not (set(train_names) & set(eval_names)),
        shared_subwords=shared_subwords(pieces, training, groups),
        n_prompts=len(expected_prompts),
        export_file_sha256=sha256_file(pairs_path),
        device=jax.devices()[0].device_kind,
        **result,
    )

    out_path = ROOT / "notes/results/anchor-sweep.json"
    out_path.write_text(json.dumps(report, separators=(",", ":"), ensure_ascii=False) + "\n")
    size_bytes = out_path.stat().st_size

    print(f"device={report['device']} n_prompts={report['n_prompts']} passed={report['gates']['passed']} json_bytes={size_bytes}")
    print("sha256:", report["export_file_sha256"])
    print("unoriented_axes:", report["unoriented_axes"])
    print("exact_lookup:", report["exact_lookup"])
    print("totals:", report["totals"])
    print("per_anchor_stats:", report["per_anchor_stats"])
    print("paired_primary_vs:", json.dumps(report["paired_primary_vs"]))
    print("anchor_comparisons:", json.dumps(report["anchor_comparisons"]))
    print("sign_consistency:", json.dumps(report["sign_consistency"]))
    print("gates:", report["gates"]["checks"])
    aus = next(a for a in report["anchors"] if a["country"] == "Australia")
    print("Australia:", json.dumps(aus))


if __name__ == "__main__":
    main()

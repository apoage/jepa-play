"""Pair-control probe: does within-country pairing matter for the anonymous axis?

R3 attribution (J74-pair-control). J73 known pooled total is 1568/1840 vs
single_anchor 1340/1840. This probe tests whether matching the two candidate
vectors from the same country during anonymous axis fitting improves over
regrouping exactly the same 80 association vectors.

Reuses J71 seed 71 unordered training sides and J72/J73 helpers.
- Keep the 40 left association vectors fixed.
- Rotate the 40 right association vectors by every cyclic shift 0..39 on the
  same order: shift 0 reproduces J73, and shifts 1..39 always break country
  pairing (all 40 training countries are distinct).
- For each shift, fit an unoriented anonymous axis per J73, then independently
  orient it with each ORIGINAL labeled association anchor, and score the same
  46 eval pairs (strict ties fail).

Predeclared PASS gates (no selection):
- shift 0 picks match J73 primary picks identically
- shift 0 total - mean(broken totals 1..39) >= 80
- shift 0 total strictly beats >= 36 / 39 broken shifts
"""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments import anchor_sweep, anonymous_axis, multitoken, neutral_anchors
from experiments.capital_axis import rank_pair
from experiments.name_context import sha256_file
from experiments.piece_length import shared_subwords
from experiments.relation_cue import load_prompts_npz
from experiments.relations import ROOT
from tools.ro02_harvest import cues

SEED = neutral_anchors.SEED
J73_RESULTS_PATH = ROOT / "notes/results/neutral-anchors.json"
TIE_SYMBOL = "-"


def _pick_char(pick_idx):
    if pick_idx == 0:
        return "0"
    if pick_idx == 1:
        return "1"
    return TIE_SYMBOL


def _picks_matrix_to_strings(picks_matrix):
    """Convert list[anchor_idx][eval_idx] in {0,1,-1} to list[str]."""
    return ["".join(_pick_char(p) for p in row) for row in picks_matrix]


def evaluate(prompt_vecs, training, eval_groups, seed=SEED, j73_primary_picks=None):
    train_pairs = [g for g in training if g[3] != "-"]
    eval_pairs = [g for g in eval_groups if g[3] != "-"]

    unordered = anonymous_axis.build_unordered_pairs(train_pairs, seed=seed)
    n_shifts = len(unordered)
    left_countries = [c for c, _, _, _ in unordered]
    right_countries = [c for c, _, _, _ in unordered]

    tr_left_all = jnp.stack(
        [jnp.asarray(prompt_vecs[cues.prompt(c, l, "association")], dtype=jnp.float32) for c, l, r, _ in unordered]
    )
    tr_right_base = jnp.stack(
        [jnp.asarray(prompt_vecs[cues.prompt(c, r, "association")], dtype=jnp.float32) for c, l, r, _ in unordered]
    )

    eval_meta = []
    eval_asc_c0 = []
    eval_asc_c1 = []
    cap_idx_list = []
    for g in eval_pairs:
        country, capital, _, other = g
        cands = sorted([capital, other])
        cap_idx = cands.index(capital)
        eval_meta.append(
            dict(
                country=country,
                capital=capital,
                other=other,
                candidates=cands,
                capital_idx=cap_idx,
            )
        )
        c0, c1 = cands
        eval_asc_c0.append(jnp.asarray(prompt_vecs[cues.prompt(country, c0, "association")], dtype=jnp.float32))
        eval_asc_c1.append(jnp.asarray(prompt_vecs[cues.prompt(country, c1, "association")], dtype=jnp.float32))
        cap_idx_list.append(cap_idx)

    v_asc_c0 = jnp.stack(eval_asc_c0)
    v_asc_c1 = jnp.stack(eval_asc_c1)

    sorted_train = sorted(train_pairs, key=lambda g: g[0])
    n_anchors = len(sorted_train)
    n_eval = len(eval_pairs)
    total_obs = n_anchors * n_eval

    # Original labeled anchors (unchanged across all shifts).
    anchor_vecs = [
        (
            jnp.asarray(prompt_vecs[cues.prompt(g[0], g[1], "association")], dtype=jnp.float32),
            jnp.asarray(prompt_vecs[cues.prompt(g[0], g[3], "association")], dtype=jnp.float32),
        )
        for g in sorted_train
    ]

    shift_totals = []
    shift_per_anchor_counts = []
    shift_picks = []
    shift_top_eigenvalues = []
    shift_zero_projections = []
    shift_matched_pairs = []

    for shift in range(n_shifts):
        idx_right = [(i + shift) % n_shifts for i in range(n_shifts)]
        matched = sum(left_countries[i] == right_countries[idx_right[i]] for i in range(n_shifts))
        shift_matched_pairs.append(int(matched))

        tr_right_shifted = tr_right_base[jnp.asarray(idx_right, dtype=jnp.int32)]
        raw_dir, top_eval = anchor_sweep.fit_unoriented_axis(tr_left_all, tr_right_shifted)
        shift_top_eigenvalues.append(float(top_eval))

        per_anchor_counts = []
        picks_rows = []
        zero_proj_count = 0

        for a_idx in range(n_anchors):
            anc_pos, anc_neg = anchor_vecs[a_idx]
            d_vec, _, is_zero, _ = anchor_sweep.orient_axis(raw_dir, anc_pos, anc_neg)
            if is_zero:
                zero_proj_count += 1
            s0_arr = np.asarray(v_asc_c0 @ d_vec)
            s1_arr = np.asarray(v_asc_c1 @ d_vec)
            row_chars = []
            correct_count = 0
            for e_idx in range(n_eval):
                idx = rank_pair(float(s0_arr[e_idx]), float(s1_arr[e_idx]))
                row_chars.append(_pick_char(idx))
                if idx == cap_idx_list[e_idx]:
                    correct_count += 1
            picks_rows.append("".join(row_chars))
            per_anchor_counts.append(int(correct_count))

        shift_totals.append(int(sum(per_anchor_counts)))
        shift_per_anchor_counts.append(per_anchor_counts)
        shift_picks.append(picks_rows)
        shift_zero_projections.append(int(zero_proj_count))

    shift0_total = shift_totals[0]
    broken_totals = shift_totals[1:]
    broken_arr = np.asarray(broken_totals, dtype=np.float64)
    broken_stats = dict(
        count=len(broken_totals),
        min=int(broken_arr.min()) if len(broken_totals) else 0,
        max=int(broken_arr.max()) if len(broken_totals) else 0,
        mean=float(broken_arr.mean()) if len(broken_totals) else 0.0,
        median=float(np.median(broken_arr)) if len(broken_totals) else 0.0,
        diff_shift0_minus_mean=float(shift0_total - broken_arr.mean()) if len(broken_totals) else 0.0,
        shift0_strictly_beats=int(sum(shift0_total > t for t in broken_totals)),
        shift0_ties=int(sum(shift0_total == t for t in broken_totals)),
        shift0_loses=int(sum(shift0_total < t for t in broken_totals)),
    )

    if j73_primary_picks is not None:
        expected_j73_strings = _picks_matrix_to_strings(j73_primary_picks)
        matches_j73 = shift_picks[0] == expected_j73_strings
    else:
        matches_j73 = False

    checks = dict(
        matches_j73_picks=bool(matches_j73),
        exceeds_broken_mean_by_80=broken_stats["diff_shift0_minus_mean"] >= 80.0,
        strictly_beats_at_least_36_of_39=broken_stats["shift0_strictly_beats"] >= 36,
    )

    return dict(
        n_shifts=n_shifts,
        n_anchors=n_anchors,
        n_eval_pairs=n_eval,
        total_observations=total_obs,
        shift_matched_pairs=shift_matched_pairs,
        shift_totals=shift_totals,
        shift_per_anchor_counts=shift_per_anchor_counts,
        shift_top_eigenvalues=shift_top_eigenvalues,
        shift_zero_projections=shift_zero_projections,
        broken_stats=broken_stats,
        gates=dict(passed=all(checks.values()), checks=checks),
        eval_pairs=eval_meta,
        schema=dict(
            shift_picks="list[shift_idx][anchor_idx] -> string of len n_eval with '0'=candidates[0], '1'=candidates[1], '-'=tie",
            shift_per_anchor_counts="list[shift_idx][anchor_idx] -> int correct out of n_eval",
            shift_totals="list[shift_idx] -> int correct out of total_observations",
        ),
        shift_picks=shift_picks,
    )


def main():
    parser = argparse.ArgumentParser()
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

    train_pairs = [g for g in training if g[3] != "-"]
    eval_pairs = [g for g in groups if g[3] != "-"]
    assert len(train_pairs) == 40, f"expected 40 training pairs, got {len(train_pairs)}"
    assert len(eval_pairs) == 46, f"expected 46 eval pairs, got {len(eval_pairs)}"

    expected_prompts = cues.manifest(training, groups)
    all_prompt_vecs = load_prompts_npz(pairs_path, expected_prompts)

    # Filter strictly to association prompts only.
    assoc_prompts = {
        cues.prompt(g[0], c, "association"): all_prompt_vecs[cues.prompt(g[0], c, "association")]
        for g in train_pairs + eval_pairs
        for c in (g[1], g[3])
    }

    j73 = json.loads(J73_RESULTS_PATH.read_text())
    actual_sha = sha256_file(pairs_path)
    assert actual_sha == j73["export_file_sha256"], (
        f"cache sha256 mismatch: {actual_sha} != {j73['export_file_sha256']}"
    )

    result = evaluate(
        assoc_prompts,
        training,
        groups,
        seed=SEED,
        j73_primary_picks=j73["picks"]["primary"],
    )

    j73_single_total = int(j73["totals"]["single_anchor"])
    broken = result["broken_stats"]
    comparison_vs_j73_single = dict(
        j73_single_total=j73_single_total,
        shift0_minus_single=result["shift_totals"][0] - j73_single_total,
        broken_mean_minus_single=broken["mean"] - j73_single_total,
        broken_above_single=int(sum(t > j73_single_total for t in result["shift_totals"][1:])),
        broken_tied_single=int(sum(t == j73_single_total for t in result["shift_totals"][1:])),
        broken_below_single=int(sum(t < j73_single_total for t in result["shift_totals"][1:])),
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
        comparison_vs_j73_single=comparison_vs_j73_single,
        **result,
    )

    out_path = ROOT / "notes/results/pair-control.json"
    out_path.write_text(json.dumps(report, separators=(",", ":"), ensure_ascii=False) + "\n")
    size_bytes = out_path.stat().st_size

    print(
        f"device={report['device']} n_prompts={report['n_prompts']} "
        f"passed={report['gates']['passed']} json_bytes={size_bytes}"
    )
    print("sha256:", report["export_file_sha256"])
    print("shift0_total:", report["shift_totals"][0])
    print("broken_stats:", report["broken_stats"])
    print("comparison_vs_j73_single:", report["comparison_vs_j73_single"])
    print("gates:", report["gates"]["checks"])


if __name__ == "__main__":
    main()

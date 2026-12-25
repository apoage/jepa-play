"""Blind-pairs probe: can anonymous association vectors recover training groups?

R3 attribution test (J75-blind-pairs). Removes the supplied training pairing from J74.
Shuffles all 80 unit association training vectors together using numpy
default_rng(75).permutation() of the lexicographically sorted prompt list.
Gives the matcher ONLY the (80, d) matrix — no names, labels, indices, or side info.

Matcher (greedy):
  Computes the JAX Gram matrix (cosine similarity on unit-normalized rows) and
  greedily selects the highest-cosine unused edge (i, j) with i < j until a
  perfect matching of 40 pairs is formed. Ties are broken by lexicographic order
  of shuffled positions (i, j).

Control (random_adjacent):
  Adjacent pairs (0, 1), (2, 3), ..., (78, 79) on the identical shuffle.

For each matching, fits the J72 unoriented anonymous axis BEFORE revealing any
anchor. Then independently orients the axis with each original labeled association
anchor and scores the supplied 46 J20 eval pairs per J73 (strict ties fail).

Predeclared PASS gates (no tuning):
- recovered exact training groups >= 20 / 40
- greedy total >= 1488 / 1840
- greedy total - random_adjacent total >= 80
- greedy total - J73 single_anchor total (1340) >= 80
"""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments import anchor_sweep, multitoken
from experiments.capital_axis import rank_pair
from experiments.name_context import sha256_file
from experiments.piece_length import shared_subwords
from experiments.relation_cue import load_prompts_npz
from experiments.relations import ROOT
from tools.ro02_harvest import cues

SEED = 75
J73_RESULTS_PATH = ROOT / "notes/results/neutral-anchors.json"
J74_RESULTS_PATH = ROOT / "notes/results/pair-control.json"
ARMS = ("greedy", "random_adjacent")


def greedy_pair_match(matrix):
    """Greedily match rows of (n, d) matrix into n/2 disjoint pairs by max cosine.

    Takes ONLY the numeric matrix — no names, labels, indices, or side info.
    Uses JAX Gram matrix. Ties broken lexicographically by (i, j) with i < j.
    """
    x = jnp.asarray(matrix, dtype=jnp.float32)
    n = int(x.shape[0])
    assert x.ndim == 2 and n % 2 == 0, f"expected even 2D matrix, got {x.shape}"

    norms = jnp.linalg.norm(x, axis=1, keepdims=True)
    x_unit = jnp.where(norms > 0, x / jnp.maximum(norms, 1e-12), 0.0)
    gram = np.asarray(x_unit @ x_unit.T, dtype=np.float32)

    # Mask lower triangle and diagonal so only upper-triangle (i < j) edges compete.
    used = np.zeros(n, dtype=bool)
    triu_mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    pairs = []
    for _ in range(n // 2):
        avail = triu_mask & (~used[:, None]) & (~used[None, :])
        scores = np.where(avail, gram, -np.inf)
        # Row-major argmax picks smallest flattened index on ties => lex (i, j).
        flat_idx = int(np.argmax(scores))
        i, j = divmod(flat_idx, n)
        pairs.append((int(i), int(j)))
        used[i] = True
        used[j] = True
    return pairs


def random_adjacent_match(n):
    """Control matching: adjacent pairs (0, 1), (2, 3), ... on the same shuffle."""
    assert n % 2 == 0, f"expected even n, got {n}"
    return [(i, i + 1) for i in range(0, n, 2)]


def score_matching(x_shuffled, pairs, anchor_vecs, eval_c0, eval_c1, cap_idx_list):
    """Fit J72 anonymous axis on pairs before revealing anchors, then orient & score."""
    idx_left = jnp.asarray([i for i, _ in pairs], dtype=jnp.int32)
    idx_right = jnp.asarray([j for _, j in pairs], dtype=jnp.int32)
    tr_left = x_shuffled[idx_left]
    tr_right = x_shuffled[idx_right]
    raw_dir, top_eval = anchor_sweep.fit_unoriented_axis(tr_left, tr_right)

    n_anchors = len(anchor_vecs)
    n_eval = len(cap_idx_list)
    picks = []
    margins = []
    correct = np.zeros((n_anchors, n_eval), dtype=bool)
    anchor_meta = []

    for a_idx, (anc_pos, anc_neg) in enumerate(anchor_vecs):
        d_vec, flipped, zero_proj, anc_margin = anchor_sweep.orient_axis(raw_dir, anc_pos, anc_neg)
        s0_arr = np.asarray(eval_c0 @ d_vec)
        s1_arr = np.asarray(eval_c1 @ d_vec)
        row_picks = []
        row_margins = []
        for e_idx in range(n_eval):
            s0 = float(s0_arr[e_idx])
            s1 = float(s1_arr[e_idx])
            pick = rank_pair(s0, s1)
            cap_idx = cap_idx_list[e_idx]
            margin = (s0 - s1) if cap_idx == 0 else (s1 - s0)
            row_picks.append(pick)
            row_margins.append(round(margin, 6))
            correct[a_idx, e_idx] = (pick == cap_idx)
        picks.append(row_picks)
        margins.append(row_margins)
        anchor_meta.append(
            dict(
                flipped=bool(flipped),
                zero_projection=bool(zero_proj),
                anchor_margin=float(anc_margin),
                total=int(correct[a_idx].sum()),
            )
        )

    counts = correct.sum(axis=1)
    return dict(
        top_eigenvalue=float(top_eval),
        total=int(correct.sum()),
        per_anchor_stats=dict(
            min=int(counts.min()),
            median=float(np.median(counts)),
            max=int(counts.max()),
        ),
        sign_consistency=dict(
            kept=sum(not a["flipped"] and not a["zero_projection"] for a in anchor_meta),
            flipped=sum(a["flipped"] for a in anchor_meta),
            zero_projection=sum(a["zero_projection"] for a in anchor_meta),
        ),
        anchor_meta=anchor_meta,
        picks=picks,
        margins=margins,
        correct=correct,
    )


def evaluate(
    prompt_vecs,
    lengths,
    training,
    eval_groups,
    seed=SEED,
    j73_supplied_total=None,
    j73_single_total=None,
    j74_broken_mean=None,
):
    train_pairs = [g for g in training if g[3] != "-"]
    eval_pairs = [g for g in eval_groups if g[3] != "-"]

    # Build lex-sorted training association prompt list (80 prompts for 40 pairs).
    prompt_to_country = {}
    prompt_list = []
    for g in train_pairs:
        country, capital, _, other = g
        for city in (capital, other):
            p = cues.prompt(country, city, "association")
            prompt_list.append(p)
            prompt_to_country[p] = country
    prompt_list.sort()
    assert len(prompt_list) == 2 * len(train_pairs)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(prompt_list))
    shuffled_prompts = [prompt_list[int(i)] for i in perm]
    shuffled_countries = [prompt_to_country[p] for p in shuffled_prompts]

    x_shuffled = jnp.stack(
        [jnp.asarray(prompt_vecs[p], dtype=jnp.float32) for p in shuffled_prompts]
    )

    # Matcher sees ONLY the numeric matrix.
    greedy_pairs = greedy_pair_match(x_shuffled)
    random_pairs = random_adjacent_match(len(shuffled_prompts))

    def _count_recovered(pairs):
        hits = 0
        for i, j in pairs:
            if shuffled_countries[i] == shuffled_countries[j]:
                hits += 1
        return hits

    greedy_recovered = _count_recovered(greedy_pairs)
    random_recovered = _count_recovered(random_pairs)

    # Prepare eval vectors and lookup coverage.
    train_lookup = {(g[0], frozenset((g[1], g[3]))) for g in train_pairs}
    eval_meta = []
    eval_c0 = []
    eval_c1 = []
    cap_idx_list = []
    exact_hits = 0
    for g in eval_pairs:
        country, capital, _, other = g
        cands = sorted([capital, other])
        cap_idx = cands.index(capital)
        in_lookup = (country, frozenset(cands)) in train_lookup
        if in_lookup:
            exact_hits += 1
        eval_meta.append(
            dict(
                country=country,
                capital=capital,
                other=other,
                candidates=cands,
                capital_idx=cap_idx,
                exact_lookup_hit=in_lookup,
                equal_token_count=(lengths[capital] == lengths[other]),
            )
        )
        c0, c1 = cands
        eval_c0.append(jnp.asarray(prompt_vecs[cues.prompt(country, c0, "association")], dtype=jnp.float32))
        eval_c1.append(jnp.asarray(prompt_vecs[cues.prompt(country, c1, "association")], dtype=jnp.float32))
        cap_idx_list.append(cap_idx)

    v_eval_c0 = jnp.stack(eval_c0)
    v_eval_c1 = jnp.stack(eval_c1)

    sorted_train = sorted(train_pairs, key=lambda g: g[0])
    anchor_vecs = [
        (
            jnp.asarray(prompt_vecs[cues.prompt(g[0], g[1], "association")], dtype=jnp.float32),
            jnp.asarray(prompt_vecs[cues.prompt(g[0], g[3], "association")], dtype=jnp.float32),
        )
        for g in sorted_train
    ]

    greedy_res = score_matching(x_shuffled, greedy_pairs, anchor_vecs, v_eval_c0, v_eval_c1, cap_idx_list)
    random_res = score_matching(x_shuffled, random_pairs, anchor_vecs, v_eval_c0, v_eval_c1, cap_idx_list)

    greedy_total = greedy_res["total"]
    random_total = random_res["total"]

    j73_single_ref = int(j73_single_total) if j73_single_total is not None else 1340
    checks = dict(
        recovered_at_least_20=greedy_recovered >= 20,
        greedy_total_at_least_1488=greedy_total >= 1488,
        beats_random_by_80=(greedy_total - random_total) >= 80,
        beats_j73_single_by_80=(greedy_total - j73_single_ref) >= 80,
    )

    n_anchors = len(sorted_train)
    n_eval = len(eval_pairs)
    total_obs = n_anchors * n_eval

    def _serialize_pairs(pairs):
        return [
            dict(
                i=i,
                j=j,
                same_country=(shuffled_countries[i] == shuffled_countries[j]),
                countries=[shuffled_countries[i], shuffled_countries[j]],
            )
            for i, j in pairs
        ]

    return dict(
        n_anchors=n_anchors,
        n_eval_pairs=n_eval,
        total_observations=total_obs,
        exact_lookup=dict(hits=exact_hits, total=n_eval),
        recovered_groups=dict(
            greedy=greedy_recovered,
            random_adjacent=random_recovered,
            total=len(train_pairs),
        ),
        totals=dict(
            greedy=greedy_total,
            random_adjacent=random_total,
            j73_supplied=j73_supplied_total,
            j73_single=j73_single_total,
            j74_broken_mean=j74_broken_mean,
        ),
        per_anchor_stats=dict(
            greedy=greedy_res["per_anchor_stats"],
            random_adjacent=random_res["per_anchor_stats"],
        ),
        unoriented_axes=dict(
            greedy_top_eigenvalue=greedy_res["top_eigenvalue"],
            random_adjacent_top_eigenvalue=random_res["top_eigenvalue"],
        ),
        sign_consistency=dict(
            greedy=greedy_res["sign_consistency"],
            random_adjacent=random_res["sign_consistency"],
        ),
        diffs=dict(
            greedy_minus_random=greedy_total - random_total,
            greedy_minus_j73_single=greedy_total - j73_single_ref,
            greedy_minus_j73_supplied=(greedy_total - j73_supplied_total) if j73_supplied_total is not None else None,
            greedy_minus_j74_broken_mean=(round(greedy_total - j74_broken_mean, 4) if j74_broken_mean is not None else None),
        ),
        gates=dict(passed=all(checks.values()), checks=checks),
        recovered_pairs=dict(
            greedy=_serialize_pairs(greedy_pairs),
            random_adjacent=_serialize_pairs(random_pairs),
        ),
        anchors=[
            dict(
                country=g[0],
                capital=g[1],
                other=g[3],
                greedy=greedy_res["anchor_meta"][idx],
                random_adjacent=random_res["anchor_meta"][idx],
            )
            for idx, g in enumerate(sorted_train)
        ],
        eval_pairs=eval_meta,
        schema=dict(
            picks="dict[arm] -> list[anchor_idx][eval_idx] in {0, 1, -1} (0=candidates[0], 1=candidates[1], -1=tie)",
        ),
        picks=dict(
            greedy=greedy_res["picks"],
            random_adjacent=random_res["picks"],
        ),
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

    j73 = json.loads(J73_RESULTS_PATH.read_text())
    j74 = json.loads(J74_RESULTS_PATH.read_text())
    actual_sha = sha256_file(pairs_path)
    assert actual_sha == j73["export_file_sha256"], "cache sha256 mismatch vs J73"
    assert actual_sha == j74["export_file_sha256"], "cache sha256 mismatch vs J74"

    j73_supplied_total = int(j73["totals"]["primary"])
    j73_single_total = int(j73["totals"]["single_anchor"])
    j74_broken_mean = float(j74["broken_stats"]["mean"])

    result = evaluate(
        assoc_prompts,
        lengths,
        training,
        groups,
        seed=SEED,
        j73_supplied_total=j73_supplied_total,
        j73_single_total=j73_single_total,
        j74_broken_mean=j74_broken_mean,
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

    out_path = ROOT / "notes/results/blind-pairs.json"
    out_path.write_text(json.dumps(report, separators=(",", ":"), ensure_ascii=False) + "\n")
    size_bytes = out_path.stat().st_size

    print(
        f"device={report['device']} n_prompts={report['n_prompts']} "
        f"passed={report['gates']['passed']} json_bytes={size_bytes}"
    )
    print("sha256:", report["export_file_sha256"])
    print("recovered_groups:", report["recovered_groups"])
    print("exact_lookup:", report["exact_lookup"])
    print("totals:", report["totals"])
    print("diffs:", report["diffs"])
    print("per_anchor_stats:", report["per_anchor_stats"])
    print("unoriented_axes:", report["unoriented_axes"])
    print("sign_consistency:", json.dumps(report["sign_consistency"]))
    print("gates:", report["gates"]["checks"])


if __name__ == "__main__":
    main()

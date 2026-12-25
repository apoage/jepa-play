"""Blind-eval probe: recover evaluation pairs and abstain on uncertain matches.

R3/R4 test (J76-blind-eval). Freezes the J75 greedy training axis (seed 75)
and the 40 individual original anchor orientations. Independently shuffles all
92 unit evaluation association vectors using numpy default_rng(76).permutation()
of the lexicographically sorted prompt list.

Gives each matcher ONLY the (92, d) numeric matrix — no metadata, labels, or
side info:
- greedy: J75 greedy max-cosine matching (all 46 edges).
- reciprocal: reciprocal unique highest-cosine neighbor edges only
  (no rematching; ties abstain; remaining vectors are GAP).
- random_adjacent: adjacent pairs (0, 1), (2, 3), ... on the identical shuffle.

Scores each accepted edge with each of the 40 frozen directed projections
(strict ties fail). A joint hit requires BOTH:
1. True pair (both vectors belong to the same country), AND
2. Capital chosen by the projection.
Wrong pairs receive zero even if a capital wins.

Predeclared PASS gates (reciprocal arm, no tuning):
- recovered true pairs >= 30 / 46
- false edges == 0
- joint hits >= 960 / 1840
- joint hits - random_adjacent joint hits >= 800
"""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments import anchor_sweep, blind_pairs, multitoken
from experiments.capital_axis import rank_pair
from experiments.name_context import sha256_file
from experiments.piece_length import shared_subwords
from experiments.relation_cue import load_prompts_npz
from experiments.relations import ROOT
from tools.ro02_harvest import cues

TRAIN_SEED = 75
EVAL_SEED = 76
J75_RESULTS_PATH = ROOT / "notes/results/blind-pairs.json"
ARMS = ("greedy", "reciprocal", "random_adjacent")


def reciprocal_nn_match(matrix):
    """Match rows of (n, d) matrix using reciprocal unique highest-cosine neighbors.

    Takes ONLY the numeric matrix — no names, labels, indices, or side info.
    Uses JAX Gram matrix on unit-normalized rows. No rematching; ties abstain.
    Returns list of accepted (i, j) edges with i < j.
    """
    x = jnp.asarray(matrix, dtype=jnp.float32)
    n = int(x.shape[0])
    assert x.ndim == 2, f"expected 2D matrix, got {x.shape}"
    if n < 2:
        return []

    norms = jnp.linalg.norm(x, axis=1, keepdims=True)
    x_unit = jnp.where(norms > 0, x / jnp.maximum(norms, 1e-12), 0.0)
    gram = np.array(x_unit @ x_unit.T, dtype=np.float32, copy=True)
    np.fill_diagonal(gram, -np.inf)

    nn = np.full(n, -1, dtype=np.int32)
    for i in range(n):
        row = gram[i]
        max_val = float(np.max(row))
        if not np.isfinite(max_val):
            continue
        best = np.flatnonzero(row == max_val)
        if best.size == 1:
            nn[i] = int(best[0])

    edges = []
    for i in range(n):
        j = int(nn[i])
        if j > i and int(nn[j]) == i:
            edges.append((i, j))
    return edges


def score_eval_edges(x_eval, edges, directed_axes, shuffled_countries, shuffled_is_capital, n_pairs_total):
    """Score accepted edges against frozen directed projections.

    Joint hit requires true pair AND capital chosen. Strict ties fail (-1).
    Wrong pairs receive zero even if a capital wins.
    """
    n_anchors = len(directed_axes)
    n_vectors = int(x_eval.shape[0])
    n_edges = len(edges)

    edge_meta = []
    true_pairs = 0
    for i, j in edges:
        same_country = shuffled_countries[i] == shuffled_countries[j]
        if same_country:
            true_pairs += 1
        cap_pos = 0 if shuffled_is_capital[i] else (1 if shuffled_is_capital[j] else -1)
        edge_meta.append(
            dict(
                i=int(i),
                j=int(j),
                same_country=bool(same_country),
                countries=[shuffled_countries[i], shuffled_countries[j]],
                capital_pos=int(cap_pos),
            )
        )

    false_edges = n_edges - true_pairs
    gap_vectors = n_vectors - 2 * n_edges
    precision = (true_pairs / n_edges) if n_edges > 0 else 0.0
    coverage = true_pairs / n_pairs_total if n_pairs_total > 0 else 0.0
    accepted_coverage = n_edges / n_pairs_total if n_pairs_total > 0 else 0.0

    picks = []
    joint_hits = 0
    per_anchor_hits = []

    if n_edges > 0:
        idx_i = jnp.asarray([i for i, _ in edges], dtype=jnp.int32)
        idx_j = jnp.asarray([j for _, j in edges], dtype=jnp.int32)
        vi = x_eval[idx_i]
        vj = x_eval[idx_j]
        for d_vec in directed_axes:
            si_arr = np.asarray(vi @ d_vec)
            sj_arr = np.asarray(vj @ d_vec)
            row_picks = []
            a_hits = 0
            for e_idx, em in enumerate(edge_meta):
                pick = rank_pair(float(si_arr[e_idx]), float(sj_arr[e_idx]))
                row_picks.append(pick)
                if em["same_country"] and pick == em["capital_pos"]:
                    a_hits += 1
            picks.append(row_picks)
            joint_hits += a_hits
            per_anchor_hits.append(a_hits)
    else:
        picks = [[] for _ in range(n_anchors)]
        per_anchor_hits = [0] * n_anchors

    cond_acc = (joint_hits / (n_anchors * n_edges)) if n_edges > 0 else 0.0
    counts = np.asarray(per_anchor_hits, dtype=np.int32)
    return dict(
        accepted_edges=int(n_edges),
        true_pairs=int(true_pairs),
        false_edges=int(false_edges),
        gap_vectors=int(gap_vectors),
        precision=round(float(precision), 6),
        coverage=round(float(coverage), 6),
        accepted_coverage=round(float(accepted_coverage), 6),
        joint_hits=int(joint_hits),
        conditional_accuracy=round(float(cond_acc), 6),
        per_anchor_stats=dict(
            min=int(counts.min()),
            median=float(np.median(counts)),
            max=int(counts.max()),
        ),
        edges=edge_meta,
        picks=picks,
    )


def evaluate(prompt_vecs, training, eval_groups, train_seed=TRAIN_SEED, eval_seed=EVAL_SEED, j75_supplied_eval=None):
    train_pairs = [g for g in training if g[3] != "-"]
    eval_pairs = [g for g in eval_groups if g[3] != "-"]

    # 1. Freeze J75 greedy training axis (seed 75) and 40 original anchor orientations.
    tr_prompt_list = sorted(
        cues.prompt(g[0], city, "association")
        for g in train_pairs
        for city in (g[1], g[3])
    )
    tr_perm = np.random.default_rng(train_seed).permutation(len(tr_prompt_list))
    tr_shuffled = [tr_prompt_list[int(i)] for i in tr_perm]
    x_train = jnp.stack([jnp.asarray(prompt_vecs[p], dtype=jnp.float32) for p in tr_shuffled])

    tr_greedy_pairs = blind_pairs.greedy_pair_match(x_train)
    idx_l = jnp.asarray([i for i, _ in tr_greedy_pairs], dtype=jnp.int32)
    idx_r = jnp.asarray([j for _, j in tr_greedy_pairs], dtype=jnp.int32)
    raw_dir, top_eval = anchor_sweep.fit_unoriented_axis(x_train[idx_l], x_train[idx_r])

    sorted_train = sorted(train_pairs, key=lambda g: g[0])
    directed_axes = []
    anchor_meta = []
    for g in sorted_train:
        anc_pos = jnp.asarray(prompt_vecs[cues.prompt(g[0], g[1], "association")], dtype=jnp.float32)
        anc_neg = jnp.asarray(prompt_vecs[cues.prompt(g[0], g[3], "association")], dtype=jnp.float32)
        d_vec, flipped, zero_proj, anc_margin = anchor_sweep.orient_axis(raw_dir, anc_pos, anc_neg)
        directed_axes.append(d_vec)
        anchor_meta.append(
            dict(
                country=g[0],
                capital=g[1],
                other=g[3],
                flipped=bool(flipped),
                zero_projection=bool(zero_proj),
                anchor_margin=float(anc_margin),
            )
        )

    # 2. Independently shuffle 92 unit evaluation association vectors (seed 76).
    ev_prompt_to_country = {}
    ev_prompt_is_cap = {}
    ev_prompt_list = []
    for g in eval_pairs:
        country, capital, _, other = g
        p_cap = cues.prompt(country, capital, "association")
        p_oth = cues.prompt(country, other, "association")
        ev_prompt_list.extend([p_cap, p_oth])
        ev_prompt_to_country[p_cap] = country
        ev_prompt_to_country[p_oth] = country
        ev_prompt_is_cap[p_cap] = True
        ev_prompt_is_cap[p_oth] = False
    ev_prompt_list.sort()
    assert len(ev_prompt_list) == 2 * len(eval_pairs)

    ev_perm = np.random.default_rng(eval_seed).permutation(len(ev_prompt_list))
    ev_shuffled_prompts = [ev_prompt_list[int(i)] for i in ev_perm]
    ev_shuffled_countries = [ev_prompt_to_country[p] for p in ev_shuffled_prompts]
    ev_shuffled_is_cap = [ev_prompt_is_cap[p] for p in ev_shuffled_prompts]

    x_eval = jnp.stack([jnp.asarray(prompt_vecs[p], dtype=jnp.float32) for p in ev_shuffled_prompts])

    # 3. Matchers see ONLY the numeric matrix.
    match_edges = dict(
        greedy=blind_pairs.greedy_pair_match(x_eval),
        reciprocal=reciprocal_nn_match(x_eval),
        random_adjacent=blind_pairs.random_adjacent_match(len(ev_shuffled_prompts)),
    )

    n_pairs_total = len(eval_pairs)
    n_anchors = len(sorted_train)
    total_obs = n_anchors * n_pairs_total

    arms_out = {}
    for arm in ARMS:
        arms_out[arm] = score_eval_edges(
            x_eval,
            match_edges[arm],
            directed_axes,
            ev_shuffled_countries,
            ev_shuffled_is_cap,
            n_pairs_total,
        )

    rec = arms_out["reciprocal"]
    rnd = arms_out["random_adjacent"]
    grd = arms_out["greedy"]

    checks = dict(
        reciprocal_true_pairs_at_least_30=rec["true_pairs"] >= 30,
        reciprocal_zero_false_edges=rec["false_edges"] == 0,
        reciprocal_joint_hits_at_least_960=rec["joint_hits"] >= 960,
        reciprocal_beats_random_by_800=(rec["joint_hits"] - rnd["joint_hits"]) >= 800,
    )

    summary = {
        arm: {
            k: arms_out[arm][k]
            for k in (
                "accepted_edges",
                "true_pairs",
                "false_edges",
                "gap_vectors",
                "precision",
                "coverage",
                "accepted_coverage",
                "joint_hits",
                "conditional_accuracy",
                "per_anchor_stats",
            )
        }
        for arm in ARMS
    }

    return dict(
        n_anchors=n_anchors,
        n_eval_pairs=n_pairs_total,
        n_eval_vectors=len(ev_shuffled_prompts),
        total_observations=total_obs,
        train_top_eigenvalue=float(top_eval),
        summary=summary,
        diffs=dict(
            reciprocal_minus_random=rec["joint_hits"] - rnd["joint_hits"],
            reciprocal_minus_greedy=rec["joint_hits"] - grd["joint_hits"],
            greedy_minus_random=grd["joint_hits"] - rnd["joint_hits"],
            reciprocal_minus_j75_supplied=(rec["joint_hits"] - j75_supplied_eval) if j75_supplied_eval is not None else None,
            greedy_minus_j75_supplied=(grd["joint_hits"] - j75_supplied_eval) if j75_supplied_eval is not None else None,
        ),
        j75_supplied_eval=j75_supplied_eval,
        gates=dict(passed=all(checks.values()), checks=checks),
        anchors=anchor_meta,
        edges={arm: arms_out[arm]["edges"] for arm in ARMS},
        schema=dict(
            picks="dict[arm] -> list[anchor_idx][edge_idx] in {0, 1, -1} (0=edge.i, 1=edge.j, -1=tie)",
        ),
        picks={arm: arms_out[arm]["picks"] for arm in ARMS},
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

    # Filter strictly to association prompts so no capital cue vectors reach evaluate().
    assoc_prompts = {
        cues.prompt(g[0], c, "association"): all_prompt_vecs[cues.prompt(g[0], c, "association")]
        for g in train_pairs + eval_pairs
        for c in (g[1], g[3])
    }

    j75 = json.loads(J75_RESULTS_PATH.read_text())
    actual_sha = sha256_file(pairs_path)
    assert actual_sha == j75["export_file_sha256"], "cache sha256 mismatch vs J75"
    j75_supplied_eval = int(j75["totals"]["greedy"])

    result = evaluate(
        assoc_prompts,
        training,
        groups,
        train_seed=TRAIN_SEED,
        eval_seed=EVAL_SEED,
        j75_supplied_eval=j75_supplied_eval,
    )

    report = dict(
        train_seed=TRAIN_SEED,
        eval_seed=EVAL_SEED,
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

    out_path = ROOT / "notes/results/blind-eval.json"
    out_path.write_text(json.dumps(report, separators=(",", ":"), ensure_ascii=False) + "\n")
    size_bytes = out_path.stat().st_size

    print(
        f"device={report['device']} n_prompts={report['n_prompts']} "
        f"passed={report['gates']['passed']} json_bytes={size_bytes}"
    )
    print("sha256:", report["export_file_sha256"])
    print("summary:", json.dumps(report["summary"]))
    print("diffs:", report["diffs"])
    print("j75_supplied_eval:", report["j75_supplied_eval"])
    print("gates:", report["gates"]["checks"])


if __name__ == "__main__":
    main()

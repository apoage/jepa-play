"""Anonymous-axis probe: discover a shared city role from unordered comparisons.

R3: Can unordered teacher comparisons improve over a single labeled example
on unseen entities where exact pair lookup cannot answer?

Predeclared scoring (seed 71, no tuning, no planning, strict ties fail):
- Reuse J20 cached prompt embeddings, manifest validation, split, and digest.
- For each of the 40 matched training pairs, sort candidate cities by name
  and randomize sides independent of labels using np.random.default_rng(71).
- X rows = differences (left - right) of unit capital prompt vectors
  (no further normalization or centering).
- Fit via JAX jnp.linalg.eigh on X @ X.T; direction = unit(X.T @ top_eigvec).
- Orient sign ONLY after fit using the lexicographically first training
  country's capital vs rival. No other labels are used for primary.
- Score by dot product on the 46 disjoint J20 eval pairs (strict ties fail).

Arms:
- primary: capital question scored with anonymous capital axis.
- neutral: association question scored with its own anonymous association axis.
- wrong_country: wrong-country capital question (cyclic shift) scored with
  primary direction.
- single_anchor: single lex-first training country capital difference
  direction unit(v_cap - v_oth) scored on capital questions.
- supervised: J20 supervised capital mean direction scored on capital questions.
- exact_lookup: exact labeled pair lookup coverage on the 46 eval pairs.

Predeclared pass iff:
- primary >= 42/46
- primary net wins >= 3 over neutral
- primary net wins >= 3 over wrong_country
- primary net wins >= 1 over single_anchor
- primary net wins >= -2 vs supervised (within 2 or better)
"""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments import multitoken
from experiments.capital_axis import fit_direction, paired_counts, rank_pair, score_dot
from experiments.name_context import sha256_file
from experiments.piece_length import shared_subwords
from experiments.relation_cue import load_prompts_npz
from experiments.relations import ROOT
from tools.ro02_harvest import cues

SEED = 71
CONTROLS = ("neutral", "wrong_country", "single_anchor", "supervised")
ARMS = ("primary",) + CONTROLS


def fit_anonymous_axis(left_vecs, right_vecs, anchor_pos, anchor_neg):
    """Fit an unoriented axis from unordered pair differences, then orient with one label.

    Args:
        left_vecs: (n, d) array of unit prompt vectors for the left side.
        right_vecs: (n, d) array of unit prompt vectors for the right side.
        anchor_pos: (d,) unit prompt vector for the single labeled positive example.
        anchor_neg: (d,) unit prompt vector for the single labeled negative example.

    Returns:
        (direction, top_eigenvalue, oriented_flipped, anchor_margin)
    """
    x = jnp.asarray(left_vecs, dtype=jnp.float32) - jnp.asarray(right_vecs, dtype=jnp.float32)
    gram = x @ x.T
    evals, evecs = jnp.linalg.eigh(gram)
    top_eval = float(evals[-1])
    top_evec = evecs[:, -1]
    raw_dir = x.T @ top_evec
    norm = jnp.maximum(jnp.linalg.norm(raw_dir), 1e-12)
    direction = raw_dir / norm

    anchor_diff = jnp.asarray(anchor_pos, dtype=jnp.float32) - jnp.asarray(anchor_neg, dtype=jnp.float32)
    anchor_dot = float(jnp.dot(anchor_diff, direction))
    flipped = anchor_dot < 0.0
    if flipped:
        direction = -direction
        anchor_dot = -anchor_dot
    return direction, top_eval, flipped, anchor_dot


def build_unordered_pairs(pairs, seed=SEED):
    """Sort each pair by city name, then randomize sides independent of labels."""
    rng = np.random.default_rng(seed)
    flips = rng.integers(0, 2, size=len(pairs))
    unordered = []
    for g, flip in zip(pairs, flips):
        country, capital, _, other = g
        c0, c1 = sorted([capital, other])
        left, right = (c1, c0) if flip else (c0, c1)
        unordered.append((country, left, right, bool(flip)))
    return unordered


def evaluate(prompt_vecs, lengths, training, eval_groups, seed=SEED):
    train_pairs = [g for g in training if g[3] != "-"]
    eval_pairs = [g for g in eval_groups if g[3] != "-"]

    # Single labeled anchor: lexicographically first training country.
    anchor_group = min(train_pairs, key=lambda g: g[0])
    anchor_country, anchor_cap, _, anchor_oth = anchor_group

    # Build unordered pairs (label-independent side assignment).
    unordered = build_unordered_pairs(train_pairs, seed=seed)

    # Capital anonymous axis (primary).
    tr_cap_left = jnp.stack([jnp.asarray(prompt_vecs[cues.prompt(c, l, "capital")], dtype=jnp.float32) for c, l, r, _ in unordered])
    tr_cap_right = jnp.stack([jnp.asarray(prompt_vecs[cues.prompt(c, r, "capital")], dtype=jnp.float32) for c, l, r, _ in unordered])
    anc_cap_pos = jnp.asarray(prompt_vecs[cues.prompt(anchor_country, anchor_cap, "capital")], dtype=jnp.float32)
    anc_cap_neg = jnp.asarray(prompt_vecs[cues.prompt(anchor_country, anchor_oth, "capital")], dtype=jnp.float32)
    d_primary, cap_top_eval, cap_flipped, cap_anc_margin = fit_anonymous_axis(
        tr_cap_left, tr_cap_right, anc_cap_pos, anc_cap_neg
    )

    # Neutral association anonymous axis.
    tr_asc_left = jnp.stack([jnp.asarray(prompt_vecs[cues.prompt(c, l, "association")], dtype=jnp.float32) for c, l, r, _ in unordered])
    tr_asc_right = jnp.stack([jnp.asarray(prompt_vecs[cues.prompt(c, r, "association")], dtype=jnp.float32) for c, l, r, _ in unordered])
    anc_asc_pos = jnp.asarray(prompt_vecs[cues.prompt(anchor_country, anchor_cap, "association")], dtype=jnp.float32)
    anc_asc_neg = jnp.asarray(prompt_vecs[cues.prompt(anchor_country, anchor_oth, "association")], dtype=jnp.float32)
    d_neutral, asc_top_eval, asc_flipped, asc_anc_margin = fit_anonymous_axis(
        tr_asc_left, tr_asc_right, anc_asc_pos, anc_asc_neg
    )

    # Single capital anchor direction alone.
    anc_diff = anc_cap_pos - anc_cap_neg
    d_single = anc_diff / jnp.maximum(jnp.linalg.norm(anc_diff), 1e-12)

    # Supervised J20 capital mean direction.
    tr_cap_pos = jnp.stack([jnp.asarray(prompt_vecs[cues.prompt(g[0], g[1], "capital")], dtype=jnp.float32) for g in train_pairs])
    tr_cap_neg = jnp.stack([jnp.asarray(prompt_vecs[cues.prompt(g[0], g[3], "capital")], dtype=jnp.float32) for g in train_pairs])
    d_supervised = fit_direction(tr_cap_pos, tr_cap_neg)

    # Exact labeled pair lookup set from training.
    train_lookup = {(g[0], frozenset((g[1], g[3]))) for g in train_pairs}
    wrong_eval = cues.wrong_countries(eval_groups)

    predictions = []
    exact_hits = 0
    for g in eval_pairs:
        country, capital, _, other = g
        cands = sorted([capital, other])
        in_lookup = (country, frozenset(cands)) in train_lookup
        if in_lookup:
            exact_hits += 1

        scores = {}
        for c in cands:
            v_cap = prompt_vecs[cues.prompt(country, c, "capital")]
            v_asc = prompt_vecs[cues.prompt(country, c, "association")]
            v_wrg = prompt_vecs[cues.prompt(wrong_eval[country], c, "capital")]
            scores[c] = dict(
                primary=float(score_dot(v_cap, d_primary)),
                neutral=float(score_dot(v_asc, d_neutral)),
                wrong_country=float(score_dot(v_wrg, d_primary)),
                single_anchor=float(score_dot(v_cap, d_single)),
                supervised=float(score_dot(v_cap, d_supervised)),
            )

        arm_picks = {}
        arm_correct = {}
        arm_margins = {}
        for arm in ARMS:
            s0, s1 = scores[cands[0]][arm], scores[cands[1]][arm]
            idx = rank_pair(s0, s1)
            pick = None if idx == -1 else cands[idx]
            arm_picks[arm] = pick
            arm_correct[arm] = pick == capital
            # Margin = score(capital) - score(other)
            arm_margins[arm] = float(scores[capital][arm] - scores[other][arm])

        len_cap = lengths[capital]
        len_oth = lengths[other]
        predictions.append(
            dict(
                country=country,
                capital=capital,
                other=other,
                wrong_country_name=wrong_eval[country],
                candidates=cands,
                exact_lookup_hit=in_lookup,
                token_counts={capital: len_cap, other: len_oth},
                equal_token_count=(len_cap == len_oth),
                scores=scores,
                margins=arm_margins,
                picks=arm_picks,
                correct=arm_correct,
            )
        )

    totals = {arm: sum(p["correct"][arm] for p in predictions) for arm in ARMS}
    equal_mask = [p["equal_token_count"] for p in predictions]
    n_equal = sum(equal_mask)
    n_unequal = len(predictions) - n_equal

    prim_c = [p["correct"]["primary"] for p in predictions]
    paired = {
        ctrl: paired_counts(prim_c, [p["correct"][ctrl] for p in predictions])
        for ctrl in CONTROLS
    }

    checks = dict(
        primary_at_least_42=totals["primary"] >= 42,
        beats_neutral_by_3=paired["neutral"]["net"] >= 3,
        beats_wrong_country_by_3=paired["wrong_country"]["net"] >= 3,
        beats_single_anchor_by_1=paired["single_anchor"]["net"] >= 1,
        within_2_of_supervised=paired["supervised"]["net"] >= -2,
    )

    return dict(
        n_train_pairs=len(train_pairs),
        n_eval_pairs=len(predictions),
        anchor=dict(
            country=anchor_country,
            capital=anchor_cap,
            other=anchor_oth,
            capital_top_eigenvalue=cap_top_eval,
            capital_flipped=cap_flipped,
            capital_anchor_margin=cap_anc_margin,
            neutral_top_eigenvalue=asc_top_eval,
            neutral_flipped=asc_flipped,
            neutral_anchor_margin=asc_anc_margin,
        ),
        exact_lookup=dict(hits=exact_hits, total=len(predictions)),
        subgroups=dict(equal_token_count=n_equal, unequal_token_count=n_unequal),
        totals=totals,
        equal_token_totals={
            arm: sum(p["correct"][arm] for p in predictions if p["equal_token_count"])
            for arm in ARMS
        },
        unequal_token_totals={
            arm: sum(p["correct"][arm] for p in predictions if not p["equal_token_count"])
            for arm in ARMS
        },
        paired_primary_vs=paired,
        gates=dict(passed=all(checks.values()), checks=checks),
        predictions=predictions,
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

    out_path = ROOT / "notes/results/anonymous-axis.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    print(f"device={report['device']} n_prompts={report['n_prompts']} passed={report['gates']['passed']}")
    print("sha256:", report["export_file_sha256"])
    print("anchor:", report["anchor"])
    print("exact_lookup:", report["exact_lookup"])
    print("subgroups:", report["subgroups"])
    print("totals:", report["totals"])
    print("equal_token_totals:", report["equal_token_totals"])
    print("unequal_token_totals:", report["unequal_token_totals"])
    print("gates:", report["gates"]["checks"])
    print("paired_primary_vs:", json.dumps(report["paired_primary_vs"]))


if __name__ == "__main__":
    main()

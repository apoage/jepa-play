"""Relation-cue probe on matched country-city prompts.

Rung 2 round 2: test whether an explicit capital cue prompt produces a
pair-specific training direction that outperforms a generic association cue,
mismatched-country capital prompts, a sign-shuffled direction, and saved J19
baselines on the 46 same-country city pairs from FRESH.

Predeclared scoring (seed 20, no tuning, no planning, ties always wrong):
- Unit-normalize raw embedding rows from .data/relation-cue/pairs.npz.
- D = unit(mean_train(norm(pos) - norm(neg))) over matched training pairs.
- Score by dot product with D.
- Primary: capital question scored with D_capital.
- Controls:
  - association: neutral association question with its own D_assoc.
  - wrong_country: wrong-country capital question scored with D_capital.
  - shuffled: capital question with D_shuf from
    np.random.default_rng(20).choice([-1, 1], size=n_train).
  - j19_s_only: saved J19 s_only picks/correctness (36/46).
  - j19_primary: saved J19 primary picks/correctness (39/46).

Predeclared pass iff:
- primary >= 42/46
- primary net wins >= 3 above EACH of the 5 controls
- primary >= 7/10 correct where J19 s_only was wrong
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
from experiments.relations import ROOT
from tools.ro02_harvest import cues

SEED = 20
J19_PATH = ROOT / "notes/results/capital-axis.json"
CONTROLS = ("association", "wrong_country", "shuffled", "j19_s_only", "j19_primary")
ARMS = ("primary",) + CONTROLS


def unit_rows(matrix):
    arr = jnp.asarray(matrix, dtype=jnp.float32)
    norms = jnp.maximum(jnp.linalg.norm(arr, axis=-1, keepdims=True), 1e-12)
    return arr / norms


def load_prompts_npz(path, expected_prompts):
    """Load and validate exported prompt embeddings, returning unit-normalized dict."""
    data = np.load(path, allow_pickle=False)
    names = [str(n) for n in data["names"]]
    vectors = np.asarray(data["vectors"], dtype=np.float32)
    if len(names) != len(set(names)):
        raise ValueError("duplicate prompts in export")
    if set(names) != set(expected_prompts):
        missing = set(expected_prompts) - set(names)
        extra = set(names) - set(expected_prompts)
        raise ValueError(f"prompt mismatch: missing={len(missing)} extra={len(extra)}")
    if vectors.ndim != 2 or vectors.shape[0] != len(names):
        raise ValueError(f"unexpected vectors shape: {vectors.shape}")
    if not np.isfinite(vectors).all():
        raise ValueError("nonfinite values in exported vectors")
    norms = np.linalg.norm(vectors, axis=1)
    if np.any(norms < 1e-8):
        raise ValueError("zero-norm vector in export")
    normed = np.asarray(unit_rows(vectors), dtype=np.float32)
    return {n: normed[i] for i, n in enumerate(names)}


def evaluate(prompt_vecs, lengths, training, eval_groups, j19_by_country, seed=SEED):
    train_pairs = [g for g in training if g[3] != "-"]
    eval_pairs = [g for g in eval_groups if g[3] != "-"]

    # Fit directions using training pairs only.
    tr_cap_pos = jnp.stack([jnp.asarray(prompt_vecs[cues.prompt(g[0], g[1], "capital")], dtype=jnp.float32) for g in train_pairs])
    tr_cap_neg = jnp.stack([jnp.asarray(prompt_vecs[cues.prompt(g[0], g[3], "capital")], dtype=jnp.float32) for g in train_pairs])
    tr_asc_pos = jnp.stack([jnp.asarray(prompt_vecs[cues.prompt(g[0], g[1], "association")], dtype=jnp.float32) for g in train_pairs])
    tr_asc_neg = jnp.stack([jnp.asarray(prompt_vecs[cues.prompt(g[0], g[3], "association")], dtype=jnp.float32) for g in train_pairs])

    d_cap = fit_direction(tr_cap_pos, tr_cap_neg)
    d_assoc = fit_direction(tr_asc_pos, tr_asc_neg)
    shuf_signs = np.random.default_rng(seed).choice([-1, 1], size=len(train_pairs))
    d_shuf = fit_direction(tr_cap_pos, tr_cap_neg, signs=shuf_signs)

    wrong_eval = cues.wrong_countries(eval_groups)

    predictions = []
    for g in eval_pairs:
        country, capital, _, other = g
        cands = sorted([capital, other])
        scores = {}
        for c in cands:
            v_cap = prompt_vecs[cues.prompt(country, c, "capital")]
            v_asc = prompt_vecs[cues.prompt(country, c, "association")]
            v_wrg = prompt_vecs[cues.prompt(wrong_eval[country], c, "capital")]
            scores[c] = dict(
                primary=float(score_dot(v_cap, d_cap)),
                association=float(score_dot(v_asc, d_assoc)),
                wrong_country=float(score_dot(v_wrg, d_cap)),
                shuffled=float(score_dot(v_cap, d_shuf)),
            )

        arm_picks = {}
        arm_correct = {}
        for arm in ("primary", "association", "wrong_country", "shuffled"):
            idx = rank_pair(scores[cands[0]][arm], scores[cands[1]][arm])
            pick = None if idx == -1 else cands[idx]
            arm_picks[arm] = pick
            arm_correct[arm] = pick == capital

        j19 = j19_by_country[country]
        if j19["capital"] != capital or j19["other"] != other:
            raise ValueError(f"J19 pair mismatch for {country}")
        arm_picks["j19_s_only"] = j19["picks"]["s_only"]
        arm_correct["j19_s_only"] = bool(j19["correct"]["s_only"])
        arm_picks["j19_primary"] = j19["picks"]["primary"]
        arm_correct["j19_primary"] = bool(j19["correct"]["primary"])

        len_cap = lengths[capital]
        len_oth = lengths[other]
        predictions.append(
            dict(
                country=country,
                capital=capital,
                other=other,
                wrong_country_name=wrong_eval[country],
                candidates=cands,
                token_counts={capital: len_cap, other: len_oth},
                equal_token_count=(len_cap == len_oth),
                scores=scores,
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

    j19_s_wrong = [p for p in predictions if not p["correct"]["j19_s_only"]]
    fixed_s_wrong = sum(p["correct"]["primary"] for p in j19_s_wrong)

    checks = dict(
        primary_at_least_42=totals["primary"] >= 42,
        beats_association_by_3=paired["association"]["net"] >= 3,
        beats_wrong_country_by_3=paired["wrong_country"]["net"] >= 3,
        beats_shuffled_by_3=paired["shuffled"]["net"] >= 3,
        beats_j19_s_only_by_3=paired["j19_s_only"]["net"] >= 3,
        beats_j19_primary_by_3=paired["j19_primary"]["net"] >= 3,
        fixes_7_of_10_j19_s_only_wrong=fixed_s_wrong >= 7,
    )

    return dict(
        n_train_pairs=len(train_pairs),
        n_eval_pairs=len(predictions),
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
        j19_s_only_wrong=dict(correct=fixed_s_wrong, total=len(j19_s_wrong)),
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

    j19_report = json.loads(J19_PATH.read_text())
    j19_by_country = {p["country"]: p for p in j19_report["predictions"]}

    result = evaluate(prompt_vecs, lengths, training, groups, j19_by_country, seed=SEED)
    assert result["totals"]["j19_s_only"] == 36
    assert result["totals"]["j19_primary"] == 39
    assert result["j19_s_only_wrong"]["total"] == 10

    report = dict(
        seed=SEED,
        goal_rule="none",
        deterministic=True,
        planning=False,
        train_unique_names=len(train_names),
        eval_unique_names=len(eval_names),
        shared_subwords=shared_subwords(pieces, training, groups),
        n_prompts=len(expected_prompts),
        export_file_sha256=sha256_file(pairs_path),
        device=jax.devices()[0].device_kind,
        **result,
    )

    out_path = ROOT / "notes/results/relation-cue.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    print(f"device={report['device']} n_prompts={report['n_prompts']} passed={report['gates']['passed']}")
    print("sha256:", report["export_file_sha256"])
    print("subgroups:", report["subgroups"])
    print("totals:", report["totals"])
    print("equal_token_totals:", report["equal_token_totals"])
    print("unequal_token_totals:", report["unequal_token_totals"])
    print("j19_s_only_wrong:", report["j19_s_only_wrong"])
    print("gates:", report["gates"]["checks"])
    print("paired_primary_vs:", json.dumps(report["paired_primary_vs"]))


if __name__ == "__main__":
    main()

"""Capital-status axis from isolated contextual city states.

Rung 2 round 1: test whether a training-only direction for capital status
improves the J15 uniform country-city cosine baseline on the 46 same-country
city pairs from FRESH, beyond token-count/spelling and shuffled-direction
controls.

Predeclared scoring (no tuning):
- S(country, city) = cosine(uniform(country), uniform(city))
- D = unit(mean_train(ctx(capital) - ctx(other_city))) where ctx is J18
  unit-normalized contextual rows centered on unique training names only.
- T(city) = ctx(city) . D
- Equal-scale normalization uses the RMS of training pair differences
  (floor 1e-8) for each score separately.
- primary = S / scale_S + T / scale_T
- Controls:
  - s_only: S alone (must get 36/46 on FRESH)
  - t_only: T alone
  - shorter: shorter canonical token count, shorter Unicode spelling tiebreaker
  - shuffled: S / scale_S + T_shuf / scale_shuf where D_shuf uses
    rng(19).choice([-1, 1], size=n_train) multiplying training differences.

Strict ties count as wrong in every arm. Predeclared pass iff:
- primary >= 41/46
- primary net wins >= 3 above EACH control
- primary net wins >= 2 vs s_only on equal-token-count pairs
"""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments import multitoken
from experiments.name_context import center_context, load_context, sha256_file
from experiments.piece_length import shared_subwords, sign_test_two_sided
from experiments.relations import ROOT

SEED = 19
SCALE_FLOOR = 1e-8


def fit_direction(ctx_caps, ctx_others, signs=None):
    """Fit unit capital-status direction from paired training city vectors."""
    diffs = jnp.asarray(ctx_caps, dtype=jnp.float32) - jnp.asarray(ctx_others, dtype=jnp.float32)
    if signs is not None:
        diffs = diffs * jnp.asarray(signs, dtype=jnp.float32)[:, None]
    mean_diff = jnp.mean(diffs, axis=0)
    norm = jnp.maximum(jnp.linalg.norm(mean_diff), 1e-12)
    return mean_diff / norm


def pair_rms_scale(pos_scores, neg_scores, floor=SCALE_FLOOR):
    """RMS of training pair differences, floored at `floor`."""
    diffs = jnp.asarray(pos_scores, dtype=jnp.float32) - jnp.asarray(neg_scores, dtype=jnp.float32)
    rms = jnp.sqrt(jnp.mean(diffs * diffs))
    return jnp.maximum(rms, floor)


def rank_pair(score_a, score_b):
    """Rank two candidate scores without labels. Returns 0, 1, or -1 on tie."""
    if score_a > score_b:
        return 0
    if score_b > score_a:
        return 1
    return -1


def shorter_score(city, lengths):
    """Higher score means shorter canonical token count, then shorter spelling."""
    return (-lengths[city], -len(city))


def score_cosine(country_vec, city_vec):
    a = jnp.asarray(country_vec, dtype=jnp.float32)
    b = jnp.asarray(city_vec, dtype=jnp.float32)
    return jnp.dot(a, b) / (
        jnp.maximum(jnp.linalg.norm(a), 1e-12) * jnp.maximum(jnp.linalg.norm(b), 1e-12)
    )


def score_dot(vec, direction):
    return jnp.dot(jnp.asarray(vec, dtype=jnp.float32), jnp.asarray(direction, dtype=jnp.float32))


def paired_counts(primary_correct, control_correct, mask=None):
    gains = 0
    losses = 0
    for i, (p, c) in enumerate(zip(primary_correct, control_correct, strict=True)):
        if mask is not None and not mask[i]:
            continue
        if p and not c:
            gains += 1
        elif c and not p:
            losses += 1
    return dict(
        gains=gains,
        losses=losses,
        net=gains - losses,
        discordances=gains + losses,
        sign_test_p=sign_test_two_sided(gains, losses),
    )


def evaluate(uniform_table, ctx_table, lengths, training, eval_groups, seed=SEED):
    train_pairs = [g for g in training if g[3] != "-"]
    eval_pairs = [g for g in eval_groups if g[3] != "-"]

    train_ctx_cap = jnp.stack([jnp.asarray(ctx_table[g[1]], dtype=jnp.float32) for g in train_pairs])
    train_ctx_oth = jnp.stack([jnp.asarray(ctx_table[g[3]], dtype=jnp.float32) for g in train_pairs])
    train_u_cty = jnp.stack([jnp.asarray(uniform_table[g[0]], dtype=jnp.float32) for g in train_pairs])
    train_u_cap = jnp.stack([jnp.asarray(uniform_table[g[1]], dtype=jnp.float32) for g in train_pairs])
    train_u_oth = jnp.stack([jnp.asarray(uniform_table[g[3]], dtype=jnp.float32) for g in train_pairs])

    d_real = fit_direction(train_ctx_cap, train_ctx_oth)
    rng = np.random.default_rng(seed)
    shuf_signs = rng.choice([-1, 1], size=len(train_pairs))
    d_shuf = fit_direction(train_ctx_cap, train_ctx_oth, signs=shuf_signs)

    train_s_cap = jax.vmap(score_cosine)(train_u_cty, train_u_cap)
    train_s_oth = jax.vmap(score_cosine)(train_u_cty, train_u_oth)
    train_t_cap = jax.vmap(lambda v: score_dot(v, d_real))(train_ctx_cap)
    train_t_oth = jax.vmap(lambda v: score_dot(v, d_real))(train_ctx_oth)
    train_ts_cap = jax.vmap(lambda v: score_dot(v, d_shuf))(train_ctx_cap)
    train_ts_oth = jax.vmap(lambda v: score_dot(v, d_shuf))(train_ctx_oth)

    scale_s = float(pair_rms_scale(train_s_cap, train_s_oth))
    scale_t = float(pair_rms_scale(train_t_cap, train_t_oth))
    scale_shuf = float(pair_rms_scale(train_ts_cap, train_ts_oth))

    arm_names = ("primary", "s_only", "t_only", "shorter", "shuffled")
    predictions = []
    for g in eval_pairs:
        country, capital, _, other = g
        # Present candidate pair in sorted order before scoring.
        cands = sorted([capital, other])
        u_cty = uniform_table[country]
        scores = {}
        for c in cands:
            s = float(score_cosine(u_cty, uniform_table[c]))
            t = float(score_dot(ctx_table[c], d_real))
            ts = float(score_dot(ctx_table[c], d_shuf))
            scores[c] = dict(
                primary=s / scale_s + t / scale_t,
                s_only=s,
                t_only=t,
                shorter=shorter_score(c, lengths),
                shuffled=s / scale_s + ts / scale_shuf,
            )

        arm_picks = {}
        arm_correct = {}
        for arm in arm_names:
            idx = rank_pair(scores[cands[0]][arm], scores[cands[1]][arm])
            pick = None if idx == -1 else cands[idx]
            arm_picks[arm] = pick
            arm_correct[arm] = pick == capital

        len_cap = lengths[capital]
        len_oth = lengths[other]
        predictions.append(
            dict(
                country=country,
                capital=capital,
                other=other,
                candidates=cands,
                token_counts={capital: len_cap, other: len_oth},
                char_lengths={capital: len(capital), other: len(other)},
                equal_token_count=(len_cap == len_oth),
                scores={c: {k: (list(v) if isinstance(v, tuple) else float(v)) for k, v in sv.items()} for c, sv in scores.items()},
                picks=arm_picks,
                correct=arm_correct,
            )
        )

    totals = {arm: sum(p["correct"][arm] for p in predictions) for arm in arm_names}
    equal_mask = [p["equal_token_count"] for p in predictions]
    unequal_mask = [not m for m in equal_mask]
    n_eval = len(predictions)
    n_equal = sum(equal_mask)
    n_unequal = sum(unequal_mask)

    prim_c = [p["correct"]["primary"] for p in predictions]
    paired = {
        ctrl: paired_counts(prim_c, [p["correct"][ctrl] for p in predictions])
        for ctrl in ("s_only", "t_only", "shorter", "shuffled")
    }
    paired_equal_vs_s = paired_counts(
        prim_c, [p["correct"]["s_only"] for p in predictions], mask=equal_mask
    )
    paired_unequal_vs_s = paired_counts(
        prim_c, [p["correct"]["s_only"] for p in predictions], mask=unequal_mask
    )

    checks = dict(
        primary_at_least_41=totals["primary"] >= 41,
        beats_s_only_by_3=paired["s_only"]["net"] >= 3,
        beats_t_only_by_3=paired["t_only"]["net"] >= 3,
        beats_shorter_by_3=paired["shorter"]["net"] >= 3,
        beats_shuffled_by_3=paired["shuffled"]["net"] >= 3,
        beats_s_only_equal_tokens_by_2=paired_equal_vs_s["net"] >= 2,
    )

    return dict(
        n_train_pairs=len(train_pairs),
        n_eval_pairs=n_eval,
        subgroups=dict(
            equal_token_count=n_equal,
            unequal_token_count=n_unequal,
        ),
        scales=dict(s=scale_s, t=scale_t, shuffled=scale_shuf),
        totals=totals,
        equal_token_totals={
            arm: sum(p["correct"][arm] for p in predictions if p["equal_token_count"])
            for arm in arm_names
        },
        unequal_token_totals={
            arm: sum(p["correct"][arm] for p in predictions if not p["equal_token_count"])
            for arm in arm_names
        },
        paired_primary_vs=paired,
        paired_primary_vs_s_equal_tokens=paired_equal_vs_s,
        paired_primary_vs_s_unequal_tokens=paired_unequal_vs_s,
        gates=dict(passed=all(checks.values()), checks=checks),
        predictions=predictions,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=ROOT / ".data")
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    context_path = data_root / "name-context" / "names.npz"

    pieces, vectors, training, groups = multitoken.data(data_root)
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

    context_raw = load_context(context_path, pieces.keys())
    uniform_table = multitoken.pool(pieces, vectors, multi=False)
    ctx_centered = center_context(context_raw, train_names)

    result = evaluate(uniform_table, ctx_centered, lengths, training, groups, seed=SEED)
    assert result["totals"]["s_only"] == 36, (
        f"expected s_only baseline 36/46, got {result['totals']['s_only']}/46"
    )

    report = dict(
        seed=SEED,
        goal_rule="none",
        deterministic=True,
        planning=False,
        scale_floor=SCALE_FLOOR,
        train_unique_names=len(train_names),
        eval_unique_names=len(eval_names),
        shared_subwords=shared_subwords(pieces, training, groups),
        context_file_sha256=sha256_file(context_path),
        device=jax.devices()[0].device_kind,
        **result,
    )

    out_path = ROOT / "notes/results/capital-axis.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    print(
        f"device={report['device']} shared_subwords={report['shared_subwords']} "
        f"passed={report['gates']['passed']}"
    )
    print("scales:", report["scales"])
    print("subgroups:", report["subgroups"])
    print("totals:", report["totals"])
    print("equal_token_totals:", report["equal_token_totals"])
    print("gates:", report["gates"]["checks"])
    print("paired_primary_vs:", json.dumps(report["paired_primary_vs"]))
    print("paired_primary_vs_s_equal_tokens:", json.dumps(report["paired_primary_vs_s_equal_tokens"]))


if __name__ == "__main__":
    main()

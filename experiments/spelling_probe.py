"""Few-shot lexical role ranking probe for offline spelling maps (J551).

Pure CLI entry point: lazy-imports ``experiments.lexical_projection``,
``experiments.spelling_map``, and ``multitoken`` only inside ``run_probe`` so
unit tests can exercise scoring and gating with synthetic data and mocks.

Decision gate:
    Proceed to live recurrent use only if ``teacher`` (Glimmer):
    - averages >= 18/25 across 8 paired seeds x 4 budgets,
    - averages >= 2 more than the strongest comparison arm overall, and
    - beats every comparison arm (averaged over budgets) in >= 6/8 seeds.
"""

from __future__ import annotations

import json
import sys

import jax
import jax.numpy as jnp

SEEDS = tuple(range(55000, 55008))
BUDGETS = (1, 4, 12, 40)
MAP_ARMS = (
    "teacher",
    "shuffled",
    "matched",
    "gaussian",
    "orthogonal",
    "authored",
    "spelling",
)
ARMS = MAP_ARMS + ("raw",)

TRAIN_PAIRS = 40
TEST_PAIRS = 25
TRAIN_ROWS = 80
TEST_ROWS = 50
TOTAL_ROWS = 130

GATE_MIN_MEAN = 18.0
GATE_MIN_MARGIN = 2.0
GATE_MIN_SEED_WINS = 6


def interleave_names(groups) -> list[str]:
    """Return flattened interleaved ``[cap, adj, ...]`` names from groups."""
    names: list[str] = []
    for row in groups:
        names.append(row[1])
        names.append(row[2])
    return names


def score_features(features, perm, budgets=BUDGETS) -> dict[int, int]:
    """Score nested few-shot budgets on 25 paired test items.

    Args:
        features: Array of shape ``(130, D)`` with 80 interleaved train rows
            followed by 50 interleaved test rows.
        perm: 1D integer permutation of ``range(40)`` over training pairs.
        budgets: Nested training pair counts to evaluate.

    Returns:
        Mapping ``budget -> count`` of strictly positive paired dot products.
    """
    x = jnp.asarray(features, dtype=jnp.float32)
    if x.ndim != 2 or x.shape[0] != TOTAL_ROWS:
        raise ValueError(f"Expected features shape ({TOTAL_ROWS}, D), got {x.shape}")
    train_diff = x[:TRAIN_ROWS:2] - x[1:TRAIN_ROWS:2]
    test_diff = x[TRAIN_ROWS::2] - x[TRAIN_ROWS + 1 :: 2]
    perm_idx = jnp.asarray(perm, dtype=jnp.int32)

    out: dict[int, int] = {}
    for budget in budgets:
        direction = jnp.mean(train_diff[perm_idx[:budget]], axis=0)
        dots = jnp.matmul(test_diff, direction, precision=jax.lax.Precision.HIGHEST)
        out[int(budget)] = int(jnp.sum(dots > 0.0))
    return out


def summarize(counts: dict[str, dict[str, dict[str, int]]], *, seeds=SEEDS, budgets=BUDGETS) -> dict:
    """Compute overall/seed/budget means and evaluate the J551 decision gate."""
    arms = list(counts.keys())
    seed_keys = [str(s) for s in seeds]
    budget_keys = [str(b) for b in budgets]

    means: dict[str, float] = {}
    seed_means: dict[str, dict[str, float]] = {}
    budget_means: dict[str, dict[str, float]] = {}

    for arm in arms:
        s_means = {}
        for sk in seed_keys:
            vals = [counts[arm][sk][bk] for bk in budget_keys]
            s_means[sk] = sum(vals) / len(vals)
        seed_means[arm] = s_means

        b_means = {}
        for bk in budget_keys:
            vals = [counts[arm][sk][bk] for sk in seed_keys]
            b_means[bk] = sum(vals) / len(vals)
        budget_means[arm] = b_means

        all_vals = [counts[arm][sk][bk] for sk in seed_keys for bk in budget_keys]
        means[arm] = sum(all_vals) / len(all_vals)

    comparisons = [arm for arm in arms if arm != "teacher"]
    teacher_mean = means["teacher"]
    best_comp_arm = max(comparisons, key=lambda a: means[a])
    best_comp_mean = means[best_comp_arm]
    margin = teacher_mean - best_comp_mean

    wins_by_comparison: dict[str, int] = {}
    for comp in comparisons:
        wins = sum(
            1
            for sk in seed_keys
            if seed_means["teacher"][sk] > seed_means[comp][sk]
        )
        wins_by_comparison[comp] = wins
    min_wins = min(wins_by_comparison.values()) if wins_by_comparison else 0

    passed = (
        teacher_mean >= GATE_MIN_MEAN
        and margin >= GATE_MIN_MARGIN
        and min_wins >= GATE_MIN_SEED_WINS
    )

    return {
        "counts": counts,
        "means": means,
        "seed_means": seed_means,
        "budget_means": budget_means,
        "gate": {
            "pass": bool(passed),
            "teacher_mean": teacher_mean,
            "best_comparison": best_comp_arm,
            "best_comparison_mean": best_comp_mean,
            "margin": margin,
            "wins_by_comparison": wins_by_comparison,
            "min_wins": min_wins,
            "thresholds": {
                "min_mean": GATE_MIN_MEAN,
                "min_margin": GATE_MIN_MARGIN,
                "min_seed_wins": GATE_MIN_SEED_WINS,
            },
        },
    }


def evaluate(x_encoded, map_fn, *, seeds=SEEDS, budgets=BUDGETS) -> dict:
    """Evaluate all mapped arms and the raw baseline across seeds and budgets."""
    x = jnp.asarray(x_encoded, dtype=jnp.float32)
    if x.shape != (TOTAL_ROWS, 32):
        raise ValueError(f"Expected encoded X shape ({TOTAL_ROWS}, 32), got {x.shape}")

    counts: dict[str, dict[str, dict[str, int]]] = {arm: {} for arm in ARMS}
    for seed in seeds:
        sk = str(seed)
        k_perm, *_ = jax.random.split(jax.random.PRNGKey(seed), 5)
        perm = jax.random.permutation(k_perm, TRAIN_PAIRS)

        arm_maps = map_fn(x[:TRAIN_ROWS], seed)
        missing = [k for k in MAP_ARMS if k not in arm_maps]
        if missing:
            raise ValueError(f"Missing map arms from spelling_map.maps: {missing}")

        for arm in MAP_ARMS:
            w = jnp.asarray(arm_maps[arm], dtype=jnp.float32)
            if w.shape != (24, 32):
                raise ValueError(f"Expected map '{arm}' shape (24, 32), got {w.shape}")
            feats = jax.nn.relu(
                jnp.matmul(x, w.T, precision=jax.lax.Precision.HIGHEST)
            )
            scored = score_features(feats, perm, budgets=budgets)
            counts[arm][sk] = {str(b): v for b, v in scored.items()}

        raw_scored = score_features(x, perm, budgets=budgets)
        counts["raw"][sk] = {str(b): v for b, v in raw_scored.items()}

    return summarize(counts, seeds=seeds, budgets=budgets)


def run_probe(*, seeds=SEEDS, budgets=BUDGETS) -> dict:
    """Run the full J551 probe with lazy imports for external modules."""
    from experiments import lexical_projection, spelling_map
    from experiments import multitoken

    pieces, vectors, train, test = multitoken.data()
    retained = lexical_projection.select(pieces, train, test)

    train_names = interleave_names(train)
    test_names = interleave_names(retained)
    all_names = train_names + test_names

    # Restrict teacher pooling strictly to the 80 training names.
    first = {w: pieces[w][:1] for w in train_names}
    subset = {i: vectors[i] for seq in first.values() for i in seq[0]}
    table = multitoken.pool(first, subset, False)
    y_train = jnp.asarray([table[w] for w in train_names], dtype=jnp.float32)
    x_all = jnp.asarray(spelling_map.encode(all_names), dtype=jnp.float32)

    return evaluate(
        x_all,
        lambda x_train, seed: spelling_map.maps(x_train, y_train, seed),
        seeds=seeds,
        budgets=budgets,
    )


def main(argv=None) -> int:
    _ = argv
    with jax.default_matmul_precision("highest"):
        result = run_probe()
    json.dump(result, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

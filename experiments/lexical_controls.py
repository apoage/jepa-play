"""Offline lexical role preservation controls for a 32-value initializer.

Evaluates train-only 32D PCA projection against full-width centered vectors
and two 32D controls (row-permutation alignment null and random-direction QR
scaled by the top 32 training singular values) across seeds 54400..54431.

Decision gate:
    projected >= 20/25
    AND projected >= median(permutation_control) + 5
    AND projected >= median(random_qr_control) + 5
    AND projected >= full_width - 2

No transformer or teacher at inference. No raw tokens or embeddings are emitted.
"""
import json

import jax
import jax.numpy as jnp
import numpy as np

SEEDS = tuple(range(54400, 54432))
N_TRAIN_PAIRS = 40
N_TEST_PAIRS = 25
N_TRAIN_ROWS = N_TRAIN_PAIRS * 2
N_TEST_ROWS = N_TEST_PAIRS * 2
N_TOTAL_ROWS = N_TRAIN_ROWS + N_TEST_ROWS
WIDTH = 32


def score_pairs(rows):
    """Score paired capital-vs-adjective ranking with ties failing.

    Args:
        rows: Array of shape (130, K) ordered as 80 train rows (40 interleaved
            capital, adjective pairs) followed by 50 test rows (25 pairs).

    Returns:
        Integer count of test pairs with strictly positive paired dot product.
    """
    arr = jnp.asarray(rows, dtype=jnp.float32)
    train_pairs = arr[:N_TRAIN_ROWS].reshape(N_TRAIN_PAIRS, 2, -1)
    test_pairs = arr[N_TRAIN_ROWS:].reshape(N_TEST_PAIRS, 2, -1)
    direction = jnp.mean(train_pairs[:, 0] - train_pairs[:, 1], axis=0)
    diffs = test_pairs[:, 0] - test_pairs[:, 1]
    scores = jnp.dot(diffs, direction, precision=jax.lax.Precision.HIGHEST)
    return int(jnp.sum(scores > 0))


def _pool_needed(pieces, vectors, train, retained, pool_fn):
    needed_words = {g[j] for rows in (train, retained) for g in rows for j in (1, 2)}
    needed_pieces = {w: pieces[w][:1] for w in needed_words}
    needed_ids = {i for seqs in needed_pieces.values() for i in seqs[0]}
    needed_vectors = {i: vectors[i] for i in needed_ids}
    return pool_fn(needed_pieces, needed_vectors, False)


def _interleave(table, rows):
    return np.stack([table[g[j]] for g in rows for j in (1, 2)]).astype(np.float32)


def run(data_fn=None, select_fn=None, project_fn=None, pool_fn=None, seeds=SEEDS):
    """Run the lexical projection and 32D control suite.

    Uses lazy imports from experiments.multitoken and
    experiments.lexical_projection when callables are not supplied.
    """
    if data_fn is None or pool_fn is None:
        from experiments import multitoken
        data_fn = data_fn or multitoken.data
        pool_fn = pool_fn or multitoken.pool
    if select_fn is None or project_fn is None:
        from experiments import lexical_projection
        select_fn = select_fn or lexical_projection.select
        project_fn = project_fn or lexical_projection.project

    pieces, vectors, train, test = data_fn()
    retained = select_fn(pieces, train, test)
    if len(train) != N_TRAIN_PAIRS:
        raise ValueError(f"expected {N_TRAIN_PAIRS} train pairs, got {len(train)}")
    if len(retained) != N_TEST_PAIRS:
        raise ValueError(f"expected {N_TEST_PAIRS} retained test pairs, got {len(retained)}")

    table = _pool_needed(pieces, vectors, train, retained, pool_fn)
    train_arr = _interleave(table, train)
    test_arr = _interleave(table, retained)

    centered, projected, singular = project_fn(train_arr, test_arr)
    centered = jnp.asarray(centered, dtype=jnp.float32)
    projected = jnp.asarray(projected, dtype=jnp.float32)
    singular = jnp.asarray(singular, dtype=jnp.float32)

    if centered.shape[0] != N_TOTAL_ROWS:
        raise ValueError(f"expected {N_TOTAL_ROWS} centered rows, got {centered.shape}")
    if projected.shape != (N_TOTAL_ROWS, WIDTH):
        raise ValueError(f"expected ({N_TOTAL_ROWS}, {WIDTH}) projected rows, got {projected.shape}")
    if singular.shape != (WIDTH,):
        raise ValueError(f"expected ({WIDTH},) singular values, got {singular.shape}")

    full_correct = score_pairs(centered)
    projected_correct = score_pairs(projected)

    permutation_controls = []
    random_qr_controls = []
    for seed in seeds:
        perm_key, gauss_key = jax.random.split(jax.random.PRNGKey(int(seed)))

        perm = jax.random.permutation(perm_key, N_TOTAL_ROWS)
        permutation_controls.append(score_pairs(projected[perm]))

        g = jax.random.normal(gauss_key, (N_TOTAL_ROWS, WIDTH), dtype=jnp.float32)
        g_centered = g - jnp.mean(g, axis=0, keepdims=True)
        q, _ = jnp.linalg.qr(g_centered, mode="reduced")
        random_qr_controls.append(score_pairs(q * singular[None, :]))

    perm_median = float(np.median(permutation_controls))
    rand_median = float(np.median(random_qr_controls))
    gate = bool(
        projected_correct >= 20
        and projected_correct >= perm_median + 5
        and projected_correct >= rand_median + 5
        and projected_correct >= full_correct - 2
    )

    return {
        "n_train_pairs": N_TRAIN_PAIRS,
        "n_test_pairs": N_TEST_PAIRS,
        "width": WIDTH,
        "seeds": list(seeds),
        "full_correct": full_correct,
        "projected_correct": projected_correct,
        "permutation_controls": permutation_controls,
        "permutation_median": perm_median,
        "random_qr_controls": random_qr_controls,
        "random_qr_median": rand_median,
        "length_only_correct": 0,
        "gate": gate,
    }


def main():
    print(json.dumps(run(), indent=2))


if __name__ == "__main__":
    main()

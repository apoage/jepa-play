# Hidden maps: discovering and composing two anonymous orthogonal transitions

Rung 3 synthetic diagnostic ([experiment](../../experiments/hidden_maps.py),
[results](hidden-maps.json), [tests](../../tests/test_hidden_maps.py)).

## Setup

Each seed (21, 22, 23) independently samples two `12x12` Haar orthogonal row
maps and generates 96 unit-norm isotropic Gaussian starts per map (192 total
pairs). Targets are `unit(x @ map + 0.01 * N(0, I))`. Rows are jointly
shuffled. The learner receives only the aligned arrays `(X, Y)` with no labels,
names, types, or group indices.

1. **Discovery.** Compute the pair affinity
   `A = exp(-((X @ X.T - Y @ Y.T) / 0.03)^2)` with zero diagonal, apply
   symmetric degree normalization `D^{-1/2} A D^{-1/2}`, and partition rows by
   the sign of the second largest eigenvector.
2. **Fitting.** Fit one linear map per cluster using ridge regression
   (`ridge=0.001`) via JAX solve.
3. **Planning.** For 128 new unit starts per seed with balanced true two-step
   plans (`00`, `01`, `10`, `11`, 32 each), the goal is the exact noiseless
   two-step output under the true maps. The planner evaluates all four plans by
   cosine similarity to the goal, rejecting ties. Cluster naming is aligned to
   true labels only when computing metrics.

## Results

| Seed | Primary cluster | Primary plans | Primary mixed (`01`/`10`) | Mean cosine | Random control | Oracle | Reversed picks match | Gates |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| 21 | 192/192 | 128/128 | 64/64 | 0.9999 | 35/128 | 128/128 | True | Pass |
| 22 | 192/192 | 128/128 | 64/64 | 0.9998 | 65/128 | 128/128 | True | Pass |
| 23 | 192/192 | 128/128 | 64/64 | 0.9999 | 52/128 | 128/128 | True | Pass |

Across all three seeds:
- Exact join control scored 0/128 (zero test starts, intermediates, or goals
  matched demonstration nodes within `1e-6`).
- Reversing the demonstration rows produced identical cluster partitions (up to
  global swap) and identical per-query picks.
- Every frozen gate passed on each seed individually (`cluster >= 173/192`,
  `plans >= 112/128`, `mixed >= 56/64`, `primary >= random + 32`,
  `oracle >= 120/128`, no exact join).

## Limitations

- The number of maps (2) is known in advance.
- Both true transitions are orthogonal; inner-product preservation
  (`X @ X.T - Y @ Y.T`) relies directly on this orthogonal prior and would not
  separate arbitrary non-orthogonal linear maps.
- Goals are provided as exact noiseless target vectors in the same latent
  space; no natural language, noisy encoder, or learned observation model is
  tested.
- Planning exhaustively checks all four length-2 compositions rather than
  searching over a larger or variable-depth horizon.

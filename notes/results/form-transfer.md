# Round 146 · Does a learned spelling adapter help frozen JEPA choice?

**Keep the uncompressed cosine baseline.** With the original Glimmer vectors, direct cosine chose the corresponding spelling for all 46 names against their paired distractor. That gives 92/92 strict groups after repeating 23 pairs over two layouts and two delays. In a separate exploratory check with all 46 candidates competing at once, it chose 43/46 correctly. These are familiar evaluation names from [round 136](name-choice.md). This is spelling recognition with frozen teacher exports, with no evidence of improved reasoning.

| Projector seed | Paired exact | Paired alternate | Reversed exact | Shifted goals | Random goals | Cosine after projection, alternate | Shuffled fit, alternate | Supervised fit, alternate | Random weights, alternate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 92 | 46 | 0 | 18 | 19 | 60 | 31 | 30 | 30 |
| 12 | 92 | 45 | 0 | 8 | 11 | 52 | 36 | 28 | 33 |
| 13 | 92 | 14 | 0 | 15 | 12 | 44 | 27 | 13 | 25 |

The [paired projector](../../experiments/form_projector.py) retained identical forms and reached an effective covariance rank near 32 for every fit. Even the best alternate score missed the 69/92 floor. It also missed the proposed 48/92 preliminary screen. Direct cosine on the same projected vectors beat every paired predictor. Stop tuning this adapter for the live controller. In particular these exports do not establish transfer to the older MiniLM task.

## Protocol

[Split](../../experiments/form_split.py) all four training fields by relation row with seed 743. Exclude both forms of the 46 test names and greedily exclude shared tokens, including between forms. Only 64 of the original 80 capital and adjective candidates survived the within-pair and test-token checks. Take 16 development and 64 fit pairs from the wider training pool. Store only numeric arrays locally. No test names enter fitting.

Train a shared 6,656 × 32 projection (212,992 additional FP32 values) with row centering and normalization, full batches, 256 Adam steps at 0.001. Use per-coordinate squared alignment plus ten times the covariance penalty. Compare shifted training correspondences, symmetric identity classification and untrained initialization. The first three arms share the same budget. All use the same frozen width-38 seed-12 [single-target predictor](single-target.md). The simulator supplies both actions and compares predicted consequences. This cycle trains the adapter only.

Require every paired fit to reach 82 exact, 69 alternate, a 23-group lead over each goal control, at least 12 over the earlier SVD cosine score of 36, zero reversed exact groups and fit effective rank at least eight. Require an additional 12 over same-projection cosine, supervised and shuffled fits for a reasoning claim. No promotion.

Call experiments.form_split.prepare with the local export root and a new numeric data directory. With DATA, FITS, FROZEN and SCORES pointing to those inputs and new outputs, run the following under the GPU lease. FROZEN contains w38_n128/fit/jepa/12.npz.

```bash
.venv/bin/python -m experiments.form_transfer "$DATA" "$FITS"
.venv/bin/python -m experiments.form_transfer "$DATA" "$FITS" --evaluate "$FROZEN" --out "$SCORES"
```

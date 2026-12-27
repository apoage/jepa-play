# Does a Glimmer-derived input map help on spelling alone?

**Reject this map.** With no test-time teacher codes, the teacher-derived map scored 15.47 of 25 on average. Spelling-only PCA reached 16.38. The teacher beat spelling PCA on one of eight seeds. No recurrent weights were changed. This experiment measured a candidate input representation before controller training.

[Maps](../../experiments/spelling_map.py) · [Probe](../../experiments/spelling_probe.py) · [Earlier 25/25 result with a codebook](lexical-projection.md)

## Frozen design

J550–551 used the same 40 training and 25 familiar evaluation pairs. The loader reads the historical archive to check prior tokenization. Only training names supply teacher vectors. Test spellings enter through signed byte n-grams alone. The evaluator supplies paired alternatives and asks which is the capital name versus the adjective.

Hash casefolded UTF-8 byte unigrams through trigrams with boundary markers into 32 signed bins and normalize. Fit ridge (.1) from 80 training spellings to the top 12 centered principal scores of pooled Glimmer training rows. Use the same fit for shuffled scores and random centered orthonormal targets scaled by teacher singular values. Scale each 12 × 32 map to Frobenius norm √12, concatenate its negative and apply ReLU. Each mapped arm costs 768 dense slots with 384 independent coefficients, plus a 24-value role direction. Raw spelling uses only a 32-value direction. Teacher acquisition and PCA are offline costs. The full teacher target matrix is 80 × 6,656 before compression.

Score with the mean labeled training difference using nested pair budgets. Each entry is mean strict wins out of 25, ties fail. JAX CPU FP32 highest, seeds 55000–55007. Run <code>python -m experiments.spelling_probe</code> with the original local exports.

| Map | 1 | 4 | 12 | 40 | Mean |
|---|---:|---:|---:|---:|---:|
| Glimmer | 15.125 | 15.500 | 15.250 | 16.000 | 15.47 |
| Shuffled targets | 13.375 | 13.125 | 14.000 | 14.125 | 13.66 |
| Matched random targets | 12.250 | 13.625 | 13.750 | 14.625 | 13.56 |
| Gaussian | 13.500 | 14.000 | 14.125 | 16.250 | 14.47 |
| Orthogonal | 14.625 | 14.375 | 15.750 | 16.375 | 15.28 |
| Authored cosine basis | 13.375 | 14.375 | 17.375 | 18.000 | 15.78 |
| Spelling PCA, uncentered | 13.625 | 15.375 | 17.500 | 19.000 | 16.38 |
| Raw spelling | 12.750 | 13.875 | 16.875 | 18.000 | 15.38 |

Require mean ≥18, ≥2 above the best comparison and wins over each comparison on ≥6 seeds after averaging budgets. All three conditions failed. The one-pair lead is exploratory. Seeds repeat the same test pairs and cannot establish generalization beyond this bank. This rules out advancing this spelling interface under the declared gate. Transfer from contextual transformations remains open.

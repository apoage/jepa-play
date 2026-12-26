# J239. Verb-position transfer for frozen J232 text routing

**Overall gate:** FAIL

In the [first run](verb-position.json) and [repeat](verb-position-repeat.json), both moved layouts failed with all prerequisites met. In each run the original order solved both paths in 1,536 of 1,536 pairs at step eight. Moving the verb to either end solved zero pairs at step eight. Restoring the original order recovered every prediction. The tables below show the first run. Replay files retain predictions and score hashes.

Each seed required at least 95% paired accuracy at step one, 90% at step eight and a 40 percentage point advantage at step eight over swapping the verbs in the same layout. A pair counts only if both endpoints are correct.

J232 trained 50,950 parameters per seed on one update of a 12-cycle with random bindings and fixed verbs (infix `[A, V, B]`). All three fits froze before any test prompt generation. Each seed used 512 paired paths and a fresh bank of 24 entity codes, matching J233 exactly. No retraining or metadata.

## Per-Seed Paired Accuracy (k1..k8)

| Seed | Condition | k1 | k2 | k3 | k4 | k5 | k6 | k7 | k8 |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 260 | infix | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 260 | prefix | 56.84% | 1.37% | 0.39% | 0.39% | 0.00% | 0.00% | 0.00% | 0.00% |
| 260 | prefix_inverse | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 260 | prefix_flipped | 38.67% | 1.17% | 0.59% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 260 | suffix | 53.52% | 2.34% | 0.78% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 260 | suffix_inverse | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 260 | suffix_flipped | 38.87% | 1.37% | 0.98% | 0.39% | 0.00% | 0.00% | 0.00% | 0.00% |
| 261 | infix | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 261 | prefix | 55.86% | 2.54% | 0.78% | 0.39% | 0.00% | 0.00% | 0.00% | 0.00% |
| 261 | prefix_inverse | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 261 | prefix_flipped | 38.87% | 2.54% | 1.17% | 0.39% | 0.00% | 0.00% | 0.00% | 0.00% |
| 261 | suffix | 54.88% | 2.93% | 1.37% | 1.37% | 0.00% | 0.00% | 0.00% | 0.00% |
| 261 | suffix_inverse | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 261 | suffix_flipped | 35.35% | 2.93% | 0.59% | 0.59% | 0.00% | 0.00% | 0.00% | 0.00% |
| 262 | infix | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 262 | prefix | 53.12% | 5.86% | 0.98% | 0.59% | 0.00% | 0.00% | 0.00% | 0.00% |
| 262 | prefix_inverse | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 262 | prefix_flipped | 42.77% | 3.32% | 0.98% | 0.78% | 0.00% | 0.00% | 0.20% | 0.00% |
| 262 | suffix | 48.05% | 2.73% | 0.98% | 0.39% | 0.20% | 0.00% | 0.20% | 0.00% |
| 262 | suffix_inverse | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 262 | suffix_flipped | 39.45% | 3.71% | 0.98% | 0.39% | 0.20% | 0.00% | 0.20% | 0.00% |

## Gates

| Seed | Prereq | Infix k1/k8 | Inv exact (P/S) | Prefix k1/k8/Δflip | Prefix | Suffix k1/k8/Δflip | Suffix | Pass |
|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 260 | True | 100.00%/100.00% | True/True | 56.84%/0.00%/+0.00% | False | 53.52%/0.00%/+0.00% | False | False |
| 261 | True | 100.00%/100.00% | True/True | 55.86%/0.00%/+0.00% | False | 54.88%/0.00%/+0.00% | False | False |
| 262 | True | 100.00%/100.00% | True/True | 53.12%/0.00%/+0.00% | False | 48.05%/0.00%/+0.00% | False | False |

## Routing Diagnostic (mean key on true source, value on true dest; scorer only)

| Seed | Layout | Verb | Key on src | Val on dst | Mean key [p0,p1,p2] | Mean val [p0,p1,p2] |
|---:|:---|:---|---:|---:|:---|:---|
| 260 | infix | follows | 0.7629 | 0.9962 | [0.7629, 0.1458, 0.0913] | [0.0022, 0.0016, 0.9962] |
| 260 | infix | precedes | 0.7836 | 0.9965 | [0.0771, 0.1393, 0.7836] | [0.9965, 0.0016, 0.0019] |
| 260 | prefix | follows | 0.3180 | 0.4788 | [0.3447, 0.318, 0.3373] | [0.3846, 0.1367, 0.4788] |
| 260 | prefix | precedes | 0.3777 | 0.1918 | [0.3568, 0.2655, 0.3777] | [0.3827, 0.1918, 0.4255] |
| 260 | suffix | follows | 0.3856 | 0.1827 | [0.3856, 0.2741, 0.3403] | [0.3862, 0.1827, 0.4311] |
| 260 | suffix | precedes | 0.3221 | 0.4654 | [0.3317, 0.3221, 0.3463] | [0.4654, 0.1466, 0.388] |
| 261 | infix | follows | 0.7806 | 0.9962 | [0.7806, 0.1353, 0.0841] | [0.0021, 0.0017, 0.9963] |
| 261 | infix | precedes | 0.7930 | 0.9966 | [0.0823, 0.1247, 0.793] | [0.9966, 0.0015, 0.0019] |
| 261 | prefix | follows | 0.3034 | 0.4770 | [0.3408, 0.3034, 0.3558] | [0.3735, 0.1495, 0.477] |
| 261 | prefix | precedes | 0.3452 | 0.1732 | [0.3889, 0.2659, 0.3452] | [0.3743, 0.1732, 0.4525] |
| 261 | suffix | follows | 0.3713 | 0.1978 | [0.3713, 0.2939, 0.3348] | [0.3917, 0.1978, 0.4104] |
| 261 | suffix | precedes | 0.2862 | 0.4337 | [0.3764, 0.2862, 0.3374] | [0.4337, 0.1558, 0.4104] |
| 262 | infix | follows | 0.7582 | 0.9961 | [0.7582, 0.1459, 0.0958] | [0.0021, 0.0017, 0.9961] |
| 262 | infix | precedes | 0.7643 | 0.9966 | [0.0901, 0.1456, 0.7643] | [0.9966, 0.0016, 0.0018] |
| 262 | prefix | follows | 0.3016 | 0.5071 | [0.3498, 0.3016, 0.3487] | [0.3783, 0.1146, 0.5071] |
| 262 | prefix | precedes | 0.3589 | 0.1452 | [0.3738, 0.2672, 0.3589] | [0.402, 0.1452, 0.4528] |
| 262 | suffix | follows | 0.3854 | 0.1223 | [0.3854, 0.2693, 0.3453] | [0.4535, 0.1223, 0.4241] |
| 262 | suffix | precedes | 0.2812 | 0.4860 | [0.3673, 0.2812, 0.3516] | [0.486, 0.1263, 0.3877] |

This diagnoses fixed-grammar transfer on synthetic text only. No claim of natural language or novel vocabulary.

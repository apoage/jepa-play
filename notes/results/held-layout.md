# J240. Held-layout transfer for frozen J232 text routing

**Overall gate:** FAIL

In the [initial run](held-layout.json) and [repeat](held-layout-repeat.json), the model solved both paths in all 1,536 pairs at step eight for each familiar layout and zero pairs for the held-out combinations. Restoring infix order recovered every prediction. Both runs used the same seeds. The tables show the first run. Independent reconstruction of the training tokens from each seed matched the saved hashes and confirmed both withheld combinations were absent.

Each seed required at least 95% paired correctness at step one, 90% at step eight and a 40 percentage point advantage at step eight over flipping the held verbs.

J232 trained 50,950 parameters per seed on one update of a 12-cycle with random bindings and fixed verbs. Training clauses were permuted once before minibatch sampling: each clause stayed `infix` (50%) or moved `FOLLOWS` to `prefix` / `PRECEDES` to `suffix` (50%). All three fits froze before any test prompt generation. Each seed used 512 paired paths and a fresh bank of 24 entity codes, matching J233 exactly. No retraining or metadata.

> **Disclosure:** Moved layout predicts verb during training (`prefix` => `FOLLOWS`, `suffix` => `PRECEDES`), and that association is reversed on `held` (`suffix` => `FOLLOWS`, `prefix` => `PRECEDES`). Synthetic grammar only; no claim of natural language.

## Training Layout Cell Counts

| Seed | follows_infix | precedes_infix | follows_prefix | precedes_suffix | follows_suffix | precedes_prefix | Cells OK | Layout SHA256 |
|---:|---:|---:|---:|---:|---:|---:|:---:|:---|
| 263 | 12431 | 12269 | 12248 | 12204 | 0 | 0 | True | `213e2e93afe7db8a` |
| 264 | 12095 | 12581 | 12119 | 12357 | 0 | 0 | True | `69246bb7f7cfc5f1` |
| 265 | 12309 | 12120 | 12430 | 12293 | 0 | 0 | True | `fdeaf19e89f821e0` |

## Per-Seed Paired Accuracy (k1..k8)

| Seed | Condition | k1 | k2 | k3 | k4 | k5 | k6 | k7 | k8 |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 263 | infix | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 263 | seen | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 263 | held | 6.64% | 1.76% | 0.78% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 263 | held_flipped | 3.91% | 0.20% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 263 | oracle | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 264 | infix | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 264 | seen | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 264 | held | 2.73% | 1.17% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 264 | held_flipped | 2.93% | 0.59% | 0.00% | 0.20% | 0.00% | 0.00% | 0.00% | 0.00% |
| 264 | oracle | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 265 | infix | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 265 | seen | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 265 | held | 5.47% | 1.37% | 0.20% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 265 | held_flipped | 2.54% | 0.20% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 265 | oracle | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |

## Gates

| Seed | Prereq | Infix k1/k8 | Seen k1/k8 | Oracle | Held k1/k8 | Held flip k8 | Δflip | Transfer | Pass |
|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 263 | True | 100.00%/100.00% | 100.00%/100.00% | True | 6.64%/0.00% | 0.00% | +0.00% | False | False |
| 264 | True | 100.00%/100.00% | 100.00%/100.00% | True | 2.73%/0.00% | 0.00% | +0.00% | False | False |
| 265 | True | 100.00%/100.00% | 100.00%/100.00% | True | 5.47%/0.00% | 0.00% | +0.00% | False | False |

## Routing Diagnostic (mean key on true source, value on true dest; scorer only)

| Seed | Condition | Verb | Layout | Key on src | Val on dst | Mean key [p0,p1,p2] | Mean val [p0,p1,p2] |
|---:|:---|:---|:---|---:|---:|:---|:---|
| 263 | infix | follows | infix | 0.6915 | 0.9970 | [0.6915, 0.2353, 0.0732] | [0.0015, 0.0016, 0.997] |
| 263 | infix | precedes | infix | 0.6838 | 0.9980 | [0.0677, 0.2484, 0.6839] | [0.998, 0.0011, 0.0008] |
| 263 | seen | follows | prefix | 0.6836 | 0.9975 | [0.2504, 0.6836, 0.066] | [0.0012, 0.0013, 0.9975] |
| 263 | seen | precedes | suffix | 0.6810 | 0.9986 | [0.0548, 0.681, 0.2642] | [0.9986, 0.0008, 0.0005] |
| 263 | held | follows | suffix | 0.3278 | 0.1601 | [0.3278, 0.3529, 0.3193] | [0.4285, 0.1601, 0.4115] |
| 263 | held | precedes | prefix | 0.3077 | 0.1502 | [0.2876, 0.4047, 0.3077] | [0.5295, 0.1502, 0.3203] |
| 264 | infix | follows | infix | 0.6977 | 0.9971 | [0.6977, 0.2334, 0.069] | [0.0017, 0.0012, 0.9971] |
| 264 | infix | precedes | infix | 0.6883 | 0.9958 | [0.0785, 0.2331, 0.6883] | [0.9958, 0.0019, 0.0023] |
| 264 | seen | follows | prefix | 0.6668 | 0.9989 | [0.2748, 0.6668, 0.0584] | [0.0004, 0.0007, 0.9989] |
| 264 | seen | precedes | suffix | 0.7078 | 0.9957 | [0.0697, 0.7078, 0.2225] | [0.9957, 0.0019, 0.0024] |
| 264 | held | follows | suffix | 0.2967 | 0.1236 | [0.2967, 0.4103, 0.293] | [0.5269, 0.1236, 0.3496] |
| 264 | held | precedes | prefix | 0.2114 | 0.0709 | [0.3522, 0.4364, 0.2114] | [0.1261, 0.0709, 0.8029] |
| 265 | infix | follows | infix | 0.6855 | 0.9958 | [0.6855, 0.2423, 0.0722] | [0.0021, 0.0021, 0.9958] |
| 265 | infix | precedes | infix | 0.6947 | 0.9963 | [0.0652, 0.2401, 0.6947] | [0.9963, 0.0019, 0.0018] |
| 265 | seen | follows | prefix | 0.6650 | 0.9970 | [0.2615, 0.665, 0.0735] | [0.0013, 0.0016, 0.997] |
| 265 | seen | precedes | suffix | 0.6688 | 0.9962 | [0.0623, 0.6688, 0.2689] | [0.9962, 0.0017, 0.0021] |
| 265 | held | follows | suffix | 0.2871 | 0.1245 | [0.2871, 0.3988, 0.3141] | [0.5555, 0.1245, 0.3199] |
| 265 | held | precedes | prefix | 0.2512 | 0.1322 | [0.3209, 0.4279, 0.2512] | [0.3093, 0.1322, 0.5585] |

This diagnoses verb/position recombination on synthetic text only. No claim of natural language or novel vocabulary.

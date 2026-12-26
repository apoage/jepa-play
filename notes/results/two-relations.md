# J243. Two relations with supplied action conditioning

**Overall gate:** PASS

In a separate JAX 0.12.2 initialization check, the RTX 3090 reproduced all saved starting fingerprints. CPU initialization matched for seeds 269 and 270. One of 256 float32 entries differed by about 9.31 × 10⁻¹⁰ for seed 271. Across the two GPU runs, trained fingerprints differed but all recorded predictions agreed.

In the [initial run](two-relations.json) and [repeat](two-relations-repeat.json) on the same seeds, the model followed both supplied sequences correctly through all eight steps on all 1,536 held-out graph pairs per run. Removing the action bonus solved zero pairs at step eight. Flipping every action solved 13 of 1,536 pairs against the original goals.

Each pair shares the graph and start. Only the first requested action changes. Each source has two different successors, and each relation is a permutation, so the two paths remain distinct through every subsequent shared action. Training used one-step targets. The test supplied the action sequence one bit at a time. Calls count individual state updates across four conditions and two arms, including batched execution.

Each seed required paired accuracy of at least 95% at step one and 90% at step eight on both familiar and held layouts. Held accuracy at step eight had to beat both controls by at least 40 percentage points.

Single shared linear router `W[64, 4]` (256 float32 scalars, no bias, logit scale `8.0`) produces a joint softmax over 12 `(slot, relation, direction)` choices per clause. Summing over `r` mixes candidate keys/values exactly as in J241; summing over `slot` and `d` produces two relation probabilities per clause. Attention logits are `10*cos(state, key) + 10*prob(requested action)`. All three fits froze before test generation.

> **Disclosure:** Fixed synthetic grammar (24 clauses, 12 nodes, two Hamiltonian cycles), supplied action bit channel and 8-step horizon. No claim of relation discovery, autonomous planning, or general language.

## Per-Seed Paired Accuracy (k1..k8)

| Seed | Condition | k1 | k2 | k3 | k4 | k5 | k6 | k7 | k8 |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 269 | seen | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 269 | held | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 269 | zero_bonus | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 269 | flip_actions | 0.00% | 0.98% | 0.78% | 1.37% | 0.00% | 1.37% | 0.39% | 0.98% |
| 270 | seen | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 270 | held | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 270 | zero_bonus | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 270 | flip_actions | 0.00% | 0.98% | 0.78% | 0.98% | 0.78% | 0.78% | 0.98% | 1.17% |
| 271 | seen | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 271 | held | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 271 | zero_bonus | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 271 | flip_actions | 0.00% | 0.59% | 0.59% | 0.39% | 0.59% | 0.59% | 0.78% | 0.39% |

## Gates

| Seed | Prereq | Seen k1/k8 | Held k1/k8 | Zero k8 | Flip k8 | Δzero | Δflip | Calls | Pass |
|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---:|:---:|
| 269 | True | 100.00%/100.00% | 100.00%/100.00% | 0.00% | 0.98% | +100.00% | +99.02% | 32768 | True |
| 270 | True | 100.00%/100.00% | 100.00%/100.00% | 0.00% | 1.17% | +100.00% | +98.83% | 32768 | True |
| 271 | True | 100.00%/100.00% | 100.00%/100.00% | 0.00% | 0.39% | +100.00% | +99.61% | 32768 | True |

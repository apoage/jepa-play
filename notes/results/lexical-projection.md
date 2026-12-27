# Does lexical role survive compression to 32 coordinates?

**Yes on 25 familiar benchmark pairs.** A supervised direction ranked a capital name above its paired nationality adjective 25 times at both widths. The test never asks which city is the capital. Suffixes or spelling may suffice. The controller took no actions.

[Projection](../../experiments/lexical_projection.py) · [Controls](../../experiments/lexical_controls.py) · [Earlier benchmark](multitoken.md) · [Export audit](../extraction-feasibility.md)

Use the first spelling only. Normalize each piece, average and renormalize. Of 55 evaluation groups, 50 capital/adjective pairs share no used token ID with any name across all four training columns. Of those, 25 match on token count. The legacy loader reads the whole archive. Only first spellings enter pooling, projection and scoring. Existing benchmark results were known. This is a compression check on reused data.

Fit the center and 32 leading right singular vectors on the 80 capital and adjective rows of the 40 training groups. In each arm compute the mean training difference and count positive dot products with the 25 test differences. Ties fail. Python supplies the two candidates and training labels.

| Representation | Correct out of 25 |
|---|---:|
| Original 6,656 coordinates | 25 |
| Projected 32 | 25 |
| Shuffle all 130 projected identities, median (range) | 12.5 (7–19) |
| Centered Gaussian QR with training singular values, median (range) | 13 (8–17) |
| Token count, all ties | 0 |

J544–545 required at least 20, at least five above both medians, and within two of full width. Passed. The shuffle mixes train and test rows after projection as an alignment null. QR matches spectral proportions across the entire random bank, without matching the training subset covariance exactly. Neither is a learned policy.

Run `JAX_PLATFORMS=cpu python -m experiments.lexical_controls` with the original local exports. JAX FP32, seeds 54400–54431. Independent float64 training Gram eigendecomposition confirmed both counts. A stored 130 × 32 bank costs 4,160 values plus indexing. The offline projection alone has 212,992 coefficients plus centering. No teacher inference or recurrent initialization occurred. Next compare grounded initializations with equal deployment costs and counterfactual action rules.

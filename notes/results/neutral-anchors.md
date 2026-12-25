# Neutral-anchors probe (J73-neutral-anchors)

**Goal:** R3 round 3. With J72 neutral axis total already known (`1568/1840`), test whether pooling 40 unordered association-prompt pairs into an unoriented axis improves over a single labeled association direction alone. No capital cue vectors are passed to the learner or scoring.

**Result:** **PASS** (all 3 predeclared gates met, no tuning).

## Setup
- **Config:** `seed=71`, `goal_rule="none"`, `deterministic=True`, `planning=False`, `cue="association_only"`.
- **Device:** `NVIDIA GeForce RTX 3090`.
- **Cache digest:** `3e66730716bf9fa239201d12103f5a08c0593af8d710d8b98828c30f0369c9b2` (matches J72).
- **Inputs:** 172 association-cue prompts only (40 training pairs + 46 disjoint eval pairs, 2 candidates each). Disjoint full entity names; exact pair lookup coverage = `0/46`.
- **Method:** Fit one unoriented association axis from unit vector differences of the 40 unordered training pairs (`eigh(X @ X.T)` top eigenvector, `neutral_top_eigenvalue=0.529135`). Independently for each of the 40 training countries:
  - `primary`: orient that unoriented axis by only that country's labeled association anchor (zero projection returns zero vector => strict ties fail).
  - `single_anchor`: unit difference of that country's labeled association anchor pair alone.
- **Scoring:** Dot product on all 46 disjoint J20 eval pairs per anchor (`40 x 46 = 1840` anchor-eval observations per arm; strict ties fail).
- **Artifacts:** `notes/results/neutral-anchors.json` (`58086` bytes, compact JSON, no raw vectors/weights/local absolute paths).

## Scores

| Arm | Total / 1840 | Min | Median | Max |
|---|---:|---:|---:|---:|
| `primary` (pooled neutral axis) | 1568 | 5 | 41.0 | 41 |
| `single_anchor` (one labeled pair) | 1340 | 17 | 35.5 | 42 |

- **Paired primary vs single_anchor:** `327` gains, `99` losses, `net = +228`.
- **Per-anchor comparison (primary vs single_anchor):** `36` improving, `1` tied, `3` regressing.
- **Sign consistency (neutral):** `2` kept, `38` flipped, `0` zero projection.
- **Exact lookup coverage:** `0 / 46`.

## Predeclared Gates

| Gate | Value | Threshold | Passed |
|---|---:|---:|:---:|
| `matches_j72_neutral_picks` | exact match (`1568`) | exact match | True |
| `beats_single_by_80` | `+228` | `>= 80` | True |
| `improves_on_at_least_24_anchors` | `36` | `>= 24` | True |

## Limitations
- **Known primary & reused split:** The J72 neutral axis total (`1568/1840`) was already known and the J20 split is reused across rounds. This is a targeted comparison against the unseen `single_anchor` association baseline, not a fresh held-out benchmark.
- **No pseudoreplication claims:** The `1840` observations share the same `46` eval pairs across all `40` anchors and are not independent draws.
- **Supplied pairs:** The learner receives curated matched country-city pairs rather than discovering candidate pairings from scratch.
- **Teacher inference on eval questions:** All vectors come from cached teacher prompt embeddings on the eval questions.
- **Shared subwords:** Full entity names are disjoint, but subword overlap exists between train and eval sets.
- **Possible city salience confound:** Without a wrong-country association prompt control, high accuracy on association prompts could reflect general city salience rather than country-city association.
- **Cannot establish country binding:** This probe does not test whether the representation binds a city to its specific country.

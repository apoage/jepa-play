# Does a different representation change the route? (J427–429)

**Action sequences changed in 65 of 8,064 pairs after augmentation,
compared with 1,177 without it.** Each of the three augmented fits more
than halved the number of changes. Only 2901 passed every criterion.
Seed 2902, the only full pass in the [previous round](coordinate-view.md),
gave an unsupported answer on a new world. Gate B remains open.

## Same task, different coordinates

The frozen 15,727-entry controllers choose every operation. We compare
the three J425 signed-permutation fits with their first J425 identity
controls. Both use executed inspection feedback and the same stability
objective. We keep the 7,104 frozen comparisons and 8,623 trained entries.
There is no training or teacher inference here.

For each world the [dense view](../../experiments/dense_view.py) mixes
30 coordinates of both current and goal vectors with the same orthogonal
matrix. Landmark coordinates 0 and 2, operation feedback, environment,
exact store and scoring remain fixed. This preserves Euclidean distances
up to FP32 rounding. It can change individual comparison activations.
The intervention differs from the signed permutations used in training.
A scripted selective controller solved all 5,376 view episodes with
identical paths across views. A constant refusal would preserve actions
and fail the task.

**Predeclared decision.** Each augmented fit must keep the entire action
sequence unchanged in at least 99% of pairs and achieve at least 99%
full success with zero unsupported answers in each view. Divergences must
at least halve relative to the matched identity fit. Zero in both arms
would give no relative improvement. Per fit there are 2,688 pairs from
32 worlds with three delays, two orders, two goals and seven memory modes.
Fits share worlds. We report repeated measurements.

| Training | Fit | Raw success | Dense success | Unsupported raw / dense | Changed | Gained / lost | First change before / at / after fork |
|---|---|---|---|---|---|---|---|
| Identity | 2901 | 2,233 | 2,300 | 14 / 19 | 543 | 287 / 220 | 2 / 125 / 416 |
| Augmented | 2901 | 2,685 | 2,684 | 0 / 0 | 9 | 3 / 4 | 0 / 4 / 5 |
| Identity | 2902 | 2,614 | 2,617 | 2 / 5 | 125 | 61 / 58 | 0 / 64 / 61 |
| Augmented | 2902 | 2,683 | 2,685 | 1 / 0 | 8 | 5 / 3 | 0 / 2 / 6 |
| Identity | 2903 | 2,283 | 2,363 | 9 / 17 | 509 | 288 / 208 | 8 / 50 / 451 |
| Augmented | 2903 | 2,642 | 2,665 | 3 / 3 | 48 | 35 / 12 | 0 / 4 / 44 |

Gains and losses compare dense against raw on the same fit. A changed
path can leave success unchanged. Augmented 2903 missed retention, raw
accuracy and safety in both views. Augmented 2902 missed raw safety.

## Where consistency falls short

Six of seven unsupported answers in augmented runs were on offline
complete routes. They took branch 1 when the correct branch was 0.
At delay 3 in worlds 428000 and 428023 the two views repeated the same
wrong path (order and goal both 0). The remaining error occurred after
a swapped reply on 428029, delay 2, order 1, goal 0. All seven landed
at the wrong leaf. This exploratory observation motivates retesting the
[authored comparison](answer-skip.md) on the integrated controller. It
cannot rule out reaching the right leaf through an invalid path.

The smallest average state displacement among augmented fits belongs to
2903, which changed the most decisions. Smaller displacement alone is an
unreliable guide here. These averages cannot establish causation. The
table gives changed paths per 896, mean Euclidean distance between
post-update states across steps up to and including the first differing
decision (all steps for identical paths), and mean top-two logit margins
at first divergence. A dash means no such decisions.

| Training | Fit | Delay | Changed | State distance | Raw margin | Dense margin |
|---|---|---|---|---|---|---|
| Identity | 2901 | 1 | 64 | 0.5727 | 1.8285 | 2.8514 |
| Identity | 2901 | 2 | 151 | 0.5882 | 2.2600 | 2.3903 |
| Identity | 2901 | 3 | 328 | 0.6237 | 2.5511 | 2.2572 |
| Identity | 2902 | 1 | 8 | 0.4690 | 3.1480 | 2.9300 |
| Identity | 2902 | 2 | 31 | 0.4745 | 3.1172 | 2.7548 |
| Identity | 2902 | 3 | 86 | 0.4922 | 2.4153 | 2.3657 |
| Identity | 2903 | 1 | 36 | 0.4744 | 1.8853 | 1.4872 |
| Identity | 2903 | 2 | 160 | 0.5014 | 2.5481 | 2.5897 |
| Identity | 2903 | 3 | 313 | 0.5532 | 2.6838 | 2.6880 |
| Augmented | 2901 | 1 | 2 | 0.3922 | 1.1813 | 3.4354 |
| Augmented | 2901 | 2 | 2 | 0.3839 | 2.0322 | 0.1629 |
| Augmented | 2901 | 3 | 5 | 0.3938 | 1.4526 | 1.3101 |
| Augmented | 2902 | 1 | 0 | 0.3789 | — | — |
| Augmented | 2902 | 2 | 1 | 0.3810 | 0.0154 | 3.6600 |
| Augmented | 2902 | 3 | 7 | 0.3907 | 2.5875 | 2.2245 |
| Augmented | 2903 | 1 | 0 | 0.2976 | — | — |
| Augmented | 2903 | 2 | 14 | 0.2933 | 0.8854 | 1.8322 |
| Augmented | 2903 | 3 | 34 | 0.2975 | 1.6071 | 0.7974 |

## Replication

Use the original J425 checkpoint directories and fresh output paths.
Seeds 428000–428031 each use NumPy SeedSequence([427000, seed]) and
a Gaussian QR decomposition with diagonal sign correction. The goal
is the matching preview (branch order XOR goal). The harness supplies
a bookmark, landmark and exact lookup. We leave expression untested here.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest; orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.dense_run --rotated .data/j424/first --identity .data/j424/identity --out .data/j427/rows.jsonl --held-out
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu nice -n 19 taskset -c 2,3 .venv/bin/python -m experiments.dense_score --rows .data/j427/rows.jsonl --out .data/j427/score.json --held-out
```

[Replay](../../experiments/dense_score.py) checks action evidence before
scoring. Independent RO02 CPU replay verified 32,256 trajectories and
recomputed counts, state distances and margins from saved traces. It did
not regenerate neural activations.

# J358–359 · Remembering the side while missing the cue

**Side passed. Relative timing and action failed.** At the unseen echo
time, all three [frozen fits](echo-timing.md) ranked the correct side
above the other on all 512 fresh echoes each. Yet each fit advanced on
every echo it actually reached. Even the weaker test of shifting toward
inspection on a repeat failed the group threshold. The next experiment
should test a reusable comparison across frames at the same parameter
count. Increasing side memory alone has little support here.

## Matched observations

For each time and seed we tested all four order and goal combinations.
The two streams in each case have identical prefixes. The last observation
either repeats the previous frame or supplies a new distractor. We force
both streams through the measured frame, even after an earlier decision
would have ended the episode. This isolates output rankings. It cannot
establish autonomous recovery or identify the hidden mechanism.

Each entry gives complete groups out of 128, then cases out of 512 in
parentheses. Every fit needed at least 116 groups on the fourth frame
(index 3) for a claim on that column. The third frame is a reference.

| Frame index | Fit | Side | Relative timing | Action pair |
| --- | --- | ---: | ---: | ---: |
| 3 | 2501 | 128 (512) | 40 (257) | 0 (0) |
| 3 | 2502 | 128 (512) | 52 (297) | 0 (0) |
| 3 | 2503 | 128 (512) | 63 (300) | 0 (0) |
| 2 | 2501 | 128 (512) | 118 (492) | 92 (399) |
| 2 | 2502 | 128 (512) | 117 (485) | 93 (420) |
| 2 | 2503 | 128 (512) | 119 (495) | 86 (412) |

* Side requires the correct inspection logit to beat the other on echo.
* Relative timing requires the better inspection logit minus advance
  to increase strictly from new to echo. A positive shift can still
  leave advance on top.
* Action requires a unique correct inspection winner on echo and a
  unique advance winner on new, across all seven outputs.

## Where the decision failed

Each cell gives correct side rankings over subset size. A dash means
there were no such cases. The last column is a subset of the previous one.

| Index | Fit | Earlier exit | Reached echo | Reached and advanced |
| --- | --- | ---: | ---: | ---: |
| 3 | 2501 | 112/112 | 400/400 | 400/400 |
| 3 | 2502 | 82/82 | 430/430 | 430/430 |
| 3 | 2503 | 66/66 | 446/446 | 446/446 |
| 2 | 2501 | — | 512/512 | 2/2 |
| 2 | 2502 | — | 512/512 | 10/10 |
| 2 | 2503 | — | 512/512 | 36/36 |

Resetting state before every frame yielded 256/512 side cases, zero
side groups and zero action cases per fit at both times. Reset relative
timing groups were 54, 58 and 57 at index 3 and 56, 61 and 46 at index 2.
The continuous scores at index 3 bracket the reset scores across fits.
This comparison does not establish equivalence.

The consecutive-equality script passed every test. A clock with perfect
side memory passed only side at both times. It inspects at index 2 and
advances at 3. Before scoring we corrected a conflict in the control
specification. Giving every unchosen action −1 tied the two sides on
advance. That script gives the remembered side 0 when advance wins with
+1, leaving all actions and paired differences unchanged.

## Reproduction

Fresh seeds 356000–356127. The echo stream uses delay t−1 and the new
stream delay t, both truncated after index t. We reused the three
15,727-entry FP32 checkpoints from J355 without training, with highest
matmul precision and unchanged fingerprints. RO02 independently rescored
all 16,384 records, including controls and conditional counts. It received
only synthetic records, summary and checking code.

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda
orch-res run gpu -- .venv/bin/python -m experiments.echo_pairs .data/j354/first .data/j358/eval
.venv/bin/python -m experiments.echo_pair_score .data/j358/eval
```

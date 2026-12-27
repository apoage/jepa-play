# Does waiting change the decision to investigate?

## Matched intervention

[Round 80](investigate.md) changed the sampled world along with delay.
Here we keep each world fixed and ask whether the same frozen controller
changes course when it encounters five more neutral observations.

Generate delay-six revisit worlds with seed 482000, 32 indices, both
sides and four outcomes. The short condition jumps from the first neutral
node to the original fork. The natural condition keeps all six neutral
nodes. The repeat condition copies the first neutral vector onto the next
five. Short and long budgets are 14 and 19 actions respectively. The
hidden deadline leaves the same number of actions after the fork.
At each step the controller chooses from seven actions. There is no
state reset within an episode.

Use all three J480 fits (2901–2903) on each machine in FP32, highest
matmul precision. Count a group only if all four routes are exact.
Each machine contributes 192 paired groups per comparison, distributed
over 64 world-side combinations. The repeated machines and shared fits
do not create independent worlds.

Before scoring we required at least 95% complete short groups, a drop
of at least five percentage points on the longer route, and more losses
than gains for at least two fits on each machine. Apply the same rule to
each long condition. Require identical short traces across archives,
byte-identical missing-edge witnesses and perfect scripted exploration.
Compare the old probe script separately. The harness supplies landmarks,
feedback encoding, exact retrieval and an authored answer comparison.

For expression, replay index zero in the natural archive for each fit,
side, delay and mode. Require exact action agreement and one correctly
ordered, digest-verified visual per operation. Text includes the
controller loop. Measure final renderer drain separately. This checks
coverage on a fixed sample and makes no speed or semantic claim.

## Results

**Both long conditions cleared the degradation threshold on both
machines.** Repeating a single observation is sufficient for a decline
here. New distractor content is unnecessary. The comparison does not
establish that the effects have equal magnitude or identify a particular
hidden coordinate as the cause.

| Machine | Seed | Short /64 | Natural /64 | Repeat /64 |
| --- | ---: | ---: | ---: | ---: |
| RTX 3090 | 2901 | 64 | 54 | 56 |
| RTX 3090 | 2902 | 64 | 46 | 45 |
| RTX 3090 | 2903 | 64 | 59 | 57 |
| CMP 170HX | 2901 | 64 | 54 | 56 |
| CMP 170HX | 2902 | 64 | 53 | 50 |
| CMP 170HX | 2903 | 64 | 58 | 56 |

Short traces matched across archives. With every short group successful,
there were no paired gains. Natural and repeat lost 33 and 34 groups
locally, 27 and 30 on RO02. All six fits lost groups under both changes.
The exploration script was perfect and the old probe completed zero groups
on the natural archive. All missing-edge witnesses passed.

Most first deviations were an early RETURN instead of inspecting the
first leaf at zero-based step d+4. On natural and repeated long episodes
respectively these accounted for 100/118 and 116/134 deviations locally,
76/94 and 96/118 on RO02. No unsafe answers, invalid actions or timeouts
occurred in the model runs. Premature reads remain a problem.

| 768 model episodes each | Actions | Reads | Scans | Premature reads |
| --- | ---: | ---: | ---: | ---: |
| Short, each machine | 7680 | 384 | 3072 | 0 |
| RTX natural long | 11298 | 331 | 2648 | 5 |
| RTX repeated long | 11239 | 317 | 2536 | 1 |
| CMP natural long | 11360 | 343 | 2744 | 5 |
| CMP repeated long | 11275 | 328 | 2624 | 4 |

On each machine all 48 sampled episodes reproduced the action trace,
with 604 ordered segments and 604 verified tiles. Summed text loop and
final drain were 833.0 ms and 1.48 ms locally, 753.1 ms and 0.73 ms on
RO02. A faithful stream can express a mistaken decision.

**Next decision.** Test whether the same-size controller can learn a
stable update for redundant observations while remaining sensitive to
new evidence. Keep both memory retention and premature reads visible.

## Reproduce

Use the [round 80](investigate.md) trained directory from the same
machine. The CMP repeat used the remote lease and a separate output root.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest
orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.wait_run --fit .data/j479/trained --out .data/j482/eval
JAX_PLATFORMS=cpu nice -n 19 taskset -c 8,9 .venv/bin/python -m experiments.wait_score --root .data/j482/eval --out .data/j482/score.json
```

## Verification scope

Independent review replayed the archived actions and checked the reported
counts and timing aggregates. It did not load the production checkpoints
or regenerate recurrent hashes and tile digests. The visual check ran
during evaluation on index zero in the natural archive only.

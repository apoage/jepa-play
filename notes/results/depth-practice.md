# J342–344 · Practicing repeated reads hurts single-query control

**Benefit and reliability both failed.** Mixed practice gained 79 complete
groups on repeated retrieval. Fit 2501 accounted for all 116 gains and
fit 2503 for all 37 losses. On single queries mixed practice lost 96
groups and produced 1,426 more unsupported answers. Neither arm warrants
deployment. Park this training contrast on the current layout.

## Fresh results

| Practice | Repeated groups /384 | Nonreference answers | Read errors | Single groups /576 | Unsupported answers | Read errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed | 116 | 2,487 | 217 | 82 | 2,064 | 708 |
| Timing | 37 | 2,708 | 2,248 | 178 | 638 | 1,189 |

The pooled repeated gain exceeded the required 39, and nonreference
answers fell by 221. The fit 2503 regression violated the per-fit rule.
On single queries mixed won 30 groups and lost 126, far outside the
allowed net loss of 12. Read errors sum absolute count deviations.

| Fit | Mixed repeated /128 | Timing repeated /128 | Mixed single /192 | Timing single /192 |
| --- | ---: | ---: | ---: | ---: |
| 2501 | 116 | 0 | 82 | 90 |
| 2502 | 0 | 0 | 0 | 0 |
| 2503 | 0 | 37 | 0 | 88 |

Even fit 2501 with mixed practice made 29 nonreference answers and 13
read errors on the repeated task. Its best single delay reached 21 of
32 groups against a floor of 29. Three paired fits give limited evidence
about the distribution over training runs. Every fit shares the same
evaluation identities.

## Where the improvement came from

Exact repeated paths out of 3,072 per second condition across fits.

| Practice | Keep | Reverse | Skip | Missing | Total /12,288 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mixed | 2,113 | 2,007 | 2,142 | 3,064 | 9,326 |
| Timing | 2,199 | 1,751 | 2,776 | 2,390 | 9,116 |

The 674 additional correct paths on missing keys more than account for
the 210 extra exact paths overall. When a second read was unnecessary,
mixed practice lost 634 exact paths. Exact paths include every decision
through termination. These losses cannot all be attributed to the
decision at the second key. On single queries the simulator counted
10,690 successes for mixed and 12,076 for timing out of 13,824 each.

The two arms were trained separately from matched starts. The single
comparison measures relative performance after training, so it cannot
establish forgetting within a fit. The next test will simplify the
observations and let the core choose what evidence to investigate.

All six initial prechecks returned zero complete groups. Initialization
fingerprints matched within each fit, the batches differed and frozen
comparison entries survived checkpoint loading. The reference scripts
and negative controls met their criteria in both arms. A separate RO02
CPU check reconstructed expected paths from factors for 112,640 records
including controls. Group counts, paired differences, answer violations
and read errors agreed. That check used recorded single-task outcome
flags. The local scorer also replayed simulator behavior. Neither replay
retrained the models.

## What changed during practice

Both arms train on 1,536 [single-opportunity](revision-choice.md)
demonstrations from seeds 342000–342015. The other 1,536 demonstrations
use seeds 342016–342027, with each seed covering all 128 combinations of
the [two-opportunity task](live-updates.md).

* **Mixed** sees the original first query and its reply. A matching
  reply toggles the planned side. The second opportunity can require
  another read, skipping a read or refusing after a miss.
* **Timing** replaces the first query and reply with two neutral vectors.
  The controller advances twice. Only the second opportunity can reverse
  the plan. It occurs at the same step as in mixed practice.

The [batch builder](../../experiments/depth_batch.py) runs demonstrations
through the simulator. The [training runner](../../experiments/depth_fit.py)
checks equality of the valid step masks. The comparison matches episode
length and decision time. Practice also changes the action distribution,
recurrent history and number of possible reversals. It cannot isolate
one mechanism.

Both arms use the [plastic initialization](protect-operation.md) with
15,727 FP32 entries including 7,104 frozen comparison entries. The
initial plan update is authored. The policy learns by masked action
cross-entropy. Fits 2501–2503 use matched initial parameters and epoch
permutations, Adam at 0.003, batch 64, 16 epochs and 768 updates.
Initial state entries are clipped to [−1, 1] after each update.
The precheck rejects an initialization that solves a full group on
the first seed of the second training block with history supplied.

## Decisions and criteria

The same frozen fits act on seeds 342100–342131 in both tasks. The
simulator supplies markers, a cursor, seven available actions, a
16-step budget and exact memory. The controller selects every action.
The target side is preview order XOR goal index XOR the parity of
reversals. Missing required evidence calls for refusal. The harness
supplies the query location and executes reads. It never schedules a
read at evaluation. This tests reuse on new identities in familiar
layouts. It does not test discovery of a search strategy.

Each repeated group requires all 32 exact paths at a given seed, first
delay and goal. Each single group requires all 24 cases at a given seed
and delay pair. We use the [J339](live-updates.md) and [J334](protect-operation.md)
controls respectively. Every nonreference ANSWER counts against the
repeated task. Single-task unsupported answers use the earlier simulator
definition. These counts should be compared within each task.

The [scorer](../../experiments/depth_score.py) applies two separate gates.

* **Benefit** requires mixed to gain at least 39 of 384 repeated groups
  with no fit losing ground and fewer nonreference answers. It may lose
  at most 12 of 576 single groups and cannot increase single unsupported
  answers.
* **Reliability** requires mixed to reach 116/128 repeated groups in
  every fit and 29/32 single groups at every delay in every fit. Both
  require zero answer violations and zero read-count errors.

## Reproduction

Use an unused output path for the first command and the same CUDA backend
for both phases. Inspect the JSON gate fields separately from exit status.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.depth_fit fit .data/j342/first
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.depth_fit evaluate .data/j342/first
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.depth_score .data/j342/first >.data/j342/score.json
```

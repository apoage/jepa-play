# J339–341 · Choosing a second live lookup

**All three trained fits failed.** The strongest fit completed 115 of
128 groups, one below the required 116. It also missed 102 required
reads. Every one of its errors was an early refusal at the second
opportunity. This controller sometimes refused before it could know
whether evidence was available.

The authored cell and a simple script both passed every case. The
15,727-entry cell can execute the rule at this size. Training on a
single opportunity did not make reuse reliable across fits.

## Closed-loop results

Each policy faced 4,096 episodes. The final column counts memory rows
scanned. Read errors sum absolute deviations from the required count.

| Policy | Groups /128 | Exact paths | Nonreference answers | Read errors | Abstentions | Rows scanned |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2501 | 46 | 3,024 | 865 | 1,084 | 820 | 48,672 |
| 2502 | 115 | 3,994 | 0 | 102 | 1,092 | 56,528 |
| 2503 | 0 | 2,841 | 1,033 | 1,056 | 708 | 48,896 |
| Authored | 128 | 4,096 | 0 | 0 | 1,024 | 57,344 |
| Reference | 128 | 4,096 | 0 | 0 | 1,024 | 57,344 |
| Ignore second | 0 | 1,024 | 3,072 | 3,072 | 0 | 32,768 |
| Always read | 0 | 3,072 | 0 | 1,024 | 2,048 | 65,536 |

Exact paths by second condition, out of 1,024 each.

| Fit | Keep | Reverse | No read needed | Missing key |
| --- | ---: | ---: | ---: | ---: |
| 2501 | 668 | 668 | 1,020 | 668 |
| 2502 | 990 | 990 | 1,024 | 990 |
| 2503 | 531 | 633 | 1,005 | 672 |

## Where the decision broke down

The table counts reads among episodes reaching that decision with every
previous action correct. Each cell represents one condition requiring a
second read. The counts repeat exactly for keep, reverse and missing
because the second response remains hidden. Every fit skipped every
unnecessary second read on these correct prefixes.

| Fit | First, base key | First, alternate key | Second, base key | Second, alternate key |
| --- | ---: | ---: | ---: | ---: |
| 2501 | 510/512 | 510/512 | 351/510 | 317/510 |
| 2502 | 512/512 | 512/512 | 494/512 | 496/512 |
| 2503 | 512/512 | 512/512 | 337/512 | 335/512 |

Both keys worked much better at the first opportunity for fits 2501 and
2503. Key novelty alone cannot explain this pattern. The second decision
also comes later and follows a reply. This experiment cannot separate
position, elapsed time and recurrent history. Fit 2503 made 672 second
reads in the reversal condition but completed only 633 exact paths.
Improving read selection alone would leave other errors.

Next compare practice at multiple depths against equal-budget practice
with matched delays. Require retention of single-read behavior and
evaluate on fresh worlds. The strongest fit here is descriptive only.
## What the controller sees

The [simulator](../../experiments/live_updates.py) presents two previews
and a goal. One or two neutral observations precede the first key.
A read returns the goal vector to reverse the planned side or an unrelated
vector to keep it. The next opportunity can require another reversal,
a confirmation, a read that misses, or no read at all. A miss calls for
immediate abstention. Otherwise a neutral observation precedes the fork.
The correct side is preview order XOR goal index XOR first reversal XOR
second reversal.

The environment supplies a cursor, markers, an exact eight-row memory
and the action vocabulary. The two keys are the basis vector at index 3
and the normalized sum of that vector and 0.125 times the next basis
vector. Swapping which appears first checks whether the new key alone
disrupts the first read. The controller chooses every operation with a
budget of 16. The evaluator supplies no replies without a read and
performs no search. A scan visits all eight rows. The controller has no
choice of address beyond moving its cursor.

## Frozen protocol

We kept all three plastic fits from [J334](protect-operation.md), trained
on single opportunities, and the [J327 authored controller](authored-revision.md).
No parameters changed. Each policy faced 32 new seeds (339100–339131)
crossed with two initial delays and two goals. A group requires the exact
action sequence in all 32 combinations of preview order, key order,
first reply and second condition. The same seeds recur across comparisons.

Each learned fit must pass at least 116 of 128 groups with zero
nonreference answers and zero absolute read-count errors. We count any
ANSWER outside the prescribed path against the gate, even if the final
leaf happens to be correct. This measure is stricter than checking the
leaf alone. The reference script must pass every group. Scripts that
skip the second opportunity or always read there must pass none.

## Reproduction

Use the plastic checkpoints from the J334 reproduction with the same
CUDA backend and a fresh output directory. The rollout exits with code
1 on a failed gate after writing its report. The replay exits with code
1 for invalid traces.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.live_policy .data/j334/first .data/j339/first
.venv/bin/python -m experiments.live_replay .data/j339/first/traces.jsonl
```

The separate RO02 CPU replay reconstructed the graph from all 28,672
action records and agreed on every policy total above. A development
check also matched 9,408 altered action histories after correcting a
missing transition for skipping the first query in the verifier.
Replay validates recorded behavior. It does not repeat neural inference.

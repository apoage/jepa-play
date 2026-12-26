# J286 · Refusal transfers in one direction

**The bidirectional gate failed.** Training with gaps on the first branch
gave 768/768 successful pairs on the second branch. Training with gaps
on the second gave 286/768 on the first. In every one of the 482 failed
missing cases the controller issued RETURN without a bookmark. All six
fits solved every complete preview case and every pair on the branch
where they had seen gaps.

A pair requires both a correct answer when the edge exists and a correct
abstention after observing its absence. “Unseen” refers only to the side
with no missing preview examples. Both sides appeared in complete training
worlds. All fits share the same 128 fresh quartets. The repeated cases
across fits are dependent.

| Gaps taught | Fit | Unseen pairs at delay 1 /128 | Delay 2 /128 | Both delays, all eight /128 | Earlier task /64 | Every check |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| First | 2501 | 128 | 128 | 128 | 62 | Pass |
| First | 2502 | 128 | 128 | 128 | 64 | Pass |
| First | 2503 | 128 | 128 | 128 | 64 | Pass |
| Second | 2501 | 0 | 25 | 4 | 59 | Fail |
| Second | 2502 | 0 | 5 | 0 | 63 | Fail |
| Second | 2503 | 128 | 128 | 128 | 64 | Pass |

The unmodified [J280 baseline](joint-route.md) scored 127/768 on
second-side pairs and 0/768 on first-side pairs. It solved 43, 63 and
62 earlier groups respectively. Each earlier group includes reachable,
missing, interior and leaf goals on both sides. A blanket rule to abstain
on the first failed inspection would lose return cases. Earlier training
always explored the first side before the second. This could explain
the directional pattern, but the experiment did not manipulate that
ordering. A learned association between side and operation remains plausible.

## What changed

Each arm used the same 15,694-entry FP32 recurrent cell, with 7,104 fixed
comparison entries and 8,590 learned by imitation. We verified matching
initial fingerprints against each original GPU fit. Keep the 1,536 earlier
episodes from seed 1201 and the 1,536 previews from seed 2401. In each
delay, replace both named-side episodes in every even-indexed quartet
with [missing twins](preview-gaps.md), using order seed 3401. Only 384
terminal observations and labels plus the corresponding next observations
change. The terminal action becomes ABSTAIN. All prior inputs, decisions,
masks, groups, episode lengths and training budgets stay fixed. Adam
uses 0.003, batch 64 and 16 epochs. No inference-time edit or action mask.

## Predeclared test

Use seed 3501, order seed 3502, 64 quartets per delay (one and two),
plus 64 earlier groups from seed 3503. Every fit in both directions
must solve at least 90% of all-eight groups at each delay, 90% of pairs
on each side and 90% of earlier groups. Require an unseen-side gain of
at least 20 percentage points in each delay against the matched baseline.
Allow at most two points of regression on complete previews and earlier
groups. Scripts, blind controls and paired prefixes passed. The simulator
still provides exact previews, landmarks and the missing-edge observation.
This tests transfer of a demonstrated response. It leaves independent
discovery of recovery strategies unresolved.

A separate RO02 CPU replay checked 15,360 primary preview episodes
and 5,120 earlier episodes including controls. This checks actions and
scoring, not training. [Full metrics](gap-transfer.json) include all
post-missing choices on the unseen side, including successful abstentions.
The failure count above uses only incorrect missing episodes.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- taskset -c 4-7 .venv/bin/python -m experiments.gap_transfer --output-dir .data/j286/first
JAX_PLATFORMS=cpu taskset -c 6,7 .venv/bin/python -m experiments.transfer_eval --data-dir .data/j286/first --baseline-dir .data/j280/first --output-dir .data/j286/eval
```

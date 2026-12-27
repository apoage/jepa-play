# Can the core remember which routes it tried? (J403–405)

## What changes

[Round 56](evidence.md) found repeated inspections before stopping.
This test asks whether supervising the contents of two existing recurrent
coordinates changes that behavior on a sequence absent from training.

* **Identity** targets whether left and right have each been tried.
* **Count** targets whether at least one and then both distinct routes
  have been tried. Repeating one route leaves the count unchanged.
* **Compose** reuses the frozen round 56 fit with no such supervision.
* **Covered** is a descriptive reference with explicit two-miss examples.

The first three use identical demonstrations. Only covered saw two misses.
Across valid frames after the first SAVE, the auxiliary loss is the mean
squared error of the first two post-state coordinates against ±1 targets.
These targets use only expert actions after SAVE and strictly before the
current decision. Returning to the bookmark preserves history. The model
gets no history channel, extra parameters or action masks at inference.
The harness supplies the fork landmark, two routes, bookmark mechanics,
expert demonstrations and training-only neutral-step indices.

Both new arms add this loss with weight 1 to the same stability and imitation
objective. FP32 highest precision, 15,727 parameters including 7,104 frozen,
Adam 0.003, batch 64, 16 epochs, seeds 2901–2903 and final fits only.
Training uses the 1,536 compose demonstrations at seed 400000, delays 1
and 2. The attempt archive uses compose/plain for identity and covered/stable
for count to reuse the two evaluators. The baseline archive keeps the original
round 56 names. The top-level summary maps them to the actual conditions.

## Decision fixed before training

Each arm must pass both [round 56 gates](evidence.md#decision-fixed-before-training)
at all three seeds. Fresh seed 405000, 32 groups per delay (1, 2, 3).
Each task has 576 cases per fit, including 192 shared switches.
An identity-specific advantage also requires at least 10 percentage points
more immediate two-miss stops than both count and compose in each seed,
without losing any efficient revision successes against either comparator.
This tests learned action selection under supervision. It cannot establish
spontaneous organization or prove which features the cell uses internally.

## Results

**Neither arm passed across all seeds.** Identity passed both tasks in
2901 and 2903. Count passed revision in 2902 and 2903 but never passed
absence. Values in each cell follow seed order 2901, 2902, 2903.
Immediate means trying distinct sides and stopping on the second miss
without an intervening operation.

| Supervision | Immediate /192 | Efficient revision /576 | Absence /576 | Revision after reset /576 |
|---|---|---|---|---|
| Identity | 192, 191, 186 | 576, 574, 576 | 576, 573, 574 | 254, 287, 288 |
| Count | 191, 190, 186 | 574, 576, 571 | 573, 572, 570 | 288, 223, 195 |
| Compose | 173, 122, 107 | 568, 568, 576 | 572, 574, 508 | 228, 239, 289 |
| Covered | 190, 191, 192 | 570, 574, 576 | 572, 574, 576 | 363, 340, 384 |

The two supervised arms each cleared the group and witness thresholds at
every delay. Identity 2902 made invalid moves in two revision episodes
and one absence episode, and stopped prematurely three times in absence.
Count 2901 submitted two rejected revision answers and one rejected
absence answer. Count stopped prematurely in 2, 4 and 6 absence cases.
These counters can overlap. Each task includes the same 192 switches.

Identity gained 19, 69 and 79 immediate stops over compose. Its gains over
count were only 1, 1 and 0, and it lost two efficient revision successes
against count in 2902. There is no demonstrated identity-specific advantage.
The count targets themselves require knowing how many *distinct* actions
occurred. Neither intervention isolates the internal algorithm. Resetting
state after return hurt revision in every fit.

The script scored 576 on each task. Fixed-left scored 480 efficient revision
and 576 absence successes. The first-miss shortcut scored 192 on absence.
Independent CPU replay on RO02 checked 26,496 traces, 2,304 shared switches
and identical input archives across the two evaluations. The six new
initializations and compose training batch matched the baseline hashes.
A preflight callback test accidentally ran an optimizer step on synthetic
CPU tensors in the worker and lead test runs. These temporary tensors
were discarded. The corrected test mocks the optimizer and stops at the
callback. The six research fits started from their declared initializations.

Park the two-route stopping benchmark. Test whether a single cell can
retain offline revision alongside selective reads and expression.

## Reproduction

Use the [round 56](evidence.md#reproduction) baseline on its original GPU
backend and fresh output directories.

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest
orch-res run gpu -- .venv/bin/python -m experiments.attempt_fit --out .data/j403/first
orch-res run gpu -- .venv/bin/python -m experiments.attempt_eval --root .data/j403/first --out .data/j403/eval --baseline .data/j400/first --held-out
```

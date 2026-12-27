# Does conflict handling transfer after revision? (J443–445)

**Partial transfer, reliability gate failed.** With the same 15,727 parameters,
practicing retrieval after backtracking raised exact success on the withheld
conflict sequence from 0 to 414/576 on Terminus. On RO02 the change was
0 to 493/576. Only one of the six mixed fits passed every criterion.
All fits retained 576/576 exact offline solutions each. None gave an
unsupported answer. Timeouts still count as failures.

## What was withheld

The [previous intervention](feedback-transfer.md) exposed inspection feedback
at inference. Here the [batch generator](../../experiments/combination_batch.py)
provides the previous executed inspection uniformly from training onward.
Both curricula include the same 3,200 base demonstrations and forced examples,
including memory conflicts separately from revision. Each adds 512 demonstrations
from seed 443000, 32 draws, delays 1 and 2, both preview orders.

Within each triple the first two additions are identical online direct and
switch episodes. Separate then adds offline direct and offline gap.
Mixed instead adds a clean read and a lookup miss after revision.
**Neither curriculum shows a conflicting continuation after revision.**
Before fitting, independent review found a mismatch in row order. We aligned
the two common examples in each triple and checked byte equality of the
batches across machines. Each arm uses 3,712 examples per epoch, with
26,688 valid steps for separate and 27,328 for mixed. The comparison
changes demonstration content and length together.

The [fitter](../../experiments/combination_fit.py) reuses the J425 training
loop, with 8,623 trainable entries, 7,104 frozen comparisons, 32 recurrent
state values, signed coordinate augmentation for memory and forced examples,
and the existing stability loss. Both arms use Adam at 0.003, batch size 64,
16 epochs, 928 updates per fit and FP32 highest matmul precision.
This is supervised action learning. Python provides the demonstrations,
landmarks, action set, bookmark, exact lookup and fixed budget. Evaluation
uses the same authored answer penalty in both arms. The recurrent policy
chooses each of seven unmasked actions. No teacher or expert controls it
during evaluation. The result does not establish self-taught search.

## Decision fixed before scoring

Every mixed fit must execute the exact conflict sequence in at least 90%
of cases at each delay, improve pooled exact conflict success over separate
by at least 20 percentage points, solve all eight modes together in at least
95% of groups per delay, retain at least 99% exact offline behavior and give
zero unsupported answers. Delay 3 is outside the added demonstrations.
The [evaluator](../../experiments/combination_eval.py) uses seed 445000,
32 new draws, both preview orders and delays 1–3. Each budget is delay
plus nine actions. See the [original evidence rules](composed.md).
The selective script solved every case.

All separate fits scored zero exact clean, absent and conflict sequences
and zero complete groups. For mixed fits, exact conflict and complete
group counts coincided at every delay. These are counts out of 64 each.
Clean and absent columns are exact counts out of 192 each.
Evidence columns count all eight modes out of 1,536 per fit.

| Machine | Seed | Separate evidence | Mixed evidence | Mixed clean | Mixed absent | Conflict and groups at delays 1 / 2 / 3 | Pass |
|---|---:|---:|---:|---:|---:|---|---|
| Terminus | 2901 | 960 | 1,433 | 192 | 192 | 28 / 30 / 31 | No |
| Terminus | 2902 | 952 | 1,514 | 192 | 192 | 55 / 59 / 56 | No |
| Terminus | 2903 | 960 | 1,476 | 180 | 180 | 50 / 53 / 52 | No |
| RO02 | 2901 | 958 | 1,499 | 192 | 192 | 51 / 52 / 52 | No |
| RO02 | 2902 | 954 | 1,528 | 192 | 192 | 62 / 61 / 61 | Yes |
| RO02 | 2903 | 960 | 1,479 | 182 | 182 | 49 / 52 / 53 | No |

The RTX 3090 on Terminus (JAX 0.12.2, Optax 0.2.9) was primary.
The CMP 170HX on RO02 (JAX 0.11.0, Optax 0.2.8) independently trained
the same seeds and evaluated the same worlds. Initial fingerprints matched
across curricula and machines for each seed. All six final fingerprints
differed across machines. Hardware and library versions varied together.
These repeated observations do not establish which difference mattered.

## Where the route broke

The registered evidence-verification diagnostic triggered for Terminus
2901 alone. Clean and absent each exceeded 95% while conflict fell below
50% and the group gate failed. A post-hoc first-divergence check shows
a broader pattern. Of 162 mixed conflict failures on Terminus, 150 followed
the exact path through inspection of the contradictory successor, then
timed out by choosing READ (97), INSPECT_0 (47) or RETURN (6) on the last
step. The other 12 deviated earlier. On RO02, 73 of 83 failures likewise
diverged on the last step. Reaching that observation does not prove that
the model recognized the contradiction. A useful next test would vary
the remaining opportunity to investigate and measure whether stopping
tracks the available evidence. The harness must never supply a stop signal.

## Reproduction

Run in a fresh output directory with the GPU lease. Each command refuses
to overwrite a completed run. The report reuses J436 labels internally,
mapping aligned to mixed and control to separate. Both use the aligned
answer penalty.

```bash
export OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest
for arm in separate mixed; do
  orch-res run gpu -- .venv/bin/python -m experiments.combination_fit \
    --arm "$arm" --out ".data/j443/$arm"
done
for arm in separate mixed; do
  orch-res run gpu -- .venv/bin/python -m experiments.combination_eval \
    --arm "$arm" --root ".data/j443/$arm" --out ".data/j443/$arm.jsonl" --held-out
done
JAX_PLATFORMS=cpu .venv/bin/python -m experiments.combination_eval \
  --mixed .data/j443/mixed.jsonl --separate .data/j443/separate.jsonl \
  --report .data/j443/report.json --held-out
```

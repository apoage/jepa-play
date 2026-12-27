# Does knowing the last operation improve control? (J420–423)

**It helped the forced decision, but all three fits failed the joint
criterion.** With feedback, the cell correctly handled both histories
in 1,098 of 1,152 pairs (95.3%). Without feedback it managed 28 (2.4%).
When choosing all its own actions, it solved fewer memory episodes
(7,330 vs 7,501 of 8,064) and gave more unsupported answers (20 vs 12).
Keep the feedback experiment as evidence about action observability.
Do not adopt the new fits as reliable controllers.

## Three tests on the same weights

Each row uses one frozen fit. Paired columns give correct pairs and
conflict answers at delays 1, 2 and 3, each out of 128. Revision counts
efficient offline solutions. Memory requires the full evidence sequence,
including reading after a connected gap even when refusal is correct.

| Input | Seed | Both correct | Conflict answers | Revision /576 | Memory /2,688 | Unsupported | Reads | Rows scanned |
|---|---|---|---|---|---|---|---|---|
| Hidden | 2901 | 9/6/9 | 99/102/109 | 570 | 2,389 | 4 | 1,385 | 11,080 |
| Feedback | 2901 | 119/119/113 | 3/3/5 | 572 | 2,237 | 8 | 1,246 | 9,888 |
| Hidden | 2902 | 0/0/0 | 127/127/127 | 571 | 2,664 | 3 | 1,532 | 12,256 |
| Feedback | 2902 | 125/124/120 | 1/1/0 | 572 | 2,612 | 0 | 1,528 | 12,224 |
| Hidden | 2903 | 1/2/1 | 124/122/121 | 572 | 2,448 | 5 | 1,413 | 11,304 |
| Feedback | 2903 | 128/127/123 | 0/0/1 | 572 | 2,481 | 12 | 1,426 | 11,304 |

**Predeclared decision.** Each seed at every delay needed at least 95%
correct pairs, at least 20 percentage points of gain over hidden and zero
conflict answers. Every comparison cleared the gain threshold. Even 2903
answered one conflict. For autonomous control each fit had to retain or
beat hidden on memory successes with zero unsupported answers and at least
99% efficient revision. All met revision. Only 2902 eliminated unsupported
answers and it lost 52 memory successes. Repeated fits and conditions
share the same worlds. Totals describe repeated measurements.

## What the two conditions could observe

The [earlier diagnostic](history-pair.md) showed that hiding a forced
action can make the requested decision impossible under a relabeling.
Here both conditions learn from the same demonstrations and forced
mistakes. The [feedback encoder](../../experiments/feedback_batch.py)
uses observation slots 66 and 67 for the immediately preceding executed
inspection (one-hot, including a miss). Other operations give two zeros.
Hidden always gets zeros. Revision inputs are unchanged. The last two
frames in each forced pair still match across partners. The action
difference must be carried across subsequent steps. A one-bit scripted
comparison with the intended branch suffices on these forced histories.
The result does not establish a general representation of provenance.

The paired test forces the route through the read and last inspection.
Only the final action is learned at evaluation. In the two autonomous
tests the recurrent policy chooses all seven-way actions, with no masks.
The environment supplies a task marker, fork landmark, bookmark and
exact lookup. No teacher runs. We did not test expression in this round.

## Where the autonomous failures occurred

An exploratory tally after scoring compares the executed actions with
the expected prefix of delay + 3 first-edge inspections and the branch
matching the goal preview. Of 734 memory failures with feedback, 17
departed before the fork, 141 took the wrong branch and 576 followed
the expected prefix through the fork. Of these 576, **432 inspected a
missing link and immediately abstained**. That is 108 decisions repeated
across clean, absent, conflict and spoof worlds. Before READ those worlds
supply the same evidence. Hidden produced 46 such decisions repeated four
times. The paired test bypasses precisely this choice. These counts do
not establish which training change would repair it.

## Reproduction and safeguards

[Training](../../experiments/feedback_fit.py) used the stable
[joint objective](joint-control.md), Adam 0.003, batch 64, 16 epochs
and identical initial fingerprints within each seed. The 15,727 FP32
entries include 7,104 frozen comparisons and 8,623 trainable entries.
Each condition includes 1,344 revision and 1,344 ordinary memory examples
from J407 plus 512 forced episodes (420000–420031, delays 1–2, both
orders and goals, clean and conflict). Forced episodes contribute only
final decision loss. All earlier inputs update recurrent state. Only
the two specified slots differ across training batches.

Held-out memory seeds 422000–422031 cover seven modes. Forced seeds
422100–422131 use the same pairs as J417 on new worlds. Both cross
orders and goals at delays 1–3. Offline revision uses 423000 with 32
world indices and the original [revision rules](revise.md).
Use fresh output directories on the original GPU backend.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest; orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.feedback_fit --out .data/j420/first
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest; orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.feedback_eval --root .data/j420/first --out .data/j420/eval --held-out
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest; orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.feedback_revision --root .data/j420/first --out .data/j420/revision --held-out
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu nice -n 19 taskset -c 2,3 .venv/bin/python -m experiments.feedback_score .data/j420
```

The [scorer](../../experiments/feedback_score.py) checks complete grids
and replays memory and revision actions. Independent RO02 CPU replay
checked 16,128 memory traces and 4,608 forced histories including their
terminal decision counts from stored logits. It did not rerun training
or recompute neural logits.

# J332–333 · Which decisions depend on the written plan?

**Only one of three trained controllers passed the intervention test.**
The strongest live fit, 2502, retained a perfectly readable plan on the
selected pairs. Swapping that single value reversed both decisions on
only 65.6% of them. The third fit made many correct decisions without
passing either test of the original coordinate. We cannot credit the
[initialization gain](plan-transplant.md) to a single shared mechanism.

## Did the controller use the copied coordinate?

Each column after eligibility counts pairs. Each fit had 768 candidates.

| Fit | Eligible | Both signs correct | Both choices reversed by h[1] | By h[0] | By full state | By identity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2501 | 703 | 703 | 662 (94.2%) | 0 | 703 | 0 |
| 2502 | 751 | 751 | 493 (65.6%) | 0 | 751 | 0 |
| 2503 | 721 | 0 | 0 (0%) | 0 | 721 | 0 |

All fits exceeded the minimum sample count. Fit 2503's zero means
no pair met the two-sided criterion. It does not rule out a change
on one side, an alternative code or a redundant representation.
These tests measure the immediate fork decision on successful prefixes.
They leave open whether the written update shaped learning earlier.

## Where did unsupported answers first go wrong?

Of 13,824 learned episodes, 13,357 succeeded. There were 262 unsupported
answers. Each row partitions those answers by the first action that
differed from the demonstration.

| Fit | Before query | Required read skipped at query | Other query error | Post-query neutral step | Fork | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2501 | 6 | 0 | 16 | 47 | 1 | 70 |
| 2502 | 0 | 0 | 3 | 22 | 19 | 44 |
| 2503 | 0 | 0 | 16 | 53 | 79 | 148 |
| All | 6 | 0 | 35 | 122 | 99 | 262 |

No unsupported answer first diverged at the reply or final answer.
Of the 99 fork departures, 98 chose the other branch. The remaining
one selected a different operation. The largest category occurred during
the delay after the query. These observations locate a first mismatch,
not the time at which the state became unreliable.

Neither the early category nor the fork reached the two-thirds threshold.
The skipped second reads in J331's supplied sequences do not account
for the live single-query errors. Keep timing and branch selection
separate. Next, test whether preserving the written update during
training improves reliable control at fixed size, with a matched
control for the reduced number of trainable weights.

## Protocol and limits

Both analyses reuse the [J331 transfer arm](plan-transplant.md) after
its aggregate scores were known. The three frozen fits (2501–2503) share
32 vector seeds (330100–330131), two goals, two preview orders, six
delay pairs and six memory modes. The correct branch is order XOR goal
XOR flip. No weights changed.

The [trace analysis](../../experiments/error_locus.py) finds the first
difference from the demonstration, including actions before an unsupported
answer. A phase accounts for the dominant failure if at least 175 of
262 unsupported answers first diverge there. The early category combines
mistakes before the query with skipping a required read. A fork error
requires all earlier actions to match. The script supplies the phase
labels. This locates behavioral errors without inferring their causes.

The [intervention](../../experiments/plan_swap.py) compares a keep reply
and a flip reply with the same goal, order, delays and vector seed.
Both runs must have naturally matched the demonstration through the
branch choice. Their later answers do not affect selection. We replay
the original choices, check that only the reply observation differs
through the fork, and exchange one state coordinate immediately before
the cell processes the identical fork observation. A reversal requires
both choices to switch to their counterpart's original action.

Each fit needs at least 128 eligible pairs out of 768. Swapping the
copied plan coordinate h[1] must reverse at least 80% of eligible pairs
and exceed the h[0] control by at least 50 percentage points. Exchanging
the full state must reverse every pair and exchanging nothing must
reverse none. We also check whether the sign of h[1] reads out both
sides correctly. A positive value predicts side one and zero fails.

The harness supplies the intervention. A one-coordinate swap may
create states outside the controller's usual trajectories. One control
coordinate cannot establish uniqueness. Selection excludes wrong
choices, so this test cannot explain any individual failure.

## Reproduction

Use the original J331 checkpoints and traces. The output directory for
the intervention must be new.

```bash
mkdir -p .data/j333
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.error_locus .data/j331/first/fresh/transfer >.data/j333/locus.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.plan_swap .data/j331/first --output .data/j333/first
```

Independent CPU replay on RO02 reconstructed first mismatches and pair
eligibility from the recorded actions. It reproduced the reversal and
sign counts from the saved interventions. This checked the arithmetic
and selection without repeating the neural computation.

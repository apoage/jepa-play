# The first wrong action usually precedes the fork · J388–390

Round 52 locates a control failure in the [round 51](chain-preview.md)
15,727-parameter cell. The first deviation usually happened **during
the distractors**. When the first problem succeeded and the second failed,
removing a distractor from the second problem repaired 63–95% of failures.
Removing one from the first repaired 5–13%. The next test should target
how the state changes while waiting for the decision cue.

This is a diagnostic on existing cases. It cannot establish fresh transfer,
an internal clock, or loss of the remembered side. Removing an observation
changes both time and content. The simulator still supplies the sequence,
budget, landmark and reset masking. Gate B stays open.

## Where the original rollout first diverged

The table covers the 512 longer pairs per fit. Entries in the three phase
columns split first and second problems. Neither preview produced a first
error. The shorter schedule had one terminal error, zero failures and
eight fork errors respectively in fit order.

| Fit | Failed | Distractors E1 / E2 | Fork E1 / E2 | Terminal E1 / E2 | Distractor share |
|---|---:|---|---|---|---:|
| 2901 | 95 | 16 / 60 | 0 / 18 | 0 / 1 | 80.0% |
| 2902 | 106 | 24 / 80 | 0 / 2 | 0 / 0 | 98.1% |
| 2903 | 164 | 48 / 76 | 8 / 32 | 0 / 0 | 75.6% |

During distractors the correct action is INSPECT_0. The first wrong
action was INSPECT_1 on 44, 72 and 94 pairs and ANSWER on 32, 32 and 30.
These counts precede downstream mistakes. The unsupported-answer count in
round 51 covers the entire rollout.

## Matched intervention

Remove the third neutral frame (zero-based position 4) from the first
problem, second problem or both. Preserve all remaining packed FP32
observations, including their order and the collision at the episode
boundary. Adjust expert indices by the deleted step. Run each frozen
carry fit continuously from its learned initial state. Compare actions
to the expert until the first deviation. Exact agreement means the
entire expert path was followed. No post-error recovery is scored.

| Fit | Eligible E2 failures | E2 repairs first / second / both | All repairs first / second / both | New failures first / second / both |
|---|---:|---|---|---|
| 2901 | 79 | 10 / 57 / 57 | 22 / 57 / 71 of 95 | 4 / 0 / 2 of 417 |
| 2902 | 82 | 4 / 78 / 78 | 22 / 78 / 102 of 106 | 0 / 0 / 0 of 406 |
| 2903 | 108 | 6 / 68 / 78 | 26 / 68 / 108 of 164 | 4 / 0 / 0 of 348 |

Eligibility requires an intact first problem and an error in the second.
The predeclared rule required at least 20 eligible pairs per fit and
at least 60% repairs with a lead of at least 20 percentage points over
the opposite single edit. Every fit met that rule for the second edit.
The separate 60% phase threshold was met for distractors in every fit.
The combined edit is descriptive. Variants reuse vectors within groups.

## Reproduction

Use the round 51 archives (world seed 386000, partner 387000, fits
2901–2903) and an empty output root. No updates or new model parameters.
The first errors agreed exactly on all 3,072 original fit/pair rows before
scoring. RO02 independently recomputed first deviations from free traces,
checked that changing only E2 left E1 errors unchanged and reproduced
repair and regression counts from recorded rows. It did not run inference.

```bash
.venv/bin/python -m experiments.chain_errors --traces .data/j384/eval/traces.jsonl.gz --out .data/j388/observed
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest
orch-res run gpu -- .venv/bin/python -m experiments.chain_shorten --root .data/j384/first --inputs .data/j384/eval/inputs.json.gz --summary .data/j384/eval/summary.json --out .data/j388/intervention
.venv/bin/python -m experiments.chain_effects --observed .data/j388/observed --intervention .data/j388/intervention --out .data/j388/paired
```

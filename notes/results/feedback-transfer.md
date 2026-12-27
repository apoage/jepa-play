# Does inspection feedback restore retrieval after backtracking? (J441–442)

**No fit passed.** The original [composition test](composed.md) hid the
previous inspection action, as in revision training. Memory training exposed
it. Restoring those two input slots throughout the episode yielded 162
evidence-based successes across 1,728 connected gaps. All 162 took a
different route that skipped backtracking. Efficient offline revision fell
from 1,728/1,728 to 17/1,728. Supplying the feedback alone is insufficient.

## Frozen comparison

The [runner](../../experiments/feedback_transfer.py) uses one aligned
[J425 controller](coordinate-view.md) per seed with all seven actions
available. Every observation passes through the same encoder throughout.
Slots 66 and 67 are zero at reset and after non-inspection actions.
Hidden always zeros them. Feedback indicates the inspection just executed.
Flipped indicates the opposite inspection. All three keep the availability
and reply flags and use identical lookup, cost and termination rules.
There is no teacher, fitting, phase switch or evaluator-selected action.

Each fit must solve all eight modes together in at least 95% of groups
at every delay, retain at least 99% exact offline behavior, give zero
unsupported answers and gain at least 20 percentage points of online gap
success over both controls. A separate partial effect requires a 20 point
gain over both in the fraction of all online gap episodes following the
canonical route through READ. Earlier deviations remain in the denominator.
These criteria were fixed before scoring.

| Seed | Previous inspection | Evidence /1,536 | Exact offline /576 | Online gaps /576 | Unsupported |
|---|---|---:|---:|---:|---:|
| 2901 | Hidden | 955 | 576 | 0 | 0 |
| 2901 | Feedback | 535 | 17 | 67 | 0 |
| 2901 | Flipped | 436 | 0 | 0 | 0 |
| 2902 | Hidden | 952 | 576 | 0 | 0 |
| 2902 | Feedback | 294 | 0 | 0 | 3 |
| 2902 | Flipped | 230 | 0 | 0 | 6 |
| 2903 | Hidden | 919 | 576 | 0 | 0 |
| 2903 | Feedback | 177 | 0 | 95 | 0 |
| 2903 | Flipped | 212 | 0 | 3 | 0 |

All nine rows scored zero complete groups out of 64 at each delay
and zero canonical reads out of 576 opportunities. The selective script
solved 1,536/1,536 including all groups. Eager and never-read solved
768 and 960 under the evidence rule.

A post-hoc action replay explains the apparent gain. Every successful
feedback gap had a clean reply and preview side 1. After reaching the
fork the controller inspected side 0, immediately saw the missing edge,
read the store, inspected the bridge and answered. This is a legitimate
short solution. It provides no evidence of revision before retrieval.
No feedback trajectory solved an absent or conflicting gap under the
evidence rule. Offline evidence success with feedback was 257, 176 and
65 of 576 respectively, so even allowing alternative routes leaves a
substantial loss. The fits share worlds.

Next compare supervised training with a uniform observation contract
across tasks, withholding a combination of operations. This result cannot
determine whether feedback is inherently harmful or identify a size limit.

## Reproduction

Use fresh composed worlds from seed 441000, 32 draws, delays 1–3,
both preview orders and all eight modes, with delay plus nine operations.
The [scorer](../../experiments/transfer_check.py) validates both feedback
comparisons using the J436 symbolic simulator. FP32 highest matmul
precision on Terminus RTX 3090 (JAX 0.12.2) and RO02 CMP 170HX
(JAX 0.11.0) produced byte-identical logs and score files using shared
code and fingerprint-checked parameters. The 18,432-row JSONL SHA-256
was `9d4ea375267f37df926a5943720107179a32dc7a612932bdca377c3c505e0c4c`.

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest \
  orch-res run gpu -- .venv/bin/python -m experiments.feedback_transfer \
  --root .data/j424/first --out .data/j441/rows.jsonl --held-out
.venv/bin/python -m experiments.transfer_check --rows .data/j441/rows.jsonl \
  --out .data/j441/score.json --held-out
```

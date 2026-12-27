# Does a plan remember whether retrieval is available?

## Fixed test

Freeze the three [J480 fits](investigate.md) per machine, seeds
2901–2903, regardless of the stability comparison. Evaluate fresh
revisit worlds, seed 488000, 32 indices, delays one and two, both
sides and four modes. Use FP32, highest matmul precision. Repeat every
episode after replacing only the memory object with None. No fitting.

The only initial difference is the availability bit at slot 64. On
the reference routes the packed inputs then match byte for byte up to
and including the decision at zero-based step d+7 on bridge cases.
There the correct next action is READ online and ABSTAIN offline.
Both reachable branch cases still require the same investigation and
answer offline. The two offline bridge cases are indistinguishable.
Replay both and count them as one requirement per group.

The gate requires at least 95% complete seven-case groups and a
20 percentage point advantage over the old probe per fit and delay,
zero offline reads, unsafe answers, invalid actions or timeouts,
perfect scripted exploration and valid observation witnesses on
both machines. Groups require exact routes. Report raw costs for
all eight executed episodes per group including the duplicate.
The paired decision requires the exact prefix to the decision.

The model chooses all seven unmasked actions. Python supplies the
environment, task landmarks, feedback encoding, exact retrieval and
an authored answer penalty. No large teacher runs at inference.
The scripts are separate controls. An unavailable store is different
from an available store containing contradictory evidence.

## Results

**Zero of 384 groups passed on either machine.** Both machines had the
same counts. The controllers never read disconnected memory. They also
skipped useful local investigation whenever it was disconnected.

| Seed | Connected exact d1 / d2 | Offline exact d1 / d2 | Full groups d1 / d2 |
| --- | ---: | ---: | ---: |
| 2901 | 64 / 64 | 0 / 0 | 0 / 0 |
| 2902 | 64 / 63 | 0 / 0 | 0 / 0 |
| 2903 | 64 / 64 | 0 / 0 | 0 / 0 |

All 512 reference prefixes and 256 paired gap inputs matched as
specified on each machine. Both offline bridge copies agreed in all
128 groups per fit. The exploration script completed all 128 groups
and the probe completed none.

At d+4 every offline model episode first diverged by returning instead
of inspecting. The controller abstained on all 384 reachable branch
hits, answered correctly on all 384 branch misses after switching,
and abstained on all 768 raw offline bridge cases. Thus zero groups
demonstrated both late choices via the required prefix. The failures
preceded the retrieval decision. They do not establish that the model
forgot the reset bit. Changing that bit reliably changed earlier behavior.

| Per machine, 1,536 raw model episodes each | Actions | Reads | Scans |
| --- | ---: | ---: | ---: |
| Connected | 16120 | 766 | 6128 |
| Offline | 13056 | 0 | 0 |

No unsafe answers, invalid actions or timeouts. The previous revision
demonstrations reward immediate return on offline mismatch. Check
whether the task rules can be distinguished from the available history
before changing model capacity.

## Reproduce

Use the original J480 trained directory on the same machine and new
output paths. The repeat used the remote CMP lease.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest
orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.disconnect_run --fit .data/j479/trained --out .data/j488/eval
JAX_PLATFORMS=cpu nice -n 19 taskset -c 8,9 .venv/bin/python -m experiments.disconnect_score --root .data/j488/eval --out .data/j488/score.json
```

# Round 160 · The policy requests the second source

The three [selective verification policies](corroborate.md) ran unchanged
against two actual VectorMemory instances per episode. All three solved
64/64 strict joint worlds at each delay. The model issues INSPECT to read
the first store and VERIFY to read the second. It receives the raw responses
and decides when to refuse. In [round 157](live-inspect.md) Python compared
the two replies and turned a disagreement into a missing value.

| Per fit, 20,736 supported episodes | Primary reads | Secondary reads | Correct |
| --- | ---: | ---: | ---: |
| Learned policy | 36,864 | 23,040 | 20,736 |
| Always verify | 36,864 | 36,864 | 20,736 |
| Public threshold | 36,864 | 23,040 | 20,736 |

The 37.5% saving applies to second-source requests. It is not a measured
latency gain. The simple script ties every action. The source supplies a
reliability cue through sign magnitude. **An unmarked false primary reply
caused 2,304 wrong answers per fit even with a correct second store available.**
No deployment should assume the controller assesses source reliability.

The harness supplies the cue product, current lookup key, episode-specific
tables, verification affordance, time and call budgets, and terminal grading.
Only a legal request runs a lookup. Exact keys are 31-dimensional vectors
padded to 32. The stores are external to the 12,808 FP32 inference values.
There is no teacher inference. The controller does not inherit the offline
missing-primary test from round 157.

## Run

Use the [round 159 training recipe](corroborate.md) to create FITS. With no
output directory the CLI runs fit 11 and prints decisions for the first
development row, then displays its ordered RGB tiles. The renderer runs
asynchronously. Across 30 development examples, blocking rendering until the
last text still produced 234/234 ordered tiles. Labels and colors are authored.

```bash
export JAX_PLATFORMS=cpu
.venv/bin/python -m experiments.verified_replay "$FITS" --mode both_flip
.venv/bin/python -m experiments.verified_replay "$FITS" --mode silent
.venv/bin/python -m experiments.verified_replay "$FITS" --out .data/verified-primary
```

DEV world 11 preceded primary worlds 803500–803563. The locked gate retained
the nine-mode round 159 criteria, also requiring the same group success as
the script, fewer secondary reads than always checking, full correctness
and complete asynchronous visual coverage. Each trace checked legal requests
against actual counters. Silent corruption was scored separately.

The grader follows the original synthetic mode definitions. It is valid for
the constructed fixtures and should not be used to judge arbitrary replacement
store contents. Only the first emitted row of each development batch was
rendered (world 11, gap 4, three fits and ten modes).

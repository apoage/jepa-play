# J372–373 · Writing a second request into continuous memory

The authored circuit passed all 8,192 paired episodes. The original circuit
answered every first request correctly and failed every change of side.
Both use 15,727 FP32 entries. No parameters were trained. This tests
whether the recurrent state can control its own next write. Learning
when to write remains open.

| Policy | First request /8192 | Same side /4096 | Changed side /4096 | Complete groups /128 |
|---|---:|---:|---:|---:|
| Original J360 | 8192 | 4096 | 0 | 0 |
| Reopened gate | 8192 | 4096 | 4096 | 128 |
| External reset | 8192 | 4096 | 4096 | 128 |
| Full equality script | 8192 | 4096 | 4096 | 128 |
| Repeat first side | 8192 | 4096 | 0 | 0 |

## What changed

The [original circuit](echo-circuit.md) suppresses writes to its side
memory once the started flag is positive. We moved one connection in
hidden row 30 from the previous flag (state 14) to the previous timing
signal (state 16). The timing signal is initially zero, positive on
ordinary advances and negative at an echo. After rectification, the
negative signal lets the side gate accept the next cue. The previous
observation stays in memory across the boundary. An accidental match
between that observation and the new cue could still mislead the circuit.

The simulator supplies a new request immediately after a correct
inspection. It defines the exact repeat convention, observations and
terminal errors. Each step sees only the current observation and previous
state. It chooses among seven actions without a mask. Only the external
reset control restores the initial state between requests. The scripts
know the request boundaries. They use full 32-coordinate repeat detection
and either update the side from the cue or reuse the first side.

## Frozen protocol and checks

Use seeds 372000 through 372127 paired with seed +1000. Cross delays
(1,3), (3,1), (2,6), (6,2) with all 16 binary order and goal combinations.
Advance until the final repeat of each request, then inspect side
1 + (order XOR goal). Stop on the first error. A group requires both
requests correct in all 64 cases for that seed pair. The gate required
at least 116 groups and at least 26 more than the original, perfect reset
and equality, and zero complete groups for repetition. Development used
1402 and 2402. RO02 independently replayed 409,600 recorded actions across
the five policies and confirmed all counts and the verdict.

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda orch-res run gpu -- .venv/bin/python -m experiments.echo_rearm --held-out --out .data/rearm/traces
.venv/bin/python -m experiments.echo_rearm_score --held-out --traces .data/rearm/traces/traces.jsonl --out .data/rearm/score
```

This narrow test uses ordinary frames. The 14-coordinate comparator
still has the [known blind spot](echo-circuit.md). The simulator supplies
the second problem and its timing. Gate B remains open. Next test whether
outcome feedback can teach the write decision without specifying which
state coordinate to use.

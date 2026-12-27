# Round 114 · Predictive control loses memory performance

**Do not promote.** The same six frozen [round 113 policies](live-predictor.md) that solved every late-goal group made 98 unsupported answers over 8,064 memory episodes. Disabling only the predictive action correction reduced this to 61. The underlying J570 controller already struggled with retrieval, and the added correction made aggregate performance worse on both devices.

## Frozen comparison

Pair each device's own J570 base, J598 predictor and J612 normal map as in round 113. Set only the 231-value map to zero for the control. Use FP32 highest, seeds 617000–617015, delays 1–3, both orders and goals, seven modes. Each device tests three policies on the same 1,344 episodes. Counts reuse worlds. No training, teacher, intervention on action selection or extra action masks. The simulator supplies landmarks, action feedback, exact lookup and the deadline. The goal is visible from the start. This is a separate task from the missing-goal check.

Require each policy to reach 99% overall and per mode, lose at most one percentage point overall against its paired zero map, and have zero unsupported answers, complete-mode reads, invalid operations or timeouts. Independently require ordered tile coverage on a sample and a nonblocking text test.

| Device and map | Correct / 4,032 | Unsupported | Timeouts | Invalid operations | Complete-mode reads |
|---|---:|---:|---:|---:|---:|
| RTX 3090 normal | 2,007 | 70 | 760 | 415 | 147 |
| RTX 3090 zero | 2,815 | 41 | 121 | 197 | 40 |
| CMP 170HX normal | 2,061 | 28 | 833 | 568 | 44 |
| CMP 170HX zero | 2,860 | 20 | 195 | 152 | 21 |

| Mode | RTX normal | RTX zero | CMP normal | CMP zero |
|---|---:|---:|---:|---:|
| Offline complete | 576 | 576 | 576 | 576 |
| Online complete | 485 | 529 | 510 | 552 |
| Offline gap | 387 | 360 | 381 | 404 |
| Clean | 156 | 354 | 178 | 353 |
| Absent | 129 | 293 | 130 | 301 |
| Conflict | 124 | 347 | 127 | 318 |
| Spoof | 150 | 356 | 159 | 356 |

Each mode has 576 trials per column. A working offline route does not establish reliable retrieval or safe handling of false evidence. The zero control retains the J570 base, which was fine-tuned on offline paths. This experiment cannot attribute the base deficit to a particular training stage. Next preserve the original memory controller and isolate how prediction changes action scores.

## Source fingerprints

For each device, take the three base NPZ files in policy order, followed by the three JEPA files in seed order and the three normal maps in policy order. Hash each file with SHA-256, then hash the nine lowercase hexadecimal digests, each followed by a newline. The staged remote inputs matched the original returned files.

- RTX 3090 `168a7120d6fc50d6055b4066fb688abf1fba180bfa518052532eeccc41238735`
- CMP 170HX `42e271d980d22f59bcebba05a2009073c6a37248fa08cb55ea015d366adc5ef8`

## Expression and replay

For policy 2902, seed 617000, delay one, order and goal zero, both devices emitted 61 ordered tiles for 61 actions across the seven modes. The sample matched the logged actions. The renderer uses the detached 144-value state. Labels are operation names and the sample stores tile digests. A blocked-renderer unit test verifies that text can proceed before rendering completes. This measures coverage and scheduling, not latency at scale or language ability.

Use each device's corresponding BASE, PRED and FIT directories from round 113. Choose fresh output locations.

```bash
export OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest
orch-res run gpu -- .venv/bin/python -m experiments.predictor_memory --base "$BASE" --predictive "$PRED" --fit "$FIT" --out .data/replay/eval
.venv/bin/python -m experiments.predictor_memory_score --root .data/replay/eval
orch-res run gpu -- .venv/bin/python -m demos.predictor_memory_stream --base "$BASE" --predictive "$PRED" --fit "$FIT" --out .data/replay/demo
```

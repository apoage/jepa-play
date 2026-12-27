# Holding a decision through distractors · J391–393

**Keep the stability loss for further experiments.** At the same parameter
count, every fit improved on both controls and more than halved the number
of first mistakes during distractors on longer pairs. Every fit still
gave unsupported answers. None met the separate reliability standard.

| Fit | Objective | Joint short / long | First error during delay, long | Unsupported short / long | Correct divergent /256 |
|---|---|---|---:|---|---:|
| 2901 | Plain | 480 / 419 | 80 | 20 / 82 | 244 |
| 2901 | Weighted | 488 / 439 | 58 | 8 / 54 | 248 |
| 2901 | Stable | 504 / 476 | 30 | 0 / 36 | 252 |
| 2902 | Plain | 512 / 432 | 56 | 0 / 44 | 246 |
| 2902 | Weighted | 512 / 452 | 44 | 0 / 28 | 250 |
| 2902 | Stable | 512 / 498 | 14 | 0 / 6 | 254 |
| 2903 | Plain | 504 / 406 | 88 | 0 / 82 | 246 |
| 2903 | Weighted | 502 / 410 | 78 | 2 / 82 | 246 |
| 2903 | Stable | 512 / 466 | 36 | 0 / 42 | 252 |

Short and long mean (2,1) and (3,3) distractors, each out of 512 pairs.
Unsupported counts include premature or wrong-location answers even if
the goal existed. Divergence requires a correct first ANSWER followed by
INSPECT on the identical second input. All comparisons use the same pairs.

| Objective | Complete groups short / long, 2901 | 2902 | 2903 |
|---|---|---|---|
| Plain | 28 / 16 | 32 / 18 | 31 / 13 |
| Weighted | 29 / 20 | 32 / 22 | 29 / 13 |
| Stable | 31 / 25 | 32 / 30 | 32 / 22 |

The unseen-history subset gave the same group counts except for plain
2903 (31 / 14) and weighted 2903 (32 / 14). The script solved all
1,024 pairs and fixed-left solved 256. There were no invalid actions,
READs or replay mismatches. All input checks passed. Independent CPU
replay on RO02 verified logged decisions, group counts, first delay errors,
unsupported answers and the adoption rule. It did not rerun inference.

The gains support this training intervention on the tested grammar.
They do not establish why it works or whether preserving state will
interfere with changing course. Next, test whether the same cell can
hold a tentative plan and abandon it when an observation contradicts it.

## Protocol fixed before scoring

[Round 52](chain-effects.md) located most first errors before the fork.
We compared three objectives on the [round 51](chain-preview.md) cell.
All use the same 15,727 parameters (8,623 trainable) and the same
training pairs. The two new objectives use privileged information during
training. They know which observations are consecutive distractors.
The policy receives no such labels at inference.

* **Plain** reuses the three J385 carry fits trained with mean action
  cross-entropy over valid steps.
* **Weighted** gives the second consecutive distractor twice the usual
  weight and divides by the sum of weights.
* **Stable** adds the mean squared change in the 32 recurrent coordinates
  from the first to the second distractor to plain loss, coefficient 1.
  Gradients flow through both states. Empty selections add zero.

For every fit, require at least five percentage points more joint success
on (3,3) than plain and, for stable, than weighted too. Require at most
half the plain first errors during distractors and no increase in pairs
with unsupported answers on (3,3), zero invalid or READ actions, and
at most two points lost against plain on (2,1). Keep stable for further
testing if it passes. Otherwise prefer weighted if it passes. Require
perfect script, action replay and matched input checks.

Reliability separately requires at least 29 of 32 complete groups for
each schedule, both across all 16 variants and on the four unseen-history
variants, zero unsupported answers, invalid actions or READs, and both
correct decisions on all 256 identical-input boundary tests. Each schedule
contains 512 pairs. Variants within groups are coupled.

This test measures supervised action selection. The simulator still supplies
the landmark, exact budget and next problem after a terminal decision. No
external state reset, branch enumeration or action masking assists the
neural policies. The grammar alone cannot close Gate B.

## Reproduction

Use the original J385 baseline directory and new output directories.
Training seed 384000, partner +1000, 1,536 pairs. Fit seeds 2901–2903,
matched initializations and permutations, FP32 highest, Adam 0.003,
16 epochs of 24 batches of 64, frozen comparison rows, initial state
clipped to [-1,1]. Freeze all six new fits before evaluating the nine
models on seed 393000, partner 394000. No checkpoint selection.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest
orch-res run gpu -- .venv/bin/python -m experiments.chain_stability_fit --out .data/j391/first
orch-res run gpu -- .venv/bin/python -m experiments.chain_stability_eval --root .data/j391/first --baseline .data/j384/first --out .data/j391/eval --held-out
```

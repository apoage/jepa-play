# Remember a branch, stop and start again · J384–387

**Gate B remains open.** Every fit beat all required controls by 20 points
or more per schedule, yet all three failed the longer delay, the
zero-unsupported-answer condition and the identical-input decision test.
Increasing the distractors in both episodes changes two things at once.
This comparison cannot locate the failure in the first or second episode.

| Fit | Carry pairs | All 16 groups | Unseen history groups | Correct divergent actions /256 | Pairs with unsupported answer |
|---|---|---|---|---:|---:|
| 2901 | 511 / 417 | 31 / 15 | 31 / 15 | 252 | 86 |
| 2902 | 512 / 406 | 32 / 12 | 32 / 12 | 250 | 78 |
| 2903 | 504 / 348 | 31 / 5 | 31 / 5 | 240 | 92 |

Paired columns give (2,1) then (3,3), each out of 512 pairs or 32 groups.
Unsupported answers count affected pairs across both schedules, including
premature answers on complete trees. No carry fit used READ or an invalid
operation. All 128 fork groups, 256 twin groups and eligible boundary
comparisons matched byte for byte. All 17 policies replayed without
disagreement. A separate CPU check on RO02 recomputed joint success,
group counts and divergent actions from logged actions and verified
packed observations. It did not rerun inference.

| Fit | Continuous restart-trained | Fork reset | External restart | Untrained |
|---|---|---|---|---|
| 2901 | 0 / 2 | 128 / 128 | 512 / 356 | 0 / 0 |
| 2902 | 14 / 4 | 6 / 2 | 496 / 288 | 0 / 0 |
| 2903 | 0 / 0 | 95 / 102 | 496 / 308 | 0 / 0 |

Script solved 512 / 512 and fixed-left 128 / 128. Training with carry
helps when running continuously. Providing a reset externally recovers
much of the restart-trained baseline. That privileged intervention is
outside the required gain comparison.

## What reached the fork?

Count post-observation states only after a correct prefix, including a
correct first episode for second forks. Each fit had 896 distinct training
fork states in 3,072 expert visits. None matched an eligible evaluation
state exactly. This rules out literal state reuse at these forks. A simple
nearest-neighbor readout still predicts the branch very well.

| Fit | Reached E1, E2 (2,1) | Reached E1, E2 (3,3) | Unique eval | Actual correct | 1-NN correct | L2 min / median / max |
|---|---|---|---:|---|---|---|
| 2901 | 512, 512 | 496, 436 | 600 | 1938/1956 | 1926/1956 | .109 / .297 / 2.207 |
| 2902 | 512, 512 | 488, 408 | 585 | 1918/1920 | 1920/1920 | .149 / .342 / 1.859 |
| 2903 | 512, 504 | 464, 380 | 564 | 1812/1860 | 1822/1860 | .195 / .379 / 2.063 |

Each coverage count is out of 512. The nearest training state supplies
its expert side with first-row tie breaking. This probe uses the learned
trajectory and excludes early failures. It says little about autonomous
recovery. Next, localize the first wrong action on the frozen fits before
changing any training or architecture.

## Test fixed before scoring

Round 50 reused nine detector states. Here the network chooses all seven
actions directly. A pair starts with one learned initial state. The first
two observations preview the left and right targets. The goal equals one
preview. After distractors, a fixed landmark signals the fork. The expert
chooses the matching side and answers on a successful move or abstains on a
missing edge. READ fails immediately.

The simulator supplies the second problem after ANSWER or ABSTAIN, even
a wrong one. It masks the new initial outcome as MOVED. The goal stays
fixed. The second root repeats either the completed first goal or the
first distractor exactly. The cell gets no clock, previous action, reset
flag or correctness signal. The simulator still supplies the problem
sequence, exact action budget and fork landmark. A scripted control knows
the grammar and fork position. Fixed-left uses that script with one
constant branch choice. This is supervised control on a constrained task.
It cannot establish independent planning, discovery of goals or retrieval.

Each of three continuous fits must solve all 16 side and missing-edge
variants in at least 29 of 32 groups per delay schedule and meet the same
threshold on the four variants with an unseen first history (right,
missing). Require zero simulator-rejected answers, invalid operations or
READs, perfect script and replay, and a joint accuracy lead of at least
20 percentage points **on each schedule** over fixed-left, resetting before
each fork and continuously running a restart-trained cell. On all 256
complete-first, left-second cases the correct first ANSWER and next
INSPECT must both occur on identical packed observations. Verify both
episodes' fork inputs across sides and all prefixes through the fork
across missing-edge twins. External reset and untrained weights are
additional diagnostics.

## Reproduction

Use an empty output root and the existing JAX environment on the RTX 3090.

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest
root=.data/j384
orch-res run gpu -- .venv/bin/python -m experiments.chain_fit --out "$root/first"
orch-res run gpu -- .venv/bin/python -m experiments.chain_rollout --root "$root/first" --out "$root/eval" --held-out
orch-res run gpu -- .venv/bin/python -m experiments.chain_audit --root "$root/first" --traces "$root/eval/traces.jsonl.gz" --out "$root/audit" --held-out
```

The 32-dimensional FP32 cell has 15,727 parameters including 7,104 frozen
comparison parameters and 8,623 trainable entries. Training uses 1,536
expert pairs from seed 384000, all combinations of one or two distractors,
excluding the first right-missing history. Partners use seed +1000.
Fits 2901–2903 use matched permutations (fit seed +10000), 16 epochs,
batches of 64, Adam 0.003, masked mean step cross-entropy and initial state
clipping to [-1,1]. Restart training replaces the state before the second
episode. Freeze all six final checkpoints before scoring seed 386000.
The 1,024 held-out pairs share vectors within groups. Variants are coupled.

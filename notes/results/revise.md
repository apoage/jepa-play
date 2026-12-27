# Revising a tentative route · J394–396

**All three stability-trained fits passed this revision test.** They
solved every case at the unseen third delay. Plain imitation failed the
gate in every fit. We will test the frozen stability-trained policies on
new layouts before making a broader claim about backtracking.

| Policy | Raw /576 | Efficient /576 | Complete groups d=1,2,3 /32 | Opposite choices d=1,2,3 /128 |
|---|---:|---:|---|---|
| Script | 576 | 576 | 32, 32, 32 | 128, 128, 128 |
| Fixed left | 576 | 480 | 0, 0, 0 | 64, 64, 64 |
| Plain 2901 | 549 | 541 | 29, 32, 18 | 122, 128, 92 |
| Plain 2902 | 523 | 521 | 31, 32, 13 | 126, 128, 84 |
| Plain 2903 | 558 | 558 | 31, 32, 25 | 126, 128, 114 |
| Stable 2901 | 575 | 575 | 31, 32, 32 | 126, 128, 128 |
| Stable 2902 | 576 | 576 | 32, 32, 32 | 128, 128, 128 |
| Stable 2903 | 576 | 576 | 32, 32, 32 | 128, 128, 128 |

The stable fits beat fixed left by 16.1–16.7 percentage points in
efficient success at each delay. Fixed left already solves every case
without the early deadline. The advantage here is saving operations.
Clearing memory after RETURN reduced stable efficient successes to
377, 384 and 384. The corresponding plain counts were 349, 335 and 366.
No reset control completed a group.

Stable 2901 followed the expert exactly in 573 cases. On all three
right-preview variants of group 14 at delay one, it chose left first.
That found the goal or gap early twice. In the direct case it returned,
retried the same side and timed out. The other stable fits followed every
expert path. Across the stable fits there were no rejected answers,
invalid operations or READs. Plain fits made 0, 15 and 0 rejected answers,
11, 29 and 8 invalid episodes and 16, 28 and 3 timeouts. Counts can overlap.

All matched input checks passed. An independent CPU replay on RO02
reconstructed outcomes from the actions and verified raw and efficient
success, complete groups and decision witnesses across 8,064 traces.
It did not run inference. This is learned behavior in a narrow supervised
world. A rule that treats every missing edge as a reason to abstain
would work on the expert paths here. A missing first edge with an
available alternative is the next test.

## Test fixed before scoring

[Round 53](chain-stability.md) improved persistence. Here the same
15,727-parameter architecture starts from scratch. We ask whether it can
also reverse a tentative choice. This experiment transfers a training
method across tasks. It does not test transfer of a frozen policy.

Two previews indicate a tentative side by matching the goal vector. After
one to three distractors a fixed landmark marks the fork. The six cases
per group cross both proposed sides with three possible outcomes.

* **Direct** puts the goal where the preview indicated.
* **Switch** swaps the leaf vectors. The first landing contradicts the
  preview. A controller that saved its place can return and try the other
  side.
* **Gap** hides the other edge in the switch world. Abstention requires
  evidence of that absence.

The cell selects among seven unmasked actions. READ fails immediately.
The simulator stores a bookmark only on SAVE and restores it only on RETURN.
The policy sees current and goal vectors and a restricted outcome. It gets
no clock, previous action, case label or correctness cue. Saving and
returning produce identical packed observations at the fork. A decision
witness requires the exact expert prefix and opposite correct inspections
at those two visits. We count all switch and gap cases in the denominator,
including failures before returning.

With d distractors the environment allows d+7 operations. Raw success
requires a correct terminal decision with no invalid operation, timeout
or READ. Efficient success also requires finishing direct cases within
d+5 operations. The score allows either first side. The script follows
the preview and saves at the landmark. The fixed control always tries
left first with the same recovery rule. It can solve every case but
exceeds the early budget on direct-right. A separate control resets each
trained state after a successful RETURN.

At every delay and for every fit require at least 29 of 32 complete
six-case groups, a 10 percentage point efficient advantage over fixed
left, at least 90% decision witnesses, and zero simulator-rejected answers,
invalid operations or READs. Require matched inputs, perfect script and
action replay, and exactly 5/6 efficient for fixed left. Prefer plain
if both pass. If neither passes, locate the first failure before tuning.

## Reproduction

Train on seed 394000, 128 groups per delay at d=1,2. Evaluate only after
freezing all six fits, seed 396000, 32 groups per delay at d=1,2,3.
Variants share vectors within groups. The third delay is unseen. Both
objectives use the same 1,536 demonstrations, initializations 2901–2903,
permutations, FP32 highest, Adam 0.003, 16 epochs, batches of 64, clipped
initial state and 7,104 frozen comparison parameters. Stable adds the
J391 mean squared state change penalty on the second consecutive distractor.
The simulator and training scripts supply the grammar and expert actions.
No teacher or external knowledge runs at inference.

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest
orch-res run gpu -- .venv/bin/python -m experiments.revise_fit --out .data/j394/first
orch-res run gpu -- .venv/bin/python -m experiments.revise_eval --root .data/j394/first --out .data/j394/eval --held-out
```

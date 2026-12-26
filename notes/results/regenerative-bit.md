# J311 · One bit can survive an open update gate

**The existing cell can keep and reverse a supplied bit.** Directly authored
weights made zero errors over 21,728 FP32 steps. A one-bit script tied them.
The harness supplies the relevant coordinate and separates commands from
distractions by magnitude. Nothing was trained. This establishes capacity
on a scalar channel. Whether the controller can learn when to update from
ambiguous evidence remains open.

## Why the signal persists

In the [existing cell](../../jepa_play/recurrent.py), the candidate can
depend on the previous state. Exponential decay of the direct carry term
alone cannot bound retention. [Two opposing ReLUs](../../experiments/regenerative_bit.py)
at rows 64 and 65 recover the signed quantity 3h + 6x by subtraction.
Here h is the first state entry and x the first observation entry. A gate
bias of ln(3) fixes the update fraction at 0.75. In real arithmetic,

    h' = 0.25 h + 0.75 tanh(3h + 6x).

Starting from zero, the state stays in [−1, 1] by convexity. For a command
x = s with sign s in {−1, +1}, even the worst previous state gives
s h' ≥ −0.25 + 0.75 tanh(3) > 0.49. For any distraction |x| ≤ 0.02,
if s h ≥ 0.45, then s h' ≥ 0.25 × 0.45 + 0.75 tanh(1.23) > 0.74.
Induction covers arbitrarily long runs in this idealized recurrence.
Logits are −h', h' and five zeros. The runner-up is zero, so the winning
margin is |h'|. The finite FP32 run below checks the implementation.

## Frozen test

Seed 311001, NumPy default_rng. Each of 16 streams alternates its starting
sign relative to the preceding stream, starting negative. Commands relative
to the starting sign are +, +, −, +, −. They precede blocks of 1, 8, 64,
256 and 1,024 uniform distractions. Replace each last draw by −0.02 times
the latest command. All other inputs are zero. Score every step including
writes. The evaluator supplies the stream independently of actions.

| Rule | Errors |
| --- | ---: |
| Authored feedback, 15,727 entries | 0 |
| Same weights with state input to both ReLUs zeroed | 10,698 |
| Store the sign whenever magnitude reaches 0.5 | 0 |
| Keep the first sign | 17,440 |
| Copy the latest sign | 10,828 |

All preregistered checks passed. Minimum signed state and action margin
were both 0.49789 against floors of 0.45. The ablation failed all 48 forced
last distractions in blocks of at least 64. Both shortcuts failed and
the script tied the error-free construction. The steps share a fixed command
schedule and are highly correlated. No claim about independent trials,
interference with existing skills, learned routing or lower precision follows.

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m experiments.regenerative_bit --seed 311001
```

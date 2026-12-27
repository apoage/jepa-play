# J374–375 · Learning when to replace a remembered choice

**Both criteria passed.** All three fits learned a working memory update
that handled two consecutive requests without a reset. Each solved 8,192
fresh pairs, including all 4,096 changes of side. The [previous
experiment](echo-rearm.md) supplied the connection by hand. Here we
trained one row of recurrent inputs in the same 15,727-entry FP32 circuit.

## The informative failure

We blocked the timing signal only on its way into the memory gate and
retrained from paired starts. The action readout could still use timing.
These fits always inspected at the correct time and solved every first
request. On switches they always chose action 1. They solved all 2,048
switches from action 2 to 1 and missed all 2,048 in the other direction.
That asymmetry disappears with the timing input available. This supports
using that signal under this training recipe. It does not prove that the
task requires this particular wiring.

The same counts below held separately for **each** fit seed 2701, 2702
and 2703. All policies faced the same cases. Same and switch count pairs
where both requests succeeded.

| Policy | First /8192 | Same /4096 | Switch /4096 | Complete groups /128 |
|---|---:|---:|---:|---:|
| Initial, either wiring | 4096 | 2048 | 0 | 0 |
| Trained, timing available | 8192 | 4096 | 4096 | 128 |
| Trained, timing blocked | 8192 | 4096 | 2048 | 0 |
| Original J360 or repeat first side | 8192 | 4096 | 0 | 0 |
| Authored J372, external reset or equality script | 8192 | 4096 | 4096 | 128 |

Every failure was a wrong side. Each initial policy failed 4,096 first
requests and another 2,048 second requests. Each trained control with
timing blocked failed 2,048 second requests.

## What the model learned

Only the 32 recurrent inputs to hidden row 30 were adjustable. In the
blocked control one of those slots was clamped to zero throughout.
The original cell already stores frames, compares 14 coordinates, detects
a repeat, encodes the cue, gates side memory and scores actions. Several
state coordinates stay zero, so 32 slots overstates the number of active
inputs. The harness supplied both echo times and the outcome for **both**
inspection actions at each echo. That is direct supervision equivalent
to giving the right side. Training continued through errors. Evaluation
stopped at the first error, with unmasked seven-way choices and the
second cue immediately following a correct inspection.

An equality script also solves the task. The result leaves the known
[partial-match failure](echo-circuit.md) unresolved. It establishes a
learned update within a written controller. Gate B still needs a decision
about whether to return, answer or abstain before another request arrives.

## Protocol and reproduction

Training used 374000–374031 and partners +1000, delays (1,3), (3,1)
and (2,2), all 16 order and goal combinations, 1,536 eight-step pairs.
Start with NumPy default_rng(fit seed) normal noise of standard deviation
0.02 and add 0.5 on the started flag. Optimize mean sigmoid BCE on
inspection logits 1 and 2 at both echoes, backpropagating through the
continuous state. Adam at 0.02, batches of 64, 20 consecutive permutations
from default_rng(fit seed + 10000), 480 updates, final iterate only.

Freeze all six fits before evaluation. Use 376000–376127 and partners
+1000 with the [J372 rule](echo-rearm.md) and schedules including delay
six. Each seed pair requires all 64 cases. Every connected fit must solve
at least 116 groups and gain at least 26 over its initial state. Authored,
reset and equality must be perfect, original and repetition must complete
zero groups. The separate timing test requires a gain of at least 26
groups over each paired blocked fit. RO02 independently replayed
1,269,760 recorded actions across 17 policies and confirmed both gates.

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest
orch-res run gpu -- .venv/bin/python -m experiments.rearm_fit --out .data/rearm-fit/first
orch-res run gpu -- .venv/bin/python -m experiments.rearm_eval --root .data/rearm-fit/first --out .data/rearm-fit/eval --held-out
```

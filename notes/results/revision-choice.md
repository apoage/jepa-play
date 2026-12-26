# J313–315 · Can a read change the plan?

**The learned controller failed the revision gate.** Two initializations
passed no complete groups even at familiar delays. The third showed
conditional revision on some fresh worlds, but made 388 unsupported answers
and 52 prohibited reads. Keep the existing deployment unchanged.

| Fit | 1,1 | 1,2 | 2,1 | 2,2 | 1,3 | 3,1 | Unsupported answers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2501 | 0 | 0 | 0 | 0 | 0 | 0 | 1,400 |
| 2502 | 0 | 0 | 0 | 0 | 0 | 0 | 1,195 |
| 2503 | 10 | 11 | 13 | 4 | 0 | 2 | 388 |
| Script | 32 | 32 | 32 | 32 | 32 | 32 | 0 |

Columns give complete groups out of 32 by delays before and after the
query. Each policy faced 4,608 episodes. Both shortcuts scored exactly
50% on hit-world fork choices and passed zero complete groups.

| Fit | Reads | Rows scanned | Missed required queries | Clean or offline reads | Wrong fork after reply | Failed abstentions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2501 | 2,112 | 16,896 | 192 | 0 | 702 | 42 |
| 2502 | 2,250 | 18,000 | 54 | 0 | 726 | 0 |
| 2503 | 2,311 | 18,096 | 48 | 52 | 136 | 37 |

There were 2,304 required queries and 1,536 refusal cases per policy.
Wrong fork counts use the first side chosen in hit worlds with exactly
one read at the uncertainty landmark. Fit 2503 also failed to choose a
side on eight such episodes. Failed abstentions count missing terminal
abstentions, independently of incorrect read behavior. Unsupported answers
include wrong locations, missing required witnesses and answers in refusal
worlds. These error categories can overlap.

**Exploratory paired check.** Hold seed, both delays and goal fixed.
Cross both preview orders with both possible successful replies. This
gives 384 quartets per policy. Fits 2501, 2502 and 2503 obtained exactly
one successful read in each of the four episodes on 348, 368 and 365
quartets respectively. They completed all four correctly on 0, 0 and
252 quartets. The script completed 384 and each shortcut completed zero.
This breakdown was added after scoring. It does not change the gate.
On these balanced cases the third fit sometimes uses both cues. The
first two often obtain evidence but fail to combine it reliably with
the initial intention. Which part of the history survives in their
recurrent state is unresolved.

A separate CPU implementation replayed all 27,648 unique traces on RO02,
reconstructing transitions and terminal outcomes from the actions and
world factors. All episode checks and aggregate counts agreed. This
verifies the environment consequences independently of neural inference.

## Who does what

The [world](../../experiments/revision_world.py) supplies two preview vectors,
one matching the goal. Their order determines an initial side. After a delay,
a visible landmark indicates uncertainty. The controller can pass it or
request an exact lookup. A matching reply means reverse the side, a nonmatch
means keep it. The reply never names the side. Without a read the two
histories are identical through the fork. The correct choice depends on both
preview order and reply. The environment also provides a cursor, bookmark,
eight-row store when connected, and a 16-operation budget.

The controller chooses from seven actions by unmasked argmax. No external
planner chooses a branch or supplies a retry. Success requires an answer on
the actual goal leaf, or abstention when the uncertain case is disconnected
or the lookup misses. Every connected uncertain case requires one read at
the landmark. Clean and disconnected cases require none. Invalid operations
and timeouts fail. A matching reply alone cannot count as reaching a leaf.

The scripted control tracks the side, availability and phase, updating
the side by XOR with the reply match. Two shortcuts keep the original
side or replace it with the match bit after a hit. Their other actions follow
the script. Before training we corrected the latter control, which initially
inverted the preview side irrespective of evidence.

## Frozen protocol

[Training](../../experiments/revision_fit.py) used 3,072 demonstrations
from seeds 313000–313031. Each crosses delays 1 and 2 before and after the
query, both orders, both goals and six memory conditions. J295 initialization
from scratch, 15,727 FP32 entries including 7,104 frozen comparison entries.
Action imitation only, Adam 0.003, batch 64, 16 epochs, 768 updates per fit.
No earlier task examples, checkpoint selection or hyperparameter search.
This tests the same architecture on a new task. Retention of earlier skills
and simultaneous expression remain untested.

[Evaluation](../../experiments/revision_eval.py) used 32 fresh seeds
313100–313131 shared across fits, controls and delays. Each group requires
all 24 cases. Each fit must pass at least 29/32 groups at every delay pair
and produce zero unsupported answers and zero clean or disconnected reads.
The script must be perfect and both shortcuts must score at most 50% on
the pooled flip and keep choices. Added delay pairs (1,3) and (3,1) move
the extra distraction to opposite sides of the query.

Run with fresh output paths. The evaluator exits 1 on a failed gate.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.revision_fit --output .data/j314/first
orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.revision_eval --data-dir .data/j314/first --output .data/j314/eval
```

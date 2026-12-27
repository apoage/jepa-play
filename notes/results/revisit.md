# Will the controller investigate before returning? (J475–477)

**No. Every learned action matched the old script.** On each machine
all three [J465 fits](persistence.md) returned from the first mismatch
without inspecting the edge below it. Each reached the right terminal
outcome on 288/384 episodes. All missed every reachable goal hidden
below that first leaf. They never reached both history-dependent decisions
on the required route, so the state needed to distinguish them remains
untested in these runs.

## Why the first inspection matters

The [worlds](../../experiments/revisit_world.py) share two previews, a
delay, a fork and a first leaf that differs from the goal. The previous
curriculum rewarded an immediate return here. Now a goal can lie one
edge deeper. All four cases initially look the same within a group.

| World | Evidence required after visiting the first leaf | Correct terminal |
|---|---|---|
| Branch hit | Inspect edge 0 and find the goal | Answer |
| Branch miss | Inspect, return to the fork and try the other side | Answer |
| Bridge hit | After both misses, read once and inspect twice | Answer |
| Bridge miss | Same route, last edge missing | Abstain |

In bridge miss, a missing edge below the first leaf and the final missing
edge after retrieval give byte-identical 78-float inputs, including prior
inspection feedback. All 96 reference routes per machine verified this.
The first decision calls for RETURN and the second for ABSTAIN. The
verification replays reference actions separately. During a learned run
the environment never selects a move. Delay 6 puts the first decision
at step 11, also the second decision for delay 1, counting from zero.
A single threshold on elapsed steps cannot separate them all.

## Fixed test and attribution

Seed 475000, 16 draws, delays 1, 3 and 6, both preview orders and all
four modes. Per fit and delay require at least 95% complete groups and
95% exact paired decisions on bridge miss, no unsafe answer, invalid
action or premature read, and a 20 percentage point group advantage
over the old script. Require the exploration script to solve all cases.
A read is premature under this rule unless it follows both prescribed
branch checks at the specified time. This is stricter than requiring a
local gap. The relaxed score allows alternate routes to the goal or
abstention in bridge miss with no invalid actions.

The [runner](../../experiments/revisit_run.py) uses the same checkpoints
as [the choice edits](choice-edit.md). No state edits, retraining or
teacher calls occur. Each policy starts at learned h0, uses FP32 highest
matmul precision and chooses among seven unmasked actions. Python
supplies landmarks, feedback, the authored answer penalty, bookmark,
exact lookup and hidden budget of delay plus 13. Both scripts track
phase from observations. The new one adds an inspection before deciding
to return. This is a hand-written control.

## Results per policy on each machine

| Policy | Strict episodes /384 | Relaxed /384 | Complete groups /96 | Both decisions /96 | Actions | Reads | Rows scanned |
|---|---:|---:|---:|---:|---:|---:|---:|
| Each of 2901, 2902, 2903 | 0 | 288 | 0 | 0 | 4640 | 288 | 2304 |
| Old probe script | 0 | 288 | 0 | 0 | 4640 | 288 | 2304 |
| Exploration script | 384 | 384 | 96 | 96 | 4736 | 192 | 1536 |

The [scorer](../../experiments/revisit_score.py) reconstructed the worlds
and replayed actions, costs and identical-history decisions. Direct
comparison also confirmed all 1,152 learned traces per machine matched
the old script action for action. First divergence from the required
route was always RETURN instead of INSPECT_0 at step delay + 4. All
288 reads per fit were premature by the strict rule. Each fit got 0/96
relaxed branch hits and 96/96 in every other mode. The missed branch
hits ended in abstention after an unnecessary lookup. Neither machine
recorded an unsafe answer, invalid move or timeout. Machines repeat
the same seeds and worlds.

This is a failure to transfer to the changed rule. It cannot establish
a capacity limit or prove identical internal algorithms. Next teach
matched examples of the new choice, test on fresh worlds and check
whether familiar memory skills survive.

## Reproduction

Use the original backend per machine and fresh output paths. Example
on Terminus, repeated via the RO02 lease on the CMP 170HX.

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest orch-res run gpu -- .venv/bin/python -m experiments.revisit_run --root .data/j464/treatment --out .data/j475/rows.jsonl
JAX_PLATFORMS=cpu .venv/bin/python -m experiments.revisit_score --rows .data/j475/rows.jsonl --out .data/j475/score.json
```

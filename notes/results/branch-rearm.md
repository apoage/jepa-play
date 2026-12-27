# J377–379 · Starting a new search from internal state

**The authored controller passed.** In all 1,536 paired searches it chose
INSPECT_0 in the middle of the first tree and SAVE at the start of the
second. Both calls received exactly the same 78 input values. The difference
came from recurrent state. The original controller solved 288 pairs.
Resetting the edited controller after each RETURN reduced success from
100% to 12.5%.

## What changed

We upgraded the [written branch controller](blind-control.md) to the
15,727-entry read-action cell. One unused hidden unit now computes
ReLU(previous abstention state + previous match state + 1). Its four
outgoing weights activate SAVE and suppress both deep-search states
and the absorbing abstention state. This is a hand-built transition.
The [learned echo gate](rearm-fit.md) motivated the question. We did
not transfer its weights. In a tree, saving a bookmark or inspecting
a missing edge can also leave the observation unchanged.

The simulator executes actions, stores the bookmark and presents the
second tree after ANSWER or ABSTAIN, including incorrect ones. The cell
chooses all seven actions without a mask. READ fails immediately. There
is no external memory lookup, teacher or training. The controller still
uses a fixed exploration order. This experiment establishes that the
circuit can resume search, leaving learned control open.

## Held-out results

Each entry under a tree type counts cases where **both** trees were
solved, out of 512. The next two columns partition those successes by
the first terminal action. Ops counts all decisions including failures.

| Policy | Direct | Deep | Return challenge | After answer | After abstain | Groups /32 | Ops |
|---|---:|---:|---:|---:|---:|---:|---:|
| Edited | 512 | 512 | 512 | 768 | 768 | 32 | 23,680 |
| Original | 96 | 96 | 96 | 288 | 0 | 0 | 17,056 |
| Original with external reset | 512 | 512 | 512 | 768 | 768 | 32 | 23,680 |
| Edited with reset after RETURN | 64 | 64 | 64 | 192 | 0 | 0 | 12,736 |
| Scripted backtracking | 512 | 512 | 512 | 768 | 768 | 32 | 23,808 |
| Fixed left | 128 | 128 | 128 | 192 | 192 | 0 | 12,032 |

The edited controller answered 768 times and abstained 768 times on
each tree position, with zero unsupported answers and zero invalid
operations. The original made 288 invalid operations. The two scripted
controls receive ordinary observations and restart separately on each
tree. External reset restores both the initial state and initial observation
marker. The return intervention restores only the recurrent state after
each RETURN, so the drop measures dependence on state across returns.
It does not isolate a particular memory coordinate.

## Frozen protocol

Use FP32 and 16 operations per tree. Pair 32 return-challenge trees from
seed 379000 with trees from seed 380000 at the same index. Cross three
second-tree types, both winning sides independently and both complete
or missing conditions independently. A group requires all 48 variants.
Development used 1402 and 2402. The second goal equals the first goal.
Its root copies the vector of the first tree's side-zero child. Map the
second initial outcome to MOVED. The restricted view hides previous
action and budget and makes SAVE and RETURN outcomes indistinguishable.

Require at least 29 groups and a gain of seven over the original, no
unsupported answers or invalid operations, perfect reset and script,
zero fixed-left groups, the exact input and action contrast in every
edited case, and at least a 20 percentage point loss on return reset.
All checks passed. RO02 replayed the recorded actions in fresh simulator
instances and checked state continuity and the edited input contrast.
This was a replay of traces, not a second neural inference run.

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest orch-res run gpu -- .venv/bin/python -m experiments.rearm_rollout --held-out --out .data/branch-rearm/run
```

# J381–382 · A learned restart detector on nine states

**The paired-search test passed. The detector saw no new post-step
states.** Each of three fits solved all 1,536 paired searches after
training exclusively on single trees. Yet all 22,144 noninitial inputs
to the detector in each fit exactly matched one of nine training vectors.
That second finding comes from a follow-up check after scoring.

The controller can use a learned signal to resume a written search.
Fresh observations and longer paths changed the sequence of states.
A nine-entry table of terminal labels would cover every noninitial
detector input. We did not run a separate table policy. These scores
give no evidence of transfer to unfamiliar internal decisions.

## What was learned

We used [the original search](blind-control.md) to collect 360 post-step
states from 64 single trees, including 64 terminal events. All trees were
solved. Only coordinates 1 through 8 varied. The written match and
abstention flags already separate the three terminal patterns from
the six others. We fit an affine prediction of the simulator's done bit
from the 32 state values. The 33 fitted entries replace the state inputs
and bias of hidden row 77 in the [authored restart circuit](branch-rearm.md).
The full controller has 15,727 FP32 entries. Search order, goal comparison,
action readout and four outgoing restart connections remain written.
Inference uses the cell's ReLU, with no external decision threshold.

The simulator keeps the bookmark and delivers a second world after
ANSWER or ABSTAIN. The initial state is used once per pair. All seven
actions compete at each step. The first call of each pair sees the
special initial state, excluded from the post-step comparison above.
Each subsequent call, including the first call on the second tree,
is included.

## Results

All three fit seeds (2801, 2802, 2803) gave the same counts separately.
Each tree type contributed 512 pairs. Entries in the two terminal
columns are successful pairs split by the first terminal action.

| Policy | Direct | Deep | Return challenge | After answer | After abstain | Groups /32 | Ops |
|---|---:|---:|---:|---:|---:|---:|---:|
| Trained on actual events | 512 | 512 | 512 | 768 | 768 | 32 | 23,680 |
| Initial or shuffled targets | 96 | 96 | 96 | 288 | 0 | 0 | 17,056 |
| Trained, reset after RETURN | 64 | 64 | 64 | 192 | 0 | 0 | 12,736 |
| Written restart or external reset | 512 | 512 | 512 | 768 | 768 | 32 | 23,680 |
| Original without reset | 96 | 96 | 96 | 288 | 0 | 0 | 17,056 |
| Written restart, reset after RETURN | 64 | 64 | 64 | 192 | 0 | 0 | 12,736 |
| Scripted backtracking | 512 | 512 | 512 | 768 | 768 | 32 | 23,808 |
| Fixed left | 128 | 128 | 128 | 192 | 192 | 0 | 12,032 |

The true-label fits made zero invalid operations or unsupported answers.
All chose INSPECT_0 inside the first search and SAVE on the identical
input starting the second. Training event errors at 0.5 fell from 64
to zero in each fit. Final mean squared errors were 2.84e−13, 3.08e−13
and 2.63e−13. Each shuffled fit made 64 errors against its own labels
with losses 0.1423, 0.1418 and 0.1404.

## Frozen protocol

Training used seed 381000, 16 pairs per stratum, direct then deep,
complete then missing. Initialize 33 values from NumPy default_rng
with the fit seed, normal standard deviation 0.02. Pair each start
with labels permuted using seed +10000. Use full-batch mean square
on the unrectified affine output, Adam 0.02, 256 updates, final iterate.
Freeze and verify all six before scoring. Development used 1402 and 2402.

Use the [round 49 rules and thresholds](branch-rearm.md) with fresh seeds
382000 and 383000. Require the written controls to pass and each trained
fit to pass those same checks, including the return intervention, plus
a gain of seven complete groups over both initialization and shuffled
labels. No selection across fits. The return-challenge trees are absent
from fitting. All fits share the same evaluation cases.

RO02 replayed 324,576 recorded actions across 18 policies. Both original
and regenerated observations gave exact within-pair equality on all
1,536 input contrasts. Cross-machine regeneration was not bit-identical.
840 contrasts differed between hosts, maximum absolute difference
8.94e−8 (NumPy 2.5.5 local, 2.3.5 remote). Two attempts asserting exact
cross-host equality failed. We measured that discrepancy separately
and retained the exact within-pair requirement. Replay checked actions,
outcomes and state coverage without repeating neural inference.

## Reproduce

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest
orch-res run gpu -- .venv/bin/python -m experiments.resume_fit --out .data/resume/first
orch-res run gpu -- .venv/bin/python -m experiments.resume_eval --root .data/resume/first --out .data/resume/eval --held-out
```

Check exact input coverage on the resulting local artifacts.

```python
import gzip, json
from collections import Counter
import numpy as np

known = set(map(tuple, np.load(".data/resume/first/dataset.npz")["X"]))
calls, outside = Counter(), Counter()
with gzip.open(".data/resume/eval/traces.jsonl.gz", "rt") as traces:
    for row in map(json.loads, traces):
        arm = row["arm"]
        if arm.endswith("_true"):
            states = row["tree1_states_before"][1:] + row["tree2_states_before"]
            calls[arm] += len(states)
            outside[arm] += sum(tuple(v) not in known for v in states)
print(len(known), calls, outside)
```

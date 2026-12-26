# J285 · Choosing a route does not guarantee a valid response to missing evidence

**Fail.** The original [J280 controllers](joint-route.md) solved all
1,536 complete episodes. When the expected edge was absent, they abstained
correctly in 146/1,536 episodes (9.5%). All 146 successes came on the
second branch. No fit solved a full group of eight. Each fit faced the
same worlds, so these are repeated measurements on 128 quartets.

| Fit | Delay | First branch /128 | Second branch /128 | RETURN | INSPECT_1 | ABSTAIN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2501 | 1 | 0 | 53 | 129 | 74 | 53 |
| 2501 | 2 | 0 | 81 | 128 | 47 | 81 |
| 2502 | 1 | 0 | 0 | 128 | 128 | 0 |
| 2502 | 2 | 0 | 0 | 128 | 128 | 0 |
| 2503 | 1 | 0 | 0 | 229 | 27 | 0 |
| 2503 | 2 | 0 | 12 | 200 | 44 | 12 |

Branch columns count correct complete/missing pairs. The last three
columns count the operation after observing the gap. RETURN was invalid
all 942 times because no bookmark had been saved. Another inspection
used up the budget in 448 cases. No missing case ended in a false
ANSWER. A timeout does not count as recognizing uncertainty.

## What the controller saw

Training included complete preview tasks and separate tasks with missing
edges and bookmarks. Here each preview quartet crosses goal and order.
Each member has a twin with only the expected outgoing edge deleted,
keeping the goal and preview vectors intact. Both policies and controls
get six actions at delay one, seven at delay two. One action remains
after the expected inspection. The policy can abstain immediately.
The test cannot establish what it would do with more time.

The original environment treats absent second edges on non-root nodes
as dead ends. A new optional fork declaration makes either missing edge
at the designated fork observable as MISSING_EDGE. The declaration is
identical across twins, including complete cases. The default remains
unchanged. All packed inputs and choices matched through the first
attempt on the removed edge. No evaluator selected an action for the cell.

## Controls and decision

Require at least 90% all-eight groups and 90% paired successes per branch
in each fit and delay. The script must solve every case, the blind script
must solve every complete case and no missing case, and twin prefixes
must agree. All controls passed. Replacing only the observed MISSING_EDGE
with MOVED eliminated all successful abstentions. The unchanged cursor
still provides a clue. This intervention does not hide every sign of a gap.

Use unedited checkpoints, seed 3301, 64 quartets per delay and presentation
seed 3302. See [full metrics](preview-gaps.json). Next test whether the
controller can learn to condition recovery on available operations while
preserving successful choices in the other tasks.

```bash
JAX_PLATFORMS=cpu taskset -c 6,7 .venv/bin/python -m experiments.preview_gaps --data-dir .data/j280/first --output-dir .data/j285/first
```

The first run logged only aggregates for the substitution control.
A repeat with separate control logging reproduced the report and every
primary trace byte for byte after decompression. All 1,536 matched
substitution traces have identical input hashes and actions up to the
missing outcome and a changed final input hash.

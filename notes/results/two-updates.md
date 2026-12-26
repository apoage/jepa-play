# J324–326 · Does the controller reuse a plan revision?

**Both gates failed. The cause remains unresolved.** Fit 2503 passed
121 of 128 fresh single groups at the fork. Just inserting two neutral
observations reduced that to one. No fit passed even one complete double
group. Within each fit, zero groups passed both single and length controls.
The predeclared diagnostic therefore has no eligible cases. We cannot
attribute the failure specifically to combining evidence.

## Fresh worlds

Each cell shows complete groups out of 128, first for the fork alone and
then for the entire action sequence through the fork.

| Fit | Single | Length | Double |
| --- | ---: | ---: | ---: |
| 2501 | 0 / 0 | 0 / 0 | 0 / 0 |
| 2502 | 2 / 2 | 0 / 0 | 0 / 0 |
| 2503 | 121 / 114 | 1 / 1 | 0 / 0 |

Individual fork choices can look substantially better. Each cell below
counts successes, with fork alone first and exact sequence second.
The last two columns count READ choices on double streams.

| Fit | Single of 512 | Length of 512 | Double of 1,024 | First READ of 1,024 | Second READ of 1,024 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2501 | 257 / 255 | 256 / 253 | 512 / 97 | 1,016 | 198 |
| 2502 | 275 / 275 | 260 / 260 | 532 / 423 | 1,024 | 842 |
| 2503 | 505 / 487 | 357 / 349 | 754 / 575 | 988 | 626 |

Fit 2502 requested the second read most often and still got only 532 of
1,024 fork decisions right. Requesting an update and using it are separate
skills. An observation-based bit script solves the development cases.
The [standalone checker](../../experiments/update_replay.py) also verifies
the rule on four factor groups. Ignoring either reply fails all four
double groups.

## Reused training identities

Group counts were identical for fork and exact sequence on this split.
Individual successes again give fork then exact, with the same denominators.

| Fit | Groups single, length, double | Single | Length | Double | Double READs first, second |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2501 | 0, 0, 0 | 256 / 256 | 257 / 257 | 512 / 152 | 1,024, 304 |
| 2502 | 0, 0, 0 | 293 / 293 | 244 / 244 | 512 / 438 | 1,024, 906 |
| 2503 | 122, 8, 0 | 506 / 506 | 374 / 374 | 765 / 649 | 1,024, 662 |

Before another composition claim, require a stable single revision across
matched delays. Test the same operation with decisions that control which
evidence arrives. Keep the bit script as the simpler baseline.

## What the experiment supplies

The [one-update task](revision-choice.md) teaches a controller to retain a
preview choice or reverse it after a lookup. A correct answer can come from
a policy specialized to one reply. To test reuse, we freeze all three
J314 fits and [construct three observation streams](../../experiments/two_updates.py).

| Condition | After the first reply | Complete group |
| --- | --- | --- |
| Single | One neutral observation, then fork | Both preview orders × keep or reverse |
| Length | Three neutral observations, then fork | Same four cases |
| Double | Another query and reply, one neutral observation, then fork | Both orders × both first replies × both second replies |

The last two streams have equal length. The second query and reply come
from a matched single stream with the same visible query key. The harness
supplies them even when the policy would skip the read. Two different replies
at one key would require a change of source or contents in a live store.
This is a test of reactions to supplied observations. It cannot establish
that the model sought a second source or reconciled conflicting facts.
Both updates are stipulated to be valid. Applying two reversals should
restore the original choice.

The [audit](../../experiments/update_audit.py) scores the unmasked seven-way
choice at the fork separately from matching every required action from
reset through the fork. The latter includes each requested read. Neither
score includes the final answer or refusal. The eight-case double group
is stricter than a four-case control. Individual decisions and the subset
passing both controls help interpret group scores.

## Frozen protocol

J314 FP32 checkpoints 2501–2503, 15,727 entries each, no updates. Seeds
313000–313031 reuse training identities. Double sequences are new even
for those identities. The primary split uses fresh seeds 324000–324031.
Each split has 128 groups per condition and fit, from 32 seeds × two
pre-query delays × two goals. The same identities recur across conditions
and fits. Each gate requires all fits to pass at least 116/128 fresh groups
in each condition. The diagnostic flags a composition gap for a fit if
at least 32 fresh groups pass both fork controls and fewer than half of
those pass all eight double choices. Smaller subsets are inconclusive.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.update_audit --data-dir .data/j314/first --output .data/j325/first
python3 experiments/update_replay.py .data/j325/first/traces.jsonl
```

The local leased RTX 3090 ran inference. Parameter fingerprints stayed
unchanged. A CPU replay on RO02 agreed on all 12,288 recorded action
sequences' scores, counts, gates and subset diagnostics. Replay reconstructs
the required actions from the factors and checks each trace. It does not
rerun neural inference.

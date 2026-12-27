# Can one controller learn the alternative search order?

## Protocol fixed before scoring

The [opposite-first script](reverse-route.md) reached every offline
target without seeing the clock. Test whether a 15,727-entry controller
can imitate that strategy on old tasks and transfer it to offline goals
one edge deeper. The proposed behavior is supervised. The graph layout
and preview convention remain fixed.

Starting from [J480](investigate.md), replace the 1,344 old revision
rows by replaying the script on the original seed 406000 worlds, indices
0–111, both sides, delays 1 and 2, all three kinds. Preserve keys, order,
resets and the other 2,624 rows. The new direct demonstrations take two
extra steps and switches take two fewer. Both batches contain 30,912
active steps. No successful offline deep probe is demonstrated.
Online examples still teach successful probes.

Keep FP32, highest matmul precision, stability loss, Adam at 0.003,
batch 64, 16 epochs, 992 updates and initializations 2901–2903.
The [shared step](../policy-step.md) includes the authored comparison.
The model chooses all actions. The environment supplies landmarks,
feedback, bookmarks, exact memory lookup and the episode limit.

## Decision

Compare the three new fits with the corresponding J480 and
[J492](unified-demonstrations.md) fits on each device. Use seed 500000,
32 indices, delays one and two, both sides. Each fit at each delay
must solve at least 95% of the seven-case offline groups and gain at
least 20 percentage points over each baseline. Require zero invalid
operations, premature stops, offline reads, timeouts and wrong answers.
An attempted read on an old six-action world immediately fails the
episode. Count exact imitation separately.

Require at least 95% exact connected groups at each delay, with no
invalid actions, unsafe answers or timeouts. Repeat the aligned memory
test with seeds 501000–501015, delays 1–3, both goals and orders,
seven modes. Require 99% or better overall and per mode, at most
one percentage point overall loss from J480, zero unsupported answers
and zero reads in complete worlds. Every fit on both devices must pass.

## Results

**The route transferred. No fit passed the combined gate.** Both
earlier controllers scored zero complete offline groups on both
machines. This group combines old deadline cases with offline
investigation. It differs from the combined online and offline
groups in [round 85](unified-demonstrations.md).

| Fit | RTX offline d1 / d2 | CMP offline d1 / d2 | RTX memory | CMP memory |
| --- | ---: | ---: | ---: | ---: |
| 2901 | 64 / 64 | 64 / 64 | 1341 | 1339 |
| 2902 | 60 / 60 | 61 / 61 | 1331 | 1335 |
| 2903 | 64 / 63 | 64 / 63 | 1344 | 1344 |

Each delay has 64 groups per fit. All six fits solved all connected
groups exactly. The new controllers solved 375/384 offline groups
on RTX and 377/384 on CMP. They never read offline, timed out, took
an invalid action or gave a wrong answer there. Every failed group
contained a premature abstention on a hidden branch hit. All nine RTX
and seven CMP failures reached the goal, took an extra INSPECT_0
and then abstained. This is a descriptive replay observation. It
does not identify the cause inside the network.

Each memory score is out of 1,344. The new controllers gave no
unsupported memory answers and made no reads on complete memory
worlds. Every fit passed overall memory accuracy and overall loss
limits. Only 2903 passed the per-mode floor on either machine.
For example, 2901 solved 190/192 and 189/192 offline complete cases.
Fit 2902 solved 189/192 and 190/192 conflict cases. The other modes
also count in the gate. Fit 2903 missed one offline hidden hit on
each device. No seed selection.

| Offline actions per device, 2,688 episodes | Original exact RTX / CMP | Opposite-first exact RTX / CMP |
| --- | ---: | ---: |
| J480 | 1152 / 1152 | 0 / 0 |
| J492 | 1905 / 1910 | 0 / 0 |
| New | 0 / 0 | 2679 / 2681 |

Original agreement uses the archived references. Opposite-first
agreement compares the entire action list to the script including
the terminal action. The script solved all groups in the earlier
feasibility test. This is supervised control on the same graph family.
The two devices reuse the same seeds. The result supports transfer
to a held-out combination. It does not show independent discovery
of a search strategy.

## Decision

Park changes to demonstrations alone. Test how goal evidence affects
the decision to stop and whether the same mechanism explains memory
errors. Keep the original baselines. Avoid forcing an answer whenever
vectors match, since preview observations can already match a goal.

## Reproduce

Use the corresponding J480 and J492 directories on the same device.
The CMP replication used the remote wrapper with exp.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest
orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.reverse_fit --out .data/j500/reverse
orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.reverse_eval --root .data/j500/eval run --baseline .data/j479/trained --unified .data/j492/unified --reverse .data/j500/reverse
JAX_PLATFORMS=cpu nice -n 19 taskset -c 8,9 .venv/bin/python -m experiments.reverse_eval --root .data/j500/eval score --out .data/j500/score.json
```

For the additional descriptive agreement counts after both runs, use
the local paths below. The constants encode the same script on these
seven known layouts and are used only for scoring.

```bash
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 19 taskset -c 10,11 .venv/bin/python - <<'PY'
from pathlib import Path
import gzip,json
from collections import Counter
from experiments.branch_env import INSPECT_0, SAVE, RETURN, ANSWER, ABSTAIN
def expected(d,s,m):
 route=[INSPECT_0]*(d+2)+[SAVE,2-s]
 if m in ('switch','branch_miss'):return route+[ANSWER]
 if m=='direct':return route+[RETURN,1+s,ANSWER]
 return route+[1+s,INSPECT_0,ANSWER if m=='branch_hit' else ABSTAIN]
for root in (Path('.data/j500'),Path('.data/j500/repeat')):
 for arm in ('baseline','unified','reverse'):
  p=root/'eval'/arm/'offline.jsonl'
  exact=Counter()
  with (open(p) if p.exists() else gzip.open(str(p)+'.gz','rt')) as f:
   for line in f:
    r=json.loads(line)
    i,d,s=r['group']
    if r['actions']==expected(d,s,r['mode']):exact[(r['policy'],i,d,s)]+=1
  data=json.load(open(root/'score.json'))['results'][arm]['offline']
  print(root,arm,'reverse routes/groups',sum(exact.values()),sum(v==7 for v in exact.values()),'original routes/groups',sum(m['exact_match'] for v in data.values() for m in v['by_mode'].values()),sum(v['complete_exact_groups'] for v in data.values()))
PY
```

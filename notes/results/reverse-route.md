# A change in search order solves both hidden deadlines

**One scripted policy solved all 896 episodes with zero exact reference
routes.** The [identical histories](prefix-collision.md) prevent perfect
imitation. A different first choice avoids the collision. This finding
changes what we should teach and how we should evaluate it.

The controller remembers which of two previews matched the goal. At
the fork landmark it saves its position and tries the other side first.
If that side reaches the goal it answers immediately. A missing edge
leaves the cursor at the fork. A move to a wrong leaf requires returning.
In either case it then tries the preview side. If the leaf fails to
match, it inspects edge zero once before answering or abstaining.

## Frozen comparison

Use seed 498000, 32 indices, delays one and two and both sides. Each
of 128 groups contains three old revision cases with d+7 operations
and four [disconnected cases](disconnect.md) with d+13. Retain the two
observationally identical offline bridge cases as separate executions.
Require all seven terminal successes in every group and zero invalid
operations, wrong answers, timeouts, reads or premature stops.

Give each script only the standard 78-value feedback observation and
its own history. No deadline, task label, graph or world key is visible.
The evaluator checks actual goals, the original missing edge for an old
gap, and observed absences on both the opposite fork edge and the
preview leaf's edge zero before accepting offline bridge abstention.
This last requirement rejects immediate guesses. The old simulator
accepts only six operations. All three scripts avoid READ. An injected
READ there raises an error and requires separate handling for learned
policies.

| Script | Complete groups | Valid terminals | Exact routes | Steps |
| --- | ---: | ---: | ---: | ---: |
| Opposite first | 128 | 896 | 0 | 7104 |
| Preview first, return on mismatch | 0 | 512 | 384 | 7360 |
| Preview first, probe on mismatch | 0 | 640 | 640 | 7616 |

Immediate return stopped prematurely on 128 hidden hits and 256 bridge
episodes. Probing first timed out on 128 old switches and 128 gaps.
Reversing the order spends two more steps on direct cases but saves
two on old switches. All scripts scored zero exact groups.

## Decision and limits

Keep the clock hidden. Test whether the same controller can learn this
route and preserve connected investigation and memory safety. Score
terminal outcomes separately from imitation. The script exploits the
known fork layout, the preview convention and the cursor remaining
at the fork on a missing edge. Python supplies the strategy. This is
a feasibility result for these generators. No neural controller was
trained or evaluated.

```bash
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 19 taskset -c 10,11 .venv/bin/python - <<'PY'
import json
from pathlib import Path
from experiments import terminal_audit as t
out=Path('.data/j498/result.json')
out.parent.mkdir(exist_ok=True)
with out.open('x') as f:
 r=t.run(seed=498000,n=32)
 json.dump(r,f,allow_nan=False)
for name,v in r['by_variant'].items():
 print(name,v['complete_terminal_groups'],v['total_raw_steps'],v['total_premature'],v['total_timeouts'])
 for m,x in v['by_mode'].items():print(m,x['terminal_ok'],x['exact_match'],x['raw_steps'])
PY
```

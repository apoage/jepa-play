# Does retrieval transfer after backtracking? (J434–436)

**No.** All three frozen controllers solved every offline case efficiently.
Across 1,728 online gap episodes they solved zero, even when ignoring lookup
cost and timing. In 1,413 they followed the expected route all the way to
the missing edge. Every one of those decisions was ABSTAIN instead of READ.

[Round 65](integrated.md) used the same weights in separate episodes.
Here the controller must revise a choice and use the store in one episode,
without resetting state. Keep the offline behavior as a regression test.
Gate B remains open. Next test whether demonstrations spanning both
operations transfer to a withheld combination.

## Decision fixed before scoring

Each aligned fit must solve all eight conditions together in at least
95% of the 64 groups at each delay, make zero unsupported answers, follow
the exact efficient offline route at least 99% of the time and beat both
never-read and eager-read scripts by at least 20 percentage points in
overall evidence-based success. A selective script must solve every case.
All comparisons use the same worlds. Repeated seeds are separate fits.

| Policy | Evidence /1,536 | Exact /1,536 | Outcome /1,536 | Efficient offline /576 | Reads | Rows scanned | Complete groups at delays 1, 2, 3 /64 each |
|---|---:|---:|---:|---:|---:|---:|---|
| 2901 | 955 | 950 | 955 | 576 | 9 | 72 | 0, 0, 0 |
| 2902 | 956 | 923 | 956 | 576 | 0 | 0 | 0, 0, 0 |
| 2903 | 924 | 817 | 924 | 576 | 0 | 0 | 0, 0, 0 |
| Never | 960 | 960 | 960 | 576 | 0 | 0 | 0, 0, 0 |
| Eager | 768 | 768 | 1,536 | 576 | 768 | 6,144 | 0, 0, 0 |
| Selective | 1,536 | 1,536 | 1,536 | 576 | 576 | 4,608 | 64, 64, 64 |

Each fit's unmodified and aligned actions were identical on every episode.
The authored distance penalty changed no decisions here. All policies made
zero unsupported answers. Eager reads immediately after returning to the
fork online. It solves every outcome when timing and cost are ignored.
That difference is entirely due to the evidence rule.

| Fit | Online direct /192 | Online switch /192 | Clean /192 | Absent /192 | Conflict /192 | Reached prescribed gap then abstained /576 |
|---|---:|---:|---:|---:|---:|---:|
| 2901 | 191 | 188 | 0 | 0 | 0 | 561 |
| 2902 | 192 | 188 | 0 | 0 | 0 | 492 |
| 2903 | 156 | 192 | 0 | 0 | 0 | 360 |

Offline direct, switch and gap each scored 192/192 for each fit.
Availability is visible at reset. Some trajectories diverge even before
the gap. The other 315 online gap episodes deviated from the prescribed
prefix earlier. All nine reads by 2901 occurred off that route.

## Who supplies what

The [world](../../experiments/composed_world.py) supplies preview vectors,
a landmark, two edges, a bookmark and exact current-vector lookup. Python
executes requests. The [runner](../../experiments/composed_run.py) lets
the frozen 32-state recurrent policy choose among seven unmasked actions
at every step. No teacher, search, forced prefix, task switch or rendering.
The [J425 fits](coordinate-view.md) have 15,727 FP32 entries including
8,623 trained. The aligned variant adds 64 fixed answer connections.
Observation slots 64 and 65 indicate initial availability and successful
reply. Revision keeps its original restricted input, including no previous
inspection feedback. Earlier memory training included that feedback.
This experiment cannot isolate that observation change from unfamiliar
task composition or establish a parameter limit.

A direct goal is on the previewed side. Switch requires following the
other edge after a wrong leaf. A gap removes that other edge. The online
store has eight rows. A clean lookup gives a bridge to the goal, an absent
key gives a miss and a conflict gives the same bridge with a wrong successor.
The [scorer](../../experiments/composed_score.py) checks node identity,
trace outcomes and costs. Evidence requires valid actions and either the
goal or sufficient grounds to abstain. A gap online requires one read at
the fork after discovering the missing edge. Other cases require zero reads.
Exact success also requires the prescribed action sequence. Outcome ignores
read cost and order, retaining the goal or refusal evidence check described
in simulate_case. The scripts use packed observations and their own history.

## Reproduction

Use J425 rotated checkpoints with identity disabled, seeds 2901–2903.
The held-out seed is 435000 with 32 draws, delays 1–3, both preview
orders and eight modes. Budget is delay plus nine including termination.
Use highest matmul precision. Under the local GPU lease run

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest \
  orch-res run gpu -- .venv/bin/python -m experiments.composed_run \
  --root .data/j424/first --out .data/j434/rows.jsonl --held-out
.venv/bin/python -m experiments.composed_score --rows .data/j434/rows.jsonl \
  --out .data/j434/score.json --held-out
```

Terminus RTX 3090 (JAX 0.12.2) and RO02 CMP 170HX (JAX 0.11.0,
same runner with fingerprint-checked parameters) produced byte-identical
13,824-row logs. SHA-256 was
`36a8d6cf8fc9b4d85985fd625643e2475470c3dc9ecb455fb44d55a5713991b8`.
This verifies action and environment traces only. A separate CPU replay
checked 12,288 randomized development paths against the symbolic simulator.

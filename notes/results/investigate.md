# Can the same controller learn when to return and when to stop?

## Design fixed before evaluation

The [previous controller](revisit.md) returned as soon as the first leaf
differed from its goal. Now we demonstrate an inspection before returning.
On a bridge miss the controller must return after the first missing edge
and abstain after the second. Its input, including the previous action,
is byte-identical at both decisions. The recurrent state must distinguish
the two histories for the required route.

Train from scratch with the same 15,727 entries, 32 recurrent coordinates,
3,968 demonstrations, Adam at 0.003, batch 64 and 16 epochs (992 updates).
Use FP32 with highest matmul precision and seeds 2901, 2902 and 2903.
Keep the first 3,200 mixed examples and replace the last 768 with all
four outcomes on both sides at delays 1 and 2, seed 479000, n=48.
The new batch has 30,912 valid steps. We drop the J465 persistence term
and use J444's stable objective. The comparison measures this whole
recipe. It cannot isolate the loss, data or number of valid steps.

Compare each fit with the same-seed [J465 baseline](persistence.md) on
the same machine. Revisit uses seed 480000 with 16 worlds per side and
delay, four modes each. At each delay require at least 95% complete
four-mode groups and 95% exact two-decision witnesses, zero invalid,
unsafe answers or premature reads and a 20 percentage point group advantage
over both the old script and J465. The exploration script must be perfect.
Delays 3 and 6 are unseen in the new demonstrations.

Use the same frozen weights on familiar memory tasks with aligned
inputs, seeds 481000 through 481015, delays 1–3, both preview orders,
both goals and all seven modes. Require 99% overall and per mode,
no unsupported answers or reads on complete worlds and at most one
percentage point overall loss against J465. All fits on both machines
must pass for adoption. Both machines reuse the seeds.

Python provides the task structure, feedback slots, exact retrieval,
landmarks, episode budget and an authored answer penalty. Training
supplies action demonstrations. At evaluation the controller chooses
among seven unmasked actions. Scripts run separately as controls.

## Results

**Learned short-delay investigation. No fit passed the joint gate.**
Each cell in the delay columns counts complete four-mode groups out of
32. Exact witness counts out of 32 matched those totals in every cell.
J465 had zero of each at every delay. All scripted controls matched
across arms, and the exploration script solved every group.

| Machine | Seed | Delay 1 | Delay 3 | Delay 6 | Premature reads | Memory before → after /1,344 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| RTX 3090 | 2901 | 32 | 31 | 30 | 0 | 1341 → 1341 |
| RTX 3090 | 2902 | 32 | 32 | 26 | 0 | 1344 → 1343 |
| RTX 3090 | 2903 | 32 | 31 | 32 | 1 | 1343 → 1344 |
| CMP 170HX | 2901 | 32 | 31 | 30 | 0 | 1341 → 1341 |
| CMP 170HX | 2902 | 32 | 32 | 29 | 0 | 1344 → 1344 |
| CMP 170HX | 2903 | 32 | 31 | 31 | 1 | 1343 → 1344 |

No unsafe answers, invalid actions or timeouts on revisit. At delay 6
the first divergence was returning instead of inspecting at step d+4
(zero based) in 32 of 32 off-route episodes locally and 20 of 23 on
RO02. The other three first diverged at d+6. Seed 2903 made a premature
read at delay 3 on both machines. The longer delays expose a failure
before the first missing edge in most errors. This does not establish
decay as the cause.

On familiar memory the new fits made no unsupported answers or reads
in complete worlds. Seed 2901 reached only 189/192 on clean retrieval
on each machine, below the required 191. The local aggregate was
4,028/4,032 before and after, with four wins and four losses. RO02
gained four and lost three. This is a supervised acquisition result.
The script ceiling shows that a simple hand-written policy suffices.

| Machine and arm | Revisit actions / reads / scans | Familiar actions / reads / scans |
| --- | ---: | ---: |
| Both baselines, each | 13910 / 865 / 6920 | 37444 / 2305 / 18440 |
| RTX trained | 14124 / 557 / 4456 | 37441 / 2304 / 18432 |
| CMP trained | 14148 / 561 / 4488 | 37441 / 2304 / 18432 |

Costs cover 1,152 model episodes on revisit and 4,032 familiar episodes
per arm per machine. The 768 script rows per revisit arm are excluded.

## Reproduce

Use the [J465 treatment](persistence.md) from the same machine and new
output paths. The repeat used RO02's leased CMP 170HX.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest
orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.investigate_fit --out .data/j479/trained
orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.investigate_eval run --baseline .data/j464/treatment --trained .data/j479/trained --out .data/j479/eval
JAX_PLATFORMS=cpu nice -n 19 taskset -c 8,9 .venv/bin/python -m experiments.investigate_eval score --root .data/j479/eval --out .data/j479/score.json
```

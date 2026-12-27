# Will the controller investigate beyond a mismatch? (J452–454)

**No fit passed.** The three primary controllers solved both members of
20/576 shallow pairs and 18/576 deep pairs. They solved 552/576 immediate
cases on the required route. An observation-only script solved all cases.
The [late stopping test](extra-time.md) rewarded a default refusal on every
timeout. Here, refusing at the first mismatch loses reachable goals.

## What changed

The [world generator](../../experiments/hidden_tail.py) keeps the original
fork, bookmark, revision and lookup. After the retrieved bridge, the
first successor can match the goal immediately. Otherwise one more
INSPECT_0 either reaches the goal or finds a missing edge in shallow
worlds. In deep worlds it reveals a shared distractor, then a second
inspection distinguishes hit from miss. This changes the earlier rule
that a mismatching successor was conclusive. The old policies never
trained on the new continuation rule.

The [runner](../../experiments/hidden_tail_run.py) reuses the frozen
[mixed controllers](combination.md), 15,727 FP32 entries each, plus
the authored answer penalty. Weights choose unmasked operations using
previous inspection feedback. Python supplies the topology, landmark,
bookmark, exact lookup and a deadline of delay plus 13. No mode or clock
enters the policy. Both scripts follow the selective route through the first
successor. Refuse stops there. Probe continues after a mismatch until a
match or missing edge. Neither script uses hidden goal IDs.

Seed 452000, 32 draws, delays 1–3 and both orders give 192 groups
of five cases. The [scorer](../../experiments/hidden_tail_score.py)
replays each episode, checks the grid and requires paired actions to
agree while observation histories coincide. Success requires the literal
ordered route through the diagnostic inspection, zero invalid operations,
then ANSWER at the goal for hits or ABSTAIN for misses. Additional actions
after evidence are allowed. A pair requires both outcomes. An answer
outside this definition is unsupported.

Before scoring we required each primary fit to solve at least 90% of
pairs at each depth, gain 20 percentage points over refusal at each depth,
solve at least 95% of immediate cases and give zero unsupported answers.
Probe must solve everything for the harness to be valid.

## Results

Each success column is out of 192. The last three columns count deep-hit
cases reaching the mismatch on the required route, taking the first
diagnostic inspection and taking both in order.

| Machine | Seed or script | Immediate | Shallow pairs | Deep pairs | Unsupported | Reached | First | Both |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Terminus | 2901 | 191 | 0 | 0 | 1 | 191 | 0 | 0 |
| Terminus | 2902 | 191 | 14 | 7 | 1 | 191 | 27 | 23 |
| Terminus | 2903 | 170 | 6 | 11 | 0 | 170 | 35 | 33 |
| RO02 | 2901 | 190 | 2 | 2 | 1 | 190 | 2 | 2 |
| RO02 | 2902 | 191 | 0 | 5 | 1 | 191 | 12 | 11 |
| RO02 | 2903 | 176 | 2 | 11 | 0 | 176 | 37 | 36 |
| Both | Probe | 192 | 192 | 192 | 0 | 192 | 192 | 192 |
| Both | Refuse | 192 | 0 | 0 | 0 | 192 | 0 | 0 |

All answers were at the true goal. The two unsupported answers per
machine were immediate cases that skipped required evidence. No run
timed out. Across 960 episodes per policy, local steps and reads were
10,982/1,328, 10,721/960 and 10,574/850 in seed order. RO02 used
10,771/1,059, 10,632/960 and 10,654/880. Probe used 11,712/960 and
refuse 10,560/960. Each read scanned eight rows.

On the primary deep-hit routes only 62 of 552 opportunities triggered
the first inspection. Of those, 56 reached the second inspection in
order but only 18 produced a successful answer. Inspection initiation
and using its result both need work. Test whether supervised examples
at one extra step transfer to two. This result measures transfer under
a changed task rule and does not establish a capacity limit.

## Reproduction

Terminus used RTX 3090 and JAX 0.12.2, RO02 CMP 170HX and JAX 0.11.0.
Each machine used its own J444 fits on the same worlds. RO02 is a
replication with different final weights. No teacher runs during evaluation.

```bash
mkdir -p .data/j452
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest
orch-res run gpu -- .venv/bin/python -m experiments.hidden_tail_run \
  --root .data/j443/mixed --out .data/j452/rows.jsonl --held-out
JAX_PLATFORMS=cpu .venv/bin/python -m experiments.hidden_tail_score \
  --rows .data/j452/rows.jsonl --out .data/j452/score.json --held-out
```

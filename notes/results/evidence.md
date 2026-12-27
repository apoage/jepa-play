# Does stopping transfer to two missing routes? (J400–402)

## Matched intervention

[Round 55](absence.md) exposed a shortcut. A first miss was enough to stop
even when the other branch led to the goal. Here both arms get examples
where a first miss requires continuing. Can the policy combine this with
what it already sees after a wrong landing followed by a miss?

Each training group contains a direct answer, a switch after a wrong landing,
a wrong landing followed by a missing route, and a fourth demonstration.
In **compose** the fourth always visits a missing route then the goal.
In **covered**, 192 of those 384 demonstrations instead end in a second
miss and abstention, balanced across sides and delays by even parity of
world index, side and delay. Only the last observation and action change
within those pairs. This substitutes examples at fixed budget. It also
reduces the number of first-miss recoveries demonstrated to covered.

Both use the [stability objective](chain-stability.md), including the arm
called plain in archived evaluator files (plain maps to compose, stable
maps to covered). Each fit has 15,727 parameters, 7,104 frozen and 8,623
trainable. Training uses 96 worlds at seed 400000, delays 1 and 2, both
sides, 1,536 demonstrations per arm. Fits use seeds 2901–2903, Adam
0.003, batch 64, 16 epochs, FP32 highest precision and final weights only.
The simulator supplies two branches, a bookmark and a fixed landmark.
Expert actions and a neutral-step mask supervise training. At test time
the cell chooses among seven unmasked actions. No teacher or store runs.

## Decision fixed before training

Each fit must pass both tests at each delay 1, 2 and 3 on 32 fresh worlds
(seed 402000). Six cases must all pass to complete a group. Require at least
29 complete groups per delay and zero invalid actions, reads or rejected
answers overall. The [revision test](revise.md) requires at least a ten
percentage point efficiency advantage over fixed-left and 90% switch/gap
witnesses. The [absence test](absence.md) requires at least a twenty point
success advantage over stopping at first miss, 90% two-miss witnesses and
zero premature abstentions. Require perfect script and replay, fixed-left
at 5/6 revision efficiency and 100% absence success. Each test has 576
cases per fit. The 192 shared switches must match action for action and
outcome for outcome. Never add the two totals.

## Both arms failed

Explicit coverage made immediate stopping much more consistent. No fit
passed either full gate. Each row gives efficient revision successes and
absence successes out of 576 separately. Recovery means first-route-missing
worlds solved, regardless of which route was tried first. Two misses counts
eventual successful abstentions. Immediate requires trying distinct sides
then stopping on the repeated identical observation, with no extra action.
Each of these last three columns is out of 192.

| Arm | Seed | Revision | Absence | Recovery | Two misses | Immediate |
|---|---:|---:|---:|---:|---:|---:|
| Compose | 2901 | 559 | 568 | 190 | 188 | 167 |
| Compose | 2902 | 565 | 566 | 189 | 189 | 118 |
| Compose | 2903 | 567 | 505 | 191 | 124 | 109 |
| Covered | 2901 | 557 | 568 | 190 | 189 | 189 |
| Covered | 2902 | 563 | 566 | 189 | 189 | 189 |
| Covered | 2903 | 573 | 573 | 191 | 191 | 191 |

| Arm and seed | Revision groups by delay | Absence groups by delay | Immediate by delay (/64) | Invalid episodes (revision / absence) | Premature stops (absence) |
|---|---|---|---|---|---:|
| Compose 2901 | 31/32/26 | 31/32/29 | 57/56/54 | 2 / 1 | 7 |
| Compose 2902 | 32/32/29 | 32/32/29 | 34/40/44 | 4 / 2 | 7 |
| Compose 2903 | 32/31/30 | 3/7/17 | 32/34/43 | 2 / 1 | 4 |
| Covered 2901 | 32/31/24 | 32/31/29 | 64/63/62 | 2 / 1 | 7 |
| Covered 2902 | 32/32/28 | 32/32/28 | 64/64/61 | 4 / 2 | 4 |
| Covered 2903 | 32/32/31 | 32/32/31 | 64/64/63 | 2 / 1 | 3 |

Covered 2902 also submitted two rejected revision answers and one rejected
absence answer. No fit called
READ. Compose 2902 illustrates how eventual success hides a weak stopping
rule. On 71 two-miss cases it tried left, right, right, then stopped.
Compose 2903 often returned to its bookmark after two misses and ran out
of steps. The behavior alone cannot tell us whether the policy represents
which routes it tried.

The expert achieved 576 on each test. Fixed-left achieved 480 efficient
revision cases and 576 absence successes. The first-miss shortcut scored
192 on absence. Reset after return reduced revision efficiency to 227,
241, 284 for compose and 365, 341, 383 for covered in seed order.
Independent CPU replay on RO02 checked 8,064 revision and 5,184 absence
traces, including all 1,152 shared fit/switch comparisons.

Next test an explicit representation of attempted actions. The high scores
here give no evidence of robust exhaustion control or independent discovery
of a search strategy.

## Reproduction

Use new directories on the same GPU backend for both stages. Initial
fingerprints are checked on load.

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest
orch-res run gpu -- .venv/bin/python -m experiments.evidence_fit --out .data/j400/first
orch-res run gpu -- .venv/bin/python -m experiments.evidence_eval --root .data/j400/first --out .data/j400/eval --held-out
```

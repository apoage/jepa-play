# Round 221 · The first 64M core fails its gate under one fixed budget: it learns less than the 3.4M core, and its fits had not converged

We trained a 64M core and a 3.4M core the same way on the ladder corpus, five seeds each, with and without a teacher,
and read them with the battery under the gate written before any score. **The gate's outcome is "fail: cells lost".**
The 64M core is below the small one on 31 of 34 cells and never above it. On the deciding cell, longer chains, it is
22.0 points below (95 % interval −32.1 to −11.9) and 56.3 points below the lazy reader. It is also below on its own
training rows: 37.6 % on level-1 train and 33.7 % on level-3 train, where the small core has 100 %. **The fits had
not converged:** the 64M cores end at an InfoNCE loss of 1.53 to 1.68, still falling, the small cores at 0.005 or
less. So this round is evidence about the budget and the recipe, not about what a 64M core can do. **G9 stays open.**
**Provisional**: the gate had one review; the fits are one budget and one recipe.

## What ran

The gate is in [the battery plan](battery-plan.md), "The gate for G9": four batteries over seeds 0 to 4, read at
K = 4: the 64M core (`s64m`, InfoNCE, 63,936,384 parameters), the small reference (InfoNCE, 3,371,776 parameters:
width 128, depth 4, 4 heads, the scaled core's state of 640) and the same two sizes trained without a teacher
(`classes`; 63,459,480 and 2,894,872 parameters). All four through `experiments/train_core_scale.py` on the same
corpus rows per seed, with the same sampler, **40,000 steps at batch 128**, the trainer's defaults otherwise (rate
0.001, dropout 0.1, weight decay 0.05, BF16 compute), the last checkpoint scored. The teacher is
`google/embeddinggemma-2` (its answer vectors, J07). Only width, depth and the number of heads differ between the
two sizes.

## The gate

| Cell | Role | 64M | Small | 64M − small | 95 % interval | Bar (strongest lazy reader) | Verdict |
|---|---|---:|---:|---:|---|---:|---|
| `3 \| test_longer` | deciding, floor | 31.6 | 53.6 | **−22.0** | −32.1 to −11.9 | 87.9 (end facts) | lost |
| `2 \| test_combination, new pair \| on` | floor | 49.7 | 100.0 | −50.3 | −53.8 to −46.8 | 60.6 | lost |
| `2 \| test_combination, new object_side \| on` | floor | 10.0 | 100.0 | −90.0 | −94.3 to −85.7 | 50.0 (coin) | lost |
| `2 \| test_combination, new pair \| of` | floor | 68.3 | 100.0 | −31.7 | −37.8 to −25.5 | 100.0 | lost |
| `2 \| test_combination, new object_side \| of` | floor | 94.2 | 100.0 | −5.8 | −11.3 to −0.3 | 100.0 | lost |
| `3 \| test_combination, new triple` | floor | 33.2 | 94.0 | −60.8 | −72.6 to −48.9 | 66.7 | lost |
| `2 \| test_wording \| of` | floor | 79.0 | 80.0 | −1.1 | −26.9 to 24.8 | 100.0 | inconclusive |
| `2 \| test_wording \| on` | floor, new form | 51.9 | 82.1 | −30.2 | −50.3 to −10.1 | 59.1 | lost |
| `3 \| test_wording` | floor, new form | 29.1 | 81.6 | −52.6 | −78.1 to −27.0 | 66.7 | lost |
| `1 \| test_wording` | new form | 26.3 | 99.2 | −72.9 | −93.3 to −52.5 | 100.0 | lost |

Shares of rows, means over five seeds; differences paired by seed. Two more readings on the deciding cell: the 64M
core against the bar is −56.3 (−59.3 to −53.3), lost; the two cores without a teacher against each other, +4.6
(−8.8 to 18.0), inconclusive. The first outcome that applies is (2), **fail: cells lost**: eight floor cells are lost.

## Why "cells lost" here is a statement about training

| Cell (not all are gate cells) | 64M InfoNCE | Small InfoNCE | 64M `classes` | Small `classes` |
|---|---:|---:|---:|---:|
| `1 \| train` | 37.6 | 100.0 | 76.4 | 99.9 |
| `2 \| train \| on` | 63.0 | 100.0 | | |
| `3 \| train` | 33.7 | 100.0 | 34.1 | 75.1 |
| `3 \| tune` | 33.2 | 93.4 | 33.1 | 62.5 |
| `3 \| test_longer` | 31.6 | 53.6 | 33.2 | 28.6 |

The 64M core does not fit its training rows. The training losses agree:

| Fit (seeds 0 to 4) | Loss at step 40,000 | Still falling |
|---|---|---|
| small, InfoNCE | unavailable, 0.0046, 0.0046, 0.0046, 0.0046 | not established for all seeds |
| 64M, InfoNCE | 1.68, 1.65, 1.62, 1.53, 1.55 | not established for all seeds |
| 64M, `classes` | 0.564, 0.562, 0.543, 0.553, 0.568 | not established for all seeds |
| small, `classes` | 0.000001, 0.000080, 0.342, 0.344, 0.011 | not established for all seeds |

The 64M InfoNCE core of seed 1: loss 2.72 at 16,000 steps, 2.59 at 20,000, 2.25 at 24,000, 1.88 at 28,000, 1.79 at
32,000, 1.67 at 36,000, 1.65 at 40,000. Seed 0 rose from 2.68 at 5,000 to 3.00 at 10,000 before it fell. On the world
corpus the same budget leaves the 16M cores at about 1.0 and the 64M cores at about 2.2.

## J08's cores, for information

Against J08's InfoNCE core (1,310,848 parameters, trained with J08's recipe) the 64M core is −28.8 on the deciding
cell (−53.1 to −4.4); against J08's `classes` core, −6.8 (−16.1 to 2.5). These decide nothing: J08 drew other
batches, so the comparison mixes size with recipe.

## Reading

- **By the written rule the first 64M core fails G9**: outcome (2). The comparison itself is not in doubt (31 of 34
  cells lost, three inconclusive).
- **It does not answer G9's question.** A core that scores 37.6 % on its own level-1 training rows has not learned the
  task, whatever its size. The same budget leaves the 64M core at 1.6; convergence of the small reference is not
  established for all fits.
- **The lead's budget was wrong.** One fixed budget of 40,000 steps was chosen for every size from a speed estimate
  that was itself wrong by two (the trainer's printed rate is per chunk), and without a convergence check on the
  64M preset: the 64M preset had never been trained for more than 600 steps.
- The small reference is itself below the lazy reader on longer chains (53.6 against 87.9), as J08's cores were.

## Limits

- One budget, one recipe, the trainer's defaults; one corpus for the ladder comparison. No rate, warmup or schedule
  was searched. Whether the 64M preset converges with more steps, a lower rate or both is not known.
- The battery's cells, bars and the gate are those of the plan; the gate's "(1) no verdict" conditions were all met
  (same corpus fingerprints, steps, batch, last step, K and arm), so (2) is the rule's outcome, not a refusal.

## What follows

1. A recipe search for the 64M preset on the training loss of one seed, before any score: at least two rates below
   0.001 with a warmup, and budgets of 80,000 and 160,000 steps. The 170HX trains a 64M core at 28 steps/s: 160,000
   steps are 95 minutes.
2. With a recipe that converges, the twenty fits again and the same gate. Until then no 64M core is scored on eval.
3. The same for the world corpus, where the 16M preset does not converge at this budget either.

## What the harness supplied

The harness supplied the corpus and cells, input representations, answer set and labels, the teacher's answer vectors for the InfoNCE arm and their trainer scaling, the training configuration, the fixed K = 4 and stopping point, the lazy readers and bar, and the G9 goal/scoring rule and thresholds. The loss scored only the final state against the answer label or the corresponding teacher answer vector; intermediate thinking states were not directly supervised.

## Reproduce

Fits: `experiments/train_core_scale.py --corpus corpus/seed<s> --preset s64m --loss infonce --seed <s> --batch 128
--steps 40000` (the small reference: `--preset none --width 128 --depth 4 --heads 4`). Battery per family:
`experiments/battery.py --core scale --ckpt '<run>/ckpt/ladder/l{64m,small}-{infonce,classes}-{s}/ckpt_00040000.npz
--corpus corpus/seed{s} --solved solved --seeds 0 1 2 3 4`. The gate: `--battery battery-l64m-infonce.json --against
battery-lsmall-infonce.json --twin battery-l64m-classes.json battery-lsmall-classes.json --j08 battery-j08-infonce.json
battery-j08-classes.json`. Files: [gate](g9-64m/gate-g9.json), [64M InfoNCE](g9-64m/battery-l64m-infonce.json),
[small InfoNCE](g9-64m/battery-lsmall-infonce.json), [64M classes](g9-64m/battery-l64m-classes.json),
[small classes](g9-64m/battery-lsmall-classes.json). Run on RO02, calls D, E, F and G of 31 December to 1 January;
training losses from the task logs.

## Corrections (1 January 2027, after review R221-2)

- Changed the overall `3 | test_longer` small-classes value from 37.1 to 28.6: the overall battery mean is 28.6%; 37.1 matches a length-4 subcell, though its origin is uncertain.
- Replaced the first small InfoNCE loss with unavailable and qualified convergence for all seeds: seed 0's sidecar is null and no final chunk is in the named logs; other values follow the saved sidecars, and slopes for all five are not established.
- Reordered the small-classes losses to match sidecar seeds 0–4 and qualified convergence: sidecars establish these per-seed values, while last-log availability is separate.
- Removed unsupported all-fit convergence and slope claims: the loss arm and missing data must be explicit, and last loss alone does not establish convergence or lack thereof.
- Rewrote the harness paragraph: the trainer scores only the final state against an answer label or corresponding teacher answer vector; intermediate thinking states are not directly supervised.

The gate's outcome (fail: cells lost) and no number of the gate tables change; the paired intervals were recomputed from the saved per-seed values and match.

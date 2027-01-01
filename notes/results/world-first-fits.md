# Round 222 · The world corpus's first fits: neither size converged at the fixed budget, and the world gate fails on the missing pair

We trained a 64M and a 16M core on the world corpus v2, three seeds each, with teacher answer-vector supervision and with class-label supervision, at the same
fixed budget as the ladder (40,000 steps at batch 128, the trainer's defaults), and read them under the world gate
written before any score. **The gate's outcome is "fail: cells lost": both halves of the missing pair are lost.**
The 64M core is 39.0 points below the 16M core on "cannot tell" for missing and contradictory items (60.2 against
99.2) and 8.2 points below on the answerable siblings (28.3 against 36.5). The deciding cell is inconclusive (−3.9,
−15.2 to 7.5), and both cores are far below the lazy reader there (29.3 and 33.2 against 85.2). **Neither size had
converged:** the 16M cores end at an InfoNCE loss of 0.8 to 1.0 and the 64M cores at 1.9 to 2.2. As in
[Round 221](g9-first-64m.md), this is evidence about the budget and the recipe. **Provisional**: three seeds (every
verdict with three seeds is provisional, the plan says), one budget, one recipe; the gate had one review.

## What ran

Four batteries over seeds 101 to 103, read at K = 4: the 64M core (`s64m`, InfoNCE, 63,936,384 parameters), the 16M
core (`s16m`, InfoNCE, 15,879,168), and the two sizes without teacher answer supervision (`classes`; 63,466,531 and
15,409,315). The classes arms retain the teacher's picture features as inputs; no live teacher runs during core inference.
All trained by `experiments/train_core_scale.py` on the corpus of each seed, 40,000 steps at batch 128, the defaults
otherwise, the last checkpoint scored. The battery is `experiments/world_battery.py` on the corpus's own splits and
cells; the bar per split is the strongest lazy reader by ask; the leakage check ran clean on all three corpora; the
paired rule for missing information makes an answerable sibling per item (none was missing beyond the written 25 %).
The gate is in [the world plan](world-plan.md), "Gate".

## The gate's cells (means over three seeds, %; differences 64M − 16M, paired by seed, 95 % t interval, 2 degrees of freedom)

| Cell | Role | 64M | 16M | Difference | Interval | Bar | Verdict |
|---|---|---:|---:|---:|---|---:|---|
| `eval_longer_chains \| form_held_out` | deciding | 29.3 | 33.2 | −3.9 | −15.2 to 7.5 | 85.2 | inconclusive |
| `eval_known` | floor | 37.7 | 33.6 | 4.1 | −6.8 to 15.0 | 68.8 | inconclusive |
| `eval_longer_chains \| form_train` | floor | 31.2 | 32.6 | −1.4 | −9.4 to 6.5 | 84.3 | inconclusive |
| `eval_new_object \| answer_side` | transfer | 46.6 | 48.3 | −1.7 | −13.0 to 9.5 | 28.5 | inconclusive |
| `eval_transfer` | transfer | 37.0 | 41.0 | −4.0 | −8.5 to 0.6 | 58.9 | inconclusive |
| `eval_pictures` | transfer | 58.4 | 57.2 | 1.2 | −10.9 to 13.3 | 57.4 | inconclusive |
| `eval_missing \| answerable sibling` | missing pair | 28.3 | 36.5 | **−8.2** | −15.1 to −1.2 | 0.0 | **lost** |
| `eval_missing \| cannot tell on missing` | missing pair | 60.2 | 99.2 | **−39.0** | −49.6 to −28.5 | 100.0 | **lost** |

Beside: the 64M core against the bar on the deciding cell is −55.9 (−59.4 to −52.4), lost; the two classes cores
against each other there, +0.2 (−4.5 to 5.0), inconclusive. Over all 126 cells of the battery: 39 lost, 77
inconclusive, 10 won. The two classes cores show the same missing pair (sibling 29.7 against 37.6; "cannot tell"
77.9 against 99.5).

## Why "cells lost" here is a statement about training

| Cell | 64M InfoNCE | 16M InfoNCE | 64M `classes` | 16M `classes` | Bar |
|---|---:|---:|---:|---:|---:|
| `train` | 59.5 | 84.4 | 64.8 | 87.3 | 68.2 |
| `dev` | 39.9 | 37.5 | 44.2 | 40.4 | 61.8 |
| `eval_known` | 37.7 | 33.6 | 41.6 | 35.3 | 68.8 |
| `eval_longer_chains \| form_held_out` | 29.3 | 33.2 | 34.3 | 34.1 | 85.2 |

The 64M core is 24.9 points below the 16M core on the training split (−33.2 to −16.6). Final training losses: 16M
InfoNCE 0.82, 1.00, 0.97; 16M `classes` 0.29, 0.28, 0.30; 64M InfoNCE 2.20, 2.15, 1.90; 64M `classes` 0.64, 0.72,
0.53. The world corpus is bigger and harder than the ladder's, and the budget that converges a 3.4M core on the
ladder converges neither size here.

## Reading

- **By the written rule the first world fits fail the world gate**: outcome (2). The 64M core abstains far less than
  the 16M core on items that lack a fact or contradict themselves (60.2 against 99.2 "cannot tell") and is also below
  on the answerable siblings.
- **It does not answer whether a 64M core recomputes a world better than a 16M core.** On the reported evaluation
  cells the InfoNCE cores are below the bar except on pictures and new-object side asks; the 64M core is below the
  16M core on the training split.
- The 64M InfoNCE picture mean is 58.4 against a bar of 57.4. This proximity is descriptive, not evidence of
  equivalence. Its new-object side mean is 46.6 against 28.5; this is a separate transfer cell, not a longer-chain gain.

## Limits

Three seeds: the half width of an interval is 2.48 standard deviations, so most cells read "inconclusive" and that is
not evidence of equality. One budget and recipe. The paired rule reports accuracy on answerable siblings and the
"cannot tell" rate on matched missing items separately. Presence and single-fact shortcuts remain; these rates do
not establish reliable selective reasoning.

## What follows

The same as in Round 221: a recipe that converges each size on its training loss before any score; for the world
corpus that means the 16M preset too. Until then no world fit is scored on eval.

## What the harness supplied

The corpus and its cells, the teacher's answer and picture vectors and the scaled targets, the training
configuration, the lazy readers and the bar, the sibling rule and the gate. The cores learned nothing but the targets.

## Corrections (1 January 2027, after review R222)

- Replaced “without a teacher” with “without teacher answer supervision” and clarified that classes arms use teacher picture features; the review found that the shorthand overstated independence from teacher inputs. Also corrected the three follow-on phrasings.
- Rephrased the evaluation-cell comparison and separated picture proximity from new-object side transfer; the review found the prior “as well as” implied unsupported equivalence and obscured exceptions. The verdict does not change.
- Replaced the selective-abstention claim with the separate sibling/missing rates and remaining shortcuts; the review found those marginals do not establish reliable paired selective reasoning. The verdict does not change.

## Reproduce

Fits: `experiments/train_core_scale.py --corpus <world-v2>/full-<s> --preset {s16m,s64m} --loss {infonce,classes}
--seed <s> --batch 128 --steps 40000`. Battery: `experiments/battery.py --core scale --ckpt
'<run>/ckpt/ladder/w{16m,64m}-{infonce,classes}-{s}/ckpt_00040000.npz' --corpus '<world-v2>/full-{s}'`. Gate:
`--battery battery-w64m-infonce.json --against battery-w16m-infonce.json --twin battery-w64m-classes.json
battery-w16m-classes.json`. Files: [gate](world-first-fits/gate-world.json), [64M](world-first-fits/battery-w64m-infonce.json),
[16M](world-first-fits/battery-w16m-infonce.json), [64M classes](world-first-fits/battery-w64m-classes.json),
[16M classes](world-first-fits/battery-w16m-classes.json). RO02, calls F and G, 1 January 2027.

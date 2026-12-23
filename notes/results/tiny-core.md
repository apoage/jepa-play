# J08, result: the first trained toddler

**In sentence forms it knows from training, the tiny core does what the matrix solves could not: it answers "what is on the left?" on unseen pairs almost without a mistake,
and combines two facts about unseen triples most of the time. It does not chain facts: on longer chains every arm is below a lazy reader of the end facts.**

**In new sentence forms this does not hold. One new form at level 2 is mostly answered with the wrong object, and at level 3 no arm is reliably above a reader of one fact.**

**The same network trained on plain answer numbers, without any teacher, shows no clear difference from the arms. So this shows that training helps, not that the teacher or JEPA does.**

2026-12-23. Text only. Model: `jepa_play/core.py` (1,310,848 parameters), `jepa_play/sigreg.py`. Script: `experiments/tiny_core.py`. All numbers: `tiny-core.json`.
The rules and settings were in the script before a trained core was scored on any test card.

**Kill rule: passed**, in 9 of 9 comparisons (three arms, three unseen-combination cells): above J07 and above the strongest lazy player, both intervals above zero.
Level 2 is clear for all arms. On new triples only InfoNCE is clear. MSE and MSE + SIGReg pass narrowly there: the seeds differ so much that leaving out almost any one of them loses the pass.
These cells use the sentence forms of training, so the kill rule says nothing about new forms.

## What was trained

Words -> small transformer -> state of 256 numbers -> the same predictor block K = 4 times -> head -> 768 numbers, compared with the frozen teacher's answer vector.
The core has its own small vocabulary and never sees the teacher's vector of a question. The answer is the closest of the 24 answer vectors, as in J07.

- **mse:** squared error. **sigreg:** the same plus SIGReg on the state, weight 0.02 without the batch-size factor (as in jepax; that is 0.00008 in the LeJEPA convention, batch 256).
- **infonce:** pick the right answer vector among those in the batch, temperature 0.1, repeated answers masked.
- **classes** (the control): cross-entropy on 24 answer numbers. No teacher.
- Target scale: average training answer subtracted, then one factor (71.4 at seed 0), so that the mean squared entry over the 24 answers is 1.
- 40,000 steps for everyone, five seeds, same start of the encoder and same batches for all arms of a seed.

## The main table

Percent right, mean ± standard deviation over five seeds, one question text at a time.

| Cards | J07 step / toddler | mse | sigreg | infonce | control | Strongest lazy player | Average vector | Commonest answer |
|---|---|---|---|---|---|---|---|---|
| 1, new wording | 100 / 100 | 92.2 ± 10.7 | 93.7 ± 6.3 | 98.4 ± 2.2 | 98.1 ± 2.7 | 100, word counter | 4.8 | 4.8 |
| 2, new pair, "on the left?" | 51.6 / 52.8 | 100 | 100 | 100 | 100 | 60.6, word counter | 5.4 | 5.2 |
| the same, no leaning object | 50.3 / 50.0 | 100 | 100 | 99.9 | 100 | about 50 | | |
| 2, new object and side, "on the left?" | 41.1 / 37.2 | 100 | 100 | 100 | 100 | 50, coin | 2.5 | 1.7 |
| 2, new pair, "left of the ball?" | 44.2 / 43.2 | 99.0 | 99.9 | 99.9 | 99.8 | 100, name the other one | 5.4 | 5.2 |
| 2, new object and side, "left of the ball?" | 35.5 / 29.4 | 100 | 100 | 100 | 100 | 100, name the other one | 2.5 | 1.7 |
| 2, new wording, "on the left?" | 51.0 / 52.0 | 84.1 ± 8.1 | 81.3 ± 12.0 | 86.2 ± 8.3 | 81.9 ± 8.2 | 59, word counter | 5.6 | 5.8 |
| 2, new wording, "left of the ball?" | 44.1 / 46.9 | 84.2 ± 9.3 | 80.7 ± 13.3 | 85.9 ± 8.2 | 81.6 ± 11.1 | 100 | 5.6 | 5.8 |
| 3, new triple | 32.1 / 33.4 | 86.7 ± 15.2 | 88.5 ± 13.8 | **97.3 ± 5.8** | 89.8 ± 18.0 | 66.7, one fact | 33.3 | 33.3 |
| 3, longer chains | 33.3 / 33.4 | 38.1 ± 6.8 | 35.7 ± 7.9 | 60.3 ± 18.4 | 38.4 ± 8.6 | **87.9**, end facts | 33.3 | 33.3 |
| 3, new wording | 31.6 / 28.8 | 70.4 ± 18.7 | 60.2 ± 16.1 | 75.1 ± 16.7 | 67.4 ± 10.8 | 66.7, one fact | 33.3 | 33.3 |

100 is rounded. Wrong texts on new pairs "on the left?", of 18,144 in five seeds: mse 1, sigreg 0, infonce 7, control 3. The two level 2 "new wording" rows are averages
over very different sentence forms, see "New sentence forms" below.

Training texts: 99.5 to 100 % for every arm at every level. Before training, all arms score 0 to 6 %.

The comparisons that decide, in points with the 95 % interval over five seeds, paired by seed:

| Cards | | mse | sigreg | infonce | control (decides nothing) |
|---|---|---|---|---|---|
| 2, new pair, "on" | minus J07 | 47.2 (45.7 to 48.6) | 47.2 (45.7 to 48.6) | 47.1 (45.7 to 48.6) | 47.1 (45.7 to 48.6) |
| | minus lazy | 39.4 (38.6 to 40.2) | 39.4 (38.6 to 40.2) | 39.4 (38.7 to 40.1) | 39.4 (38.6 to 40.2) |
| 2, new object and side, "on" | minus J07 | 58.9 (57.8 to 59.9) | 58.9 (57.8 to 60.0) | 58.9 (57.8 to 60.0) | 58.9 (57.8 to 60.0) |
| | minus lazy | 50.0 (49.9 to 50.0) | 50.0 | 50.0 | 50.0 |
| 3, new triple | minus J07 | 53.3 (34.3 to 72.3) | 55.1 (37.9 to 72.3) | 63.9 (56.5 to 71.3) | 56.4 (34.0 to 78.8) |
| | minus lazy | 20.0 (1.1 to 38.9) | 21.8 (4.7 to 39.0) | 30.7 (23.4 to 37.9) | 23.1 (0.7 to 45.5) |
| 3, longer chains (cannot save the rule) | minus J07 | 4.6 (-3.7 to 12.9) | 2.3 (-7.5 to 12.0) | 26.9 (4.0 to 49.7) | 4.9 (-5.7 to 15.5) |
| | minus lazy | -49.8 (-58.4 to -41.3) | -52.1 (-62.7 to -41.6) | -27.5 (-50.9 to -4.2) | -49.5 (-60.9 to -38.2) |

J07 here is the better of its two ways in each seed. New triples, seed by seed: mse 81, 95, 99, 62, 96. sigreg 88, 96, 65, 99, 95. infonce 100, 100, 100, 87, 100. control 98, 94, 58, 100, 100.

Looked at afterwards, decides nothing: new triples minus the lazy bar with one seed left out. For mse the interval stays above zero only without its worst seed, 3 (26.1, 13.6 to 38.6);
for sigreg only without its worst seed, 2 (27.8, 20.6 to 34.9). Without seed 0, on which the settings were chosen, it is 21.4 (-6.0 to 48.7) and 21.9 (-3.4 to 47.3), much like without
seeds 1 or 4. So this is spread between seeds, no sign of a bias from choosing settings. InfoNCE stays above zero whichever seed is left out.

**Between the arms nothing is settled.** InfoNCE has the highest mean at level 3, but its lead over mse is 10.7 points (-2.1 to 23.4) on new triples and 22.3 (-0.6 to 45.2)
on longer chains. SIGReg against mse: 1.8 (-29.2 to 32.8).

## What is really answered

**Level 2 has no favourite any more.** New pairs, "on the left?":

| | J07 step | J07 toddler | every trained arm | untrained core | perfect reader |
|---|---|---|---|---|---|
| answers that are the favourite of their pair | 73 % | 90 % | 50.0 % | 75 % (control 83 %) | 50 % |
| answer changes when the opposite side is asked, same scene text | 8 % | 12 % | 100 % | 8 % (control 9 %) | 100 % |

If the right answer is an object that was never on that side in a level 2 training card, all arms still get 100 % (J07: 29 and 15 %). Level 3 training facts may contain such an
object on its missing left or right side, so for those two sides the combination is new to level 2 questions, not to all training texts.

### New sentence forms

Looked at afterwards, decides nothing. Each seed holds out 6 of 20 sentence forms per level; the facts in them are training facts.

**Level 2: the average of 81 to 86 % hides a systematic mistake.** Form 4 is "on the left is the A, on the right is the B. name the thing on the left." It is held out in seeds 0, 1, 3 and 4.

| "On the left?", seeds 0 / 1 / 3 / 4 | mse | sigreg | infonce | control |
|---|---|---|---|---|
| form 4, right | 0 / 8 / 0 / 0 | 3 / 0 / 0 / 0 | 0 / 1 / 27 / 8 | 0 / 0 / 13 / 76 |
| form 4, names the other object, the wrong one | 100 / 91 / 99 / 100 | 20 / 100 / 100 / 100 | 100 / 99 / 73 / 92 | 100 / 100 / 87 / 24 |
| all other new forms, mean of five seeds, right | 96.8 | 93.6 | 98.0 | 91.4 |

- "Left of the ball?" fails in form 4 too (0 to 21 % right, control in seed 4: 87 %). There the wrong answer is mostly the ball itself, which
  stands in the question (sigreg in seed 0: only 21 %).
- In seed 2 form 4 was trained. New pairs asked in it get 95.5 / 99.8 / 100 / 100 % there (both kinds of question together).
- A reason that fits, not proven: most trained forms say the object first and its side after it, so the core may tie an object to the side words that follow it.
  Knowing two other forms with the side first did not help: 8 ("left: A. right: B.") and 18 ("on the left you get the A, ...") are trained in every seed.
- Form 4 is not the only failure: the control gets 2 % in form 6 (seed 2) and 1 % in form 15 (seed 3), sigreg 22 % in form 12 (seed 0). Those wrong answers are mostly neither of the two objects.

**Level 3: no arm is reliably above the one-fact reader (66.7 %) in new forms,** though the triples were trained. Points above it: mse 3.8 (-19.5 to 27.0), sigreg -6.4 (-26.4 to 13.6),
infonce 8.4 (-12.2 to 29.1), control 0.7 (-12.7 to 14.2). It depends on the form: some get 100 %, and in some the answer is mostly an object, which is never right there
(form 2 in seed 2: 86 to 100 % of the answers).

New triples in new forms were not tested.

### Level 3, "cannot tell" apart

| Cards | mse | sigreg | infonce | control | One fact | End facts |
|---|---|---|---|---|---|---|
| new triple, left or right | 84.6 | 85.8 | 96.7 | 89.3 | 100 | 100 |
| new triple, cannot tell | 90.9 | 93.8 | 98.6 | 90.7 | 0 | 100 |
| longer, left or right | 44.0 | 37.4 | 64.4 | 36.4 | 100 | 100 |
| longer, cannot tell | 26.3 | 32.4 | 52.3 | 42.3 | 0 | 63.6 |
| longer, cannot tell, both end facts agree | 35.3 | 42.6 | 42.8 | 48.4 | 0 | 0 |
| length 4, all | 49.9 | 44.9 | 66.6 | 42.8 | 66.7 | 89.4 |
| length 5, all | 26.2 | 26.6 | 54.1 | 33.9 | 66.7 | 86.3 |

- New triples are no constant answer: every arm gives each of the three answers for 32 to 35 % of the cards.
- The scores on "both end facts agree" are above the lazy readers' 0 %, but they are no sign of chaining: the same models fail the easier long chains.
- On longer chains the core often breaks altogether: 22 % (mse), 15 % (sigreg), 4 % (infonce) and 9 % (control) of its answers there name an object, which is never right at level 3.
  On triples this never happens.
- Many longer chains are also longer texts than any in training. Length in words is not the whole reason for the failure: length-4 texts no longer than the longest training text
  get only 54.1 / 49.1 / 67.8 / 44.8 % (mse / sigreg / infonce / control; looked at afterwards). Three facts are still new there, so no cause is proven.

## More thinking steps change nothing

Percent right with the predictor run K times. Trained with K = 4.

| Level 3 | K = 1 | K = 2 | K = 4 | K = 8 |
|---|---|---|---|---|
| new triple: mse / sigreg / infonce / control | 86.7 / 85.3 / 97.4 / 89.9 | 86.7 / 88.5 / 97.4 / 89.9 | 86.7 / 88.5 / 97.3 / 89.8 | 86.6 / 88.4 / 97.3 / 89.7 |
| length 4 | 50.0 / 42.5 / 66.4 / 42.4 | 49.9 / 44.6 / 66.4 / 42.5 | 49.9 / 44.9 / 66.6 / 42.8 | 50.0 / 44.9 / 66.8 / 43.0 |
| length 5 | 27.5 / 24.6 / 54.8 / 33.3 | 26.7 / 26.4 / 54.5 / 33.4 | 26.2 / 26.6 / 54.1 / 33.9 | 26.0 / 26.8 / 53.9 / 34.6 |

The answer is nearly settled after one step, so the encoder does the work and the loop is close to decoration. It stays stable at K = 8. This does not say that a loop cannot help:
nothing in the training asked for step-by-step work.

## The states during training

Encoder output, tune cards, mean of five seeds. "Probe": a ridge line from the state to the answer, fitted on training texts.

| | Step | Mean std per dimension (lowest) | Effective rank of 256 | Probe: level 2 "on" / level 3 | Tune: level 2 "on" / level 3 | Cosine minus average vector: level 2 "on" / level 3 |
|---|---|---|---|---|---|---|
| all teacher arms | 0 | 0.08 (0.05) | 23.6 | 53 / 33 | 5 / 0 | -0.27 / -0.54 |
| mse | 4,000 | 0.79 (0.47) | 13.4 | 100 / 33 | 100 / 33 | 0.73 / 0.00 |
| mse | 20,000 | 1.35 (0.74) | 10.8 | 100 / 53 | 100 / 52 | 0.73 / 0.14 |
| mse | 40,000 | 1.30 (0.68) | 10.4 | 100 / 85 | 100 / 85 | 0.73 / 0.32 |
| sigreg | 40,000 | 1.11 (0.58) | 18.9 | 100 / 88 | 100 / 89 | 0.73 / 0.36 |
| infonce | 4,000 | 1.02 (0.56) | 11.6 | 99 / 82 | 99 / 83 | 0.69 / 0.26 |
| infonce | 40,000 | 1.66 (0.82) | 11.9 | 100 / 97 | 100 / 97 | 0.73 / 0.40 |
| control | 40,000 | 2.72 (1.09) | 12.9 | 100 / 83 | 100 / 90 | |

- Cosines are taken after subtracting the average answer; the average vector is that of the card's level. All eleven looks per run are in the JSON.
- **No collapse, also without SIGReg.** Fixed targets may be the reason; no run without them was made. The std looks healthy while the rank is only 10 to 19 of 256, so the std alone would mislead.
- The untrained encoder already gives a line 53 % on level 2 "on": it holds which objects are there. That is the 50 % of J07.
- **MSE sits at the average level 3 answer for a long time** (error exactly that of the average vector until about step 8,000), then leaves it at a different moment in each seed. InfoNCE leaves earlier.
- **The weak level 3 seeds did learn their training cards.** mse seeds 0 and 3, sigreg seed 2 and the control's seed 2 end at 99 to 100 % on the 120 training triples but at 60 to 72 % on the
  tune triples, flat over the last looks, where the learning rate has gone to zero. They generalise badly; the end of training did not cut them short (looked at afterwards).

## Settings, all chosen on seed 0 with tune cards

38 tries, each with its log in the JSON (`tries`). Score: mean of level 2 "on", level 2 "of" and level 3.

| Round | Tried | Seen |
|---|---|---|
| 1. 6,000 steps, batch 32 / 112 / 112 of level 1 / 2 / 3 | rate 3e-4, 1e-3, 3e-3, all four arms | level 2 solved by all; level 3: mse and sigreg stuck at 33 %, infonce 59, control 58 |
| 2. 20,000 steps, mse and infonce | dropout 0.2; more level 3 (16 / 80 / 160); K = 2 | mse level 3: 35, 33, 59, 66. infonce: 96 to 100 throughout |
| 3. 20,000 steps, more level 3 | rates; K = 2; SIGReg 0.1, 1, 10; temperature 0.03, 0.3; weight decay 0.3 | level 3: SIGReg weight 10 / 1 / 0.1 gives 34 / 49 / 61; weight decay 0.3 puts mse back to 33 |
| 4. 40,000 steps, more level 3 | mse rate 1e-3, 2e-3; SIGReg 0.1, 0.02 | mse level 3: 94, 67. SIGReg: 66, 98 |

Chosen: 40,000 steps, batch 16 / 80 / 160, K = 4, dropout 0.1, weight decay 0.05, rate 1e-3 (control 2e-3). The steps were raised because mse needed them; infonce and
control were not tried at 40,000 before the real runs. The best SIGReg weight was the smallest one tried, so SIGReg helped nothing we could see and less may be better still.

**One seed is a shaky judge.** The GPU does not repeat a run bit for bit, and small differences grow: mse with the chosen settings on seed 0 got 94 % on level 3 tune cards in the tries and
72 % in the real run, sigreg 98 and 90 %. Differences of 20 points between single runs at level 3 mean little.

## Several seeds in one vmap: not worth it here

RTX 3090, arm sigreg, 200 steps after compiling.

| Copies | Steps/s | Copies x steps/s | Peak VRAM (JAX) | Copy 0 against the same seed alone, largest weight gap |
|---|---|---|---|---|
| alone, no vmap | 135 | 135 | 0.71 GB | 4.6e-5 (two identical runs) |
| 1 | 127 | 127 | 0.71 GB | 5.0e-5 |
| 2 | 58 | 116 | 1.42 GB | 7.2e-5 |

Two copies are slower in total than one, so the test stopped there as planned and the seeds ran one after another: about 300 s of training each, 0.69 GB peak.
A NaN forced into copy 1 stayed there; copy 0 moved by 6.1e-5, as between identical runs. The gap at N = 2 is a little above that of the one pair of identical runs, another reason not to use it.

## What this means

- **J07's failure at level 2 was the recipe, not the cards.** The cards can be learned, and the answer follows the asked side. This holds for
  sentence forms known from training: in one new form the core mostly names the wrong object. So it learned to read the side in those forms, not in general.
- **Nothing here speaks for the teacher's space.** The control has no teacher and no difference was shown. That is not proof of "equally good": infonce minus control on new
  triples is 7.6 points (-18.0 to 33.1). What vectors as answers are good for must be shown elsewhere:
  with answers never seen in training, or with the mouth and the search (J09).
- **No deduction claim.** A triple needs both facts, and combining them carries over from 120 trained triples to new ones, in known sentence forms only. Chains of three and four facts do not work.
- **New sentence forms are now the weak spot,** at level 2 because of whole forms that fail and at level 3 in general. At level 1 the solved toddler and the word counter are still better.

## The 15 questions

1. **Is the new part running?** Trained 100 against untrained 5 % at level 2. The thinking loop runs but adds nothing.
2. **Is the cause proven?** Not for the order of the arms, nor for why chains fail.
3. **Does the test measure the model that will be used?** Saved models give the saved answers again (one seed per arm, 1,500 texts, CPU against GPU, all four K: 100 % equal).
4. **Five seeds, how many variants?** Yes; 38 tries on seed 0 with tune cards. See the check with one seed left out.
5. **Can the test fail and pass?** Made-up answers went through the same scoring: a perfect reader passes; a coin, a fixed favourite and random answers fail.
6. **Lazy answers:** in the tables, computed again on the same cards.
7. **Did the thing we care about move?** Top-1 and the answer to the opposite side, not only the cosine. Averages over wordings hid a lost side in one form; the review found it.
8. **Suspiciously round?** 100 % at level 2 also holds for the control. Exactly 33.3 % at level 3 was the average answer, seen in the tries.
9. **Is the signal correct?** 32 real cards are learned by heart by all arms (100 %); with swapped questions 12.5 %.
10. **Is the answer in the input?** Both objects are, so the lazy players are the bar.
11. **Real path?** A test checks that only training texts reach the training data.
12. **How much data?** About 32,000 different training texts per seed, but only 120 triples and 120 pairs.
13. **Old numbers valid?** J07's scores came out again from its saved vectors.
14. **Missing things?** Missing files stop the script; so does a NaN. None appeared.
15. **Finished?** All 20 runs.

## Run it again

On the GPU, one per call: `overfit`, `gate`, `settings --arm A --set name=value`, `train --arm A --seeds S`. On the CPU: `measure --seed S`, `combine`.
The numbers "looked at afterwards" are under `afterwards` in the JSON; that part of the script was added after the review and the rules above it did not change.
Not tracked: `.data/core/<arm>_seed<s>.npz` holds texts, card numbers in `make_ladder(seed)`, splits, right answers, the answers for every K before and after training, and for all test
texts the predicted vectors at K = 4 (`vector / scale + mean` is in the teacher's space; for infonce only the direction counts). Models: `.checkpoints/tiny_core/`.

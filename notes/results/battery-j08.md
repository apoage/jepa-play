# The first battery run: the J08 1.3M core, four arms, five seeds

**The battery reproduces the J08 main table on all four arms: eleven rows, the largest difference 0.05 points, every
printed digit equal. The comparisons that decided J08 come out with the same intervals. The attribution table shows
what J08 said: no arm is reliably above the control without a teacher, so training helps and nothing here speaks for
the teacher or JEPA.**

2026-12-31. Harness: `experiments/battery.py`; plan and rules: [battery-plan.md](battery-plan.md). Data: `battery-j08-<arm>.json`.
Teacher: `google/embeddinggemma-2` (J07's record, `embeddinggemma-2` in the J08 note). Data: `make_ladder(seed)`, seeds 0 to 4,
the J08 cards. Host supplied: the teacher's answer vectors (J07), the card code, the vocabulary of the training texts, the
lazy readers' recipe. Core: `jepa_play/core.py`, 1,310,848 parameters, J08's training configuration, final-step checkpoints
(40,000 steps, one per seed), scored at K = 4; K = 1, 2, 8 are in the JSON and change nothing (as in J08).

## The J08 main table, reproduced

Percent right, mean over five seeds. The J08 note column is `notes/results/tiny-core.md` typed in; the battery column is
computed again from the checkpoints. The bar is the strongest lazy reader per seed (named; `end_facts` only on `test_longer`).

| Cards | J08 note: mse / sigreg / infonce / classes | battery: mse / sigreg / infonce / classes | bar | verdict mse / sigreg / infonce / classes |
|---|---|---|---|---|
| 1, new wording | 92.2 / 93.7 / 98.4 / 98.1 | 92.2 / 93.7 / 98.4 / 98.1 | 100 word_bag | inconclusive x4 |
| 2, new pair, "on the left?" | 100 / 100 / 100 / 100 | 100 / 100 / 100 / 100 | 60.6 word_bag | won x4 |
| the same, no leaning object | 100 / 100 / 99.9 / 100 | 100 / 100 / 99.9 / 100 | 50.6 coin, word_bag_kind | won x4 |
| 2, new object and side, "on" | 100 / 100 / 100 / 100 | 100 / 100 / 100 / 100 | 50 coin | won x4 |
| 2, new pair, "left of the ball?" | 99.0 / 99.9 / 99.9 / 99.8 | 99.0 / 99.9 / 99.9 / 99.8 | 100 word_bag | inconclusive x4 |
| 2, new object and side, "of" | 100 / 100 / 100 / 100 | 100 / 100 / 100 / 100 | 100 word_bag | tied x4 |
| 2, new wording, "on the left?" | 84.1 / 81.3 / 86.2 / 81.9 | 84.1 / 81.3 / 86.2 / 81.9 | 59.1 word_bag, word_bag_kind | won x4 |
| 2, new wording, "left of the ball?" | 84.2 / 80.7 / 85.9 / 81.6 | 84.2 / 80.7 / 85.9 / 81.6 | 100 word_bag | lost x4 |
| 3, new triple | 86.7 / 88.5 / 97.3 / 89.8 | 86.7 / 88.5 / 97.3 / 89.8 | 66.7 one_fact | won x4 |
| 3, longer chains | 38.1 / 35.7 / 60.3 / 38.4 | 38.1 / 35.7 / 60.3 / 38.4 | 87.9 end_facts | lost x4 |
| 3, new wording | 70.4 / 60.2 / 75.1 / 67.4 | 70.4 / 60.2 / 75.1 / 67.4 | 66.7 one_fact | inconclusive x4 |

Largest difference over the eleven rows and four arms: 0.05 points (the J08 note rounds to 0.1).

The deciding comparisons, paired over seeds, points with the 95 % interval (J08's figures in brackets):

| Cell | infonce - bar | J08 |
|---|---|---|
| 2, new pair, "on" | 39.4 (38.7 to 40.1) | 39.4 (38.7 to 40.1) |
| 3, new triple | 30.7 (23.4 to 37.9) | 30.7 (23.4 to 37.9) |
| 3, longer chains | -27.5 (-50.9 to -4.2) | -27.5 (-50.9 to -4.2) |
| 3, new wording | 8.4 (-12.2 to 29.1) | 8.4 (-12.2 to 29.1) |

What the verdicts say, in the battery's words: every arm wins the known-form relation and triple cells and loses the
longer chains to the reader of the end facts; at level 3 in new forms every arm is inconclusive against the one-fact
reader; "left of the ball?" in new forms is lost to the word counter, which is always right there. The coin makes the
"of" cells unwinnable (M5R's change 2): they are a floor, not a claim.

## Attribution: training apart from the teacher

Teacher arm minus the control (`classes`, no teacher), paired over five seeds, points (95 % interval):

| Cards | mse - classes | sigreg - classes | infonce - classes |
|---|---|---|---|
| 1, new wording | -5.9 (-21.5 to 9.7) | -4.4 (-12.7 to 3.8) | 0.3 (-2.9 to 3.6) |
| 2, new wording, "on" | 2.2 (-13.5 to 18.0) | -0.6 (-19.2 to 18.0) | 4.3 (-12.3 to 21.0) |
| 2, new wording, "of" | 2.6 (-18.5 to 23.7) | -0.8 (-24.2 to 22.6) | 4.3 (-15.7 to 24.4) |
| 3, new triple | -3.1 (-38.8 to 32.5) | -1.3 (-9.3 to 6.7) | 7.6 (-18.0 to 33.1) |
| 3, longer chains | -0.3 (-5.7 to 5.1) | -2.6 (-5.4 to 0.1) | 22.0 (-2.1 to 46.0) |
| 3, new wording | 3.1 (-13.1 to 19.2) | -7.1 (-13.8 to -0.5) | 7.7 (-8.9 to 24.4) |

No interval lies above zero for any teacher arm on any cell: J08's "infonce minus control on new triples is 7.6 points
(-18.0 to 33.1)" comes out again. The one interval below zero (sigreg, new wording at level 3) is sigreg *below* the
control. So on these cells the teacher's answer vectors buy nothing that training on answer numbers does not: training
helps, the teacher has not been shown to. This is the baseline the 64M core and its no-teacher twin are measured against.

## Chains, by length and answer (infonce against the control)

| Cell | infonce | classes | bar | infonce verdict |
|---|---|---|---|---|
| length 4 | 66.6 | 42.8 | 89.4 end_facts | inconclusive |
| length 5 | 54.1 | 33.9 | 86.3 end_facts | lost |
| answer left or right | 64.4 | 36.4 | 100 one_fact | lost |
| answer cannot tell | 52.3 | 42.4 | 63.6 end_facts | lost |
| answer cannot tell, end facts agree | 42.8 | 48.4 | 28.8 word_bag | inconclusive |

The one cell where infonce is above its bar on the chains is the one where the end-facts reader scores 0, so the bar
falls to the word counter; the control does better there than infonce. As J08 said, no sign of chaining.

## Run it again

    # from the checkout root; JEPA_PLAY_MAIN names the checkout that holds the J08 checkpoints and J07's data
    for arm in infonce mse sigreg classes; do
      JAX_PLATFORMS=cpu .venv/bin/python -m experiments.battery --core tiny --arm $arm \
        --ckpt "$JEPA_PLAY_MAIN/.checkpoints/tiny_core/${arm}_seed{s}.eqx" \
        --solved "$JEPA_PLAY_MAIN/.data/solved" --seeds 0 1 2 3 4 --out notes/results/battery-j08-$arm.json --quiet
    done
    JAX_PLATFORMS=cpu .venv/bin/python -m experiments.battery --core compare --out /tmp/compare.json \
      --files classes=notes/results/battery-j08-classes.json mse=notes/results/battery-j08-mse.json \
             sigreg=notes/results/battery-j08-sigreg.json infonce=notes/results/battery-j08-infonce.json

About 7 to 10 minutes per arm on Terminus at load 100, CPU only. On RO02, see the plan.

The four JSON files were computed again after the gate rework (M5CL, 31 December 2026), which adds `floor only`,
`final step` and `missing seeds`; every mean, interval and verdict is unchanged.

## Not tracked

`battery-j08-<arm>.json` are tracked (0.5 MB each): every cell's mean, interval, controls and paired differences, plus
the per-seed scores. The checkpoints and J07's vectors are not (AGENTS.md).

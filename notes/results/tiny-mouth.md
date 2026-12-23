# Tiny mouth, result: say it and draw it from the same vector

**From frozen text vectors, a small mouth names and draws object + side combinations it never saw: words right 99.3 %, drawing right 95.3 %.
From 768 picture vectors the same mouth and training fail: the words get the object (99.8 %) but rarely the side (19.0 %), and most drawings are unreadable.
The side is in those vectors, though: a plain linear reader gets it right in 98.8 % of the same unseen cards.**

2026-12-23. CPU only. Mouth: `jepa_play/mouth.py`, 238,390 parameters. Script: `experiments/tiny_mouth.py`. All numbers: `tiny-mouth.json`.
Examples with all kinds of failures: `tiny-mouth.png`.

**Kill rule: passed** (text vectors). On training combinations the mouth followed the swapped-in vector in 100, 98.3, 100, 100 and 100 % of swaps; the rule asks
for 90 % in every seed, with words and drawing both naming the right object and side. The picture-vector mouth reaches only 44 to 53 % and would fail it.

![Examples](tiny-mouth.png)

## What it means

- **The kill rule alone is weak evidence.** The vector is the mouth's only input, so "follows the swapped vector" is the same as "reads that card correctly".
  A twin trained on shuffled cards gets 100 % of the *words* right on its own training cards, purely by heart (its drawings pull it down to 51 to 69 % for both outputs).
  The unseen combinations are the real evidence: there the twin has 1.7 % and the mouth 99.3 %.
- **The good result is about text vectors, where the side word is in the caption.** Simple linear readers do as well there (100 %, table below). So it shows that object and
  side add up in these vectors and that the mouth uses it, no more. It says nothing about what a trained core will put into its vector.
- **The picture result is about this mouth and its training, not about the vectors.** Its settings were chosen on text vectors. With only the input rescaled, the same mouth and
  training say the right side in 71 to 84 % of the unseen cards instead of 19 % (looked at afterwards, below).
- **From picture vectors the mouth usually says the opposite side.** On unseen combinations it says "right" for 73 % of the left ones and "left" for 71 % of the right
  ones. So its left/right is below chance, not at chance. A likely reason (not tested): left and right vectors of one object are almost equal, and in training that object only ever
  came with the other side.
- On picture vectors the words are 100 % right in training and 19 % right on unseen combinations. The training score of the words does not show that the mouth fails to use the side.
- **The picture-vector drawings are poor altogether.** Only 48.8 % of the training drawings are right, and unseen drawings show the right object in 15.8 %. So their 0 % does
  not measure a loss of the side.
- **Part of the picture skill is built in.** The mouth puts one 12 x 12 stamp on a 5 x 5 grid of places. The split into what and where, the object size and the grid are
  given; it learns which vector means which stamp and place.

## The numbers

Percent, mean ± standard deviation over five seeds. A seed changes the held-out combinations and the start weights. Each seed trains on 60 combinations and is
scored on the other 20: one side per object, each side held out for five objects. Text: 3 wordings per combination, all three also in training. Pictures: 4 per combination.

### Text vectors

| | Words: object | side | both | Drawing: object | side | both |
|---|---|---|---|---|---|---|
| training combinations | 100 ± 0 | 100 ± 0 | 100 ± 0 | 99.7 ± 0.7 | 99.7 ± 0.7 | 99.7 ± 0.7 |
| **unseen combinations** | 100 ± 0 | 99.3 ± 0.9 | **99.3 ± 0.9** | 97.0 ± 3.6 | 95.3 ± 5.6 | **95.3 ± 5.6** |
| nearest training vector | 98.0 ± 2.2 | 2.0 ± 2.2 | 0 | same answer | | |
| average vector | 5 | 25 | 1.0 ± 2.2 | 0 | 0 | 0 |
| zero vector | 0 | 5.0 ± 11.2 | 0 | 0 | 0 | 0 |
| twin trained on shuffled cards | 7.3 ± 3.0 | 17.3 ± 3.5 | 1.7 ± 2.4 | 1.0 ± 1.5 | 3.0 ± 3.0 | 0 |

### 768 picture vectors, same mouth and settings

| | Words: object | side | both | Drawing: object | side | both |
|---|---|---|---|---|---|---|
| training combinations | 100 ± 0 | 100 ± 0 | 100 ± 0 | 48.8 ± 2.6 | 49.7 ± 3.3 | 48.8 ± 2.6 |
| **unseen combinations** | 99.8 ± 0.6 | 19.0 ± 7.1 | **19.0 ± 7.1** | 15.8 ± 11.9 | 0.2 ± 0.6 | **0** |
| nearest training vector | 100 ± 0 | 0 | 0 | same answer | | |
| average vector | 5 | 25 | 0 | 0 | 0 | 0 |
| zero vector | 2.0 ± 2.7 | 10.0 ± 13.7 | 0 | 1.0 ± 2.2 | 5.0 ± 11.2 | 1.0 ± 2.2 |
| twin trained on shuffled cards | 6.5 ± 3.2 | 24.8 ± 7.7 | 0.8 ± 1.1 | 1.0 ± 1.6 | 2.5 ± 2.0 | 0 |

- The nearest-vector lookup cannot get "both" right: the right answer is never in its training part. It finds the object and then a wrong side.
- `nearest_centred`, the same lookup after taking off the training mean, is also one of the lazy players in the second rule. It gets 0 % "both" in every seed too.
- A fixed answer can score at most 5 % (object), 25 % (side) and 1.25 % (both) over all 80 combinations. On the 20 unseen
  combinations of one seed, a lucky fixed answer can reach 5 % (both); the average and the zero vector never exceed that.
- Second rule set before the run: on unseen combinations, words and drawing must both beat all lazy players and the twin in every seed. Text: yes. Pictures: no.

### Looked at afterwards: is the side in the vectors?

Added after a review, when the results above were known. It decides nothing and does not touch the rules. Same splits, same vectors, unseen combinations, mean over five seeds.

| Reader | Text: object and side | Pictures: object | side | both |
|---|---|---|---|---|
| the mouth's words, from above | 99.3 | 99.8 | 19.0 | 19.0 |
| linear reader (ridge) | 100 | 100 | **98.8** (96.2 to 100) | 98.8 |
| object part + side part, least squares | 100 | 100 | 93.5 (90.0 to 96.2) | 93.5 |

- The penalty of the linear reader was chosen on training cards only. On pictures any penalty from 0.001 to 100 gives 97.8 to 99.5 %. At 1000 it falls to 60.8 %, with 36.0 % on the
  opposite side: a reader held back too strongly makes the same kind of error as the mouth.
- Control: when each object gets its own renaming of the sides, the same reader finds the side in 6.9 % (highest of 100 runs: 18.8 %). So it needs a side direction shared by
  the objects, and the picture vectors have one.

The same mouth and training on picture vectors, with the input turned to the main directions of the training vectors, each brought to the same spread:

| Input | Words, unseen: object | side | Drawing, training: both | Drawing, unseen: object | both |
|---|---|---|---|---|---|
| as above, 768 numbers | 99.8 | 19.0 | 48.8 | 15.8 | 0 |
| 40 directions | 100 | 82.5 (77.5 to 90.0) | 98.6 | 50.0 | 46.2 (26.2 to 56.2) |
| 80 directions | 100 | 84.2 (72.5 to 96.2) | 98.5 | 22.7 | 20.2 |
| 160 directions | 100 | 70.7 (63.7 to 83.8) | 92.3 | 7.5 | 5.8 |

All sizes tried are shown, and none was picked on a separate split, so this names no best mouth. It changes the number of directions and their scale together, so it does not say which matters.

### Swapped vectors and agreement

| Share of cards | Text, training | Text, unseen | Pictures, training | Pictures, unseen |
|---|---|---|---|---|
| words follow the other vector | 100 ± 0 | 99.3 ± 0.9 | 100 ± 0 | 18.0 ± 9.8 |
| drawing follows it | 99.7 ± 0.7 | 96.0 ± 4.2 | 49.2 ± 3.2 | 0 |
| words and drawing agree | 99.7 ± 0.7 | 96.0 ± 5.6 | 48.8 ± 2.6 | 9.8 ± 7.5 |

For pictures, unseen, every agreement is an agreement on a wrong card. The two outputs are separate readers of one vector; neither sees the other.

### What is answered on unseen combinations

All seeds together, true side in rows. "Nothing" means the checker could not read the drawing.

| Output, true side | says left | right | top | bottom | nothing |
|---|---|---|---|---|---|
| Text, words, left | 75 | 0 | 0 | 0 | 0 |
| Text, words, right | 2 | 73 | 0 | 0 | 0 |
| Text, words, top | 0 | 0 | 75 | 0 | 0 |
| Text, words, bottom | 0 | 0 | 0 | 75 | 0 |
| Text, drawing, left | 73 | 0 | 0 | 0 | 2 |
| Text, drawing, right | 5 | 69 | 0 | 0 | 1 |
| Text, drawing, top | 0 | 0 | 75 | 0 | 0 |
| Text, drawing, bottom | 0 | 0 | 0 | 69 | 6 |
| Pictures, words, left | 15 | 73 | 4 | 8 | 0 |
| Pictures, words, right | 71 | 19 | 9 | 1 | 0 |
| Pictures, words, top | 18 | 17 | 20 | 44 | 1 |
| Pictures, words, bottom | 25 | 12 | 41 | 22 | 0 |
| Pictures, drawing, left | 0 | 18 | 3 | 2 | 77 |
| Pictures, drawing, right | 17 | 0 | 1 | 0 | 82 |
| Pictures, drawing, top | 0 | 11 | 0 | 5 | 84 |
| Pictures, drawing, bottom | 4 | 1 | 1 | 1 | 93 |

Every true side has 75 text and 100 picture vectors.

**Text failures:** 14 of 300 unseen vectors, from only 7 seed-and-combination cases. "Hourglass right" fails in all three seeds that hold it out (1, 3, 4): it is drawn on
the left or as two half pictures. A snowman in seed 1 is drawn at the top, a crown in seed 4 four pixels too high.

## How the mouth was chosen

On MiniLM text vectors of the same captions, with three other splits. No EmbeddingGemma vector was used until the shape, the steps, the rate and the rules were fixed. The 80
combinations are the same ones, though, so "unseen" means unseen by the trained weights, not by the design.
About 20 settings were tried, some on one split only. "Both right" on unseen MiniLM combinations:

| Mouth | Words | Drawing |
|---|---|---|
| two hidden layers, every pixel on its own (one split) | 90 | 2 |
| no hidden layer, stamp on any of 17 x 17 places | 98 | 2 |
| two hidden layers, stamp on 5 x 5 places | 63 | 52 |
| no hidden layer, stamp on 5 x 5 places | 98 | 83 |
| the same, longer and faster training (**used here**) | 97 | 92 |

The numbers behind this table were not saved. Only the last two shapes were run again later, with the final code: the last row came out the same (97 and 92), the row above it
at 97 and 88 instead of 98 and 83. The first three rows could not be checked. Why they do worse is a guess: hidden layers may learn the training pairs by heart, and free places may let
every object have its own "left".

## Checks

- Overfits 32 cards, words and every pixel. Same seed, same mouth. No gradient reaches the input vector.
- The picture checker compares a drawing with 21,600 true drawings and never sees words or vectors. It reads all 1600 jittered cards of seeds 0 to 4 correctly, and reads nothing
  from blank, white, noisy or centred pictures or from one object in two places.
- Fake teachers: with object and side, both rules pass; with the object only, both fail. `check` also tests the swap, the nearest-vector lookup and the
  agreement on answers known by hand. These three were added after the review; an error put into each on purpose is now noticed.
- The script and the mouth had the same checksum before the first real run and after the last. Seed 1 run twice: identical files. After the review both files changed (the
  part looked at afterwards, `check`, a comment; not the rules, the model or the training). All seeds were run again: every earlier score and the example sheet came out identical.

## Limits

- 20 objects, 4 sides, white on black, one fixed size. Seeds share all of them, so five seeds are not five independent tests.
- Every picture target is the standard drawing, also for the picture vectors, whose cards vary a little in place and size.
- The settings were tuned for text vectors. On picture vectors the last loss is still 0.7 to 1.1 (text: 0.006 to 0.04), so longer training would probably fix the *training*
  drawings. Whether longer training alone would also fix the unseen side was not tried; rescaling the input helps a lot. J05's probe finds the side in 80 to 85 % of cases on a
  harder split: new objects, all sides trained. Here every object was trained with its three other sides.
- The sentence form is fixed, so "a star on the left" is really two choices and an article.

## Run it again

`check`, then `run` and `afterwards` for `--seed 0` to `--seed 4`, then `combine`, all with `JAX_PLATFORMS=cpu`. It needs the vectors of `experiments/left_or_right.py`.

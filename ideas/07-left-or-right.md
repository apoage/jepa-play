# Left or right: look at the teacher before training a student

Status: **flex drafted**, 2026-12-22. Ran 2026-12-23: kill rule passed. The side is in the teacher's picture vector, but plain comparison with
captions misses it, so the student needs a small trained head ([result](../notes/results/07-left-or-right.md)).

> **Flex drafted** (owner's term): brand new parts, no proof, high confidence, good vibe.
>
> **House rule: do not trust something because it is new.** This project is a pure experimental shitshow, and it is allowed to be.
> The parts may be wild. The measuring may not. New things get used the day they pass a small test, and not a day earlier.

## Question

Does the teacher know the difference between "ball left" and "ball right", in words and in pictures? If it does not, no student can
learn it from the teacher, and the pictures or the loss have to do that work.

No training. One afternoon-sized script for whoever builds it.

## Teachers

| Teacher | Why | Trust |
|---|---|---|
| EmbeddingGemma 2 (744M, Apache-2.0) | text and images in one 768-d space | new: September 2026 |
| A small, older text embedder (MiniLM or bge-small) | the boring control. If it does as well on text, new bought nothing there | known |
| Raw pixels, for images | the lazy baseline: left/right is easy to see in pixels | - |

## Before any result: is the teacher loaded correctly?

- The JAX ports are the flex drafted part: `meristax` 3.0.0 is from 19 December 2026, `eqx-zoo` is three months old. Neither has been run here.
- Compare about ten embeddings with the official model. A port can load, run and still be slightly wrong.
- **Open decision for the owner:** the model card's own example uses sentence-transformers, which needs PyTorch. Either allow a throwaway
  environment for those ten reference vectors, or find published ones. Without a reference, mark every result "port not verified".
- Set `jax_default_matmul_precision=highest` for the comparison.
- Use the same text prefix on everything compared: `task: sentence similarity | query: ...`. Images get no prefix.

## Cards

- 20 objects x left, right, top, bottom = 80 recipes. Many objects matter more than many positions (`2601.12809`).
- Each recipe gives three captions ("star left", "a star on the left", "left star") and one white-on-black picture.
- Draw each picture at 32x32 for the student and also larger for the teacher. The teacher may not read tiny drawings.
- Jitter size and exact position a little, so there is more than one picture per recipe.

## Measure

| # | Measure | Tells us |
|---|---|---|
| 1 | Cosine: same object with opposite side, other object with same side, same meaning in other words | what the space cares about |
| 2 | The same after subtracting the mean embedding | whether a shared offset hides the difference |
| 3 | Image -> caption: pick the right one of the four sides | whether plain comparison finds the side |
| 4 | Linear probe for the side, tested on objects it never saw | whether the side is in the vector at all |
| 5 | Take the direction `left - right` from text and use it on images | whether words and pictures mean the same "left" |
| 6 | `ball left - ball right + star right`: is `star left` nearest, not counting the three inputs? | whether the side is a clean move |

Report 3 and 4 against chance (25 %), and repeat the probe with shuffled labels, which must fall to chance.
**Trap:** the probe on *text* is almost free, because the word "left" is in the caption. The picture probe, 3 and 5 are the real tests.

## What each outcome means

| Outcome | Then |
|---|---|
| 3 works | use the teacher as it is |
| 3 fails, 4 works on pictures | the side is in there but plain comparison misses it: give the student a small trained head |
| 4 fails on pictures, larger pictures work | the teacher cannot read 32x32: embed the large version |
| 4 fails on all pictures | use the teacher for words only and let the student's own eyes learn the side |
| The boring control does as well on text | use the boring one for text |

Published hint: across ten image-text encoders the side could be read from the image vector by a probe (0.77-0.99), while plain
comparison stayed at chance in nine of them (`2611.05565`). So the second row is the most likely outcome.

## Score to beat later

Print the score of a lazy student that always answers with the *average* vector. Every trained toddler has to beat that number.
See the checklist in `notes/scout/things-that-fooled-us.md`.

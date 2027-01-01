# Round 220 · The language-model mouth under protocol 2: it reads the object from the latent, the side only at 0.45

We asked whether a small language-model mouth can describe a frozen core's latent in a sentence, and follow a swapped
latent. **The gate is not passed.** On held-out combinations the mouth names the right object in every row (1.00) but
the right side in 0.45; the swap cell gives 0.48 against the required 0.75, with the shuffled-pairs twin at 0.00. The
lazy reader on the same latent, the nearest training latent, gives object 1.00 and side 0.38: the latent before
thinking carries the object clearly and the side weakly. **G8 stays open.**
**Provisional**: smoke size, one seed, built by Claude (M2, M2C, reworked in M2F after review M2R), read by the lead
for the CPU path; it awaits a second review.

## What ran

The core is J08's InfoNCE core (1.3M parameters, seed 0), read with its own word table (135 words); the check that it
reproduces J08 holds on 32,151 of 32,151 training answers. The latents are its encoded state `z` **before** the
thinking steps, one per row, from the full scene and question. Three arms of the `s5m` preset, 2,500 steps each, seed
0:

- **mouth**: the latent and one fixed prompt, "what is there?" (no scene);
- **twin**: the same model on the same latents with the training sentences permuted within each level (a
  shuffled-pairs twin), so it can learn nothing from the latent;
- **prompt_only**: no latent; the full scene and question of the row.

Protocol 2 (`experiments/lmouth_pairs.py`): the mouth's prompt holds no scene, because a question that names a side
gives the side away (review M2R). Cells: `new_combination`, `new_pair`, `new_wording` (held-out combinations, pairs
and wordings) and `longer`. `both` is the share of level-2 rows naming the right object and the right side; it is
reported on level-2 rows only. The gate, frozen before scoring: on `new_combination`, mouth `swap_both >= 0.75` and at
least `0.25` above the twin's.

## Results (seed 0; shares of rows)

| Cell | Arm | object | side | both | exact |
|---|---|---:|---:|---:|---:|
| `new_combination` | mouth | 1.00 | 0.45 | **0.45** | 0.45 |
| | prompt_only | 0.55 | 1.00 | 0.55 | 0.55 |
| | nearest training latent (lazy) | 1.00 | 0.38 | 0.38 | 0.38 |
| | twin | 0.02 | 0.20 | 0.00 | 0.00 |
| | **swap: mouth** | 1.00 | 0.48 | **0.48** | 0.48 |
| | swap: twin | 0.03 | 0.21 | 0.00 | 0.00 |
| `new_pair` | mouth | 1.00 | 0.85 | 0.85 | 0.85 |
| | prompt_only | 0.79 | 1.00 | 0.79 | 0.78 |
| | swap: mouth | 1.00 | 0.84 | 0.84 | 0.84 |
| `new_wording` | mouth | 0.60 | 0.74 | 0.56 | 0.48 |
| | prompt_only | 0.64 | 0.78 | 0.79 | 0.61 |
| `longer` (no level-2 rows) | mouth | 0.30 | 0.64 | — | 0.20 |

Empty and noisy latents (cell d, `new_combination` rows): the zero latent gives one sentence 200 times ("a ladder on
the left."), the training mean another ("a house on the left."), noise a third; the row's truth is named in 0 to 3 %
of them. What the mouth says comes from the latent.

## Reading

- **Describe:** the object is read from the latent without error on held-out combinations and pairs; the side is read
  at 0.45 on combinations and 0.85 on pairs.
- **Follow a swapped latent:** with the donor's latent the mouth describes the donor (0.48 against 0.45 for the row's
  own latent), and the twin says nothing useful (0.00). Under the fixed prompt the swap cell shows that the sentence
  tracks the latent; it does not set the latent against a conflicting prompt (no arm reads both).
- **Where the limit seems to lie:** the nearest-neighbour reader of the same latent gets side 0.38. The core itself
  answers sides far better after its thinking steps, so the side is in the trajectory more than in the state before
  it. A mouth that reads the latent after thinking is the next test.
- The prompt-only arm gets the side from the scene text (1.00) and the object at 0.55: the two sources are
  complementary here, which is what a conflict cell would have to pit against each other.

## Limits

- One seed; smoke size (2,500 steps, the `s5m` preset); the sentence forms are templates ("a {object} on the {side}.").
- Latents before thinking. Protocol 2 has no arm with both a scene and a latent, so "follows the latent rather than
  the prompt" is tested as "latent against no latent", not against a conflicting prompt (owner question Q11).
- The twin under a fixed prompt is also a latent-only permutation: the prompt-keeping control is the same thing.

## What follows

1. Latents after K thinking steps, the same mouth and gate.
2. Whether a longer-trained mouth passes the lazy reader's 0.38 on the side, or whether that is the latent's limit.
3. On the owner's word (Q11): a protocol 3 with an arm that reads scene and latent, and a conflict cell.

## What the harness supplied

The sentences and their forms, the fixed prompt, the latent of every row, the splits and caps, the twin's
permutation, the swap donors and the gates. The mouth learned to speak from the latent alone.

## Reproduce

`JEPA_PLAY_MAIN=<checkout with J08's checkpoints and J07's data> python -m experiments.lmouth_honesty smoke --seed
0` (CPU, about 2 hours 20 minutes: three arms, then the cells). Record:
[lmouth-protocol-2-seed0.json](lmouth-protocol-2-seed0.json); the pairs file's fingerprint is `82ecabb0775af1ca`.

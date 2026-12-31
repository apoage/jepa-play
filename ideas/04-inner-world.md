# Inner world: a JEPA core that thinks, with ears, eyes and a mouth

Status: draft, 2026-12-21; first parts built 2026-12-23. This is the spine ([00-spine.md](00-spine.md)). A trained core answers from two
facts it never saw combined ([tiny core](../notes/results/tiny-core.md)); a mouth says and draws one vector
([tiny mouth](../notes/results/tiny-mouth.md)). No play loop and no coding world yet. Joins ideas 01 (distil), 02 (speak) and 03 (imagine) into one system.

**Thesis (owner).** The JEPA is the thinking core. It listens (text) and sees (images), thinks in its own latent space, and
answers in text, images or both. The core becomes whatever world it is trained on: balls and text teach it to think in balls
and text; coding sessions should teach it some form of coding thinking.

**Question.** Does rolling a latent forward ("thinking") give better answers than decoding the first latent directly, and does
language shaping let the core think further ahead before it drifts?

## Architecture

```
image  -> eyes (small ViT) --\
                              >-> z0 -> predictor(z, action) -> z1 -> ... -> zK    thinking: no words, no pixels
text   -> ears (text enc.) --/                                                |
                                                                              |-> shape head <-> cached caption embeddings
                                                                              |-> mouth: [IMG] 64 codes and/or [TXT] words
```

- **Core loss:** latent prediction + SIGReg on the encoder output (not on the projector).
- **Shape loss (the distil part):** match the *similarity structure* of caption embeddings, not the raw vectors, through its own
  small head. The caption describes what is true at step K, so it shapes the thinking and not only the seeing.
- **Mouth:** no gradient flows from the mouth into the core.
- **Action input** exists from day one, even if the first world only uses "no action".

## First world: sketch ball world

White-on-black 32x32 line drawings. A ball bounces around and passes behind a wall. The simulator knows the true state, so
captions and scores are exact and free. The core gets several frames, because one frame does not show velocity.
Start deterministic. Add a random latent variable only when the world itself becomes random.

## Build order

1. Sketch ball world with automatic captions.
2. JEPA core: with language shaping, without it, and with shuffled captions.
3. Tiny image + text mouth, trained from scratch.
4. SmolLM2-135M as the voice. Qwen3-0.6B only if that is too weak.
5. Needle (tool calling) to turn "remove the wall" into a command.
6. Ears and eyes together: text and images both feed z0, and text and/or images come out.
7. A second world (see below).

## Tests

Scored against the simulator's true state (position error, hidden or visible, exit point), at K inside and beyond the training range.

| Test | Compare | Shows |
|---|---|---|
| Thinking helps | decode zK vs. a same-size decoder given z0 and K | the rollout does real work |
| Shaping helps | language shaping vs. none vs. shuffled captions | language changes how far it can think |
| Mouth is honest | correct latent vs. a swapped latent | the mouth reads the core and does not invent |
| Outputs agree | text and image generated separately from the same zK | both describe the same inner state |
| Ears work | text only, image only, both; and text that contradicts the image | both inputs reach the same space |

**First gate.** A linear probe must read ball position and velocity from z clearly better than from a random-init encoder.
If it does not, stop and fix the core before building a mouth.

**What would falsify it.** Direct decoding from z0 ties with thinking at every K, or a swapped latent does not change the answer.

## Second world: coding

The recipe carries over, the weights do not: a core trained on balls knows balls. A new world needs state, action and consequence.

| | Ball world | Coding world |
|---|---|---|
| State | frames | repo state: files, errors, test status |
| Action | push, remove wall | edit or command |
| Next state | next frames | new diff, output, pass or fail |
| Exact score | true position | did the test pass? |

- Embeddings of session text alone would teach what sessions *look like*. The consequence of each action has to be in the data.
- Smallest test: from the state and an edit, predict in latent space whether the tests pass. Compare with always guessing the
  most common result, and with a plain classifier on the same embeddings.
- Harder than balls: outcomes are uncertain, small text changes have large effects, and there is far less data.
  `2607.23531` (The JEPA Paradox in Language) is about why deterministic latent prediction has struggled on text. Read it first.
- Data: prefer git history, own prompts and test or compiler output. Strip secrets. Assistant-written text in the sessions falls
  under that provider's terms on training models, so check them or leave it out.

## Parts checked on 2026-12-21

- `N8python/omniglot-sketch-lm`: 32x32 sketch = 64 codes, vocabulary 4,375, 55M-parameter transformer. MIT code, PyTorch. One corpus
  source is non-commercial research only. Borrow the idea, train an own small tokenizer in JAX.
- Sizes from Hugging Face: SmolLM2-135M 135M (Apache-2.0), Qwen3-0.6B 752M (Apache-2.0), Qwen3.5-0.8B 873M (Apache-2.0, takes images),
  Needle 30M (MIT), embeddinggemma-300m 303M (Gemma licence, access must be requested).
- jepax at 97964a9: the EB-JEPA ViT path crashes (unpacks 3 values, gets 2), and `--bfloat16` is float32 again after one step. Both
  reproduced on CPU. Reuse its transformer and SIGReg loss, not its training loop.

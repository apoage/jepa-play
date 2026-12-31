# Ladder: from associations to deduction, on generated cards

Status: idea from a chat, 2026-12-21; first run 2026-12-23. The yardstick for what the core can do, not the schedule: research priorities moved
to ideas 09 to 13 on 2026-12-26 (steering the owner sent). Levels 1 to 3 pass in sentence forms the model knows, also for a core trained
without a teacher; longer chains and new sentence forms fail ([first trained core](../notes/results/tiny-core.md)).
`04-inner-world.md` and `05-toddler-school.md` are the larger versions.

**Idea (owner).** Show the model a ball on the left, as an image or as text. It answers with a picture of a ball on the left and
the text "ball left". Tell it "ping" and it answers "pong", maybe with a paddle icon. Simple Q/A embeddings from an LLM with visual
associations. This is the first layer. Then scale with the quality of the answers: associations, relations, deduction, pattern transfer,
and whatever else can be generated and looped.

```
text and/or image -> one shared vector (shaped by LLM embeddings)
                  -> JEPA predicts the ANSWER's vector from the question's vector
                  -> mouth: text and/or image
```

## The ladder

| Level | Learns | Example |
|---|---|---|
| 1. Association | this goes with that | ping -> pong + paddle icon |
| 2. Relation | how things connect | ball left, star right: "what is right of the ball?" -> star |
| 3. Deduction | chaining relations | A left of B, B left of C: "where is A from C?" -> left |
| 4. Transfer | same pattern, new things | the same questions with shapes never seen in that role |

Move up only after passing cards that were never trained on.

## Cards come from recipes

The LLM writes a small recipe. Code renders everything from it, so text, image and answer cannot disagree.

```
star left, ball right -> picture
                      -> "star left, ball right"
                      -> the same words drawn inside a picture
                      -> questions with correct answers
```

- Text -> text cards are fine too.
- The picture of a ball, the word "ball" and an image of the word "ball" should land close together.
- Two kinds of cards: **facts to remember** (ping -> pong) and **ideas to combine** (star + left). Only the second kind can test
  generalisation.
- Interactive part: the LLM sees which cards failed and writes more cards near those mistakes. A precomputed corpus runs alongside.

## Tests

| Test | How | Shows |
|---|---|---|
| Combining | train on ball left, ball right, star right; ask for "star left" | ideas, not memorised cards |
| Coming home | opposite of opposite of left -> left; mirror a picture twice -> same picture | relations are real moves in the space |
| Inverse | A left of B -> B right of A | relations are consistent |
| Thinking steps | let the predictor run 1, 2, 4 ... steps before the mouth answers | whether longer chains need more thinking |
| Same place | compare vectors for picture, word and drawn word | eyes and ears share one space |

Cards the LLM writes near a mistake must never be copied from the test cards.

## Doubts

- Text embeddings of "ball left" and "ball right" are probably very close. The images have to pull them apart. Measure this first, it is cheap.
- Levels 1 and 2 should come fairly naturally. Level 3 may not appear from more cards alone, because it needs several steps.

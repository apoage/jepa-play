# Round 136 · Can a synthetic predictor choose a name?

**No width passed.** Even on identical spellings the best frozen JEPA fit solved only 6 of 92 strict groups. Direct cosine solved all 92. Increasing width did not rescue this interface.

| Width | JEPA exact | JEPA alternate | JEPA shuffled | JEPA random | Supervised alternate |
|---|---:|---:|---:|---:|---:|
| 38 | 0–5 | 0–3 | 4–10 | 9–19 | 7–12 |
| 112 | 0–6 | 2–4 | 0–3 | 7–20 | 2–4 |
| 256 | 1–4 | 0–3 | 1–3 | 8–20 | 0–7 |
| Direct cosine | 92 | 36 | 20 | 24 | — |

Ranges cover seeds 11–13. The second checkpoint set reproduced the counts. Direct cosine ignores layout and delay, so 92 groups represent only 23 distinct pairs. Neither the controls nor the second run supply independent additional names.

Use [name_world](../../experiments/name_world.py) to project frozen Glimmer exports through 32 principal directions fitted on 80 training rows. Select 46 token-disjoint country forms with seed 702. Pair them in order and use seeds 702000–702022, two layouts, delays one and three. Require both goals in both preview orders. Compare first spelling, alternate spelling, alternate shifted by two rows, and random unit goals from seed 703. Use [name_choice](../../experiments/name_choice.py) on both sets of frozen 128-world fits (512 training rows each). Every fit at a width must score at least 82 exact and 69 alternate, with alternate beating each control by at least 23. Ties fail.

Python supplied two actions and compared predicted consequences. The model never ran the teacher. This tests static code transfer into a frozen selector. It does not test initialization, factual recall or autonomous planning. Retain direct similarity as a control and reconsider alignment between the predictor’s training goals and the unmixed lexical goals before further scaling.

The earlier predictor learned to match a destination mixed with its partner to a similarly mixed goal. Here the supplied goal is a single projected name. Even identical spellings therefore change the relationship between the target and the correct action. Layout, delay and input distribution also vary. This failure rejects direct reuse under this interface. It cannot isolate lexical transfer ability.

The initial width-112 evaluation used two RTX cards. After review we reran each of the six frozen sets on the opposite hardware class (CMP 170HX or RTX 3090). All six score files matched byte for byte.

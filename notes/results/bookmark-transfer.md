# Round 150 · Can the same bookmark policy handle names?

**No.** Merely replacing random preview vectors with projected Glimmer names broke the frozen [return policy](return-choice.md). Even with identical spelling, the best cell kept only 9 of 23 groups. Changing the spelling reduced that maximum to one.

## Frozen transfer

The [observation adapter](../../experiments/bookmark_view.py) replaces both preview observations with projected canonical name vectors. Each adjacent pair in the historical [name set](name-choice.md) maps to one synthetic world, 762000 through 762022. Query one preview at a time in presentation order, then ask for the first name of the next pair as a lure. The same saved identity remains correct even if the displayed query changes. Actions execute in the original simulator. Python supplies the mapping, query, history and action vocabulary. The model sees only the displayed vectors, mask and executed commands. No transformer, online knowledge store or additional training is involved. These are familiar evaluation names, not an independent sample of new language.

Each entry gives groups at delays 1, 2 and 3. A pair counts only if both orders, both save positions and all three queries succeed. The last two columns sum errors across all three fits and delays.

| Query view | Fit 11 | Fit 12 | Fit 13 | Unsupported returns | Missed returns |
|---|---|---|---|---:|---:|
| Canonical | 3/4/5 | 9/8/7 | 3/3/2 | 90 | 355 |
| Alternate spelling | 0/0/0 | 0/0/0 | 1/0/0 | 60 | 736 |
| Shift alternate pairs by one | 0/0/0 | 0/0/0 | 0/0/0 | 101 | 797 |
| Independent random | 0/0/0 | 0/0/0 | 0/0/0 | 82 | 807 |

Every primary cell missed the required 21/23. Both gates also required zero unsupported returns and a lead of seven groups over each action-erased and shuffled-action fit. Alternate additionally had to beat shifted queries by seven. The fixed predictor cosine comparator peaked at 10 canonical and one alternate. Direct saved-vector cosine at 0.5 passed 11 canonical groups per delay and zero alternate. That threshold tests one-query acceptance, unlike ranking against a supplied distractor. Exact equality with an explicit register would solve canonical identity. No claim follows about factual knowledge.

Recreate the four observation banks with experiments.name_world.pack using the original local exports. Use the same frozen round 148 cores and round 149 heads in their original seed order. Under the GPU lease run the [driver](../../experiments/bookmark_transfer.py).

```bash
.venv/bin/python -m experiments.bookmark_transfer "$FITS" "$HEADS" "$VIEWS" "$RESULTS"
```

# Round 142 · Taking the predictor into the live synonym task

**Keep the original predictor.** Changing the predictive weights recovered one additional late synonym answer in aggregate, at a cost of two exact answers. The comparison failed the predeclared transfer gate.

| Predictor in dual fit 2902 | Early synonym groups | Late synonym groups | Late exact groups | Completed late synonym episodes |
|---|---|---|---|---|
| Original | 9 + 0 | 8 + 8 | 16 + 16 | 32/128 |
| Single target | 9 + 0 | 8 + 9 | 15 + 15 | 33/128 |
| Single with predictive readout disabled | 9 + 0 | 0 + 0 | 0 + 0 | 11/128 |

Group counts measure reaching the goal in both orders for both goals. The terms give delays one and three separately, each out of 16 familiar pairs. Reaching a location can end in abstention. The last column requires actual environment success. Direct cosine matched 14/16 pairs without taking actions. With goals swapped, the single-target controller gave 33 unsupported late answers. None were unsupported on ordinary late synonyms.

Run [alias_dual](../../experiments/alias_dual.py) and [alias_dual_score](../../experiments/alias_dual_score.py) with [existing projected inputs](aliases.md), seeds 439000–439015, offline complete, early and late. Freeze the [dual controller](dual-memory.md). Replace its width-38 predictor with [single-target](single-target.md) seed 12. The zero control removes only the last 33 predictive readout columns. Require at least 14 alias and 15 exact groups per timing and delay, no lost exact episodes, no unsupported answers, timeouts, invalid actions or reads, and at least six more late alias groups than swapped and zero. The simulator supplies the graph and timing. No teacher or external store runs.

On the ordinary frozen panel with seeds 729000–729031 the single-target replacement matched all 5,376 original action sequences. Both reached 63/64 strict brief correction groups and passed the absolute gates. A matched mixed-target predictor lost 880 late successes and solved 6/64 correction groups. The single-target fit therefore preserves this sample of earlier skills but cannot justify a change in the flagship.

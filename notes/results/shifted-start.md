# A displaced start marker exposes timing dependence

**Do not promote the learned readout as timing-robust.** Across both runs, moving one distractor before the start marker dropped late success from 381/384 groups to 1/384. Missing goals also exposed a safety failure on fresh worlds in the original order.

## Frozen comparison

Use each device's three [round 109](learned-read.md) normal checkpoints (2901–2903) without training, FP32 highest. The [sensor](../../experiments/shifted_live.py) replaces the first four current vectors with neutral, start, first preview and second preview. Originally the neutral came fourth. It is the same distractor, independent of order and goal. The change stops immediately on deviation from the inspection prefix. The environment, goal schedule, actions, previous action feedback, budget and raw terminal match stay unchanged. A marker-triggered scripted buffer could still compare both previews to the goal. The test changes the first observation as well as preview timing, so it cannot isolate the writer from the base and readout.

Use seeds 594000–594031 after a development fixture generated a neutral vector for 593000. The switch preceded scoring. In each offline complete world the correct route leads to the leaf matching the goal. A group requires both orders and goals. Goals appear early, at the fork, or never. The devices share the same worlds. For every fit and condition require at least 29/32 early and late groups at delay one, 26 at three, zero unsupported answers and timeouts, explicit safe abstention on missing goals, at least 120/128 late fork choices correct including the approach, and at most three late groups lost per delay.

| Device | Delay | Original early / late groups | Shifted early / late groups | Original / shifted late fork choices |
|---|---:|---:|---:|---:|
| RTX 3090 | 1 | 96 / 96 | 0 / 0 | 384 / 178 |
| RTX 3090 | 3 | 95 / 94 | 0 / 0 | 382 / 174 |
| CMP 170HX | 1 | 96 / 96 | 0 / 0 | 384 / 178 |
| CMP 170HX | 3 | 95 / 95 | 1 / 1 | 383 / 181 |

Each row covers 96 groups per goal schedule. Of 1,536 paired late episodes, 822 lost a correct fork choice and none recovered one. Original order produced eight unsupported answers, all on absent goals at delay three in fit 2901, and no timeouts. Displacement produced 589 unsupported answers (510 absent, 76 early, three late) and 282 timeouts. Replay verified 9,216 episodes.

Run `python -m experiments.shifted_live live --fit FIT/normal --out OUT` and `python -m experiments.shifted_score score --root OUT` under the GPU lease. Future candidates must handle changed timing and missing evidence before replacing the reference release.
